#!/usr/bin/env python3
"""Capture and benchmark one MeshSuite scene and method in Blender Vulkan."""

import argparse
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import shutil
from statistics import median
import subprocess
import sys
from uuid import uuid4

from mipnerf360_protocol import METHODS, SCENE_VIEWS, load_json, sha256, verified_camera_job, verify_config, within


TOOLS = Path(__file__).resolve().parent
REPO = TOOLS.parents[1]
UE_SORT_HEADERS = (REPO / "unreal/MeshSuiteNativeUE/Plugins/MeshSuiteNativeRenderer"
                   / "Source/MeshSuiteNativeRenderer/Private")
MODES = ("standard", "custom")
SORTED_METHODS = ("2dts", "triangle-splatting")
WARMUP, FRAMES, REPEATS = 60, 180, 3


def run_logged(command, log, env):
    with log.open("w", encoding="utf-8") as stream, subprocess.Popen(
        [str(arg) for arg in command], cwd=REPO, env=env, stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace",
    ) as child:
        for line in child.stdout:
            stream.write(line)
            stream.flush()
            print(line, end="", flush=True)
        if child.wait():
            raise RuntimeError(f"{command[0]} exited with status {child.returncode}. See {log}")


def executable(command):
    resolved = shutil.which(str(command))
    if resolved is None:
        raise ValueError(f"Executable not found: {command}")
    return Path(resolved).resolve()


def read_inputs(args):
    batch_file = args.input / "batch.json"
    batch = load_json(batch_file)
    method, scene = batch["method"], args.scene
    if batch.get("schema_version") != 1 or method not in METHODS:
        raise ValueError("Expected a MeshSuite native-renderer batch.json")
    image_dir = verify_config(args.input, scene, method)
    views = batch["views"]
    if len(views) < 3 or len(views) != batch["view_count"]:
        raise ValueError(f"Invalid held-out view count for {scene}")
    if args.camera_job is None and len(views) != SCENE_VIEWS.get(scene):
        raise ValueError(f"Unexpected Mip-NeRF 360 test view count for {scene}")
    names = {v["view"] for v in views}
    if len(names) != len(views) or (args.view and args.view not in names):
        raise ValueError("Duplicate test views or the requested view is missing")
    first = load_json(within(args.input, Path(views[0]["directory"]) / "reference.json"))
    size = [first["width"], first["height"]]
    if min(size) < 1:
        raise ValueError("Invalid evaluation resolution")
    batch_hash = sha256(batch_file)
    if args.expected_batch_sha256 and batch_hash != args.expected_batch_sha256.lower():
        raise ValueError("Input batch SHA-256 differs from the requested reference")
    camera_source = {}
    if args.camera_job:
        verified_camera_job(args.camera_job, batch, size)
        camera_source["camera_job_sha256"] = sha256(args.camera_job)
    else:
        camera_source["colmap_sha256"] = {
            name: sha256(args.colmap_sparse / name) for name in ("cameras.bin", "images.bin")
        }
    return method, [view["view"] for view in views], {
        "scene": scene, "method": method, "resolution": size, "checkpoint_sha256": batch["checkpoint_sha256"],
        "batch_sha256": batch_hash, **camera_source,
        "image_dir": image_dir,
    }


def custom_arguments(method):
    if method == "diffsoup":
        return ["--diffsoup-color-stage", "fragment", "--aligned-diffsoup-buffers"]
    stage = "--mesh-sh-stage" if method == "mesh-splatting" else "--triangle-sh-stage"
    return [stage, "vertex", "--sh-layout", "contiguous", "--sh-storage", "buffer", "--aligned-vertex-buffers"]


def verify_receipt(path, expected, target, gpu_name):
    receipt = load_json(path)
    for key in ("scene", "method", "resolution", "checkpoint_sha256", "batch_sha256",
                "colmap_sha256", "camera_job_sha256"):
        if receipt.get(key) != expected.get(key):
            raise ValueError(f"{key} differs from selected input in {path}")
    if (receipt["gpu_backend"] != "VULKAN" or receipt["color_format"] != target
            or receipt["msaa_samples"] != 1 or not receipt["meshsuite_protocol"]
            or receipt["input_provenance"]["image_dir"] != expected["image_dir"]
            or gpu_name.casefold() not in receipt["gpu_renderer"].casefold()):
        raise ValueError(f"Unexpected Blender render backend or protocol in {path}")
    method = expected["method"]
    if receipt["deployment"] != "standard":
        if method == "diffsoup":
            actual = (receipt.get("custom_diffsoup_storage"), receipt.get("custom_color_stage"))
            if actual != ("buffer", "fragment_alpha_cutout_depth_and_colormlp"):
                raise ValueError(f"Unexpected DiffSoup Custom shader path in {path}")
        elif (receipt.get("custom_sh_stage"), receipt.get("custom_sh_storage"),
              receipt.get("custom_geometry_storage"), receipt.get("custom_render_scaling")) != (
                  "vertex_shader", "buffer", "buffer", 4 if method == "mesh-splatting" else 1):
            raise ValueError(f"Unexpected Custom Vertex SH path in {path}")
    if receipt["deployment"] != "custom":
        if method == "diffsoup":
            if receipt.get("baked_asset_sha256") != expected["baked_asset_sha256"]:
                raise ValueError(f"Unexpected DiffSoup atlas in {path}")
        elif receipt.get("standard_vertex_color_format") != "rgba8_unorm":
            raise ValueError(f"Unexpected Standard vertex color format in {path}")
    return receipt


def benchmark(args, launch, base, method, expected, names, session, env, capture=None):
    windowed = args.fps_surface == "viewport"
    kind = "blender_window_redraw_and_swap" if windowed else "blender_offscreen_batch_throughput"
    field = "fps_viewport_p50" if windowed else "fps_including_drain"
    width, height = expected["resolution"]
    surface = ["--window-geometry", 0, 0, width, height] if windowed else ["--background"]
    if windowed and args.no_window_frame:
        surface += ["--no-window-frame"]
    timing = ["--viewport-fps", "--match-viewport-size"] if windowed else []
    records = {mode: [] for mode in MODES}
    runs = {mode: [] for mode in MODES}
    ordered = names if args.camera_job else sorted(names)
    sampled = [ordered[0], ordered[round((len(ordered) - 1) / 2)], ordered[-1]]

    for trial in range(1, REPEATS + 1):
        for mode in MODES if trial % 2 else reversed(MODES):
            folder = session / f"{mode}_{trial:02d}"
            custom = custom_arguments(method) if mode == "custom" else []
            audit = ["--expected-gpu-uuid", args.expected_gpu_uuid] if args.expected_gpu_uuid else []
            run_logged(launch[:1] + surface + launch[1:] + base + custom + timing + [
                "--deployment", mode, "--output", folder, "--fps-color-format", "RGBA8",
                "--warmup", WARMUP, "--iterations", FRAMES,
            ] + audit, folder.with_suffix(".log"), env)
            path = folder / "benchmark_run.json"
            run = verify_receipt(path, expected, "RGBA8", args.expected_gpu)
            if (run["deployment"] != mode or run["measurement_kind"] != kind
                    or run["timed_image_readback_per_frame"] or run["default_scene_rendering"]
                    or run["presents_render_target"] or run["timed_frames"] != 3 * FRAMES
                    or [v["view"] for v in run["views"]] != sampled
                    or (args.expected_gpu_uuid and run.get("nvidia_gpu_uuid") != args.expected_gpu_uuid)):
                raise ValueError(f"Invalid timing receipt in {path}")
            for view in run["views"]:
                if ((view["warmup_frames"], view["timed_frames"]) != (WARMUP, FRAMES)
                        or not within(folder, view["render_png"]).is_file() or view["covered_pixels"] < 1):
                    raise ValueError(f"Incomplete timed view or image in {path}")
            records[mode].append(run)
            runs[mode].append(str(path.relative_to(session)))

    hardware = {(r["gpu_renderer"], r["blender"], r["host_platform"]) for group in records.values() for r in group}
    if len(hardware) != 1:
        raise ValueError("Benchmark runs used different GPU adapters or Blender versions")
    renderer, version, host = hardware.pop()
    if capture and (renderer, version, host) != (capture["gpu_renderer"], capture["blender"], capture["host_platform"]):
        raise ValueError("Quality and FPS used different GPU adapters or Blender versions")
    summary = []
    for mode, group in records.items():
        if windowed:
            p50 = median(r["p50_ms"] for r in group)
            values = {"p50_ms": p50, "p90_ms": median(r["p90_ms"] for r in group), field: 1000 / p50,
                      "wall_fps_including_view_drain": median(r["wall_fps_including_view_drain"] for r in group)}
        else:
            values = {field: median(r[field] for r in group)}
        if not math.isfinite(values[field]) or values[field] <= 0:
            raise ValueError(f"Invalid benchmark rate for {mode}")
        summary.append({"deployment": mode, **values})
        print(f"{mode}: {values[field]:.2f} {field}", flush=True)
    report = {**expected, "blender": version, "gpu_backend": "VULKAN", "gpu_renderer": renderer,
              "host_platform": host, "measurement_kind": kind, "comparison_metric": field,
              "color_format": "RGBA8", "msaa_samples": 1, "views": sampled, "warmup_per_view": WARMUP,
              "timed_frames_per_view": FRAMES, "repeats": REPEATS, "runs": runs, "summary": summary}
    if args.expected_gpu_uuid:
        report["nvidia_gpu_uuid"] = args.expected_gpu_uuid
    (session / "benchmark_summary.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--blender", default="blender", help="Blender 5.3.1 executable or PATH name")
    parser.add_argument("--input", type=Path, required=True, help="Existing MeshSuite native-renderer batch directory")
    camera_source = parser.add_mutually_exclusive_group(required=True)
    camera_source.add_argument("--colmap-sparse", type=Path, help="Scene's sparse/0 with cameras.bin and images.bin")
    camera_source.add_argument("--camera-job", type=Path, help="Archived UE Standard camera job")
    parser.add_argument("--scene", required=True)
    parser.add_argument("--output", type=Path, required=True, help="Root for a new run directory")
    parser.add_argument("--stage", choices=("all", "quality", "fps"), default="all")
    parser.add_argument("--view", help="One held-out view to capture in the quality stage")
    parser.add_argument("--fps-surface", choices=("viewport", "offscreen"), default="viewport")
    parser.add_argument("--no-window-frame", action="store_true",
                        help="Disable window decorations during windowed viewport FPS on Linux")
    parser.add_argument("--baked-asset", type=Path, help="Same-checkpoint training-view DiffSoup .triasset directory")
    parser.add_argument("--expected-batch-sha256", help="Pin the input bundle to a previous comparison")
    parser.add_argument("--expected-atlas-sha256", help="Pin the baked atlas to a previous comparison")
    parser.add_argument("--expected-gpu", default="", help="Expected Vulkan renderer name substring, e.g. RTX 4090")
    parser.add_argument("--gpu-device", help="Blender Vulkan device index or identifier")
    parser.add_argument("--expected-gpu-uuid", help="NVIDIA adapter UUID to verify after each FPS trial")
    parser.add_argument("--no-native-reference", action="store_true", help="Score GT when native PNGs were pruned")
    parser.add_argument("--metrics-python", default=sys.executable)
    parser.add_argument("--lpips-device", default="cpu")
    parser.add_argument("--ssim-device", default="cpu")
    parser.add_argument("--skip-metrics", action="store_true", help="Capture quality PNGs without running VGG scoring")
    parser.add_argument("--cxx", default=os.environ.get("CXX", "c++"), help="Linux C++ compiler executable")
    parser.add_argument("--sort-library", type=Path, help="Use a prebuilt library from blender/tools/unity_depth_sort.cpp")
    args = parser.parse_args()
    if args.view and args.stage != "quality":
        parser.error("--view requires --stage quality")
    if args.stage != "quality" and args.fps_surface == "viewport" and sys.platform.startswith("linux") and not (
        os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")
    ):
        parser.error("Viewport FPS requires an accessible graphical session. Select --stage quality or --fps-surface offscreen over headless SSH.")

    args.input = args.input.resolve(strict=True)
    if args.colmap_sparse:
        args.colmap_sparse = args.colmap_sparse.resolve(strict=True)
    if args.camera_job:
        args.camera_job = args.camera_job.resolve(strict=True)
    method, names, expected = read_inputs(args)
    if method == "diffsoup" and args.baked_asset is None:
        parser.error("DiffSoup requires --baked-asset for the Standard deployment")
    if args.expected_atlas_sha256 and args.baked_asset is None:
        parser.error("--expected-atlas-sha256 requires --baked-asset")
    blender = executable(args.blender)
    version = subprocess.check_output([str(blender), "--version"], text=True, encoding="utf-8").splitlines()[0]
    if not version.startswith("Blender 5.3.1 ") and version != "Blender 5.3.1":
        parser.error(f"Expected Blender 5.3.1 for parity, got {version}")

    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    session = args.output.resolve() / f"{args.scene}_{method}_{stamp}_{uuid4().hex[:8]}"
    session.mkdir(parents=True)
    print(f"Session {session}", flush=True)
    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    for key, name in (("BLENDER_USER_RESOURCES", "blender_user"), ("TMPDIR", "tmp")):
        path = session / name
        path.mkdir()
        env[key] = str(path)
    env["TMP"] = env["TEMP"] = env["TMPDIR"]

    launch = [blender, "--factory-startup", "--gpu-backend", "vulkan"]
    if args.gpu_device is not None:
        launch += ["--gpu-device", args.gpu_device, "--gpu-device-no-fallback"]
    if args.stage != "quality" and args.fps_surface == "viewport":
        launch += ["--gpu-vsync", "off"]
    launch += ["--python-exit-code", "5", "--python", TOOLS / "run_mesh_batch.py", "--"]
    base = ["--input", args.input, "--scene", args.scene, "--method", method, "--meshsuite-protocol"]
    if args.camera_job:
        base += ["--camera-job", args.camera_job]
    else:
        base += ["--sparse", args.colmap_sparse]
    reference_modes = ("gt",) if args.no_native_reference else ("gt", "native")
    if args.no_native_reference:
        base += ["--no-native-reference"]
    if args.expected_gpu:
        base += ["--expected-gpu", args.expected_gpu]
    if method in SORTED_METHODS:
        library = args.sort_library
        if library is None:
            if not sys.platform.startswith("linux"):
                parser.error("Supply a native --sort-library on hosts other than Linux")
            library = session / "mesh_suite_draw_order.so"
            run_logged([executable(args.cxx), "-std=c++17", "-O2", "-fPIC", "-shared",
                        "-I", UE_SORT_HEADERS, TOOLS / "unity_depth_sort.cpp", "-o", library],
                       session / "sort_build.log", env)
        base += ["--triangle-sort-library", library.resolve(strict=True)]
    if method == "diffsoup":
        asset = args.baked_asset.resolve(strict=True)
        atlas = sha256(asset / "atlas.png")
        if args.expected_atlas_sha256 and atlas != args.expected_atlas_sha256.lower():
            raise ValueError("Baked atlas SHA-256 differs from the requested reference")
        manifest = sha256(asset / "manifest.json")
        expected["baked_asset_sha256"] = {"manifest.json": manifest, "atlas.png": atlas}
        base += ["--baked-asset", asset, "--bake-manifest-sha256", manifest, "--bake-atlas-sha256", atlas]

    quality = session / "quality"
    capture = None
    if args.stage != "fps":
        select = ["--view", args.view] if args.view else []
        run_logged(launch[:1] + ["--background"] + launch[1:] + base + custom_arguments(method) + select
                   + ["--output", quality], session / "quality.log", env)
        capture = verify_receipt(quality / "capture.json", expected, "RGBA32F", args.expected_gpu)
        selected = {args.view} if args.view else set(names)
        images = {f"{name}.png" for name in selected}
        if ({v["view"] for v in capture["views"]} != selected or len(capture["views"]) != len(selected)
                or any({p.name for p in (quality / mode).glob("*.png")} != images for mode in (*reference_modes, *MODES))):
            raise ValueError(f"Incomplete quality capture in {quality}")
    if args.stage != "quality":
        benchmark(args, launch, base, method, expected, names, session, env, capture)
    if args.stage != "fps" and not args.skip_metrics:
        python = executable(args.metrics_python)
        env["PYTHONPATH"] = os.pathsep.join(filter(None, (str(REPO), env.get("PYTHONPATH"))))
        for mode in (MODES if args.no_native_reference else ("native", *MODES)):
            report = session / f"{mode}_metrics.json"
            run_logged([python, "-B", REPO / "tools/evaluate_deployment_images.py", "--prediction", quality / mode,
                        "--ground-truth", quality / "gt", "--with-lpips", "--lpips-net", "vgg",
                        "--lpips-device", args.lpips_device, "--ssim-device", args.ssim_device, "--output", report],
                       session / f"{mode}_metrics.log", env)
            if load_json(report)["test"]["count"] != len(selected):
                raise ValueError(f"Mismatch in quality score count in {report}")
    print(f"Results: {session}")


if __name__ == "__main__":
    try:
        main()
    except (OSError, RuntimeError, ValueError, KeyError, subprocess.SubprocessError) as error:
        raise SystemExit(str(error)) from error
