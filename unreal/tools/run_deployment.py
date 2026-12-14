"""Capture or time the Unity-style Standard and Custom paths in standalone Unreal."""

import argparse
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import shutil
from statistics import median, quantiles
import subprocess
import sys
from uuid import uuid4

import numpy as np
from PIL import Image
from deployment_cameras import deployment_cameras
from input_validation import load_json, sha256, validate_batch, validate_diffsoup_bake, within

CUSTOM_MODES = {
    "triangle-splatting": "triangle_unity_raster",
    "2dts": "d2ts_unity_raster",
    "mesh-splatting": "mesh_unity_centroid_4x",
    "diffsoup": "diffsoup_unity_raster",
}


def fps_scene_args(quality):
    # MeshSuite submits its own RDG. RenderOffscreen alone still draws the Entry world.
    return [] if quality else ["-ExecCmds=ShowFlag.Rendering 0"]


def verify_scene_disabled(log):
    # Check the applied value, not just the echoed command line.
    if not any(line.rstrip().endswith(']ShowFlag.Rendering = "0"')
               for line in log.read_text(encoding="utf-8", errors="replace").splitlines()):
        raise RuntimeError(f"UE did not confirm ShowFlag.Rendering 0. Inspect {log}")


def encode_images(output, references, size):
    width, height = size
    rendered = output / "renders"
    rendered.mkdir()
    for view, ref in references:
        name = view["view"]
        pixels = np.fromfile(output / name / "ue_rgba.f32", dtype="<f4").reshape(height, width, 4)
        if not np.isfinite(pixels).all() or not np.any(pixels[..., 3] > 0):
            raise ValueError(f"Invalid or blank Unity-style output: {name}")
        remaining = 1 - np.clip(pixels[..., 3:], 0, 1)
        rgb = pixels[..., :3] + remaining * np.asarray(ref["background_rgb"], dtype=np.float32)
        Image.fromarray(np.rint(np.clip(rgb, 0, 1) * 255).astype(np.uint8)).save(rendered / f"{name}.png")


def verify_receipt(raw, selected, method, deployment, checkpoint, size, quality, warmup, iterations,
                   *, expected_rhi="D3D12", engine_managed_timing=False, launch_surface="offscreen"):
    target = "rgba32f" if quality else "rgba8_unorm"
    mode = "standard" if deployment == "standard" else CUSTOM_MODES[method]
    scaling = 4 if mode == "mesh_unity_centroid_4x" else 1
    bounded = not quality and not engine_managed_timing
    pacing = "bounded_gpu_completion" if bounded else "engine_managed"
    viewport_clock = not quality and engine_managed_timing and launch_surface == "windowed"
    clock = "ue_frame_clock_at_viewport_tick" if viewport_clock else "on_begin_frame_wall_clock"
    if raw.get("frame_time_source") != clock:
        raise ValueError(f"Expected player timing source {clock}, got {raw.get('frame_time_source')}. "
                         "Rebuild the player from the same checkout as this runner.")
    if (raw["method"] != method or raw["render_mode"] != mode or raw["render_scaling"] != scaling
            or raw["render_target"] != target or raw["checkpoint_sha256"] != checkpoint
            or raw.get("rhi") != expected_rhi or raw.get("depth_target") != "d24_unorm_s8"
            or raw.get("outer_targets") != "persistent_per_player"
            or raw.get("frame_pacing") != pacing
            or raw.get("launch_surface", "offscreen") != launch_surface
            or raw.get("max_frames_in_flight") != (2 if bounded else None)
            or raw.get("image_readback") is not quality
            or (raw["width"], raw["height"]) != size
            or (raw["color_msaa_samples"], raw["depth_msaa_samples"]) != (2, 2)
            or raw["warmup_per_view"] != warmup or raw["iterations_per_view"] != iterations
            or [v["view"] for v in raw["views"]] != [view["view"] for view, _ in selected]):
        raise ValueError(f"The player receipt differs from the Unity-style render job (expected {expected_rhi})")
    if deployment == "standard" and (raw.get("geometry_submission"), raw.get("vertex_input")) != (
            "indexed", "hardware_streams"):
        raise ValueError("The Standard render did not report indexed hardware vertex streams")
    durations = []
    for view in raw["views"]:
        times = view["engine_frame_samples_ms"]
        drain = view.get("gpu_drain_ms")
        wall_ms = view.get("timed_wall_ms", None if viewport_clock else sum(times))
        if (len(times) != iterations or view["submitted_frames"] != warmup + iterations
                or view["gpu_completed_frames"] != view["submitted_frames"]
                or drain is None or not math.isfinite(drain) or drain < 0
                or wall_ms is None or not math.isfinite(wall_ms) or wall_ms <= 0
                or any(not math.isfinite(ms) or ms <= 0 for ms in times)):
            raise ValueError(f"Invalid timing or missing GPU completions in view {view['view']}")
        durations.extend(times)
    return durations


def validate_standard_job(path, job, model, root, references, cameras, train_count):
    first = references[0][1]
    names = [view["name"] for view in job["views"]]
    if (job["checkpoint_sha256"] != first["checkpoint_sha256"]
            or (job["width"], job["height"]) != (first["width"], first["height"])
            or (job["near"], job["far"]) != (0.01, 300.0)
            or job["triangle_count"] != first["triangle_count"]
            or names != [view["view"] for view, _ in references]):
        raise ValueError("The Standard job does not match the input batch and complete held-out views")
    background = "white" if first["background_rgb"] == [1, 1, 1] else "black"
    if job["background_color"] != background:
        raise ValueError("The Standard job uses a different background")
    if first["method"] == "diffsoup":
        validate_diffsoup_bake(job, model)
        if job["bake_training_views"] != train_count:
            raise ValueError(f"DiffSoup bake used {job['bake_training_views']} training views, expected {train_count}")
    elif (job["method"] != first["method"] or job["appearance"] != "sh_dc_vertex_color"
            or Path(job["asset"]).resolve() != model.parent
            or (path.parent / "colors.bin").stat().st_size != job["vertex_count"] * 4):
        raise ValueError("The Standard job does not point to the matching SH-DC mesh")
    for standard, camera, (view, _) in zip(job["views"], cameras, references):
        clip = np.asarray(standard["clip_rows"], dtype=np.float32)
        if not np.array_equal(clip, np.asarray(camera["clip_rows"], dtype=np.float32)):
            raise ValueError(f"Standard job has a different COLMAP projection for {view['view']}")
        expected_gt = within(root, view["directory"]) / "gt.png"
        standard_gt = Path(standard["gt"]).resolve(strict=True)
        if standard_gt != expected_gt:
            with Image.open(standard_gt) as a, Image.open(expected_gt) as b:
                if a.size != b.size or a.convert("RGB").tobytes() != b.convert("RGB").tobytes():
                    raise ValueError(f"Standard job has different GT pixels for {view['view']}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--colmap-sparse", type=Path, help="COLMAP sparse folder; also overrides the Standard job source")
    parser.add_argument("--standard-job", type=Path, help="Prepared job.json from the Standard capture tools")
    parser.add_argument("--deployment", choices=("standard", "custom"), default="custom")
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--player", type=Path)
    parser.add_argument("--graphics-adapter", type=int, help="UE graphics adapter index")
    parser.add_argument("--stage", choices=("quality", "fps"), required=True)
    parser.add_argument("--view", action="append", help="Optional quality smoke-test view")
    parser.add_argument("--fps-pacing", choices=("bounded", "engine"),
                        help="FPS pacing strategy (default: bounded)")
    parser.add_argument("--fps-windowed", action="store_true",
                        help="Use an evaluation-resolution window. With engine pacing, sample the UE frame clock")
    parser.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args()
    if not args.prepare_only and sys.platform not in {"win32", "linux"}:
        parser.error("The UE deployment player supports Windows and Linux")
    if args.graphics_adapter is not None and args.graphics_adapter < 0:
        parser.error("--graphics-adapter must be nonnegative")
    expected_rhi = "Vulkan" if sys.platform == "linux" else "D3D12"
    graphics_args = (["-vulkan", "-ini:Engine:[ConsoleVariables]:r.Vulkan.Depth24Bit=1"]
                     if expected_rhi == "Vulkan" else
                     ["-d3d12", "-ini:Engine:[ConsoleVariables]:r.D3D12.Depth24Bit=1"])
    if args.graphics_adapter is not None:
        graphics_args += [f"-graphicsadapter={args.graphics_adapter}"]
    quality = args.stage == "quality"
    if quality and (args.fps_pacing is not None or args.fps_windowed):
        parser.error("--fps-pacing and --fps-windowed require --stage fps")
    engine_managed_timing = args.fps_pacing == "engine"
    launch_surface = "windowed" if args.fps_windowed else "offscreen"
    is_standard = args.deployment == "standard"
    if is_standard and not args.standard_job:
        parser.error("Standard uses --standard-job")
    if not is_standard and (not args.colmap_sparse or args.standard_job):
        parser.error("Custom uses --colmap-sparse")
    if args.view and not quality:
        parser.error("FPS uses the first, middle, and last held-out views")
    if not args.prepare_only and (args.player is None or not args.player.is_file()):
        parser.error("Provide a packaged UE player using --player")

    root = args.input.resolve(strict=True)
    references = validate_batch(root)
    batch = load_json(root / "batch.json")
    method = batch["method"]
    if method not in CUSTOM_MODES:
        raise ValueError("This entry point does not support the requested method and deployment")
    model = within(root, batch["model"])
    config = load_json(root / "resolved_config.json")
    size = (references[0][1]["width"], references[0][1]["height"])
    surface_args = [f"-ResX={size[0]}", f"-ResY={size[1]}", "-ForceRes"] if args.fps_windowed else ["-RenderOffscreen"]
    player_environment = None
    if sys.platform == "linux" and args.fps_windowed:
        player_environment = os.environ.copy()
        if not player_environment.get("DISPLAY"):
            player_environment["DISPLAY"] = ":0"
    if any((ref["width"], ref["height"]) != size for _, ref in references):
        raise ValueError("The held-out views must use one common resolution")
    sparse = args.colmap_sparse
    if is_standard:
        standard_job = args.standard_job.resolve(strict=True)
        standard_settings = load_json(standard_job)
        if sparse is None:
            source = standard_settings.get("colmap_sparse")
            if source:
                sparse = Path(source)
            elif method == "diffsoup":
                sparse = Path(standard_settings["asset"]).parent / "sparse" / "0"
            else:
                parser.error("Pass --colmap-sparse for a Standard job without a recorded COLMAP source")
    sparse = sparse.resolve(strict=True)
    by_name = {view["view"]: (view, ref) for view, ref in references}
    camera_protocol = deployment_cameras(config, sparse, method, size, by_name)
    cameras = camera_protocol.cameras
    names = [camera["name"] for camera in cameras]
    references = [by_name[name] for name in names]
    provenance = {"dataset": camera_protocol.dataset, "image_dir": camera_protocol.image_dir,
                  "batch_sha256": sha256(root / "batch.json"),
                  "colmap_sha256": {name: sha256(sparse / name) for name in ("cameras.bin", "images.bin")}}
    if is_standard:
        validate_standard_job(standard_job, standard_settings, model, root, references, cameras,
                              camera_protocol.training_views)

    last = len(references) - 1
    if quality:
        if args.view and (len(set(args.view)) != len(args.view) or not set(args.view).issubset(names)):
            parser.error("Unknown or repeated --view")
        indices = [i for i, name in enumerate(names) if not args.view or name in args.view]
        warmup, iterations, repeat = 1, 1, 1
    else:
        if len(references) < 3:
            parser.error("FPS requires at least three held-out views")
        indices = [0, round(last / 2), last]
        warmup, iterations, repeat = 60, 180, 3

    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "_" + uuid4().hex[:8]
    output = args.output_root.resolve() / stamp
    selected = [references[i] for i in indices]
    receipt = []
    print(f"Unity-style {method} {args.deployment} {args.stage}: {output}", flush=True)
    for i in range(repeat):
        run = output / f"run_{i+1:02d}"
        run.mkdir(parents=True)
        capture = run / "capture"
        job = run / "job.json"
        settings = {
            "manifest": str(model),
            "output": str(capture),
            "references": [str(within(root, v["directory"]) / "reference.json") for v, _ in selected],
            "unity_protocol": True,
            "input_provenance": provenance,
            "capture_quality": quality,
            "warmup": warmup,
            "iterations": iterations,
        }
        if is_standard:
            settings.update(standard_job=str(standard_job), standard_8bit_target=not quality)
        else:
            settings["unity_cameras"] = [cameras[j] for j in indices]
        if engine_managed_timing:
            settings["engine_managed_timing"] = True
        job.write_text(json.dumps(settings, indent=2), encoding="utf-8")
        if args.prepare_only:
            continue

        log = run / "unreal.log"
        command = [str(args.player.resolve()), "-MeshSuiteContinuous", f"-MeshSuiteContinuousJob={job}",
                   *graphics_args, *surface_args, *fps_scene_args(quality), "-windowed", "-novsync", "-unattended",
                   "-nosplash", "-nosound", f"-abslog={log}"]
        print(f"Launching run {i+1}/{repeat}. Log: {log}", flush=True)
        try:
            with (run / "stdout.log").open("wb") as stream:
                code = subprocess.run(command, env=player_environment, stdout=stream,
                                      stderr=subprocess.STDOUT, timeout=600).returncode
        except subprocess.TimeoutExpired as error:
            raise RuntimeError(f"Standalone UE timed out after {error.timeout}s. Inspect {log}") from error
        if code:
            raise RuntimeError(f"Standalone UE exited with {code}. Inspect {log}")
        result = capture / "continuous_result.json"
        if not result.is_file():
            raise RuntimeError(f"Standalone UE exited without a result. Inspect {log} or {run / 'stdout.log'}")
        raw = load_json(result)
        durations = verify_receipt(raw, selected, method, args.deployment, batch["checkpoint_sha256"],
                                   size, quality, warmup, iterations, expected_rhi=expected_rhi,
                                   engine_managed_timing=engine_managed_timing, launch_surface=launch_surface)
        if quality:
            encode_images(capture, selected, size)
        else:
            verify_scene_disabled(log)
        receipt.append((raw, durations))

    if args.prepare_only:
        return
    if quality:
        gt = capture / "gt"
        gt.mkdir()
        for view, _ in selected:
            shutil.copyfile(within(root, view["directory"]) / "gt.png", gt / f'{view["view"]}.png')
        print(f"Render PNGs: {capture / 'renders'}")
        print(f"Matched GT PNGs: {gt}")
    else:
        devices = {(raw["gpu_adapter"], raw["rhi"]) for raw, _ in receipt}
        if len(devices) != 1:
            raise ValueError("UE runs disagree on GPU or RHI")
        adapter, rhi = devices.pop()
        runs = []
        for raw, times in receipt:
            drain_by_view = {view["view"]: view["gpu_drain_ms"] for view in raw["views"]}
            wall_ms = sum(view.get("timed_wall_ms", sum(view["engine_frame_samples_ms"])) for view in raw["views"])
            wall_ms_with_drain = wall_ms + sum(drain_by_view.values())
            runs.append({"timed_frames": len(times), "p50_ms": median(times),
                         "p90_ms": quantiles(times, n=10, method="inclusive")[-1],
                         "timed_wall_ms": wall_ms,
                         "gpu_drain_ms_by_view": drain_by_view,
                         "wall_fps_including_view_drain": 1000 * len(times) / wall_ms_with_drain})
        p50 = median(run["p50_ms"] for run in runs)
        p90 = median(run["p90_ms"] for run in runs)
        protocol = receipt[0][0]
        summary = {"dataset": camera_protocol.dataset, "scene": camera_protocol.scene, "method": method,
                   "deployment": args.deployment,
                   "measurement_kind": "standalone UE continuous wall-clock frame intervals",
                   "render_mode": receipt[0][0]["render_mode"], "render_scaling": receipt[0][0]["render_scaling"],
                   "checkpoint_sha256": batch["checkpoint_sha256"], "resolution": size,
                   "input_provenance": provenance, "outer_targets": "persistent_per_player",
                   "views": [v["view"] for v, _ in selected], "gpu_adapter": adapter, "rhi": rhi,
                   "requested_adapter_index": args.graphics_adapter,
                   "render_target": "rgba8_unorm", "msaa_samples": 2, "depth_target": protocol["depth_target"],
                   "frame_pacing": protocol["frame_pacing"], "max_frames_in_flight": protocol.get("max_frames_in_flight"),
                   "launch_surface": launch_surface,
                   "frame_time_source": protocol["frame_time_source"],
                   "default_scene_rendering": False,
                   "image_readback": False,
                   "warmup_per_view": warmup, "iterations_per_view": iterations, "runs": runs,
                   "p50_ms": p50, "p90_ms": p90,
                   "p50_fps": 1000 / p50, "p90_fps": 1000 / p90}
        (output / "benchmark_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
