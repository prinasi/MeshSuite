#!/usr/bin/env python3
"""Compare Blender to existing MeshSuite UE/Unity deployments using archived UE jobs."""

import argparse
import csv
import fcntl
import json
from math import prod
import os
from pathlib import Path
import shutil
import subprocess
import sys

from mipnerf360_protocol import load_json, sha256


REPO = Path(__file__).resolve().parents[2]
TOOLS = Path(__file__).resolve().parent


def save_json(path, obj):
    path.write_text(json.dumps(obj, indent=2) + "\n", encoding="utf-8")


def audit_gpu(session, process_log, gpu, expected_uuid=None, allow_idle_gui=(), allow_active_compositor=False):
    allowed_idle = {"Xorg", "gnome-shell", *allow_idle_gui}
    allowed_active = {"Xorg", "gnome-shell"} if allow_active_compositor else set()
    trials = [load_json(p) for p in session.glob("*_??/benchmark_run.json")]
    own_pids = {str(trial["pid"]) for trial in trials}
    observed = set()
    for line in process_log.read_text().splitlines():
        if line.startswith("#") or not line.strip():
            continue
        parts = line.split()
        if len(parts) < 14:
            raise RuntimeError(f"Invalid GPU process sample: {line}")
        _, _, adapter, pid, _, *utilization, name = parts
        if pid == "-":
            continue
        active = any(v not in {"0", "-"} for v in utilization[:6])
        if pid in own_pids:
            if int(adapter) == gpu:
                observed.add(pid)
            elif active:
                raise RuntimeError(f"Blender drew on an unselected adapter: {line.strip()}")
        elif (active and name not in allowed_active) or (not active and name not in allowed_idle):
            raise RuntimeError(f"Unexpected GPU activity during timing: {line.strip()}")
    verified = expected_uuid and all(trial.get("nvidia_gpu_uuid") == expected_uuid for trial in trials)
    if len(own_pids) != 6 or (not verified and own_pids != observed) or not observed:
        raise RuntimeError("GPU process log did not verify every Blender trial on its intended card")


def prepare(reference, root, export_python):
    dataset, scene, variant = (reference[k] for k in ("dataset", "scene", "method"))
    capture = Path(reference["ue_standard_capture"]) / "run_01/capture"
    ue_run = next(parent for parent in capture.parents if (parent / "input/batch.json").is_file())
    original = ue_run / "input"
    batch = load_json(original / "batch.json")
    model = load_json(original / batch["model"])
    standard_jobs = sorted((ue_run / "standard_job").rglob("job.json"))
    job_path = standard_jobs[-1]
    job = load_json(job_path)
    capture_receipt = load_json(capture / "continuous_result.json")
    checkpoint = reference["checkpoint_sha256"]
    if (any(receipt["checkpoint_sha256"] != checkpoint for receipt in
            (batch, model["source"], job, capture_receipt))
            or capture_receipt["render_mode"] != "standard"
            or any(job[key] != capture_receipt[key] for key in ("width", "height"))):
        raise ValueError("The archived UE capture, camera job and model disagree")
    view_names = {view["view"] for view in batch["views"]}
    gt = capture / "gt"
    if ({path.stem for path in gt.glob("*.png")} != view_names
            or {view["name"] for view in job["views"]} != view_names
            or len(view_names) != int(reference["views"])):
        raise ValueError("The archived UE camera and GT sets disagree")

    unity = REPO / "outputs" / variant / dataset / scene
    asset = unity / "unity_native" / f'{batch["method"]}.triasset'
    if not (asset / "manifest.json").is_file() and batch["method"] == "diffsoup":
        asset = root / "exported" / "diffsoup.triasset"
        if not (asset / "manifest.json").is_file():
            source = REPO / model["source"]["checkpoint"]
            if sha256(source) != checkpoint:
                raise ValueError(f"Cannot restore the DiffSoup asset from a different checkpoint: {source}")
            subprocess.run([export_python, "-B", str(REPO / "tools/export_unity_triasset.py"),
                            "--method", "diffsoup", "--checkpoint", str(source), "--output", str(asset),
                            "--background-color", job["background_color"]], cwd=REPO, check=True)
    shared = load_json(asset / "manifest.json")
    if shared["source"]["checkpoint_sha256"] != checkpoint:
        raise ValueError(f"Unity model uses a different checkpoint: {asset}")
    bake = None
    if batch["method"] == "diffsoup":
        bake = unity / "unity_baked/diffsoup.triasset"
        unity_receipt = load_json(unity / "unity_standard_engine/msbench_run_protocol.json")
        if (unity_receipt["checkpoint_sha256"] != checkpoint
                or unity_receipt["asset_manifest_sha256"] != sha256(bake / "manifest.json")):
            raise ValueError(f"DiffSoup bake differs from Unity capture: {bake}")

    path = root / "input"
    if not (path / "batch.json").is_file():
        (path / "model.triasset/buffers").mkdir(parents=True, exist_ok=True)
        for key, entry in model["buffers"].items():
            source = shared["buffers"][key]
            if entry != source:
                raise ValueError(f"The archived Unity and UE buffers differ: {asset} / {key}")
            buffer_path = asset / source["file"]
            if buffer_path.stat().st_size != 4 * prod(entry["shape"]):
                raise ValueError(f"Unexpected buffer size: {buffer_path}")
            link = path / "model.triasset" / entry["file"]
            if not link.exists():
                os.link(buffer_path, link)
        (path / batch["model"]).write_bytes((original / batch["model"]).read_bytes())
        (path / "resolved_config.json").write_bytes((original / "resolved_config.json").read_bytes())
        (path / "camera_job.json").write_bytes(job_path.read_bytes())
        background = {"black": [0, 0, 0], "white": [1, 1, 1]}[job["background_color"]]
        for view in batch["views"]:
            name = view["view"]
            folder = path / view["directory"]
            folder.mkdir(parents=True, exist_ok=True)
            image = folder / "gt.png"
            if not image.exists():
                os.link(gt / f"{name}.png", image)
            ref = folder / "reference.json"
            save_json(ref, {"view": name, "checkpoint_sha256": checkpoint,
                            "width": job["width"], "height": job["height"], "background_rgb": background,
                            "files_sha256": {"gt.png": sha256(image)}})
            view["reference_sha256"] = sha256(ref)
        save_json(path / "batch.json", batch)
    return path, bake, batch


def run_stage(args, case, path, bake, stage):
    output = case / stage
    receipt = output / "session.txt"
    if receipt.is_file():
        session = Path(receipt.read_text().strip())
        if stage == "fps":
            expected_metric = "fps_viewport_p50" if args.fps_surface == "viewport" else "fps_including_drain"
            if load_json(session / "benchmark_summary.json")["comparison_metric"] != expected_metric:
                raise ValueError(f"Use a separate output root for {args.fps_surface} FPS: {case}")
        return session
    output.mkdir(parents=True, exist_ok=True)
    if stage == "quality" and shutil.disk_usage(output).free < 5 * 1024**3:
        raise RuntimeError("Less than 5 GiB free for additional captures")
    log = output / "runner.log"
    command = [
        sys.executable, "-B", str(TOOLS / "run_deployment.py"), "--blender", args.blender,
        "--input", str(path), "--camera-job", str(path / "camera_job.json"),
        "--scene", case.parent.name, "--output", str(output), "--stage", stage,
        "--fps-surface", args.fps_surface, "--no-native-reference",
        "--expected-gpu", "RTX 4090", "--gpu-device", str(args.gpu),
        "--metrics-python", args.metrics_python, "--lpips-device", args.lpips_device,
        "--ssim-device", args.lpips_device,
        "--sort-library", str(args.output / "sort.so"),
    ]
    if bake:
        command += ["--baked-asset", str(bake)]
    if args.no_window_frame and stage == "fps" and args.fps_surface == "viewport":
        command += ["--no-window-frame"]
    if args.smoke:
        command += ["--view", load_json(path / "batch.json")["views"][0]["view"], "--skip-metrics"]
    env = {**os.environ, "CUDA_DEVICE_ORDER": "PCI_BUS_ID", "CUDA_VISIBLE_DEVICES": str(args.gpu)}
    monitor = None
    expected_uuid = None
    if stage == "fps":
        processes = subprocess.check_output(
            ["nvidia-smi", "--query-compute-apps=pid,process_name", "--format=csv,noheader"], text=True
        ).strip()
        if processes:
            raise RuntimeError(f"Unexpected compute GPU processes before timing: {processes}")
        expected_uuid = subprocess.check_output(
            ["nvidia-smi", "-i", str(args.gpu), "--query-gpu=uuid", "--format=csv,noheader"],
            text=True,
        ).strip()
        command += ["--expected-gpu-uuid", expected_uuid]
    with log.open("w") as stream, (output / "gpu_processes.log").open("w") as gpu_log:
        if stage == "fps":
            monitor = subprocess.Popen(["stdbuf", "-oL", "nvidia-smi", "pmon", "-s", "um", "-o", "DT"],
                                       stdout=gpu_log, stderr=subprocess.STDOUT)
        try:
            subprocess.run(command, check=True, cwd=REPO, env=env, stdout=stream, stderr=subprocess.STDOUT)
        finally:
            if monitor:
                monitor.terminate()
                monitor.wait()
    session = Path(next(line.removeprefix("Results: ") for line in log.read_text().splitlines()
                        if line.startswith("Results: ")))
    if stage == "fps":
        audit_gpu(session, output / "gpu_processes.log", args.gpu, expected_uuid,
                  allow_idle_gui=args.allow_idle_gui,
                  allow_active_compositor=args.allow_active_compositor)
    receipt.write_text(str(session) + "\n")
    return session


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, default=REPO / "outputs/unreal_comparison/ue_deployments.csv")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--blender", required=True)
    parser.add_argument("--metrics-python", required=True)
    parser.add_argument("--lpips-device", default="cuda:0")
    parser.add_argument("--gpu", type=int, required=True)
    parser.add_argument("--stage", choices=("quality", "fps", "all"), default="all")
    parser.add_argument("--fps-surface", choices=("offscreen", "viewport"), default="offscreen")
    parser.add_argument("--no-window-frame", action="store_true")
    parser.add_argument("--allow-idle-gui", nargs="*", default=[])
    parser.add_argument("--allow-active-compositor", action="store_true",
                        help="Permit Xorg/gnome-shell compositing activity during windowed viewport FPS")
    parser.add_argument("--reuse-from", type=Path,
                        help="Symlink prepared inputs and completed quality/ from an existing benchmark root")
    parser.add_argument("--scenes", nargs="+")
    parser.add_argument("--methods", nargs="+")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if args.smoke and args.stage != "quality":
        parser.error("--smoke requires --stage quality")
    args.output = args.output.resolve()
    args.output.mkdir(parents=True, exist_ok=True)
    if args.reuse_from is not None:
        args.reuse_from = args.reuse_from.resolve(strict=True)
    sort_lib = args.output / "sort.so"
    if not sort_lib.exists() and args.reuse_from is not None and (args.reuse_from / "sort.so").is_file():
        sort_lib.symlink_to(args.reuse_from / "sort.so")
    if not sort_lib.exists():
        headers = REPO / "unreal/MeshSuiteNativeUE/Plugins/MeshSuiteNativeRenderer/Source/MeshSuiteNativeRenderer/Private"
        subprocess.run(["c++", "-std=c++17", "-O2", "-fPIC", "-shared", "-I", str(headers),
                        str(TOOLS / "unity_depth_sort.cpp"), "-o", str(sort_lib)], check=True)
    with args.reference.open(newline="") as stream:
        references = list(csv.DictReader(stream))
    errors = 0
    for row in references:
        scene, method = row["scene"], row["method"]
        if (args.scenes and scene not in args.scenes) or (args.methods and method not in args.methods):
            continue
        case = args.output / row["dataset"] / scene / method
        print(f"{row['dataset']}/{scene}/{method}", flush=True)
        try:
            if args.reuse_from is not None:
                reuse_case = args.reuse_from / row["dataset"] / scene / method
                if not (case / "input").exists() and (reuse_case / "input/batch.json").is_file():
                    case.mkdir(parents=True, exist_ok=True)
                    (case / "input").symlink_to((reuse_case / "input").resolve())
                if not (case / "quality").exists() and (reuse_case / "quality/session.txt").is_file():
                    case.mkdir(parents=True, exist_ok=True)
                    (case / "quality").symlink_to((reuse_case / "quality").resolve())
            path, bake, _ = prepare(row, case, args.metrics_python)
            for stage in ("quality", "fps") if args.stage == "all" else (args.stage,):
                with (args.output / ".gpu_phases.lock").open("a") as lock:
                    fcntl.flock(lock, fcntl.LOCK_EX if stage == "fps" else fcntl.LOCK_SH)
                    run_stage(args, case, path, bake, stage)
        except (OSError, RuntimeError, ValueError, KeyError, StopIteration, subprocess.SubprocessError) as exc:
            errors += 1
            print(f"{case}: {exc}", file=sys.stderr, flush=True)
    if errors:
        raise SystemExit(f"{errors} case(s) failed")


if __name__ == "__main__":
    main()
