"""Run the MeshSuite Unreal deployment campaign and score matched Unity captures."""

from __future__ import annotations

import argparse
import csv
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import shlex
import shutil
from statistics import mean
import subprocess
import sys
from tempfile import TemporaryDirectory, mkdtemp

from input_validation import load_json, sha256, within

TOOLS = Path(__file__).resolve().parent
REPO = TOOLS.parents[1]
sys.path.insert(0, str(REPO))

from msbench.cli.config import dataset_config, load_cli_config, output_dir, section  # noqa: E402
from msbench.methods import METHOD_VARIANTS, configured_scenes, scene_config_inputs  # noqa: E402
from msbench.unity_assets import resolve_checkpoint  # noqa: E402
from tools.evaluate_deployment_images import image_index  # noqa: E402

EXPORTERS = {
    "2dts": "capture_2dts_batch.py",
    "triangle-splatting": "capture_triangle_splatting_batch.py",
    "mesh-splatting": "capture_mesh_splatting_batch.py",
    "diffsoup": "capture_diffsoup_batch.py",
}
ALL_METHODS = (
    "2dts",
    "2dts-opaque",
    "triangle-splatting",
    "triangle-splatting-game-engine",
    "mesh-splatting",
    "diffsoup",
)
DATASETS = ("mipnerf360", "tandt", "nerf_synthetic")
DEPLOYMENTS = ("standard", "custom")
QUALITY = ("psnr", "ssim", "lpips_vgg")


def base_method_name(method: str) -> str:
    return METHOD_VARIANTS[method][0] if method in METHOD_VARIANTS else method


def load_scene_config(method: str, dataset: str, scene: str, staging_dir: Path) -> tuple[Path, object]:
    inputs = scene_config_inputs(REPO / "configs", method, dataset, scene)
    if len(inputs) == 1:
        return inputs[0], load_cli_config(inputs[0])
    composed = staging_dir / f"{method}_{dataset}_{scene}.yaml"
    composed.write_text(json.dumps({"_base_": [str(path.resolve()) for path in inputs]}, indent=2) + "\n", encoding="utf-8")
    return composed, load_cli_config(composed)


def run(command, *, log=None, env=None):
    command = [str(arg) for arg in command]
    print(shlex.join(command), flush=True)
    if log is None:
        subprocess.run(command, cwd=REPO, env=env, check=True)
        return
    with log.open("wb") as stream:
        result = subprocess.run(command, cwd=REPO, env=env, stdout=stream, stderr=subprocess.STDOUT)
    if result.returncode:
        raise RuntimeError(f"Command exited with {result.returncode}. See {log}")


def launch_stage(args, common, mode, stage, work, standard_job):
    attempt = Path(mkdtemp(prefix="attempt-", dir=work))
    command = [sys.executable, TOOLS / "run_deployment.py", *common,
               "--deployment", mode, "--stage", stage, "--output-root", attempt]
    if mode == "standard":
        command += ["--standard-job", standard_job]
    if stage == "fps":
        command += ["--fps-pacing", args.fps_pacing]
        if args.fps_windowed:
            command += ["--fps-windowed"]
    if args.view:
        command += ["--view", args.view]
    if args.graphics_adapter is not None:
        command += ["--graphics-adapter", args.graphics_adapter]
    run(command, log=attempt / "launch.log")
    (result,) = [path for path in attempt.iterdir() if path.is_dir()]
    return result


def score_quality(evaluator, prediction, gt, report_path, engine):
    if image_index(prediction).keys() != image_index(gt).keys():
        raise ValueError(f"{engine} capture has a different set of held-out images: {prediction}")
    run([*evaluator, "--prediction", prediction, "--output", report_path])
    report = load_json(report_path)
    return {**{f"{engine}_{metric}": report["test"][metric] for metric in QUALITY},
            f"{engine}_vs_cuda_psnr": report["de_facto_fidelity"]["psnr"],
            "views": report["test"]["count"]}


def quality_row(args, result, batch_dir, batch, work, unity_output, unity_bake):
    capture = result / "run_01/capture"
    gt = capture / "gt"
    native = work / "native"
    native.mkdir()
    for view in batch["views"]:
        name = view["view"]
        if (gt / f"{name}.png").is_file():
            reference = within(batch_dir, view["directory"]) / "native_rgb.png"
            os.link(reference, native / f"{name}.png")
    evaluator = [sys.executable, REPO / "tools/evaluate_deployment_images.py",
                 "--ground-truth", gt, "--de-facto", native,
                 "--with-lpips", "--lpips-net", "vgg", "--lpips-device", args.lpips_device]
    scores = score_quality(evaluator, capture / "renders", gt, work / "ue_quality.json", "ue")
    if unity_output is None:
        return scores
    try:
        receipt = load_json(unity_output / "msbench_run_protocol.json")
        if (receipt["checkpoint_sha256"] != batch["checkpoint_sha256"] or
                receipt["method"] != batch["method"] or
                receipt["renderer_condition"] != unity_output.name.removeprefix("unity_").replace("_", "-") or
                load_json(unity_output / "capture_settings.json")["msaa_samples"] != 2):
            raise ValueError(f"Unity capture uses a different checkpoint or render protocol: {unity_output}")
        if unity_bake is not None:
            manifest = unity_bake / "manifest.json"
            if receipt["asset_manifest_sha256"] != sha256(manifest):
                raise ValueError("Unity capture does not match the shared DiffSoup bake")
        scores.update(score_quality(evaluator, unity_output / "test", gt, work / "unity_quality.json", "unity"))
    except (KeyError, OSError, ValueError, subprocess.CalledProcessError) as error:
        scores["unity_comparison_error"] = str(error)
    return scores


def input_files(dataset, effective, dataset_root):
    if dataset["name"] == "nerf_synthetic":
        transforms = [dataset_root / f"transforms_{split}.json" for split in ("test", "train")]
        images = [dataset_root / frame["file_path"] for frame in load_json(transforms[0])["frames"]]
        images = [path if path.suffix else path.with_suffix(".png") for path in images]
        return transforms + images
    sparse = dataset_root / "sparse/0"
    image_dir = dataset_root / effective["image_dir"]
    return [sparse / "cameras.bin", sparse / "images.bin", *sorted(
        path for path in image_dir.iterdir() if path.suffix.lower() in {".jpg", ".jpeg", ".png"})]


def file_versions(paths):
    versions = []
    for path in paths:
        stat = path.stat()
        versions.append((str(path), stat.st_size, stat.st_mtime_ns))
    return versions


def _iteration_sort_key(path: Path) -> tuple[int, float]:
    match = re.fullmatch(r"iteration_(\d+)", path.parent.name)
    iteration = int(match.group(1)) if match else -1
    if iteration < 0 and path.stem.isdigit():
        iteration = int(path.stem)
    return (iteration, path.stat().st_mtime)


def checkpoint_candidates(method: str, out_dir: Path, preferred: list[Path] | None = None) -> list[Path]:
    """Collect local checkpoint candidates ordered by manifest hint, then newest iteration."""
    candidates: list[Path] = []
    if preferred:
        candidates.extend(path for path in preferred if path.is_file())
    try:
        candidates.append(resolve_checkpoint(method, out_dir))
    except FileNotFoundError:
        pass
    if method in {"triangle-splatting", "mesh-splatting", "t2splat"}:
        for direct in (out_dir / "point_cloud_state_dict.pt", out_dir / "ckpt" / "point_cloud_state_dict.pt"):
            if direct.is_file():
                candidates.append(direct)
        globbed = list((out_dir / "point_cloud").glob("iteration_*/point_cloud_state_dict.pt"))
        globbed += list((out_dir / "ckpt" / "point_cloud").glob("iteration_*/point_cloud_state_dict.pt"))
        candidates.extend(sorted(globbed, key=_iteration_sort_key, reverse=True))
    elif method == "2dts":
        globbed = []
        for root in (out_dir / "ckpt", out_dir):
            for suffix in ("*.ckpt", "*.pth", "*.pt"):
                globbed.extend(root.glob(suffix))
        candidates.extend(sorted(globbed, key=_iteration_sort_key, reverse=True))
    elif method == "diffsoup":
        for direct in (out_dir / "final_params.pt", out_dir / "ckpt" / "final_params.pt"):
            if direct.is_file():
                candidates.append(direct)
    unique: list[Path] = []
    seen: set[Path] = set()
    for path in candidates:
        resolved = path.resolve()
        if resolved not in seen and resolved.is_file():
            seen.add(resolved)
            unique.append(resolved)
    return unique


def resolve_unity_checkpoint(method: str, out_dir: Path, deployments) -> Path:
    """Resolve the local checkpoint matching verified Unity Standard/Custom protocols."""
    engine_method = base_method_name(method)
    protocols: dict[str, dict] = {}
    preferred: list[Path] = []
    for mode in DEPLOYMENTS:
        unity_dir = out_dir / f"unity_{mode}_engine"
        protocol_path = unity_dir / "msbench_run_protocol.json"
        if not protocol_path.is_file():
            if mode in deployments:
                raise FileNotFoundError(f"Missing Unity protocol for {mode}: {protocol_path}")
            continue
        receipt = load_json(protocol_path)
        settings_path = unity_dir / "capture_settings.json"
        if not settings_path.is_file():
            raise FileNotFoundError(f"Missing Unity capture settings for {mode}: {settings_path}")
        settings = load_json(settings_path)
        expected_condition = f"{mode}-engine"
        if receipt.get("method") != engine_method or receipt.get("renderer_condition") != expected_condition:
            raise ValueError(f"Unity protocol method/condition mismatch in {protocol_path}")
        if settings.get("msaa_samples") != 2:
            raise ValueError(f"Unity capture {unity_dir} does not use 2x MSAA (got {settings.get('msaa_samples')})")
        ckpt_sha = receipt.get("checkpoint_sha256")
        if not isinstance(ckpt_sha, str) or len(ckpt_sha) != 64:
            raise ValueError(f"Unity protocol lacks valid checkpoint_sha256: {protocol_path}")
        protocols[mode] = receipt

        asset_value = receipt.get("asset")
        asset_dir = Path(asset_value) if asset_value else None
        if engine_method == "diffsoup" and mode == "standard" and (asset_dir is None or not (asset_dir / "manifest.json").is_file()):
            asset_dir = out_dir / "unity_baked/diffsoup.triasset"
        if asset_dir is not None and (asset_dir / "manifest.json").is_file():
            manifest_path = asset_dir / "manifest.json"
            if engine_method == "diffsoup" and mode == "standard":
                expected_manifest_sha = receipt.get("asset_manifest_sha256")
                if not expected_manifest_sha or sha256(manifest_path) != expected_manifest_sha:
                    raise ValueError(f"Unity baked DiffSoup manifest hash mismatch: {manifest_path}")
            manifest = load_json(manifest_path)
            if manifest.get("method") != engine_method:
                raise ValueError(f"Unity asset manifest method mismatch in {manifest_path}")
            source = manifest.get("source", {})
            if source.get("checkpoint_sha256") != ckpt_sha:
                raise ValueError(
                    f"Unity asset manifest {manifest_path} checkpoint_sha256 {source.get('checkpoint_sha256')} "
                    f"differs from protocol {ckpt_sha}"
                )
            ckpt_hint = source.get("checkpoint")
            if ckpt_hint:
                hint_path = Path(ckpt_hint)
                if not hint_path.is_absolute():
                    hint_path = REPO / hint_path
                if hint_path.is_file():
                    preferred.append(hint_path)
        elif engine_method == "diffsoup" and mode == "standard":
            raise FileNotFoundError(f"Missing Unity baked DiffSoup manifest for {out_dir}")

    hashes = {mode: receipt["checkpoint_sha256"] for mode, receipt in protocols.items()}
    unique_hashes = set(hashes.values())
    if len(unique_hashes) != 1:
        detail = ", ".join(f"{mode}={digest}" for mode, digest in sorted(hashes.items()))
        raise ValueError(f"Unity Standard/Custom protocols disagree on checkpoint_sha256 ({detail}) under {out_dir}")

    expected_sha = next(iter(unique_hashes))
    checked: list[str] = []
    for candidate in checkpoint_candidates(engine_method, out_dir, preferred):
        digest = sha256(candidate)
        if digest == expected_sha:
            return candidate
        checked.append(f"{candidate}={digest[:12]}")
    raise FileNotFoundError(
        f"No local {method} checkpoint under {out_dir} matches Unity checkpoint_sha256={expected_sha} "
        f"(checked: {', '.join(checked) or 'none'})"
    )


def cleanup_stage_floats(result_dir: Path) -> None:
    """Remove large intermediate ue_rgba.f32 buffers after PNG encoding and scoring succeed."""
    for name in ("ue_rgba.f32", "reference_raster_ue_rgba.f32"):
        for path in result_dir.glob(f"run_*/capture/*/{name}"):
            if path.is_file():
                path.unlink()


def cleanup_scene_inputs(work: Path, inputs: Path, baked: Path | None, shared_bake: bool) -> None:
    """Remove bulky native float arrays and asset buffer copies once a scene completes."""
    for target in (inputs / "views", inputs / "model.triasset" / "buffers", work / "replay"):
        if target.is_dir():
            shutil.rmtree(target)
    if baked is not None and not shared_bake and baked.is_relative_to(work):
        for sub in (baked / "buffers", baked / "atlas.png"):
            if sub.is_dir():
                shutil.rmtree(sub)
            elif sub.is_file():
                sub.unlink()
    for colors in (work / "standard_job").glob("*/*/colors.bin"):
        if colors.is_file():
            colors.unlink()
    (inputs / ".pruned").write_text("pruned\n", encoding="utf-8")


def _stage_outputs_complete(args, config, work: Path, batch_hash: str, standard_job: Path | None) -> bool:
    for mode in args.deployments:
        unity_output = Path(output_dir(config)) / f"unity_{mode}_engine" if args.compare_unity else None
        for stage in args.stages:
            unity_inputs = []
            if stage == "quality" and unity_output is not None:
                unity_paths = [unity_output / "msbench_run_protocol.json", unity_output / "capture_settings.json",
                               *sorted((unity_output / "test").glob("*.png"))]
                unity_inputs = [str(unity_output), *file_versions(path for path in unity_paths if path.is_file())]
            stage_key = fingerprint([batch_hash, args.player_hash, args.runner_hash,
                                     str(standard_job) if mode == "standard" else None,
                                     args.fps_windowed, args.fps_pacing, args.view, args.lpips_device,
                                     args.graphics_adapter, unity_inputs])
            if not (work / mode / stage / stage_key / "complete.json").is_file():
                return False
    return True


def run_scene(args, method, config_path, config, checkpoint, root):
    engine_method = base_method_name(method)
    dataset = section(config, "dataset")
    trainer = section(config, "trainer")
    adapter = section(config, "adapter")
    dataset_root = Path(dataset["root"])
    checkpoint_hash = sha256(checkpoint)
    method_python = args.method_python.get(method) or args.method_python.get(engine_method, sys.executable)
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=args.cuda_device) if args.cuda_device is not None else None
    image_override = "images_4" if engine_method == "diffsoup" and dataset["name"] == "mipnerf360" else None
    effective = dataset_config(config, split="test", stage="render", image_dir=image_override)
    data_versions = file_versions(input_files(dataset, effective, dataset_root))
    asset_key = fingerprint([config.to_dict(), checkpoint_hash, args.exporter_hash, method_python, data_versions])
    work = root / asset_key
    work.mkdir(parents=True, exist_ok=True)
    sparse = dataset_root / "sparse/0"
    inputs = work / "input"

    # Compute existing baked asset location for DiffSoup so pruned resume checks match standard_job.
    existing_bake = Path(output_dir(config)) / "unity_baked/diffsoup.triasset"
    shared_bake = engine_method == "diffsoup" and args.compare_unity and (existing_bake / "manifest.json").is_file()
    baked = None
    if "standard" in args.deployments and engine_method == "diffsoup":
        baked = existing_bake.resolve() if shared_bake else work / "baked.triasset"

    if (inputs / ".pruned").is_file():
        can_reuse_pruned = False
        if args.resume and not args.prepare_only and (inputs / "batch.json").is_file():
            existing_job = None
            if "standard" in args.deployments:
                if baked is None or (baked / "manifest.json").is_file():
                    jobs = work / "standard_job" / fingerprint([str(baked), sha256(baked / "manifest.json") if baked else None])
                    found = sorted(jobs.glob("*/job.json"))
                    existing_job = found[-1] if found else None
            if "standard" not in args.deployments or existing_job is not None:
                can_reuse_pruned = _stage_outputs_complete(
                    args, config, work, sha256(inputs / "batch.json"), existing_job
                )
        if not can_reuse_pruned:
            shutil.rmtree(inputs)
            if baked is not None and not shared_bake and baked.exists():
                shutil.rmtree(baked)

    if dataset["name"] == "nerf_synthetic" and not (inputs / ".pruned").is_file():
        replay = work / "replay"
        run([sys.executable, REPO / "tools/prepare_unity_replay.py", "--dataset", dataset_root,
             "--output", replay, "--background", dataset.get("background", "white")])
        sparse = replay / "sparse/0"

    if not (inputs / "batch.json").is_file():
        export = [method_python, TOOLS / EXPORTERS[engine_method], "--config", config_path,
                  "--checkpoint", checkpoint, "--output", inputs,
                  "--expected-checkpoint-sha256", checkpoint_hash]
        if image_override:
            export += ["--image-dir", image_override]
        run(export, log=work / "export.log", env=env)
    batch = load_json(inputs / "batch.json")
    if batch["checkpoint_sha256"] != checkpoint_hash:
        raise ValueError(f"Export does not match requested checkpoint: {checkpoint}")

    standard_job = None
    if "standard" in args.deployments:
        prepare = [sys.executable, TOOLS / "prepare_standard.py", "--input", inputs, "--colmap-sparse", sparse]
        if engine_method == "diffsoup":
            if not (baked / "manifest.json").is_file():
                bake = [method_python, REPO / "tools/bake_diffsoup_standard_asset.py",
                        "--dataset", dataset_root, "--checkpoint", checkpoint, "--output", baked,
                        "--downscale", trainer["downscale"]]
                background = adapter.get("render_params", {}).get("bg_color")
                if background is not None:
                    bake += ["--background-color", background]
                run(bake, log=work / "bake.log", env=env)
            prepare += ["--baked-asset", baked]
        jobs = work / "standard_job" / fingerprint([str(baked), sha256(baked / "manifest.json") if baked else None])
        existing = sorted(jobs.glob("*/job.json"))
        if not existing:
            run([*prepare, "--output-root", jobs])
            existing = sorted(jobs.glob("*/job.json"))
        standard_job = existing[-1]
    if args.prepare_only:
        return [], 0

    common = ["--player", args.player, "--input", inputs, "--colmap-sparse", sparse]
    batch_hash = sha256(inputs / "batch.json")
    rows = []
    failures = 0
    for mode in args.deployments:
        row = {"dataset": dataset["name"], "scene": dataset["scene"], "method": method,
               "deployment": mode, "checkpoint_sha256": checkpoint_hash}
        unity_output = Path(output_dir(config)) / f"unity_{mode}_engine" if args.compare_unity else None
        for stage in args.stages:
            try:
                unity_inputs = []
                if stage == "quality" and unity_output is not None:
                    unity_paths = [unity_output / "msbench_run_protocol.json", unity_output / "capture_settings.json",
                                   *sorted((unity_output / "test").glob("*.png"))]
                    unity_inputs = [str(unity_output), *file_versions(path for path in unity_paths if path.is_file())]
                stage_key = fingerprint([batch_hash, args.player_hash, args.runner_hash,
                                         str(standard_job) if mode == "standard" else None,
                                         args.fps_windowed, args.fps_pacing, args.view, args.lpips_device,
                                         args.graphics_adapter, unity_inputs])
                stage_dir = work / mode / stage / stage_key
                stage_dir.mkdir(parents=True, exist_ok=True)
                done = stage_dir / "complete.json"
                if args.resume and done.is_file():
                    values = load_json(done)
                    if stage == "quality" and args.cleanup in ("floats", "inputs") and "unity_comparison_error" not in values:
                        if values.get("quality_output"):
                            cleanup_stage_floats(Path(values["quality_output"]))
                    row.update(values)
                    failures += int("unity_comparison_error" in values)
                    continue
                for attempt in range(args.retries + 1):
                    try:
                        result = launch_stage(args, common, mode, stage, stage_dir, standard_job)
                        break
                    except RuntimeError as error:
                        if attempt == args.retries:
                            raise
                        print(f"Retrying {mode} {stage}: {error}", file=sys.stderr)
                if stage == "quality":
                    evaluation = Path(mkdtemp(prefix="score-", dir=stage_dir))
                    values = quality_row(args, result, inputs, batch, evaluation, unity_output,
                                         baked if mode == "standard" else None)
                else:
                    summary = load_json(result / "benchmark_summary.json")
                    values = {name: summary[name] for name in
                              ("p50_fps", "p90_fps", "gpu_adapter", "rhi", "requested_adapter_index",
                               "launch_surface", "frame_pacing")}
                values[f"{stage}_output"] = str(result)
                temporary = done.with_suffix(".tmp")
                temporary.write_text(json.dumps(values, indent=2) + "\n")
                temporary.replace(done)
                if stage == "quality" and args.cleanup in ("floats", "inputs") and "unity_comparison_error" not in values:
                    cleanup_stage_floats(result)
                row.update(values)
                if "unity_comparison_error" in values:
                    failures += 1
                    print(f"{unity_output}: {values['unity_comparison_error']}", file=sys.stderr)
            except (ValueError, OSError, RuntimeError, subprocess.CalledProcessError) as error:
                failures += 1
                row[f"{stage}_error"] = str(error)
                print(f"{method}/{dataset['scene']} {mode} {stage}: {error}", file=sys.stderr)
        rows.append(row)
    if failures == 0 and args.cleanup == "inputs" and not args.view and not (inputs / ".pruned").is_file():
        cleanup_scene_inputs(work, inputs, baked, shared_bake)
    return rows, failures


def fingerprint(values):
    encoded = json.dumps(values, sort_keys=True, default=str).encode()
    return hashlib.sha256(encoded).hexdigest()


def write_csv(path, rows):
    keys = list(dict.fromkeys(key for row in rows for key in row))
    temporary = path.with_suffix(".tmp")
    with temporary.open("w", newline="") as stream:
        if keys:
            writer = csv.DictWriter(stream, fieldnames=keys)
            writer.writeheader()
            writer.writerows(rows)
    temporary.replace(path)


def deployment_gaps(rows):
    grouped = {}
    for row in rows:
        key = (row["dataset"], row["scene"], row["method"], row.get("checkpoint_sha256"))
        grouped.setdefault(key, {})[row["deployment"]] = row

    for (dataset, scene, method, checkpoint), modes in grouped.items():
        if not all(mode in modes for mode in DEPLOYMENTS):
            continue
        result = {"dataset": dataset, "scene": scene, "method": method, "checkpoint_sha256": checkpoint}
        standard, custom = (modes[mode] for mode in DEPLOYMENTS)
        for engine in ("ue", "unity"):
            for metric in QUALITY:
                key = f"{engine}_{metric}"
                if key in standard and key in custom:
                    result[f"{key}_custom_minus_standard"] = custom[key] - standard[key]
        for metric in QUALITY:
            ue = f"ue_{metric}_custom_minus_standard"
            unity = f"unity_{metric}_custom_minus_standard"
            if ue in result and unity in result:
                result[f"{metric}_gap_ue_minus_unity"] = result[ue] - result[unity]
        if ("p50_fps" in standard and "p50_fps" in custom and
                all(standard.get(key) == custom.get(key) for key in
                    ("gpu_adapter", "rhi", "requested_adapter_index", "launch_surface", "frame_pacing"))):
            result["ue_fps_custom_over_standard"] = custom["p50_fps"] / standard["p50_fps"]
        if len(result) > 4:
            yield result


def gap_means(rows):
    grouped = {}
    for row in rows:
        key = row["dataset"], row["method"]
        values = grouped.setdefault(key, {})
        for metric, value in row.items():
            if isinstance(value, (int, float)):
                values.setdefault(metric, []).append(value)
    for (dataset, method), metrics in grouped.items():
        summary = {"dataset": dataset, "method": method}
        for name, values in metrics.items():
            summary[name] = mean(values)
            summary[f"{name}_paired_scenes"] = len(values)
        yield summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--player", type=Path, help="Packaged Unreal Player entry point")
    parser.add_argument("--output-root", type=Path, default=REPO / "outputs/unreal_deployment")
    parser.add_argument("--methods", nargs="+", choices=ALL_METHODS, default=list(EXPORTERS))
    parser.add_argument("--datasets", nargs="+", choices=DATASETS, default=["mipnerf360"])
    parser.add_argument("--scenes", nargs="+")
    parser.add_argument("--deployments", nargs="+", choices=DEPLOYMENTS, default=list(DEPLOYMENTS))
    parser.add_argument("--stages", nargs="+", choices=("quality", "fps"), default=["quality", "fps"])
    parser.add_argument("--view", help="Single-view quality smoke test")
    parser.add_argument("--method-python", action="append", default=[], metavar="METHOD=PYTHON")
    parser.add_argument("--cuda-device", help="CUDA_VISIBLE_DEVICES for native export and bake")
    parser.add_argument("--graphics-adapter", type=int, help="UE graphics adapter index")
    parser.add_argument("--lpips-device", default="cpu")
    parser.add_argument("--fps-pacing", choices=("engine", "bounded"), default="engine")
    parser.add_argument("--fps-windowed", action="store_true")
    parser.add_argument("--compare-unity", action="store_true", help="Re-score existing paired Unity PNGs")
    parser.add_argument("--cleanup", choices=("none", "floats", "inputs"), default="none",
                        help="Prune large raw floats (floats) or also native input buffers after completion (inputs)")
    parser.add_argument("--resume", action="store_true", help="Reuse completed stages for matching campaign inputs")
    parser.add_argument("--retries", type=int, default=1)
    parser.add_argument("--prepare-only", action="store_true", help="Export inputs and prepare Standard jobs")
    parser.add_argument("--dry-run", action="store_true", help="List scene configs and checkpoints without starting engines")
    args = parser.parse_args()
    if args.retries < 0:
        parser.error("--retries must be nonnegative")
    if args.graphics_adapter is not None and args.graphics_adapter < 0:
        parser.error("--graphics-adapter must be nonnegative")
    if args.view and (args.stages != ["quality"] or args.compare_unity):
        parser.error("--view requires --stages quality and full-scene Unity scoring must be disabled")
    try:
        args.method_python = dict(item.split("=", 1) for item in args.method_python)
    except ValueError:
        parser.error("--method-python requires METHOD=PYTHON")
    if not set(args.method_python).issubset(ALL_METHODS):
        parser.error("--method-python names must match a supported method")
    if not args.dry_run and not args.prepare_only:
        if args.player is None or not args.player.is_file():
            parser.error("--player must point to the packaged Unreal Player")
        args.player = args.player.resolve()
        package = args.player.parent
        if args.player.suffix == ".sh":
            binary = package / "MeshSuiteNativeUE/Binaries/Linux/MeshSuiteNativeUE"
            if not binary.is_file():
                parser.error(f"Packaged Player binary missing: {binary}")
        else:
            binary = args.player
        args.player_hash = [str(args.player), sha256(args.player), sha256(binary)]
    export_sources = [*(TOOLS / name for name in EXPORTERS.values()),
                      *TOOLS.glob("capture_*_reference.py"), REPO / "msbench/unity_assets.py",
                      REPO / "tools/bake_diffsoup_standard_asset.py"]
    runner_sources = [TOOLS / name for name in ("batch_deployment.py", "run_deployment.py",
                                               "prepare_standard.py", "deployment_cameras.py", "input_validation.py")]
    args.exporter_hash = [sha256(path) for path in sorted(export_sources)]
    args.runner_hash = [sha256(path) for path in sorted([*runner_sources, REPO / "tools/evaluate_deployment_images.py"])]

    os.chdir(REPO)
    root = args.output_root.resolve()
    if args.dry_run:
        return run_campaign(args, root)
    root.mkdir(parents=True, exist_ok=True)
    with (root / ".lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.error(f"A campaign is already using {root}")
        return run_campaign(args, root)


def run_campaign(args, root):
    rows = []
    failures = selected = 0
    with TemporaryDirectory(prefix="msue-configs-") as config_tmp:
        config_staging = Path(config_tmp)
        for method in dict.fromkeys(args.methods):
            engine_method = base_method_name(method)
            for dataset in dict.fromkeys(args.datasets):
                scenes = sorted(configured_scenes(REPO / "configs", method, dataset))
                for scene in scenes:
                    if args.scenes and scene not in args.scenes:
                        continue
                    selected += 1
                    print(f"{dataset}/{scene}/{method}", flush=True)
                    try:
                        path, config = load_scene_config(method, dataset, scene, config_staging)
                        out_dir = Path(output_dir(config))
                        checkpoint = (
                            resolve_unity_checkpoint(method, out_dir, args.deployments)
                            if args.compare_unity
                            else resolve_checkpoint(engine_method, out_dir)
                        )
                        print(f"  {checkpoint.resolve()}", flush=True)
                        if not args.dry_run:
                            scene_rows, scene_failures = run_scene(args, method, path, config, checkpoint,
                                                                  root / dataset / scene / method)
                            rows.extend(scene_rows)
                            failures += scene_failures
                    except (KeyError, OSError, ValueError, RuntimeError, subprocess.CalledProcessError) as error:
                        failures += 1
                        rows.extend({"dataset": dataset, "scene": scene, "method": method, "deployment": mode,
                                     "setup_error": str(error)} for mode in args.deployments)
                        print(f"  {error}", file=sys.stderr)
    if not selected:
        print("No scene configs match the requested methods, datasets and scenes", file=sys.stderr)
        return 2
    if not args.dry_run and not args.prepare_only:
        write_csv(root / "deployment_metrics.csv", rows)
        gaps = list(deployment_gaps(rows))
        write_csv(root / "deployment_gaps.csv", gaps)
        write_csv(root / "deployment_gap_means.csv", list(gap_means(gaps)))
    print(f"{selected} scene configurations, {failures} failures")
    return int(failures > 0)


if __name__ == "__main__":
    raise SystemExit(main())
