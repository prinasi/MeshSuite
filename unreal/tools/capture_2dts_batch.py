"""Prepare the complete native test split and shared weights for UE parity."""

from __future__ import annotations

import argparse
import gc
import json
import math
import inspect
from pathlib import Path
import sys
import tempfile

from capture_triangle_splatting_reference import sha256, write_reference
from capture_2dts_reference import native_runtime, capture_rgb_and_alpha


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--expected-views", type=int)
    parser.add_argument("--expected-size", type=int, nargs=2)
    parser.add_argument("--expected-checkpoint-sha256")
    args = parser.parse_args()
    repo = Path(__file__).resolve().parents[2]
    sys.path.insert(0, str(repo))
    from msbench.cli.config import adapter_config, dataset_config, load_cli_config
    from msbench.core.builder import build_adapter, build_dataset
    from msbench.unity_assets import export_triasset, resolve_checkpoint

    config = load_cli_config(args.config)
    checkpoint = resolve_checkpoint("2dts", args.checkpoint).resolve()
    options = adapter_config(config, checkpoint=str(checkpoint))
    if options.get("type") != "2dts":
        parser.error("The config must select 2dts")
    before = sha256(checkpoint)
    if args.expected_checkpoint_sha256 and before != args.expected_checkpoint_sha256:
        parser.error("Checkpoint differs from the previously validated single-view checkpoint")
    dataset_options = dataset_config(config, split="test", stage="render")
    if dataset_options.get("split") != "test":
        parser.error("The config must select the test split")
    print("Loading the complete test split...", flush=True)
    dataset = build_dataset(dataset_options)
    if not len(dataset) or (args.expected_views and len(dataset) != args.expected_views):
        parser.error(f"Unexpected test view count: {len(dataset)}")
    samples = [dataset.sample(index) for index in range(len(dataset))]
    names = [Path(sample.name).stem for sample in samples]
    if len(set(names)) != len(names):
        parser.error("Test view names must be unique")
    for sample in samples:
        if sample.image is None:
            parser.error(f"Ground truth is missing: {sample.name}")
        if args.expected_size and (sample.camera.width, sample.camera.height) != tuple(args.expected_size):
            parser.error(f"Unexpected resolution for {sample.name}")
    output = args.output.resolve()
    if output.exists():
        parser.error(f"Output already exists: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f".{output.name}.preparing-", dir=output.parent))
    print("Loading the native 2DTS model...", flush=True)
    adapter = build_adapter(options)
    runtime, _ = native_runtime(adapter, samples[0])
    allowed_sort_levels = (0, 2) if adapter.ste_threshold is not None else (0,)
    if runtime["sort_level"] not in allowed_sort_levels or runtime["vertex_color"]:
        parser.error("The validated UE path requires per-triangle SH and sort_level 0 (or 2 with ste_threshold)")
    print(f"Exporting shared weights to {staging}", flush=True)
    export_options = {}
    parameters = inspect.signature(export_triasset).parameters
    if "d2ts_gamma_rescale" in parameters:
        export_options["d2ts_gamma_rescale"] = bool(adapter.gamma_rescale)
    if "d2ts_ste_threshold" in parameters and adapter.ste_threshold is not None:
        export_options["d2ts_ste_threshold"] = float(adapter.ste_threshold)
    if "background_color" in parameters:
        export_options["background_color"] = adapter._bg_color_str
    package = export_triasset("2dts", checkpoint, staging / "model.triasset", **export_options)
    manifest = json.loads(package.manifest_path.read_text(encoding="utf-8"))
    if manifest["source"]["checkpoint_sha256"] != before:
        raise RuntimeError(f"Checkpoint changed while exporting; partial inputs are at {staging}")
    rendering = manifest["rendering"]
    expected_source = rendering.get("source_primitive_count", rendering["primitive_count"])
    if (expected_source != runtime["primitive_count"] or
            rendering["active_sh_degree"] != runtime["active_sh_degree"] or
            not math.isclose(rendering["gamma"], runtime["gamma"], rel_tol=1e-12)):
        raise RuntimeError(f"Export differs from the loaded model; partial inputs retained at {staging}")
    resolved = {**config.to_dict(), "effective_dataset": dataset_options}
    (staging / "resolved_config.json").write_text(json.dumps(resolved, indent=2), encoding="utf-8")
    shared_files = {path: sha256(path) for path in sorted(package.path.rglob("*")) if path.is_file()}
    shared_files[staging / "resolved_config.json"] = sha256(staging / "resolved_config.json")
    source_paths = (
        "msbench/renderers/d2ts_adapter.py",
        "msbench/vendor/d2ts/diff_recon/renderer/triangle_renderer.py",
        "msbench/vendor/d2ts/diff_recon/utils/camera.py",
        "msbench/vendor/_cmod/d2ts_rasterization/__init__.py",
        "msbench/vendor/_csrc/d2ts_rasterization/src/forward.cu",
        "msbench/vendor/_csrc/d2ts_rasterization/src/rasterizer.cu",
        "msbench/vendor/_csrc/d2ts_rasterization/src/auxiliary.h",
        "msbench/vendor/_csrc/d2ts_rasterization/src/config.h",
    )
    source_hashes = {name: sha256(repo / name) for name in source_paths}
    gc.collect()
    batch = {
        "schema_version": 1,
        "method": "2dts",
        "checkpoint_sha256": before,
        "model": "model.triasset/manifest.json",
        "view_count": len(samples),
        "views": [],
    }
    for index, sample in enumerate(samples):
        directory = f"views/{index:05d}_{names[index]}"
        print(f"[{index+1:02d}/{len(samples):02d}] Rendering native reference: {sample.name}", flush=True)
        result, checks = capture_rgb_and_alpha(adapter, sample)
        import torch
        if (tuple(result.alpha.shape) != (sample.camera.height, sample.camera.width) or
                not torch.isfinite(result.alpha).all() or not torch.isfinite(result.rgb).all()):
            raise RuntimeError(f"Invalid RGB/alpha for {sample.name}; partial inputs: {staging}")
        reference = write_reference(adapter, sample, staging / directory, manifest, shared_files, source_hashes, render_output=result)
        view_runtime, camera = native_runtime(adapter, sample)
        reference["native_runtime"] = view_runtime
        reference["reference_checks"] = checks
        reference["projection_matrix"] = camera.projection_matrix.tolist()
        reference["pixel_convention"] = "native projToPix/pixToProj; integer pixel indices correspond to pixel centres"
        del result
        (staging / directory / "reference.json").write_text(json.dumps(reference, indent=2), encoding="utf-8")
        batch["views"].append({
            "index": index,
            "view": sample.name,
            "directory": directory,
            "reference_sha256": sha256(staging / directory / "reference.json"),
        })
        print(f"[{index+1:02d}/{len(samples):02d}] Saved {directory}", flush=True)
    if sha256(checkpoint) != before:
        raise RuntimeError(f"Checkpoint changed during rendering; partial inputs are at {staging}")
    (staging / "batch.json").write_text(json.dumps(batch, indent=2), encoding="utf-8")
    staging.rename(output)
    print(f"Complete: {len(samples)} native references -> {output}", flush=True)


if __name__ == "__main__":
    main()
