"""Prepare the complete native test split and shared weights for UE parity."""

from __future__ import annotations

import argparse
import gc
import json
import inspect
from pathlib import Path
import sys
import tempfile

from capture_triangle_splatting_reference import sha256
from capture_diffsoup_reference import native_runtime, write_diffsoup_reference


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--image-dir")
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
    checkpoint = resolve_checkpoint("diffsoup", args.checkpoint).resolve()
    options = adapter_config(config, checkpoint=str(checkpoint))
    if options.get("type") != "diffsoup":
        parser.error("The config must select diffsoup")
    before = sha256(checkpoint)
    if args.expected_checkpoint_sha256 and before != args.expected_checkpoint_sha256:
        parser.error("Checkpoint differs from the previously validated single-view checkpoint")
    dataset_options = dataset_config(config, split="test", stage="render", image_dir=args.image_dir)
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
    print("Loading the native DiffSoup model...", flush=True)
    adapter = build_adapter(options)
    adapter._ensure_runtime()
    print(f"Exporting shared weights to {staging}", flush=True)
    export_options = {}
    parameters = inspect.signature(export_triasset).parameters
    if "background_color" in parameters:
        background = adapter._background_color(adapter.device).cpu().tolist()
        export_options["background_color"] = "white" if background == [1, 1, 1] else "black"
    package = export_triasset("diffsoup", checkpoint, staging / "model.triasset", **export_options)
    manifest = json.loads(package.manifest_path.read_text(encoding="utf-8"))
    if manifest["source"]["checkpoint_sha256"] != before:
        raise RuntimeError(f"Checkpoint changed while exporting; partial inputs are at {staging}")
    runtime = native_runtime(adapter, manifest)
    rendering = manifest["rendering"]
    if (rendering["primitive_count"] != runtime["primitive_count"] or
            rendering["rmax"] != runtime["level"] or rendering["feature_dim"] != runtime["feature_dim"]):
        raise RuntimeError(f"Export differs from loaded model; retain {staging}")
    resolved = {"config": config.to_dict(), "effective_dataset": dataset_options, "effective_adapter": options}
    (staging / "resolved_config.json").write_text(json.dumps(resolved, indent=2, default=str), encoding="utf-8")
    shared_files = {path: sha256(path) for path in sorted(package.path.rglob("*")) if path.is_file()}
    shared_files[staging / "resolved_config.json"] = sha256(staging / "resolved_config.json")
    source_paths = [
        "msbench/renderers/diffsoup_adapter.py",
        "msbench/vendor/diffsoup/diffsoup/rasterize.py",
        "msbench/vendor/diffsoup/diffsoup/multires.py",
        "msbench/vendor/_csrc/diffsoup_core/cuda/rasterize.cu",
        "msbench/vendor/_csrc/diffsoup_core/cuda/multires.cu",
        "msbench/vendor/_csrc/diffsoup_core/cuda/encoding.cu",
        "msbench/vendor/_csrc/diffsoup_core/cuda/cuda_common.cuh",
    ]
    source_hashes = {name: sha256(repo / name) for name in source_paths}
    gc.collect()
    batch = {
        "schema_version": 1,
        "method": "diffsoup",
        "checkpoint_sha256": before,
        "model": "model.triasset/manifest.json",
        "view_count": len(samples),
        "views": [],
    }
    for index, sample in enumerate(samples):
        directory = f"views/{index:05d}_{names[index]}"
        print(f"[{index+1:02d}/{len(samples):02d}] Rendering native reference: {sample.name}", flush=True)
        write_diffsoup_reference(adapter, sample, staging / directory, package.manifest_path,
            manifest, runtime, shared_files, source_hashes)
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
