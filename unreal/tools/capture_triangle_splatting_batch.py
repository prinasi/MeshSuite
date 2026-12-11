"""Prepare the complete native test split and shared weights for UE parity."""

from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path
import sys
import tempfile

from capture_triangle_splatting_reference import sha256, write_reference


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
    from msbench.unity_assets import export_triasset

    config = load_cli_config(args.config)
    checkpoint = args.checkpoint.resolve()
    if checkpoint.is_dir():
        checkpoint = checkpoint / "point_cloud_state_dict.pt"
    options = adapter_config(config, checkpoint=str(checkpoint))
    if options.get("type") != "triangle-splatting":
        parser.error("The config must select triangle-splatting")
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
    print(f"Exporting shared weights to {staging}", flush=True)
    background = options.get("render_params", {}).get("bg_color")
    package = export_triasset("triangle-splatting", checkpoint, staging / "model.triasset",
                              background_color=background)
    manifest = json.loads(package.manifest_path.read_text(encoding="utf-8"))
    if manifest["source"]["checkpoint_sha256"] != before:
        raise RuntimeError(f"Checkpoint changed while exporting; partial inputs are at {staging}")
    resolved = {**config.to_dict(), "effective_dataset": dataset_options}
    (staging / "resolved_config.json").write_text(json.dumps(resolved, indent=2), encoding="utf-8")
    shared_files = {path: sha256(path) for path in sorted(package.path.rglob("*")) if path.is_file()}
    shared_files[staging / "resolved_config.json"] = sha256(staging / "resolved_config.json")
    source_hashes = {
        name: sha256(repo / name)
        for name in (
            "msbench/renderers/triangle_splatting_adapter.py",
            "msbench/vendor/triangle_splatting/triangle_renderer/__init__.py",
            "msbench/vendor/_csrc/triangle_splatting_rasterization/cuda_rasterizer/forward.cu",
            "msbench/vendor/_csrc/triangle_splatting_rasterization/cuda_rasterizer/rasterizer_impl.cu",
        )
    }
    gc.collect()
    adapter = build_adapter(options)
    batch = {
        "schema_version": 1,
        "method": "triangle-splatting",
        "checkpoint_sha256": before,
        "model": "model.triasset/manifest.json",
        "view_count": len(samples),
        "views": [],
    }
    for index, sample in enumerate(samples):
        directory = f"views/{index:05d}_{names[index]}"
        print(f"[{index+1:02d}/{len(samples):02d}] Rendering native reference: {sample.name}", flush=True)
        write_reference(adapter, sample, staging / directory, manifest, shared_files, source_hashes)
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
