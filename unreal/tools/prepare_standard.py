"""Prepare an opaque Standard UE job from a native reference batch."""

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
from uuid import uuid4

import numpy as np
from PIL import Image

from deployment_cameras import camera_rows, colmap_views
from input_validation import load_json, validate_diffsoup_bake, within


def mesh_buffer(asset, manifest, name, dtype, columns):
    entry = manifest["buffers"][name]
    shape = entry["shape"]
    relative = f"buffers/{name}.bin"
    path = within(asset, relative)
    if (entry["dtype"] != dtype or entry["file"] != relative or shape[0] < 1
            or shape[1:] not in ([columns], [1, columns])
            or path.stat().st_size != shape[0] * columns * 4):
        raise ValueError(f"Invalid TriAsset buffer: {path}")
    return path, shape[0]


def vertex_colors(asset, manifest, triangle_count):
    _, vertex_count = mesh_buffer(asset, manifest, "positions", "float32", 3)
    index_path, faces = mesh_buffer(asset, manifest, "indices", "int32", 3)
    dc_path, count = mesh_buffer(asset, manifest, "sh_dc", "float32", 3)
    if faces != triangle_count or count not in (vertex_count, triangle_count):
        raise ValueError("Inconsistent TriAsset triangle or colour count")

    dc = np.fromfile(dc_path, dtype="<f4").reshape(count, 3)
    if not np.isfinite(dc).all():
        raise ValueError("Non-finite SH-DC coefficient")
    rgb = np.rint(np.clip(dc * np.float32(0.28209479177387814) + np.float32(0.5), 0, 1)
                  * np.float32(255)).astype(np.uint32)
    packed = rgb[:, 0] | (rgb[:, 1] << 8) | (rgb[:, 2] << 16)
    if count != vertex_count:
        indices = np.fromfile(index_path, dtype="<i4")
        if vertex_count != triangle_count * 3 or not np.array_equal(indices, np.arange(vertex_count, dtype="<i4")):
            raise ValueError("Per-face SH-DC requires sequential triangle-soup indexing")
        packed = np.repeat(packed, 3)
    return packed.astype("<u4", copy=False)


def prepare_job(root, sparse, baked_asset):
    batch = load_json(root / "batch.json")
    model = within(root, batch["model"])
    manifest = load_json(model)
    method = batch["method"]
    if (method not in {"2dts", "triangle-splatting", "mesh-splatting", "diffsoup"}
            or manifest["method"] != method
            or manifest["source"]["checkpoint_sha256"] != batch["checkpoint_sha256"]
            or not batch["views"] or len(batch["views"]) != batch["view_count"]):
        raise ValueError("Batch and TriAsset disagree, or the method is unsupported")
    if (method == "diffsoup") != (baked_asset is not None):
        raise ValueError("Provide --baked-asset for DiffSoup only")

    rendering = manifest["rendering"]
    background = rendering["background_color"]
    if background not in {"black", "white"}:
        raise ValueError(f"Unsupported background: {background}")
    targets = [(view["view"], within(root, view["directory"]) / "gt.png") for view in batch["views"]]
    sizes = set()
    for _, gt in targets:
        with Image.open(gt) as image:
            sizes.add(image.size)
    if len(sizes) != 1:
        raise ValueError("Expected a common GT image size")
    size = sizes.pop()
    cameras = colmap_views(sparse, 1, 1, render_size=size)
    held_out = list(camera_rows(cameras[::8], size))
    if [camera["name"] for camera in held_out] != [name for name, _ in targets]:
        raise ValueError("COLMAP held-out views differ from the reference batch")

    triangles = rendering["primitive_count"]
    job = {
        "width": size[0], "height": size[1],
        "colmap_sparse": str(sparse),
        "near": 0.01, "far": 300.0,
        "background_color": background,
        "views": [{"name": name, "gt": str(gt), "clip_rows": camera["clip_rows"]}
                  for (name, gt), camera in zip(targets, held_out)],
        "checkpoint_sha256": batch["checkpoint_sha256"],
        "triangle_count": triangles,
    }
    if baked_asset is not None:
        job.update(asset=str(baked_asset), bake_training_views=len(cameras) - len(held_out))
        validate_diffsoup_bake(job, model)
        return job, None

    colors = vertex_colors(model.parent, manifest, triangles)
    job.update(asset=str(model.parent), method=method, appearance="sh_dc_vertex_color",
               vertex_count=colors.size)
    return job, colors


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="Extracted native reference batch")
    parser.add_argument("--colmap-sparse", type=Path, required=True)
    parser.add_argument("--baked-asset", type=Path, help="DiffSoup training-view .triasset directory")
    parser.add_argument("--output-root", type=Path, required=True)
    args = parser.parse_args()
    bundle = args.input.resolve(strict=True)
    sparse = args.colmap_sparse.resolve(strict=True)
    baked = args.baked_asset.resolve(strict=True) if args.baked_asset is not None else None
    job, colors = prepare_job(bundle, sparse, baked)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "_" + uuid4().hex[:8]
    run = args.output_root.resolve() / stamp
    run.mkdir(parents=True)
    if colors is not None:
        colors.tofile(run / "colors.bin")
    job_path = run / "job.json"
    job_path.write_text(json.dumps(job, indent=2), encoding="utf-8")
    print(job_path)


if __name__ == "__main__":
    main()
