"""Capture one Python/CUDA reference view for the Triangle Splatting UE port."""

import hashlib
import json
import os
from pathlib import Path


def sha256(path: Path) -> str:
    checksum = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            checksum.update(block)
    return checksum.hexdigest()


def write_reference(adapter, sample, output: Path, manifest: dict, shared_files: dict[Path, str],
                    source_hashes: dict[str, str], *, render_output=None) -> dict:
    import numpy as np
    from msbench.core.rendering import render_sample, save_image

    output.mkdir(parents=True, exist_ok=True)
    result = render_sample(adapter, sample, device=adapter.device) if render_output is None else render_output
    if result.alpha is None:
        raise ValueError("A measured native alpha image is required for reference capture")
    camera = adapter._build_native_camera(sample.camera.to(adapter.device))
    save_image(output / "native_rgb.png", result.rgb)
    save_image(output / "gt.png", sample.image)
    np.save(output / "native_rgb.npy", result.rgb.detach().cpu().numpy())
    np.save(output / "native_alpha.npy", result.alpha.detach().cpu().numpy())
    model_manifest = next(path for path in shared_files if path.name == "manifest.json")
    metadata = {
        "schema_version": 1,
        "method": adapter.name,
        "view": sample.name,
        "checkpoint_sha256": manifest["source"]["checkpoint_sha256"],
        "triangle_count": manifest["rendering"]["primitive_count"],
        "model": os.path.relpath(model_manifest, output).replace("\\", "/"),
        "active_sh_degree": manifest["rendering"]["active_sh_degree"],
        "width": camera.image_width,
        "height": camera.image_height,
        "near": sample.camera.near,
        "far": sample.camera.far,
        "background_rgb": result.extras["background_color"],
        "world_view_transform": camera.world_view_transform.tolist(),
        "full_proj_transform": camera.full_proj_transform.tolist(),
        "camera_center": camera.camera_center.tolist(),
        "matrix_convention": "rows as stored by CUDA wrapper; row-vector multiplication",
        "pixel_convention": "CUDA ndc2Pix(v,S)=((v+1)*S-1)/2; integer pixel samples",
        "colour_convention": "native image code values; RGB PNG clamp and round only",
        "renderer_sources_sha256": source_hashes,
    }
    files = {
        path.name: sha256(path)
        for path in sorted(output.iterdir()) if path.is_file() and path.name != "reference.json"
    }
    files.update({
        os.path.relpath(path, output).replace("\\", "/"): checksum
        for path, checksum in shared_files.items()
    })
    metadata["files_sha256"] = files
    (output / "reference.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return metadata
