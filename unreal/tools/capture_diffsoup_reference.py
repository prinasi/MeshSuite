"""Capture complete DiffSoup state and native intermediate buffers for UE parity."""

import json
import os

from capture_triangle_splatting_reference import sha256


class CaptureBackend:
    """Observe existing backend calls without replacing any rendering equations."""
    def __init__(self, backend):
        self.backend = backend
        self.outputs = {}

    def __getattr__(self, name):
        original = getattr(self.backend, name)
        if name not in {"rasterize_multires_triangle_alpha", "multires_triangle_color", "encode_view_dir_sh2"}:
            return original

        def observed(*args, **kwargs):
            output = original(*args, **kwargs)
            self.outputs[name] = output.detach()
            return output
        return observed


def capture_intermediates(adapter, camera):
    import torch

    adapter._ensure_runtime()
    backend = adapter._ds

    def capture_eval():
        observer = CaptureBackend(backend)
        try:
            adapter._ds = observer
            output = adapter.render(camera, mode="eval")
        finally:
            adapter._ds = backend
        return output, observer.outputs

    # RGB, visibility and MLP input all come from the same ordinary eval pass.
    # In particular, never pair RGB from one raster with alpha from another.
    canonical, captured = capture_eval()
    raster = captured["rasterize_multires_triangle_alpha"]
    features = captured["multires_triangle_color"].reshape(
        1, camera.height, camera.width, adapter._feature_dim)
    directions = captured["encode_view_dir_sh2"]
    mlp_input = torch.cat([features, directions], dim=-1)
    if adapter._output_needs_vertical_flip():
        raster = torch.flip(raster, dims=(-3,))
        mlp_input = torch.flip(mlp_input, dims=(-3,))
    alpha = (raster[0, ..., 3] > 0).to(canonical.rgb.dtype)
    if canonical.alpha is not None and not torch.equal(alpha, canonical.alpha):
        raise RuntimeError("Captured raster visibility differs from native eval alpha")
    canonical.alpha = alpha

    # Native fragment compaction uses atomicAdd. Equal packed depth keys then
    # break ties by compacted index, which is not a stable original face ID.
    # Measure repeatability separately; it must not alter the captured pass.
    repeated, repeat_buffers = capture_eval()
    repeat_raster = repeat_buffers["rasterize_multires_triangle_alpha"]
    if adapter._output_needs_vertical_flip():
        repeat_raster = torch.flip(repeat_raster, dims=(-3,))
    difference = (canonical.rgb - repeated.rgb).abs()
    face_changed = raster[0, ..., 3] != repeat_raster[0, ..., 3]
    both_visible = (raster[0, ..., 3] > 0) & (repeat_raster[0, ..., 3] > 0)
    equal_packed_depth = (raster[0, ..., 2] + 2.0) == (repeat_raster[0, ..., 2] + 2.0)
    return canonical, raster[0], mlp_input[0], {
        "capture_revision": 2,
        "reference_rgb_mode": "native eval",
        "reference_buffers_from_same_eval_pass": True,
        "alpha_source": "visibility from that same native eval raster",
        "raster_visibility_matches_alpha": True,
        "native_repeatability": {
            "rgb_identical": bool(torch.equal(canonical.rgb, repeated.rgb)),
            "rgb_max_absolute_error": float(difference.max().item()),
            "rgb_mean_absolute_error": float(difference.mean().item()),
            "changed_rgb_pixels": int(torch.any(difference != 0, dim=-1).sum().item()),
            "changed_face_id_pixels": int(face_changed.sum().item()),
            "changed_face_id_at_equal_packed_depth": int((face_changed & both_visible & equal_packed_depth).sum().item()),
            "pixel_count": camera.width * camera.height,
        },
    }


def native_runtime(adapter, manifest):
    import torch

    layers = []
    for name, layer in adapter._color_mlp.mlp.named_children():
        description = {"name": f"mlp.{name}", "type": type(layer).__name__}
        if isinstance(layer, torch.nn.Linear):
            description.update(input_dim=layer.in_features, output_dim=layer.out_features,
                weight_buffer=manifest["rendering"]["color_mlp_buffers"][f"mlp.{name}.weight"],
                bias_buffer=manifest["rendering"]["color_mlp_buffers"][f"mlp.{name}.bias"])
        layers.append(description)
    runtime = {
        "primitive_count": int(adapter._faces.shape[0]),
        "vertex_count": int(adapter._vertices.shape[0]),
        "level": adapter._level,
        "feature_dim": adapter._feature_dim,
        "features_shape": list(adapter._features.shape),
        "alpha_shape": list(adapter._alpha.shape),
        "stochastic": False,
        "alpha_threshold": 0.5,
        "visibility": "native alpha test followed by nearest-depth fragment",
        "depth_ties": "packed float32(z+2), then compacted fragment index; native compaction order may vary",
        "view_encoding": "native encode_view_dir_sh2",
        "output_y_flipped": adapter._output_needs_vertical_flip(),
        "color_mlp_layers": layers,
        "color_rule": "(1-input[3])*input[:3] + input[3]*MLP(input)",
        "mlp_input_dim": adapter._color_mlp.input_dim,
        "background_rgb": adapter._background_color(adapter.device).cpu().tolist(),
    }
    return runtime


def write_diffsoup_reference(adapter, sample, output, manifest_path, manifest, runtime, shared_files, source_hashes):
    import numpy as np
    import torch
    from msbench.core.rendering import save_image

    output.mkdir(parents=True, exist_ok=True)
    camera = sample.camera.to(adapter.device)
    result, raster, mlp_input, checks = capture_intermediates(adapter, camera)
    for name, tensor, shape in (
        ("native_rgb", result.rgb, (camera.height, camera.width, 3)),
        ("native_alpha", result.alpha, (camera.height, camera.width)),
        ("native_raster", raster, (camera.height, camera.width, 4)),
        ("native_mlp_input", mlp_input, (camera.height, camera.width, adapter._color_mlp.input_dim)),
    ):
        if tuple(tensor.shape) != shape or not torch.isfinite(tensor).all():
            raise RuntimeError(f"Invalid {name}; partial inputs at {output}")
        np.save(output / f"{name}.npy", tensor.detach().float().cpu().numpy())
    save_image(output / "native_rgb.png", result.rgb)
    save_image(output / "gt.png", sample.image)
    with torch.no_grad():
        mvp = adapter._build_mvp(camera, device=adapter.device)
        inverse = torch.inverse(mvp)
        K = adapter._camera_intrinsics(camera, device=adapter.device)
    reference = {
        "schema_version": 1, "method": "diffsoup", "view": sample.name,
        "checkpoint_sha256": manifest["source"]["checkpoint_sha256"],
        "model": os.path.relpath(manifest_path, output).replace("\\", "/"),
        "triangle_count": runtime["primitive_count"], "width": camera.width, "height": camera.height,
        "native_runtime": runtime, "background_rgb": runtime["background_rgb"],
        "mvp": mvp[0].tolist(), "mvp_inverse": inverse[0].tolist(),
        "world_to_camera": camera.viewmats[0].tolist(), "K": K[0].tolist(),
        "matrix_convention": "column vectors: clip=MVP*world; matrices stored by rows",
        "intermediate_convention": "all saved image buffers aligned with native_rgb.png; raster=(bary0,bary1,z,face_id+1)",
        "colour_convention": "native image code values; no additional transfer function",
        "reference_checks": checks,
        "renderer_sources_sha256": source_hashes,
        "files_sha256": {str(path.relative_to(output)).replace("\\", "/"): sha256(path)
                         for path in sorted(output.rglob("*")) if path.is_file()},
    }
    reference["files_sha256"].update({os.path.relpath(path, output).replace("\\", "/"): digest
                                      for path, digest in shared_files.items()})
    (output / "reference.json").write_text(json.dumps(reference, indent=2), encoding="utf-8")
    return reference
