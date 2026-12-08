"""Export complete 2DTS weights, runtime settings and one native UE reference."""

import math


def capture_rgb_and_alpha(adapter, sample):
    """Keep eval RGB; obtain measured alpha through the native auxiliary path."""
    import torch
    from msbench.core.rendering import render_sample

    canonical = render_sample(adapter, sample, device=adapter.device)
    if canonical.alpha is not None:
        return canonical, {"alpha_source": "native eval output"}
    renderer_type = adapter._TriangleRenderer

    def with_auxiliary(*args, **kwargs):
        kwargs["rich_info"] = True
        return renderer_type(*args, **kwargs)

    # rich_info exposes 1-final_T from the same CUDA renderer. Remain in eval
    # and torch.no_grad throughout; no model or training settings are changed.
    try:
        adapter._TriangleRenderer = with_auxiliary
        auxiliary = render_sample(adapter, sample, device=adapter.device)
    finally:
        adapter._TriangleRenderer = renderer_type
    if auxiliary.alpha is None:
        raise RuntimeError("Native auxiliary rendering did not return alpha")
    difference = float((canonical.rgb - auxiliary.rgb).abs().max().item())
    if not torch.equal(canonical.rgb, auxiliary.rgb):
        raise RuntimeError(f"Auxiliary rendering changed native RGB (max error {difference}); retain inputs for diagnosis")
    canonical.alpha = auxiliary.alpha.squeeze()
    return canonical, {
        "alpha_source": "native rich_info final_T; alpha=1-final_T",
        "auxiliary_rgb_identical_to_eval": True,
        "auxiliary_rgb_max_absolute_error": difference,
    }


def native_runtime(adapter, sample):
    gamma = float(adapter.gamma)
    if not math.isfinite(gamma) or gamma <= 0:
        raise ValueError(f"Invalid gamma: {gamma}")
    import scipy.special
    beta = 1.0 / gamma
    ratio = 1.0 / math.sqrt((2.0**beta)*beta*scipy.special.gamma(beta)) if adapter.gamma_rescale else 1.0
    camera = adapter._build_native_camera(sample.camera.to(adapter.device))
    runtime = {
        "gamma": gamma,
        "gamma_rescale": bool(adapter.gamma_rescale),
        "gamma_vertex_rescale": ratio,
        "opacity_floor": float(adapter.opacity_floor),
        "ste_threshold": adapter.ste_threshold,
        "back_culling": bool(adapter.back_culling),
        "sort_level": int(adapter.sort_level),
        "active_sh_degree": min(adapter.active_sh_degree, adapter.max_sh_degree),
        "vertex_color": adapter._model.f_dc.ndim == 4,
        "primitive_count": int(adapter._model.vertex.shape[0]),
        "render_scaling": 1,
        "background_name": adapter._bg_color_str,
        "tan_fovx": camera.tan_fovx,
        "tan_fovy": camera.tan_fovy,
        "coverage": "ray-plane intersection and 3D barycentric eccentricity",
        "alpha_upper_bound": 0.99,
        "gaussian_cutoff": 1.0 / 255.0,
        "transmittance_cutoff": 1e-4,
    }
    return runtime, camera
