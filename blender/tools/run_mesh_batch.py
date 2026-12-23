"""Render all held-out views or time the first, middle and last views."""

import argparse
import errno
import hashlib
import json
import math
import os
from pathlib import Path
from statistics import median, quantiles
import struct
import subprocess
import sys
from time import perf_counter_ns
import zlib

sys.path.insert(0, str(Path(__file__).resolve().parent))
from render_mesh_view import (
    SH_DC, SUPERSAMPLE, bpy, camera_rows, colmap_views, geometry_texture, gpu, measure_frames,
    mesh_buffer, np, prepare_area_resolve, prepare_mesh, prepare_sh_compute, prepare_sh_texture,
    prepare_vertex_sh_storage, upload_storage,
    read_json, read_rgba,
)
from mipnerf360_protocol import METHODS, SCENE_VIEWS, verified_camera_job, verify_config, within
PNG_SOURCES = {"gt": "gt.png", "native": "native_rgb.png"}


def png_chunk(kind, payload):
    return struct.pack(">I", len(payload)) + kind + payload + struct.pack(">I", zlib.crc32(kind + payload))


def display_rgb8(rgba, background):
    rgb = rgba[::-1, :, :3] + (1.0 - np.clip(rgba[::-1, :, 3:], 0.0, 1.0)) * background
    return np.rint(np.clip(rgb, 0.0, 1.0) * 255.0).astype(np.uint8)


def save_rgb(path, pixels):
    height, width = pixels.shape[:2]
    scanlines = np.zeros((height, width * 3 + 1), dtype=np.uint8)
    scanlines[:, 1:] = pixels.reshape(height, -1)
    header = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    path.write_bytes(b"\x89PNG\r\n\x1a\n" + png_chunk(b"IHDR", header)
                     + png_chunk(b"IDAT", zlib.compress(scanlines.tobytes(), 3)) + png_chunk(b"IEND", b""))


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def close_benchmark_window():
    bpy.ops.wm.quit_blender()
    return None


def audit_nvidia_adapter(expected):
    listing = subprocess.check_output(
        ["nvidia-smi", "--query-compute-apps=gpu_uuid,pid", "--format=csv,noheader,nounits"],
        text=True,
    )
    adapters = set()
    for line in listing.splitlines():
        adapter, pid = (field.strip() for field in line.split(","))
        if pid == str(os.getpid()):
            adapters.add(adapter)
    if adapters != {expected}:
        raise RuntimeError(f"This Blender process appeared on NVIDIA adapters {sorted(adapters)}, expected {expected}")
    return expected


def main():
    started = perf_counter_ns()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    camera_source = parser.add_mutually_exclusive_group(required=True)
    camera_source.add_argument("--sparse", type=Path)
    camera_source.add_argument("--camera-job", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--method", choices=METHODS, default="mesh-splatting")
    parser.add_argument("--scene", help="Enable the MeshSuite deployment input protocol")
    parser.add_argument("--deployment", choices=("standard", "custom"), help="Measure FPS for this deployment")
    parser.add_argument("--view", help="Capture one held-out view for a quality smoke test")
    parser.add_argument("--expected-gpu", help="Require this substring in the Vulkan renderer name")
    parser.add_argument("--expected-gpu-uuid", help="Verify the NVIDIA adapter after timing")
    parser.add_argument("--fps-color-format", choices=("RGBA8", "RGBA32F"), default="RGBA8")
    parser.add_argument("--fps-first-view-only", action="store_true")
    parser.add_argument("--viewport-fps", action="store_true", help="Time Blender window redraw and swap")
    parser.add_argument("--viewport-quality", action="store_true", help="Capture all views using the viewport FPS render target")
    parser.add_argument("--match-viewport-size", action="store_true", help="Require presentation at the evaluation resolution")
    parser.add_argument("--meshsuite-protocol", action="store_true")
    parser.add_argument("--no-native-reference", action="store_true")
    parser.add_argument("--profile-render-stages", action="store_true",
                        help="Report stage timings separately from the windowed FPS benchmark")
    parser.add_argument("--mesh-sh-stage", choices=("vertex", "compute"), default="compute")
    parser.add_argument("--triangle-sh-stage", choices=("vertex", "compute"), default="compute")
    parser.add_argument("--sh-layout", choices=("planar", "contiguous"), default="planar")
    parser.add_argument("--sh-storage", choices=("texture", "buffer"), default="texture")
    parser.add_argument("--aligned-vertex-buffers", action="store_true",
                        help="Use procedural Vertex SH with resident geometry buffers and unrolled SH")
    parser.add_argument("--aligned-diffsoup-buffers", action="store_true",
                        help="Use GPU buffers for the DiffSoup fragment decoder and geometry")
    parser.add_argument("--vertex-sh-mode", choices=("full", "fetch", "fixed", "raster_limited"),
                        help="Run a Custom Vertex SH diagnostic")
    parser.add_argument("--custom-quality-only", action="store_true")
    parser.add_argument("--diffsoup-color-stage", choices=("fragment", "compute"), default="compute")
    parser.add_argument("--compare-triangle-sh-quality", action="store_true")
    parser.add_argument("--triangle-sort-library", type=Path)
    parser.add_argument("--baked-asset", type=Path)
    parser.add_argument("--bake-manifest-sha256")
    parser.add_argument("--bake-atlas-sha256")
    parser.add_argument("--warmup", type=int, default=60)
    parser.add_argument("--iterations", type=int, default=180)
    parser.add_argument("--fixture", action="store_true")
    args = parser.parse_args(sys.argv[sys.argv.index("--") + 1:])
    png_sources = {"gt": "gt.png"} if args.no_native_reference else PNG_SOURCES
    if args.warmup < 1 or args.iterations < 2:
        parser.error("Use at least one warmup and two measured frames")
    if args.view and args.deployment:
        parser.error("--view is for quality capture only")
    if not (args.scene or args.fixture):
        parser.error("Specify the Mip-NeRF 360 scene")
    if args.fps_first_view_only and not args.deployment:
        parser.error("--fps-first-view-only requires --deployment")
    if args.viewport_fps and (not args.deployment or bpy.app.background):
        parser.error("--viewport-fps requires a deployment and Blender launched without --background")
    if args.viewport_quality and (args.deployment or bpy.app.background or args.compare_triangle_sh_quality):
        parser.error("--viewport-quality requires a window and the regular quality capture stage")
    if args.match_viewport_size and not args.viewport_fps:
        parser.error("--match-viewport-size requires --viewport-fps")
    if args.profile_render_stages and (
        args.viewport_fps or args.deployment != "custom" or args.method == "diffsoup"
        or (args.mesh_sh_stage if args.method == "mesh-splatting" else args.triangle_sh_stage) != "vertex"
    ):
        parser.error("Stage profiling requires a non-viewport Custom Vertex SH run")
    windowed = args.viewport_fps or args.viewport_quality
    compare_quality = args.compare_triangle_sh_quality
    if compare_quality and args.method not in {"triangle-splatting", "2dts"}:
        parser.error("Triangle SH comparison requires Triangle Splatting or 2DTS")
    if compare_quality and args.deployment:
        parser.error("Compare Triangle SH quality in a separate run from FPS")
    sh_stage = args.mesh_sh_stage if args.method == "mesh-splatting" else args.triangle_sh_stage
    if args.custom_quality_only and (
        args.deployment or compare_quality or args.method == "diffsoup" or sh_stage != "vertex"
    ):
        parser.error("--custom-quality-only requires a Vertex SH quality capture")
    if args.sh_layout == "contiguous" and (
        args.method == "diffsoup" or args.deployment == "standard" or compare_quality or sh_stage != "vertex"
    ):
        parser.error("Contiguous SH requires the Custom Vertex shader")
    if args.vertex_sh_mode and (
        args.deployment != "custom" or not args.viewport_fps or not args.meshsuite_protocol
        or args.sh_layout != "contiguous" or sh_stage != "vertex" or args.method == "diffsoup"
    ):
        parser.error("Vertex SH diagnostics require the contiguous Custom Vertex viewport protocol")
    if args.sh_storage == "buffer":
        if (args.sh_layout != "contiguous" or args.deployment == "standard" or sh_stage != "vertex"
                or compare_quality or args.vertex_sh_mode or args.method == "diffsoup"):
            parser.error("The Vertex SH storage buffer requires the full contiguous Custom Vertex shader")
        if not all(hasattr(owner, name) for owner, name in (
            (gpu.types, "GPUStorageBuf"),
            (gpu.types.GPUShaderCreateInfo, "storage_buf"),
            (gpu.types.GPUShader, "storage_block"),
        )):
            parser.error("The Vertex SH storage buffer requires Blender 5.3 or later")
    if args.aligned_vertex_buffers and (args.sh_storage != "buffer" or not args.meshsuite_protocol):
        parser.error("Aligned Vertex buffers require the MeshSuite Custom Vertex buffer protocol")
    if args.aligned_diffsoup_buffers and (
        args.method != "diffsoup" or args.diffsoup_color_stage != "fragment" or not args.meshsuite_protocol
    ):
        parser.error("Aligned DiffSoup buffers require the MeshSuite fragment decoder")
    vertex_sh_mode = args.vertex_sh_mode or "full"
    sorted_method = args.method in {"triangle-splatting", "2dts"}
    diff_method = args.method == "diffsoup"
    if sorted_method and args.deployment != "standard" and not args.triangle_sort_library:
        parser.error("Triangle Splatting and 2DTS Custom require the Unity-compatible depth sort library")
    if diff_method and args.deployment != "custom" and not args.baked_asset:
        parser.error("DiffSoup Standard requires the original training-view baked asset")
    if diff_method and args.deployment != "custom" and args.meshsuite_protocol and not (
        args.bake_manifest_sha256 and args.bake_atlas_sha256
    ):
        parser.error("MeshSuite Standard DiffSoup requires reference hashes for the bake manifest and atlas")

    batch_path = args.input / "batch.json"
    batch_hash = digest(batch_path)
    batch = read_json(batch_path)
    views = batch["views"]
    names = [item["view"] for item in views]
    checkpoint = batch["checkpoint_sha256"]
    if (batch.get("schema_version") != 1 or batch["method"] != args.method or len(views) < 3
            or len(set(names)) != len(views) or len(views) != batch["view_count"]
            or any(Path(name).name != name or name in {"", ".", ".."} for name in names)):
        raise ValueError("Invalid input batch or view names")
    scene = args.scene or "bonsai"
    image_dir = verify_config(args.input, scene, args.method) if args.scene and not args.fixture else None
    config_hash = digest(args.input / "resolved_config.json") if image_dir else None
    if not args.fixture and not args.camera_job and len(names) != SCENE_VIEWS.get(scene):
        raise ValueError(f"Unexpected Mip-NeRF 360 test view count for {scene}")

    references_by_name = {}
    for item in views:
        directory = within(args.input, item["directory"])
        path = directory / "reference.json"
        if digest(path) != item["reference_sha256"]:
            raise ValueError(f"Reference checksum mismatch: {path}")
        reference = read_json(path)
        if reference["view"] != item["view"] or reference["checkpoint_sha256"] != checkpoint:
            raise ValueError(f"Incorrect view or checkpoint in {path}")
        if config_hash:
            declared = [checksum for name, checksum in reference["files_sha256"].items()
                        if name.replace("\\", "/").endswith("/resolved_config.json") or name == "resolved_config.json"]
            if declared and any(checksum != config_hash for checksum in declared):
                raise ValueError(f"Reference does not match the resolved dataset settings: {path}")
        references_by_name[item["view"]] = (directory, reference)
    references = list(references_by_name.values())
    size = references[0][1]["width"], references[0][1]["height"]
    if any((ref["width"], ref["height"]) != size for _, ref in references):
        raise ValueError("Expected a constant evaluation resolution")
    mesh_method = args.method == "mesh-splatting"
    terminal_d2ts = False
    scaling = SUPERSAMPLE if mesh_method else 1
    high_size = tuple(dimension * scaling for dimension in size)
    if args.camera_job:
        job = verified_camera_job(args.camera_job, batch, size)
        cameras = []
        job_views = {view["name"]: view for view in job["views"]}
        for name in names:
            view = job_views[name]
            rows = np.asarray(view["clip_rows"], dtype=np.float64).reshape(4, 4)
            xyz = rows[[0, 1, 3], :3]
            cameras.append({
                "name": view["name"], "clip_rows": view["clip_rows"],
                "camera_position": np.linalg.solve(xyz, -rows[[0, 1, 3], 3]).tolist(),
                "camera_forward": (rows[3, :3] / np.linalg.norm(rows[3, :3])).tolist(),
            })
        camera_provenance = {"camera_job_sha256": digest(args.camera_job)}
        training_view_count = job.get("bake_training_views")
    else:
        camera_provenance = {"colmap_sha256": {
            name: digest(args.sparse / name) for name in ("cameras.bin", "images.bin")
        }}
        all_colmap_cameras = colmap_views(args.sparse, 1, 1, render_size=size)
        cameras = list(camera_rows(all_colmap_cameras[::8], size))
        training_view_count = len(all_colmap_cameras) - len(cameras)
    cameras_by_name = {camera["name"]: camera for camera in cameras}
    if set(cameras_by_name) != set(names):
        raise ValueError("Input batch and COLMAP have different held-out views")
    names = list(cameras_by_name)
    midpoint = round((len(names) - 1) / 2)
    selected = names
    if args.deployment:
        selected = names[:1] if args.fps_first_view_only else [names[0], names[midpoint], names[-1]]
    elif args.view:
        if args.view not in cameras_by_name:
            raise ValueError(f"{args.view} is not a held-out view of {scene}")
        selected = [args.view]
    references = [references_by_name[name] for name in selected]

    model = within(args.input, batch["model"])
    manifest = read_json(model)
    settings = manifest["rendering"]
    if manifest["source"]["checkpoint_sha256"] != checkpoint or manifest["method"] != args.method or (
        mesh_method and not args.fixture and not settings.get("terminal_solid_eligible")
    ):
        raise ValueError("Unexpected model or render settings")
    def checked_buffer(name, dtype):
        entry = manifest["buffers"][name]
        path = within(model.parent, entry["file"])
        expected = entry.get("sha256")
        if expected and digest(path) != expected:
            raise ValueError(f"Model buffer checksum mismatch: {path}")
        return mesh_buffer(model.parent, manifest, name, dtype)

    positions = checked_buffer("positions", "<f4")
    indices = checked_buffer("indices", "<i4")
    dc = None if diff_method else checked_buffer("sh_dc", "<f4").reshape(-1, 3)
    color_count = len(positions) if mesh_method else len(indices)
    if (len(positions) - 1 > 2**24 or not len(indices)
            or indices.min() < 0 or indices.max() >= len(positions)
            or dc is not None and len(dc) != color_count
            or settings["primitive_count"] != len(indices)):
        raise ValueError("Invalid geometry or unexpected render resolution")
    if sorted_method and (len(positions) != len(indices) * 3
                            or not np.array_equal(indices.ravel(), np.arange(len(positions), dtype=np.int32))):
        raise ValueError("Standard Triangle Splatting requires sequential triangle-soup indices")

    gpu.init()
    if gpu.platform.backend_type_get() != "VULKAN":
        raise RuntimeError("Expected a Vulkan context")
    renderer = gpu.platform.renderer_get()
    if args.expected_gpu and args.expected_gpu.casefold() not in renderer.casefold():
        raise RuntimeError(f"Expected Vulkan GPU {args.expected_gpu!r}, got {renderer!r}")
    if windowed:
        from viewport_fps import ViewportFps

        # The benchmark opens its own temporary Blender session.
        bpy.context.preferences.use_preferences_save = False
        bpy.context.preferences.view.use_save_prompt = False
        viewport = ViewportFps(expected_size=size if args.match_viewport_size else None,
                               present_output=not args.meshsuite_protocol)

    # These objects are held by the prepared draw calls and updated per view.
    clip_rows = np.zeros((4, 4), dtype=np.float32)
    camera_position = [0.0, 0.0, 0.0]
    target_format = args.fps_color_format if args.deployment else "RGBA32F"
    if args.viewport_quality:
        target_format = "RGBA8"
    bake_hashes = None
    d2ts_depth_test = args.meshsuite_protocol and args.method == "2dts"
    if diff_method:
        from diffsoup_raster import prepare_baked, prepare_neural

    needs_standard = args.deployment != "custom" and not (compare_quality or args.custom_quality_only)
    if needs_standard:
        if diff_method:
            manifest_path = args.baked_asset / "manifest.json"
            if args.meshsuite_protocol:
                bake_hashes = {}
                for path, expected in ((manifest_path, args.bake_manifest_sha256),
                                       (args.baked_asset / "atlas.png", args.bake_atlas_sha256)):
                    actual = digest(path)
                    if actual != expected.lower():
                        raise ValueError(f"DiffSoup bake SHA-256 mismatch for {path}: expected {expected}, got {actual}")
                    bake_hashes[path.name] = actual
            baked = read_json(manifest_path)
            baked_rendering = baked["rendering"]
            standard = baked_rendering["standard_engine"]
            atlas, bake = standard["atlas"], standard["bake"]
            if (baked["method"] != "diffsoup" or baked["source"]["checkpoint_sha256"] != checkpoint
                    or baked_rendering["primitive_count"] != len(indices)
                    or baked_rendering["background_color"] != settings["background_color"]
                    or not standard["supported"] or standard["appearance"] != "baked_texture_cutout"
                    or standard["alpha_test"] != 0.5 or bake["split"] != "train"
                    or (not args.fixture and bake["views"] != training_view_count)
                    or atlas["file"] != "atlas.png" or atlas["filter"] != "bilinear"
                    or atlas["mipmaps"] or atlas["format"] != "rgba8-straight-alpha"):
                raise ValueError("The DiffSoup atlas must match the native checkpoint and training-view protocol")
            baked_positions = mesh_buffer(args.baked_asset, baked, "positions", "<f4")
            baked_indices = mesh_buffer(args.baked_asset, baked, "indices", "<i4")
            if (baked_indices.shape != indices.shape or baked_positions.shape[1:] != (3,)
                    or baked_indices.min() < 0 or baked_indices.max() >= len(baked_positions)
                    or not np.array_equal(baked_positions[baked_indices], positions[indices])):
                raise ValueError("DiffSoup baked geometry differs from the native checkpoint")
            standard_fb, standard_color, standard_depth, draw_standard = prepare_baked(
                size, args.baked_asset, clip_rows, target_format, hardware_clamp=args.meshsuite_protocol,
            )
        else:
            rgb8 = np.rint(np.clip(dc * SH_DC + 0.5, 0.0, 1.0) * 255.0)
            if sorted_method:
                rgb8 = np.repeat(rgb8, 3, axis=0)
            if args.meshsuite_protocol:
                color = np.empty((len(rgb8), 4), dtype=np.uint8)
                color[:, :3] = rgb8
                color[:, 3] = 255
            else:
                color = rgb8 / 255.0
            standard_fb, standard_color, standard_depth, draw_standard = prepare_mesh(
                size, {"model_position_in": positions, "color": color}, indices, clip_rows=clip_rows,
                color_format=target_format, packed_color=args.meshsuite_protocol,
            )
        if standard_color.format != target_format:
            raise RuntimeError(f"Standard color format is {standard_color.format}, expected {target_format}")
    if diff_method and args.deployment != "standard":
        mapping = settings["color_mlp_buffers"]
        layers = []
        for index, width in ((0, 16), (2, 16), (4, 3)):
            weight = checked_buffer(mapping[f"mlp.{index}.weight"], "<f4")
            bias = checked_buffer(mapping[f"mlp.{index}.bias"], "<f4")
            if weight.shape != (width, 16) or bias.shape != (width,):
                raise ValueError("Unexpected DiffSoup ColorMLP tensor layout")
            layers.append((weight, bias))
        if settings["feature_dim"] != 7:
            raise ValueError("Expected seven DiffSoup neural texture features")
        resolved, draw_custom = prepare_neural(size, positions, indices, checked_buffer("features", "<f4"),
            checked_buffer("alpha", "<f4"), layers, settings["rmax"], clip_rows, camera_position, target_format,
            color_stage=args.diffsoup_color_stage, use_buffers=args.aligned_diffsoup_buffers)
    elif args.deployment != "standard":
        degree = settings["active_sh_degree"]
        rest = checked_buffer("sh_rest", "<f4")
        if (degree not in (0, 1, 2, 3) or rest.ndim != 3 or len(rest) != color_count
                or rest.shape[1] < (degree + 1)**2 - 1 or rest.shape[2] != 3):
            raise ValueError("Invalid SH coefficient data")
        sh_storage = prepare_vertex_sh_storage(dc, rest, degree) if args.sh_storage == "buffer" else None
        if mesh_method:
            geometry_storage = centroid_textures = None
            colors = dispatch = vertex_sh = None
            if args.aligned_vertex_buffers:
                geometry_storage = upload_storage(positions, "FLOAT"), upload_storage(indices, "INT")
                vertex_sh = degree, 0, camera_position
                attributes = None
            else:
                vertices, sh_size, coefficient_count = prepare_sh_texture(dc, rest, positions, degree,
                                                                          layout=args.sh_layout)
                centroid_textures = vertices, geometry_texture(indices)
                attributes = {"source_vertex": indices.reshape(-1)}
                if args.mesh_sh_stage == "compute":
                    colors, dispatch = prepare_sh_compute(
                        vertices, sh_size, coefficient_count, len(positions), camera_position
                    )
                else:
                    vertex_sh = degree, sh_size[1], camera_position
            high_fb, high_color, high_depth, draw_high = prepare_mesh(
                high_size, attributes, indices if geometry_storage else None, screen_space=True,
                clip_rows=clip_rows, centroid_textures=centroid_textures,
                vertex_sh=vertex_sh, color_texture=colors, sh_layout=args.sh_layout,
                vertex_sh_mode=vertex_sh_mode, sh_storage=sh_storage, geometry_storage=geometry_storage,
            )
            resolved, resolve = prepare_area_resolve(high_color, size, color_format=target_format)

            def draw_custom():
                if dispatch is not None:
                    dispatch()
                draw_high()
                resolve()
        else:
            from triangle_raster import prepare_triangle_raster

            opacity = checked_buffer("opacity_logits", "<f4").reshape(-1)
            d2ts_window = None
            sigma = None
            if args.method == "2dts":
                gamma = settings["gamma"]
                rescale = settings.get("gamma_vertex_rescale", 1.0) if args.fixture else settings["gamma_vertex_rescale"]
                terminal_d2ts = bool(settings.get("terminal_solid_eligible"))
                if not all(math.isfinite(value) and value > 0 for value in (gamma, rescale)):
                    raise ValueError("Invalid 2DTS gamma window")
                if terminal_d2ts:
                    if not args.aligned_vertex_buffers:
                        raise ValueError("Terminal-solid 2DTS requires the aligned Vertex buffer path")
                    rescale *= (2 * math.log(2)) ** (0.5 / gamma)
                d2ts_window = (gamma, rescale, (-2 * math.log(1 / 255)) ** (0.5 / max(gamma, 1e-4)))
            else:
                sigma = checked_buffer("sigma_logits", "<f4").reshape(-1)
            if opacity.size != len(indices) or sigma is not None and sigma.size not in (1, len(indices)):
                raise ValueError("Invalid Triangle Splatting opacity or sigma buffer")
            if not args.fixture and degree != 3:
                raise ValueError("The Unity Triangle Splatting deployment shader expects degree 3 SH")
            sh_stage = args.triangle_sh_stage
            sh_stages = ("vertex", "compute") if compare_quality else (sh_stage,)
            resolved, prepare_order, draw_triangle = prepare_triangle_raster(
                size, positions, indices, dc, rest, opacity, sigma, degree, clip_rows, camera_position,
                color_format=target_format, sort_library=args.triangle_sort_library,
                sh_stages=sh_stages, d2ts_window=d2ts_window, depth_test=d2ts_depth_test, sh_layout=args.sh_layout,
                vertex_sh_mode=vertex_sh_mode, sh_storage=sh_storage, use_geometry_storage=args.aligned_vertex_buffers,
                terminal_solid=terminal_d2ts,
            )

            def draw_custom():
                draw_triangle(sh_stage)
    if args.deployment != "standard" and resolved.texture_color.format != target_format:
        raise RuntimeError(f"Custom color format is {resolved.texture_color.format}, expected {target_format}")

    report = {
        "pid": os.getpid(),
        "checkpoint_sha256": checkpoint, "batch_sha256": batch_hash, "resolution": size,
        "scene": scene, "method": args.method, "custom_render_scaling": scaling,
        "custom_sh_stage": (None if diff_method else
                            "vertex_and_compute" if compare_quality else f"{sh_stage}_shader"),
        **camera_provenance,
        "custom_internal_resolution": high_size, "fixture": args.fixture, "gpu_backend": "VULKAN",
        "gpu_renderer": renderer, "blender": bpy.app.version_string, "host_platform": sys.platform,
        "default_scene_rendering": False, "msaa_samples": 1, "projection_device": "GPU",
        "color_format": target_format, "standard_depth_format": "DEPTH32F_STENCIL8",
        "custom_depth_format": "DEPTH32F_STENCIL8" if mesh_method or diff_method else None,
        "triangle_count": len(indices), "deployment": args.deployment, "views": [],
        "meshsuite_protocol": args.meshsuite_protocol,
    }
    if image_dir:
        config = read_json(args.input / "resolved_config.json")
        report["input_provenance"] = {"dataset": config.get("config", config)["dataset"].get("name", "mipnerf360"),
                                      "image_dir": image_dir,
                                      "resolved_config_sha256": config_hash}
    if args.aligned_diffsoup_buffers:
        report["custom_diffsoup_storage"] = "buffer"
    if not diff_method and args.deployment != "standard":
        report["custom_sh_layout"] = args.sh_layout
        report["custom_sh_storage"] = args.sh_storage
    if args.aligned_vertex_buffers:
        report.update(custom_geometry_storage="buffer", custom_vertex_ids="procedural_vertex_id",
                      custom_sh_evaluation="explicit_per_degree")
    if args.deployment and not args.fps_first_view_only:
        report["fps_view_selection"] = "first_round_even_midpoint_last"
    if args.vertex_sh_mode:
        report["vertex_sh_mode"] = vertex_sh_mode
        if vertex_sh_mode == "raster_limited":
            report["raster_scissor_size"] = [min(16, dimension) for dimension in (high_size if mesh_method else size)]
    if bake_hashes is not None:
        report.update(baked_asset_sha256=bake_hashes, standard_atlas_address_mode="hardware_clamp_to_edge")
    if not diff_method and needs_standard:
        report["standard_vertex_color_format"] = "rgba8_unorm" if args.meshsuite_protocol else "rgb32f"
    if sorted_method and terminal_d2ts:
        report.update(custom_blend="none", custom_sort="none", custom_depth_test="greater_equal",
                      custom_depth_write=True, custom_visibility="terminal_solid")
    elif sorted_method:
        report.update(custom_blend="back-to-front premultiplied over",
                      custom_sort="reversed Unity-compatible introsort, once per fixed view",
                      custom_depth_test="greater_equal" if d2ts_depth_test else "none", custom_depth_write=False)
    if mesh_method and args.deployment != "standard":
        report["custom_internal_color_format"] = high_color.format
    if diff_method:
        report.update(custom_color_stage=("fragment_alpha_cutout_depth_and_colormlp"
                                          if args.diffsoup_color_stage == "fragment"
                                          else "per_pixel_compute_after_alpha_cutout_and_hardware_depth"),
                      standard_appearance="training_view_baked_rgba8_cutout",
                      depth_test="greater_equal", depth_clear=0.0)
    if args.viewport_fps:
        report.update(measurement_kind="blender_window_redraw_and_swap", frame_time_source="viewport_draw_callback_start",
                      presents_render_target=viewport.present_output)
    elif args.deployment:
        report.update(measurement_kind="blender_offscreen_batch_throughput",
                      frame_time_source="cpu_submission_wall_clock_with_gpu_drain", presents_render_target=False)
    if args.deployment:
        fps_images = []
    if args.viewport_quality:
        report["capture_kind"] = "blender_window_redraw_and_swap"
    if args.profile_render_stages:
        report.update(profile_render_stages=True, input_and_render_setup_wall_ms=(perf_counter_ns() - started) / 1e6,
                      render_profile_scope="Separate batches, CPU submission plus GPU completion; sort and batch setup are outside frame timing")
    args.output.mkdir(parents=True, exist_ok=False)
    if not args.deployment and not compare_quality:
        for mode in (("standard", "custom", *png_sources) if needs_standard else ("custom",)):
            (args.output / mode).mkdir()

    for index, (directory, ref) in enumerate(references, 1):
        name = ref["view"]
        camera = cameras_by_name[name]
        clip_rows[:] = np.asarray(camera["clip_rows"], dtype=np.float32).reshape(4, 4)
        camera_position[:] = camera["camera_position"]
        view_setup = (prepare_order(camera["camera_forward"])
                      if sorted_method and args.deployment != "standard" and prepare_order else None)
        if compare_quality:
            images = {}
            for stage in sh_stages:
                draw_triangle(stage)
                with resolved.bind():
                    images[stage] = read_rgba(gpu.state.active_framebuffer_get(), size)
                image = images[stage]
                if not np.isfinite(image).all() or not np.any(image[:, :, 3] > 0):
                    raise RuntimeError(f"Invalid {stage} image for {name}")
            background = np.asarray(ref["background_rgb"], dtype=np.float32)
            vertex_rgb = display_rgb8(images["vertex"], background)
            compute_rgb = display_rgb8(images["compute"], background)
            delta = np.abs(vertex_rgb.astype(np.int16) - compute_rgb.astype(np.int16))
            counts = {
                "view": name,
                "pixels": int(delta.shape[0] * delta.shape[1]),
                "changed_rgb8_pixels": int(np.count_nonzero(np.any(delta != 0, axis=2))),
                "max_rgb8_channel_difference": int(delta.max()),
                "max_float_rgba_difference": float(np.max(np.abs(images["vertex"] - images["compute"]))),
                "changed_coverage_pixels": int(np.count_nonzero(
                    (images["vertex"][:, :, 3] > 0) != (images["compute"][:, :, 3] > 0)
                )),
            }
            if index == 1:
                save_rgb(args.output / f"{name}_vertex.png", vertex_rgb)
                save_rgb(args.output / f"{name}_compute.png", compute_rgb)
            report["views"].append(counts)
            print(f"[{index}/{len(views)}] {name}: {counts['changed_rgb8_pixels']} changed RGB8 pixels, "
                  f"max {counts['max_rgb8_channel_difference']}/255", flush=True)
            continue
        if args.deployment:
            if args.deployment == "standard":
                draw, target, bind = draw_standard, standard_color, standard_fb.bind
            else:
                draw, target, bind = draw_custom, resolved.texture_color, resolved.bind
            if args.viewport_fps:
                stats = viewport.measure(draw, target, bind, args.warmup, args.iterations)
                speed = f"{stats['fps_viewport_p50']:.2f} viewport P50 FPS"
            else:
                stats = measure_frames(draw, bind, size, args.warmup, args.iterations)
                speed = f"{stats['wall_fps_including_drain']:.2f} FPS including drain"
            with bind():
                image = read_rgba(gpu.state.active_framebuffer_get(), size)
            covered = image[:, :, 3] > 0
            coverage = int(np.count_nonzero(covered))
            limited_raster = vertex_sh_mode == "raster_limited"
            if (not limited_raster and not coverage) or not np.isfinite(image).all():
                raise RuntimeError(f"Invalid FPS sample image for {name}")
            if limited_raster and coverage > 16 * 16:
                raise RuntimeError(f"Render coverage exceeds the diagnostic scissor for {name}")
            stats["covered_pixels"] = coverage
            if args.vertex_sh_mode:
                stats["coverage_mask_sha256"] = hashlib.sha256(np.packbits(covered).tobytes()).hexdigest()
            image_dir = "viewport_renders" if args.viewport_fps else "offscreen_renders"
            stats["render_png"] = f"{image_dir}/{name}.png"
            fps_images.append((stats["render_png"], display_rgb8(
                image, np.asarray(ref["background_rgb"], dtype=np.float32)
            )))
            if args.profile_render_stages:
                phases = {"full_render_ms_per_frame": 1000 / stats["wall_fps_including_drain"]}
                if view_setup is not None:
                    phases["before_timing_ms_per_view"] = view_setup
                if mesh_method:
                    for pass_name, pass_draw, pass_bind, pass_size in (
                        ("raster_4x_ms_per_frame", draw_high, high_fb.bind, high_size),
                        ("area_resolve_ms_per_frame", resolve, resolved.bind, size),
                    ):
                        pass_stats = measure_frames(pass_draw, pass_bind, pass_size, args.warmup, args.iterations)
                        phases[pass_name] = 1000 / pass_stats["wall_fps_including_drain"]
                stats["render_profile"] = phases
                print(f"{name} stage profile: {json.dumps(phases)}", flush=True)
            report["views"].append({"view": name, **stats})
            print(f"[{index}/{len(views)}] {name}: {speed}", flush=True)
            continue

        images = {}
        if needs_standard:
            for mode, filename in png_sources.items():
                source = directory / filename
                target = args.output / mode / f"{name}.png"
                if digest(source) != ref["files_sha256"][filename]:
                    raise ValueError(f"Image checksum mismatch: {source}")
                if args.camera_job:
                    try:
                        os.link(source, target)
                        continue
                    except OSError as exc:
                        if exc.errno != errno.EXDEV:
                            raise
                target.write_bytes(source.read_bytes())
            if args.viewport_quality:
                viewport.redraw(draw_standard, standard_color, 1)
            else:
                draw_standard()
            images["standard"] = read_rgba(standard_fb, size)
        if args.viewport_quality:
            viewport.redraw(draw_custom, resolved.texture_color, 1)
        else:
            draw_custom()
        with resolved.bind():
            images["custom"] = read_rgba(gpu.state.active_framebuffer_get(), size)
        counts = {"view": name}
        for mode, image in images.items():
            covered = int(np.count_nonzero(image[:, :, 3] > 0))
            if not covered or not np.isfinite(image).all():
                raise RuntimeError(f"Invalid {mode} image for {name}")
            save_rgb(args.output / mode / f"{name}.png", display_rgb8(
                image, np.asarray(ref["background_rgb"], dtype=np.float32)
            ))
            counts[f"{mode}_covered_pixels"] = covered
        report["views"].append(counts)
        print(f"[{index}/{len(views)}] Saved {name} ({', '.join(images)})", flush=True)

    if args.deployment:
        for name, pixels in fps_images:
            image_path = args.output / name
            image_path.parent.mkdir(exist_ok=True)
            save_rgb(image_path, pixels)
    if args.viewport_fps:
        times = [sample for view in report["views"] for sample in view["viewport_frame_samples_ms"]]
        duration = sum(times) + sum(view["gpu_drain_after_timing_ms"] for view in report["views"])
        report.update(timed_frames=len(times), timed_image_readback_per_frame=False,
                      p50_ms=median(times), p90_ms=quantiles(times, n=10, method="inclusive")[-1],
                      fps_viewport_p50=1000 / median(times),
                      wall_fps_including_view_drain=1000 * len(times) / duration)
    elif args.deployment:
        stats = report["views"]
        times = [value for view in stats for value in view["submit_frame_samples_ms"]]
        duration = sum(view["timed_wall_ms"] + view["gpu_drain_ms"] for view in stats)
        report.update(timed_frames=len(times), timed_image_readback_per_frame=False,
                      submit_p50_ms=median(times), submit_p90_ms=quantiles(times, n=10, method="inclusive")[-1],
                      fps_including_drain=1000 * len(times) / duration)
    if args.deployment and args.expected_gpu_uuid:
        report["nvidia_gpu_uuid"] = audit_nvidia_adapter(args.expected_gpu_uuid)
    if compare_quality:
        comparisons = report["views"]
        report["quality_comparison"] = {
            "view_count": len(comparisons),
            **{key: sum(view[key] for view in comparisons)
               for key in ("pixels", "changed_rgb8_pixels", "changed_coverage_pixels")},
            **{key: max(view[key] for view in comparisons)
               for key in ("max_rgb8_channel_difference", "max_float_rgba_difference")},
        }
    filename = ("quality_comparison.json" if compare_quality else
                "benchmark_run.json" if args.deployment else "capture.json")
    (args.output / filename).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    if windowed:
        bpy.app.timers.register(close_benchmark_window)


if __name__ == "__main__":
    main()
