"""Validation for UE deployment batches and DiffSoup training-view bakes."""

import hashlib
import json
import math
from pathlib import Path

def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def within(root: Path, relative: str, boundary: Path | None = None) -> Path:
    path = (root / relative).resolve()
    if not path.is_relative_to(boundary or root):
        raise ValueError(f"Input path escapes its package: {relative}")
    return path


def validate_inputs(root: Path, *, package_root: Path | None = None,
                    verified_files: dict[Path, str] | None = None,
                    checked_models: set[Path] | None = None,
                    allow_flipped_output: bool = False) -> dict:
    boundary = package_root or root
    verified_files = {} if verified_files is None else verified_files
    checked_models = set() if checked_models is None else checked_models
    reference = load_json(root / "reference.json")
    method = reference.get("method")
    if method == "diffsoup":
        return validate_diffsoup_inputs(root, package_root=boundary,
            verified_files=verified_files, checked_models=checked_models,
            allow_flipped_output=allow_flipped_output)
    mesh = method == "mesh-splatting"
    d2ts = method == "2dts"
    if reference.get("schema_version") != 1 or method not in ("triangle-splatting", "mesh-splatting", "2dts", "diffsoup"):
        raise ValueError("Expected a Triangle Splatting, MeshSplatting or 2DTS reference package")
    count = reference["triangle_count"]
    width, height = reference["width"], reference["height"]
    if not isinstance(count, int) or not 0 < count <= (2**31-1)//(192 if mesh else 96):
        raise ValueError("Unsupported triangle count")
    if not all(isinstance(v, int) and v > 0 for v in (width, height)) or width*height > (2**31-1)//16:
        raise ValueError("Unsupported image dimensions")
    degree = reference["active_sh_degree"]
    if degree not in (0, 1, 2, 3):
        raise ValueError("Supported active SH degrees are 0 through 3")
    for key in (("world_view_transform", "full_proj_transform", "projection_matrix") if d2ts else ("world_view_transform", "full_proj_transform")):
        matrix = reference[key]
        if len(matrix) != 4 or any(len(row) != 4 for row in matrix):
            raise ValueError(f"Invalid 4x4 matrix: {key}")
        if not all(math.isfinite(v) for row in matrix for v in row):
            raise ValueError(f"Nonfinite matrix: {key}")
    for key in ("camera_center", "background_rgb"):
        if len(reference[key]) != 3 or not all(math.isfinite(v) for v in reference[key]):
            raise ValueError(f"Invalid vector: {key}")

    files = reference.get("files_sha256", {})
    required = {"native_rgb.npy", "native_alpha.npy", "native_rgb.png", "gt.png", reference["model"]}
    if not required.issubset(files):
        raise ValueError("Reference package lacks required file checksums")
    for relative, expected in files.items():
        path = within(root, relative, boundary)
        checksum = verified_files.get(path)
        if checksum is None:
            checksum = sha256(path)
            verified_files[path] = checksum
        if checksum != expected:
            raise ValueError(f"Checksum mismatch: {relative}")
    manifest_path = within(root, reference["model"], boundary)
    manifest = load_json(manifest_path)
    if manifest["method"] != method:
        raise ValueError("Weight package selects a different method")
    if manifest["source"]["checkpoint_sha256"] != reference["checkpoint_sha256"]:
        raise ValueError("Reference and weights were produced from different checkpoints")
    if manifest["rendering"]["primitive_count"] != count:
        raise ValueError("Reference and weights have different triangle counts")
    if manifest["rendering"]["active_sh_degree"] != degree:
        raise ValueError("Reference and weights have different active SH degrees")
    buffers = manifest["buffers"]
    vertex_count = manifest["rendering"].get("source_vertex_count") if mesh else count*3
    if not isinstance(vertex_count, int) or vertex_count <= 0:
        raise ValueError("Invalid vertex count")
    colour_count = vertex_count if mesh else count
    rest = buffers["sh_rest"]["shape"]
    if len(rest) != 3 or rest[0] != colour_count or rest[2] != 3 or rest[1]+1 < (degree+1)**2:
        raise ValueError("Invalid residual SH layout")
    if not mesh and math.prod(rest) * 4 > 2**31-1:
        raise ValueError(f"{method} residual SH exceeds the native buffer size limit")
    shapes = {
        "positions": [count*3, 3],
        "indices": [count, 3],
        "opacity_logits": [count, 1],
        "sigma_logits": [count, 1],
        "sh_dc": [count, 1, 3],
        "sh_rest": rest,
    }
    if d2ts:
        runtime = reference["native_runtime"]
        is_solid = bool(manifest["rendering"].get("terminal_solid_eligible"))
        allowed_sort_levels = (0, 2) if is_solid else (0,)
        if runtime["sort_level"] not in allowed_sort_levels or runtime["vertex_color"] or runtime["render_scaling"] != 1:
            raise ValueError("This 2DTS prototype requires per-triangle SH, render scaling 1, and sort_level 0 (or 2 for solid)")
        expected_source = manifest["rendering"].get("source_primitive_count", count)
        if runtime["primitive_count"] != expected_source or runtime["active_sh_degree"] != degree:
            raise ValueError("2DTS runtime and exported counts/SH degree differ")
        gamma = runtime["gamma"]
        if not math.isfinite(gamma) or gamma <= 0 or not math.isclose(gamma, manifest["rendering"]["gamma"], rel_tol=1e-7):
            raise ValueError("Invalid or inconsistent 2DTS gamma")
        beta = 1.0/gamma
        ratio = 1.0/math.sqrt(2.0**beta*beta*math.gamma(beta)) if runtime["gamma_rescale"] else 1.0
        if not math.isclose(ratio, runtime["gamma_vertex_rescale"], rel_tol=1e-7):
            raise ValueError("2DTS triangle rescale differs from its native gamma rule")
        if not math.isfinite(runtime["opacity_floor"]) or not 0 <= runtime["opacity_floor"] <= 1:
            raise ValueError("Invalid 2DTS opacity floor")
        threshold = runtime["ste_threshold"]
        if threshold is not None and (not math.isfinite(threshold) or not 0 <= threshold <= 1):
            raise ValueError("Unsupported 2DTS STE threshold")
        for key in ("tan_fovx", "tan_fovy"):
            if not math.isfinite(runtime[key]) or runtime[key] <= 0:
                raise ValueError(f"Invalid 2DTS ray parameter: {key}")
        if (runtime["alpha_upper_bound"] != 0.99 or runtime["gaussian_cutoff"] != 1/255 or
                runtime["transmittance_cutoff"] != 1e-4):
            raise ValueError("Unsupported native 2DTS cutoff constants")
        shapes.pop("sigma_logits")
        if buffers["opacity_logits"]["shape"] == [count]:
            shapes["opacity_logits"] = [count]
    if mesh:
        runtime = reference["native_runtime"]
        if runtime["render_scaling"] != 4 or (runtime["high_resolution_width"], runtime["high_resolution_height"]) != (width*4, height*4):
            raise ValueError("This Mesh prototype requires native 4x supersampling")
        if width*height*16 > (2**31-1)//16:
            raise ValueError("Supersampled image exceeds the prototype buffer limit")
        if reference.get("vertex_count", vertex_count) != vertex_count or runtime["source_vertex_count"] != vertex_count or runtime["primitive_count"] != count:
            raise ValueError("Mesh vertex/face counts do not match")
        for key in ("sigma", "opacity_floor"):
            value = runtime[key]
            if not math.isfinite(value) or not math.isclose(value, manifest["rendering"][key], rel_tol=1e-7, abs_tol=1e-12):
                raise ValueError(f"Native runtime differs from exported weights: {key}")
        if runtime["sigma"] <= 0 or not 0 <= runtime["opacity_floor"] <= 1 or runtime["alpha_upper_bound"] != 0.999:
            raise ValueError("Unsupported Mesh activation parameters")
        shapes = {
            "positions": [vertex_count, 3], "indices": [count, 3],
            "vertex_weight_logits": [vertex_count, 1], "sigma_logits": [],
            "sh_dc": [vertex_count, 1, 3], "sh_rest": rest, "triangle_opacity": [count],
        }
    import numpy as np

    for name, shape in shapes.items():
        description = buffers[name]
        dtype = "int32" if name == "indices" else "float32"
        if description["shape"] != shape or description["dtype"] != dtype:
            raise ValueError(f"Unexpected buffer contract: {name}")
        path = within(manifest_path.parent, description["file"], boundary)
        if path not in verified_files or path.stat().st_size != math.prod(shape)*4:
            raise ValueError(f"Unchecked or incorrectly sized buffer: {name}")
        if manifest_path not in checked_models and path.stat().st_size:
            values = np.memmap(path, dtype="<i4" if name == "indices" else "<f4", mode="r")
            for start in range(0, values.size, 1024*1024):
                chunk = values[start:start+1024*1024]
                if name == "indices":
                    if mesh:
                        if np.any(chunk < 0) or np.any(chunk >= vertex_count):
                            raise ValueError("Mesh index points outside the shared vertex buffer")
                    elif not np.array_equal(chunk, np.arange(start, start+chunk.size, dtype=np.int32)):
                        raise ValueError("Only the native independent-triangle index layout is supported")
                elif name in ("opacity_logits", "sigma_logits", "vertex_weight_logits"):
                    # Saturated trained logits may be infinite. Native sigmoid
                    # and exponential activations define these values as well.
                    if np.isnan(chunk).any():
                        raise ValueError(f"NaN weights: {name}")
                elif name == "triangle_opacity":
                    if not np.isfinite(chunk).all() or np.any(chunk < runtime["opacity_floor"]-1e-7) or np.any(chunk > 1):
                        raise ValueError("Invalid activated face opacity")
                elif not np.isfinite(chunk).all():
                    raise ValueError(f"Nonfinite weights: {name}")
            del values
    checked_models.add(manifest_path)
    native = np.load(root / "native_rgb.npy", mmap_mode="r", allow_pickle=False)
    alpha = np.load(root / "native_alpha.npy", mmap_mode="r", allow_pickle=False)
    if native.shape != (height, width, 3) or alpha.shape != (height, width):
        raise ValueError("Reference image/alpha shapes do not match the camera")
    if not np.isfinite(native).all() or not np.isfinite(alpha).all():
        raise ValueError("Reference output contains nonfinite values")
    return reference

def validate_batch(root: Path) -> list[tuple[dict, dict]]:
    batch = load_json(root / "batch.json")
    views = batch.get("views", [])
    if batch.get("schema_version") != 1 or batch.get("method") not in ("triangle-splatting", "mesh-splatting", "2dts", "diffsoup"):
        raise ValueError("Expected a supported native renderer batch package")
    if not views or len(views) != batch.get("view_count"):
        raise ValueError("Incomplete batch manifest")
    files: dict[Path, str] = {}
    models: set[Path] = set()
    directories, names = set(), set()
    references = []
    model = within(root, batch["model"])
    for index, view in enumerate(views):
        directory = within(root, view["directory"])
        if directory == root or not directory.is_relative_to(root / "views"):
            raise ValueError("Batch references must be inside the views directory")
        if directory in directories or view["view"] in names or view["index"] != index:
            raise ValueError("Duplicate or out-of-order test views")
        directories.add(directory)
        names.add(view["view"])
        if sha256(directory / "reference.json") != view["reference_sha256"]:
            raise ValueError(f"Reference manifest checksum mismatch: {view['view']}")
        reference = validate_inputs(directory, package_root=root, verified_files=files,
                                    checked_models=models, allow_flipped_output=True)
        if (reference["method"] != batch["method"] or reference["view"] != view["view"] or
                reference["checkpoint_sha256"] != batch["checkpoint_sha256"]):
            raise ValueError("Batch reference identity mismatch")
        if within(directory, reference["model"], root) != model:
            raise ValueError("All batch views must use the same shared model")
        if references:
            previous = references[0][1]
            for key in ("active_sh_degree", "renderer_sources_sha256", "width", "height", "native_runtime"):
                current, initial = reference.get(key), previous.get(key)
                if key == "native_runtime" and batch["method"] == "2dts":
                    # FOV is camera-specific; renderer settings must stay fixed.
                    current = {k: v for k, v in current.items() if k not in ("tan_fovx", "tan_fovy")}
                    initial = {k: v for k, v in initial.items() if k not in ("tan_fovx", "tan_fovy")}
                if current != initial:
                    raise ValueError(f"Batch views disagree about {key}")
        references.append((view, reference))
        print(f"[{index+1:02d}/{len(views):02d}] Inputs verified: {reference['view']}", flush=True)
    return references

def validate_diffsoup_inputs(root, *, package_root=None, verified_files=None, checked_models=None,
                             allow_flipped_output=False):
    import numpy as np

    boundary = package_root or root
    verified_files = {} if verified_files is None else verified_files
    checked_models = set() if checked_models is None else checked_models
    ref = load_json(root / "reference.json")
    if ref.get("schema_version") != 1 or ref.get("method") != "diffsoup":
        raise ValueError("Expected a native DiffSoup reference package")
    width, height, count = ref["width"], ref["height"], ref["triangle_count"]
    # The raster stores 1-based face IDs as float32.
    if (not all(isinstance(x, int) and x > 0 for x in (width, height, count)) or
            width*height > (2**31-1)//64 or count > (1 << 24)):
        raise ValueError("Unsupported DiffSoup dimensions/count")
    runtime = ref["native_runtime"]
    vertices, level = runtime["vertex_count"], runtime["level"]
    if not isinstance(vertices, int) or vertices <= 0 or not isinstance(level, int) or not 0 <= level <= 8:
        raise ValueError("Invalid DiffSoup vertex count or lattice level")
    output_y_flipped = runtime["output_y_flipped"]
    if (runtime["stochastic"] is not False or not isinstance(output_y_flipped, bool) or
            (output_y_flipped and not allow_flipped_output) or
            runtime["alpha_threshold"] != 0.5 or runtime["feature_dim"] != 7 or
            runtime["mlp_input_dim"] != 16 or runtime["primitive_count"] != count):
        raise ValueError("This DiffSoup prototype requires unflipped deterministic rasterization, 7 features and a 16-input ColorMLP")
    for name in ("mvp", "mvp_inverse", "world_to_camera"):
        matrix = np.asarray(ref[name], dtype=np.float64)
        if matrix.shape != (4, 4) or not np.isfinite(matrix).all():
            raise ValueError(f"Invalid matrix: {name}")
    if not np.allclose(np.asarray(ref["mvp"]) @ np.asarray(ref["mvp_inverse"]), np.eye(4), atol=1e-3, rtol=1e-3):
        raise ValueError("DiffSoup MVP/inverse are inconsistent")
    if len(ref["background_rgb"]) != 3 or not all(math.isfinite(x) for x in ref["background_rgb"]):
        raise ValueError("Invalid DiffSoup background")
    if runtime["background_rgb"] != ref["background_rgb"]:
        raise ValueError("Conflicting native background settings")
    required = {ref["model"], "native_rgb.npy", "native_alpha.npy", "native_rgb.png", "gt.png",
                "native_raster.npy", "native_mlp_input.npy"}
    files = ref["files_sha256"]
    if not required.issubset(files):
        raise ValueError("DiffSoup reference is missing required checksums")
    for relative, expected in files.items():
        path = within(root, relative, boundary)
        actual = verified_files.get(path)
        if actual is None:
            actual = verified_files[path] = sha256(path)
        if actual != expected:
            raise ValueError(f"Checksum mismatch: {relative}")
    manifest_path = within(root, ref["model"], boundary)
    manifest = load_json(manifest_path)
    rendering, buffers = manifest["rendering"], manifest["buffers"]
    if (manifest["method"] != "diffsoup" or manifest["source"]["checkpoint_sha256"] != ref["checkpoint_sha256"] or
            rendering["primitive_count"] != count or rendering["rmax"] != level or rendering["feature_dim"] != 7):
        raise ValueError("DiffSoup model and native reference differ")
    samples = ((1 << level)+1)*((1 << level)+2)//2
    if max(vertices*3, count*samples*7)*4 > 2**31-1:
        raise ValueError("DiffSoup positions or features exceed the native buffer size limit")
    shapes = {"positions": [vertices, 3], "indices": [count, 3],
              "features": [count, samples, 7], "alpha": [count, samples, 1]}
    layers = runtime["color_mlp_layers"]
    if [layer["type"] for layer in layers] != ["Linear", "ReLU", "Linear", "ReLU", "Linear", "Sigmoid"]:
        raise ValueError("Unsupported ColorMLP activation sequence")
    mapping = rendering["color_mlp_buffers"]
    for layer, index, out_dim in zip(layers[::2], (0, 2, 4), (16, 16, 3)):
        if layer["input_dim"] != 16 or layer["output_dim"] != out_dim or layer["name"] != f"mlp.{index}":
            raise ValueError("Unsupported ColorMLP layer dimensions")
        for kind, shape in (("weight", [out_dim, 16]), ("bias", [out_dim])):
            key = mapping[f"mlp.{index}.{kind}"]
            if layer[f"{kind}_buffer"] != key:
                raise ValueError("ColorMLP layer points at the wrong tensor")
            shapes[key] = shape
    for name, shape in shapes.items():
        desc = buffers[name]
        dtype = "int32" if name == "indices" else "float32"
        if desc["shape"] != shape or desc["dtype"] != dtype:
            raise ValueError(f"Unexpected DiffSoup tensor layout: {name}")
        path = within(manifest_path.parent, desc["file"], boundary)
        if path not in verified_files or path.stat().st_size != math.prod(shape)*4:
            raise ValueError(f"Unchecked or incorrectly sized tensor: {name}")
        if manifest_path not in checked_models:
            values = np.memmap(path, dtype="<i4" if name == "indices" else "<f4", mode="r")
            for start in range(0, values.size, 1024*1024):
                chunk = values[start:start+1024*1024]
                if name == "indices":
                    if np.any(chunk < 0) or np.any(chunk >= vertices):
                        raise ValueError("Invalid DiffSoup vertex index")
                elif not np.isfinite(chunk).all():
                    raise ValueError(f"Nonfinite tensor: {name}")
            del values
    checked_models.add(manifest_path)
    arrays = {}
    for name, shape in (("native_rgb", (height, width, 3)), ("native_alpha", (height, width)),
                        ("native_raster", (height, width, 4)), ("native_mlp_input", (height, width, 16))):
        value = np.load(root / f"{name}.npy", allow_pickle=False, mmap_mode="r")
        if value.dtype != np.float32 or value.shape != shape or not np.isfinite(value).all():
            raise ValueError(f"Invalid DiffSoup reference array: {name}")
        arrays[name] = value
    raster, alpha = arrays["native_raster"], arrays["native_alpha"]
    if not np.array_equal((raster[..., 3] > 0).astype(np.float32), alpha):
        raise ValueError("Reference raster and alpha disagree")
    if np.any(raster[..., 3] < 0) or np.any(raster[..., 3] > count) or np.any(raster[..., 3] != np.floor(raster[..., 3])):
        raise ValueError("Reference face IDs are invalid")
    if not ref["reference_checks"].get("reference_buffers_from_same_eval_pass"):
        raise ValueError("DiffSoup references must come from one native eval pass")
    return ref

def validate_diffsoup_bake(job, model):
    from PIL import Image

    asset = Path(job["asset"]).resolve(strict=True)
    manifest = load_json(asset / "manifest.json")
    native = load_json(model)
    rendering = manifest["rendering"]
    standard = rendering["standard_engine"]
    atlas = standard["atlas"]
    bake = standard["bake"]
    if (manifest["method"] != "diffsoup" or manifest["source"]["checkpoint_sha256"] != job["checkpoint_sha256"]
            or rendering["primitive_count"] != job["triangle_count"]
            or rendering["background_color"] != job["background_color"]
            or not standard["supported"] or standard["appearance"] != "baked_texture_cutout"
            or standard["alpha_test"] != 0.5 or bake["split"] != "train"
            or bake["views"] != job["bake_training_views"] or bake["views"] < 1
            or atlas["file"] != "atlas.png" or atlas["filter"] != "bilinear" or atlas["mipmaps"]
            or atlas["format"] != "rgba8-straight-alpha"):
        raise ValueError("The scored Standard job requires the matching DiffSoup training-view bake")
    vertex_count = native["buffers"]["positions"]["shape"][0]
    for name, dtype, shape in (("positions", "float32", [vertex_count, 3]),
                               ("indices", "int32", [job["triangle_count"], 3]),
                               ("uvs", "float32", [vertex_count, 2])):
        buffer = manifest["buffers"][name]
        relative = f"buffers/{name}.bin"
        if (buffer["dtype"] != dtype or buffer["shape"] != shape or buffer["file"] != relative
                or (asset / relative).stat().st_size != math.prod(shape) * 4):
            raise ValueError(f"Invalid DiffSoup baked buffer: {name}")
    with Image.open(asset / "atlas.png") as image:
        if image.mode != "RGBA" or image.size != (atlas["width"], atlas["height"]):
            raise ValueError("DiffSoup bake PNG does not match the asset manifest")
