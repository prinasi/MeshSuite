"""Input protocol shared by the Blender batch runner and render worker."""

import hashlib
import json
from pathlib import Path, PurePosixPath


SCENE_VIEWS = {
    "bonsai": 37, "counter": 30, "kitchen": 35, "room": 39,
    "bicycle": 25, "garden": 24, "stump": 16, "flowers": 22, "treehill": 18,
}
METHODS = ("2dts", "triangle-splatting", "mesh-splatting", "diffsoup")


def load_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def image_dir_for(scene, method):
    return "images_2" if scene in {"bonsai", "counter", "kitchen", "room"} and method != "diffsoup" else "images_4"


def verify_config(input_dir, scene, method):
    path = input_dir / "resolved_config.json"
    config = load_json(path)
    source = config.get("config", config)["dataset"]
    effective = config.get("effective_dataset", source)
    root = PurePosixPath(str(effective["root"]).replace("\\", "/"))
    expected = image_dir_for(scene, method)
    dataset = source.get("name", "mipnerf360")
    if dataset != "mipnerf360":
        expected = effective.get("image_dir", "images")
    if (dataset not in {"mipnerf360", "tandt", "nerf_synthetic"} or (source.get("scene") or root.name) != scene
            or effective.get("image_dir", "images") != expected or effective.get("resolution") != 1
            or (dataset != "nerf_synthetic" and effective.get("eval_every", 8) != 8)
            or effective.get("split", "test") != "test"):
        raise ValueError(f"Expected {scene}/{method}, stored {expected}, and COLMAP 1-in-8 test split in {path}")
    return expected


def verified_camera_job(path, batch, size):
    job = load_json(path)
    views = job["views"]
    if ([job["width"], job["height"]] != list(size)
            or job["checkpoint_sha256"] != batch["checkpoint_sha256"]
            or sorted(view["name"] for view in views) != sorted(view["view"] for view in batch["views"])):
        raise ValueError(f"Camera job does not match the reference batch: {path}")
    return job


def within(root, relative):
    path = (root / relative).resolve(strict=True)
    if not path.is_relative_to(root.resolve()):
        raise ValueError(f"Input metadata points outside {root}: {relative}")
    return path
