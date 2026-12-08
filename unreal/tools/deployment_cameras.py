"""COLMAP holdout and reversed-Z projection for UE deployment."""

import math
from pathlib import Path
import struct

import numpy as np

def read_record(stream, fmt):
    size = struct.calcsize("<" + fmt)
    data = stream.read(size)
    if len(data) != size:
        raise ValueError("Truncated COLMAP binary record")
    return struct.unpack("<" + fmt, data)


def colmap_views(sparse: Path, downscale: int, eval_every: int, indices=None, *, render_size=None):
    """Read undistorted PINHOLE records, matching MeshSuite's sorted holdout."""
    cameras = {}
    with (sparse / "cameras.bin").open("rb") as stream:
        for _ in range(read_record(stream, "Q")[0]):
            cid, model, width, height = read_record(stream, "iiQQ")
            if model not in (0, 1):
                raise ValueError(f"Camera {cid}: only undistorted SIMPLE_PINHOLE/PINHOLE supported")
            params = read_record(stream, "d" * (3 if model == 0 else 4))
            fx, fy, cx, cy = params if model == 1 else (params[0], params[0], *params[1:])
            if not width or not height:
                raise ValueError("COLMAP image dimensions must be positive")
            if render_size is None and (width % downscale or height % downscale):
                raise ValueError("Image dimensions must divide exactly by downscale")
            w, h = render_size if render_size is not None else (width // downscale, height // downscale)
            sx, sy = w / width, h / height
            x, y, px, py = fx * sx, fy * sy, cx * sx, cy * sy
            if (w <= 0 or h <= 0 or x <= 0 or y <= 0
                    or not all(math.isfinite(v) for v in (x, y, px, py))):
                raise ValueError("Capture requires positive resolution and valid pinhole intrinsics")
            if render_size is None and (abs(x-y) > 1e-6 or abs(px-w/2) > 1e-6 or abs(py-h/2) > 1e-6):
                raise ValueError("FOV projection requires equal fx/fy and a centered principal point; set render_size for custom projection")
            if cid in cameras:
                raise ValueError("Duplicate COLMAP camera ID")
            cameras[cid] = (w, h, x, y, px, py)
        if stream.read(1):
            raise ValueError("Unexpected trailing cameras.bin data")
    images = []
    image_file = sparse / "images.bin"
    with image_file.open("rb") as stream:
        for _ in range(read_record(stream, "Q")[0]):
            row = read_record(stream, "idddddddi")
            name = bytearray()
            while True:
                char = stream.read(1)
                if not char:
                    raise ValueError("Truncated COLMAP image name")
                if char == b"\0":
                    break
                name.extend(char)
            q, t = row[1:5], row[5:8]
            if not all(math.isfinite(x) for x in (*q, *t)) or abs(sum(x*x for x in q)-1) > 1e-5:
                raise ValueError("Invalid COLMAP pose")
            w, x, y, z = q
            rotation = [[1-2*y*y-2*z*z, 2*x*y-2*w*z, 2*x*z+2*w*y],
                        [2*x*y+2*w*z, 1-2*x*x-2*z*z, 2*y*z-2*w*x],
                        [2*x*z-2*w*y, 2*y*z+2*w*x, 1-2*x*x-2*y*y]]
            center = [-sum(rotation[j][i]*t[j] for j in range(3)) for i in range(3)]
            if row[8] not in cameras:
                raise ValueError("Image refers to missing camera")
            images.append({"image_name": name.decode("utf-8"), "camera_id": row[8],
                           "rotation": rotation, "center": center})
            stream.seek(read_record(stream, "Q")[0] * 24, 1)
            if stream.tell() > image_file.stat().st_size:
                raise ValueError("Truncated COLMAP observations")
        if stream.read(1):
            raise ValueError("Unexpected trailing images.bin data")
    images.sort(key=lambda im: Path(im["image_name"]).stem)
    holdout = images[::eval_every]
    selected = list(range(len(holdout))) if indices is None else indices
    if not selected or len(set(selected)) != len(selected):
        raise ValueError("Select at least one unique test index")
    views, names = [], set()
    for i in selected:
        if i < 0 or i >= len(holdout):
            raise ValueError(f"Test index {i} outside 0..{len(holdout)-1}")
        view = dict(holdout[i])
        # Both slash conventions are accepted in COLMAP names; flatten for output.
        output = Path(view["image_name"].replace("\\", "/")).stem + ".png"
        if output.casefold() in names:
            raise ValueError("Duplicate output image stem")
        names.add(output.casefold())
        width, height, fx, fy, cx, cy = cameras[view["camera_id"]]
        view.update(test_index=i, output=output, width=width, height=height,
                    fx=fx, fy=fy, cx=cx, cy=cy)
        views.append(view)
    if len({(v["width"], v["height"]) for v in views}) != 1:
        raise ValueError("This capture version requires a common image resolution")
    return views

def camera_rows(cameras, size):
    width, height = size
    near, far = 0.01, 300.0
    for camera in cameras:
        rotation = np.asarray(camera["rotation"], dtype=np.float64)
        position = np.asarray(camera["center"], dtype=np.float64)
        x, y, z = np.column_stack((rotation, -(rotation @ position)))
        depth = -near / (far - near) * z
        depth[3] += near * far / (far - near)
        clip = np.stack((x * (2 * camera["fx"] / width),
                         y * (-2 * camera["fy"] / height), depth, z))
        forward = rotation[2] / np.linalg.norm(rotation[2])
        yield {"name": Path(camera["output"]).stem, "camera_position": position.tolist(),
               "camera_forward": forward.tolist(),
               "clip_rows": clip.ravel().tolist()}
