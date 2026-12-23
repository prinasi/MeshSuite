"""Vulkan buffer, shader and raster helpers for MeshSuite Blender deployment."""

import json
from pathlib import Path
from statistics import median, quantiles
import sys
from time import perf_counter_ns

import bpy
import gpu
from gpu_extras.batch import batch_for_shader
import numpy as np


UE_TOOLS = Path(__file__).resolve().parents[2] / "unreal" / "tools"
sys.path.insert(0, str(UE_TOOLS))
from deployment_cameras import camera_rows, colmap_views


SH_DC = np.float32(0.28209479177387814)
SUPERSAMPLE = 4


def geometry_texture(values):
    count = len(values)
    width = min(count, 4096)
    height = (count + width - 1) // width
    packed = np.zeros((height * width, 4), dtype=np.float32)
    packed[:count, :3] = values
    upload = gpu.types.Buffer("FLOAT", (height, width, 4), packed.reshape(height, width, 4))
    return gpu.types.GPUTexture((width, height), format="RGBA32F", data=upload)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def mesh_buffer(root, manifest, name, dtype):
    entry = manifest["buffers"][name]
    return np.fromfile(root / entry["file"], dtype=dtype).reshape(entry["shape"])


def sh_color(dc, rest, positions, camera, degree):
    # CPU reference for the original image probe and the GPU regression check.
    direction = positions - np.asarray(camera, dtype=np.float32)
    length = np.linalg.norm(direction, axis=1, keepdims=True)
    x, y, z = (direction / np.maximum(length, np.finfo(np.float32).tiny)).T
    xx, yy, zz = x*x, y*y, z*z
    basis = (
        -0.4886025119029199*y, 0.4886025119029199*z, -0.4886025119029199*x,
        1.0925484305920792*x*y, -1.0925484305920792*y*z,
        0.31539156525252005*(2*zz-xx-yy), -1.0925484305920792*x*z,
        0.5462742152960396*(xx-yy),
        -0.5900435899266435*y*(3*xx-yy), 2.890611442640554*x*y*z,
        -0.4570457994644658*y*(4*zz-xx-yy), 0.3731763325901154*z*(2*zz-3*xx-3*yy),
        -0.4570457994644658*x*(4*zz-xx-yy), 1.445305721320277*z*(xx-yy),
        -0.5900435899266435*x*(xx-3*yy),
    )
    rgb = dc * SH_DC
    for i in range((degree + 1)**2 - 1):
        rgb += basis[i][:, None] * rest[:, i, :]
    return np.maximum(rgb + 0.5, 0.0)


def allocate_sh_atlas(count, planes, layout):
    limit = gpu.capabilities.max_texture_size_get()
    contiguous = layout == "contiguous"
    slots = min(count, 512, limit // planes) if contiguous else min(count, 4096, limit)
    rows = (count + slots - 1) // slots
    size = (slots * planes, rows) if contiguous else (slots, rows * planes)
    if max(size) > limit:
        raise ValueError(f"SH atlas size {size} for layout {layout} exceeds the GPU limit {limit}")
    if contiguous:
        # Each primitive's texels occupy adjacent X coordinates without crossing rows.
        packed = np.zeros((rows * slots, planes, 4), dtype=np.float32)
        data = packed.transpose(1, 0, 2)
    else:
        packed = data = np.zeros((planes, rows * slots, 4), dtype=np.float32)
    return packed, data, size, (slots, rows)


def prepare_sh_texture(dc, rest, positions, degree, *, layout="planar"):
    count = len(positions)
    coefficient_count = (degree + 1)**2
    packed, data, (width, height), logical_size = allocate_sh_atlas(count, coefficient_count + 1, layout)
    data[0, :count, :3] = positions
    data[1, :count, :3] = dc
    data[2:, :count, :3] = rest[:, :coefficient_count - 1, :].transpose(1, 0, 2)
    upload = gpu.types.Buffer("FLOAT", (height, width, 4), packed.reshape(height, width, 4))
    source = gpu.types.GPUTexture((width, height), format="RGBA32F", data=upload)
    return source, logical_size, coefficient_count


def prepare_vertex_sh_storage(dc, rest, degree):
    count = (degree + 1)**2
    floats = len(dc) * count * 3
    backing = np.zeros((floats + 3) // 4 * 4, dtype=np.float32)
    packed = backing[:floats].reshape(len(dc), count, 3)
    packed[:, 0, :] = dc
    packed[:, 1:, :] = rest[:, :count - 1, :]
    return gpu.types.GPUStorageBuf(gpu.types.Buffer("FLOAT", backing.size, backing))


def upload_storage(data, element_type, storage=None):
    values = np.ascontiguousarray(data).reshape(-1)
    if values.size % 4:
        values = np.pad(values, (0, 4 - values.size % 4))
    upload = gpu.types.Buffer(element_type, values.size, values)
    if storage is None:
        return gpu.types.GPUStorageBuf(upload)
    storage.update(upload)
    return storage


def procedural_triangle_batch(face_count):
    # GPUBatch requires a vertex buffer to specify the draw length. The shader
    # uses gl_VertexID and does not consume this attribute.
    layout = gpu.types.GPUVertFormat()
    layout.attr_add(id="unused", comp_type="U8", len=1, fetch_mode="INT")
    count = face_count * 3
    vertices = gpu.types.GPUVertBuf(layout, count)
    vertices.attr_fill("unused", np.zeros(count, dtype=np.uint8))
    return gpu.types.GPUBatch(type="TRIS", buf=vertices)


VERTEX_GEOMETRY_SOURCE = """
vec3 buffer_position(int vertex) {
    int offset = vertex * 3;
    return vec3(geometry_positions[offset], geometry_positions[offset + 1], geometry_positions[offset + 2]);
}
ivec3 buffer_triangle(int face) {
    int offset = face * 3;
    return ivec3(geometry_indices[offset], geometry_indices[offset + 1], geometry_indices[offset + 2]);
}
"""


VERTEX_SH_STORAGE_SOURCE = """
vec3 read_sh_storage(int item, int coefficient_index) {
    int offset = (item * (SH_REST_COUNT + 1) + coefficient_index) * 3;
    return vec3(sh_storage[offset], sh_storage[offset + 1], sh_storage[offset + 2]);
}
"""


# Like the Unity and UE shaders, evaluate each degree explicitly. Keep the
# prior Blender accumulation order so the change can preserve RGB8 results.
VERTEX_SH_UNROLLED_SOURCE = """
vec3 evaluate_buffer_sh(int item, vec3 direction) {
    float x = direction.x, y = direction.y, z = direction.z;
    float xx = x*x, yy = y*y, zz = z*z;
    vec3 rgb = 0.28209479177387814 * read_sh_storage(item, 0);
#if SH_REST_COUNT >= 3
    rgb += (-0.4886025119029199*y) * read_sh_storage(item, 1);
    rgb += (0.4886025119029199*z) * read_sh_storage(item, 2);
    rgb += (-0.4886025119029199*x) * read_sh_storage(item, 3);
#endif
#if SH_REST_COUNT >= 8
    rgb += (1.0925484305920792*x*y) * read_sh_storage(item, 4);
    rgb += (-1.0925484305920792*y*z) * read_sh_storage(item, 5);
    rgb += (0.31539156525252005*(2*zz-xx-yy)) * read_sh_storage(item, 6);
    rgb += (-1.0925484305920792*x*z) * read_sh_storage(item, 7);
    rgb += (0.5462742152960396*(xx-yy)) * read_sh_storage(item, 8);
#endif
#if SH_REST_COUNT >= 15
    rgb += (-0.5900435899266435*y*(3*xx-yy)) * read_sh_storage(item, 9);
    rgb += (2.890611442640554*x*y*z) * read_sh_storage(item, 10);
    rgb += (-0.4570457994644658*y*(4*zz-xx-yy)) * read_sh_storage(item, 11);
    rgb += (0.3731763325901154*z*(2*zz-3*xx-3*yy)) * read_sh_storage(item, 12);
    rgb += (-0.4570457994644658*x*(4*zz-xx-yy)) * read_sh_storage(item, 13);
    rgb += (1.445305721320277*z*(xx-yy)) * read_sh_storage(item, 14);
    rgb += (-0.5900435899266435*x*(xx-3*yy)) * read_sh_storage(item, 15);
#endif
    return max(rgb + 0.5, 0.0);
}
"""


def prepare_sh_on_gpu(dc, rest, positions, camera, degree):
    source, size, coefficient_count = prepare_sh_texture(dc, rest, positions, degree)
    return prepare_sh_compute(source, size, coefficient_count, len(positions), camera)


def prepare_sh_compute(source, size, coefficient_count, count, camera):
    width, rows = size
    output = gpu.types.GPUTexture((width, rows), format="RGBA32F")

    info = gpu.types.GPUShaderCreateInfo()
    info.local_group_size(64, 1, 1)
    info.sampler(0, "FLOAT_2D", "sh_data")
    info.image(0, "RGBA32F", "FLOAT_2D", "sh_color", qualifiers={"WRITE"})
    info.push_constant("VEC3", "camera_position")
    info.push_constant("INT", "vertex_count")
    info.push_constant("INT", "coefficient_count")
    info.compute_source("""
        vec3 load_sh(ivec2 point, int plane, int rows) {
            return texelFetch(sh_data, point + ivec2(0, plane * rows), 0).rgb;
        }

        void main() {
            ivec2 point = ivec2(gl_GlobalInvocationID.xy);
            ivec2 size = imageSize(sh_color);
            if (point.x >= size.x || point.y * size.x + point.x >= vertex_count) {
                return;
            }

            vec3 delta = load_sh(point, 0, size.y) - camera_position;
            vec3 direction = delta / max(length(delta), 1.17549435e-38);
            float x = direction.x, y = direction.y, z = direction.z;
            float xx = x*x, yy = y*y, zz = z*z;
            float basis[15] = float[15](
                -0.4886025119029199*y, 0.4886025119029199*z, -0.4886025119029199*x,
                1.0925484305920792*x*y, -1.0925484305920792*y*z,
                0.31539156525252005*(2*zz-xx-yy), -1.0925484305920792*x*z,
                0.5462742152960396*(xx-yy),
                -0.5900435899266435*y*(3*xx-yy), 2.890611442640554*x*y*z,
                -0.4570457994644658*y*(4*zz-xx-yy), 0.3731763325901154*z*(2*zz-3*xx-3*yy),
                -0.4570457994644658*x*(4*zz-xx-yy), 1.445305721320277*z*(xx-yy),
                -0.5900435899266435*x*(xx-3*yy)
            );
            vec3 rgb = load_sh(point, 1, size.y) * 0.28209479177387814;
            for (int i = 0; i < coefficient_count - 1; ++i) {
                rgb += basis[i] * load_sh(point, i + 2, size.y);
            }
            imageStore(sh_color, point, vec4(max(rgb + 0.5, 0.0), 1.0));
        }
    """)
    shader = gpu.shader.create_from_info(info)
    groups_x = (width + 63) // 64

    def dispatch():
        shader.bind()
        shader.uniform_sampler("sh_data", source)
        shader.image("sh_color", output)
        shader.uniform_float("camera_position", camera)
        shader.uniform_int("vertex_count", count)
        shader.uniform_int("coefficient_count", coefficient_count)
        gpu.compute.dispatch(shader, groups_x, rows, 1)

    return output, dispatch


def mesh_shader(screen_space, use_color_texture, project_on_gpu, vertex_sh_degree=None, *,
                packed_color=False, sh_layout="planar", vertex_sh_mode="full", use_sh_storage=False,
                use_geometry_storage=False):
    info = gpu.types.GPUShaderCreateInfo()
    stage = gpu.types.GPUStageInterfaceInfo("mesh_smoke_interface")
    (stage.no_perspective if screen_space else stage.smooth)("VEC3", "vertex_color")
    info.vertex_out(stage)
    info.fragment_out(0, "VEC4", "result")

    helpers = ""
    if project_on_gpu:
        for index in range(4):
            info.push_constant("VEC4", f"clip_row{index}")
        helpers += """
            vec4 project(vec3 position) {
                vec4 p = vec4(position, 1.0);
                vec4 clip = vec4(dot(clip_row0, p), dot(clip_row1, p),
                                 dot(clip_row2, p), dot(clip_row3, p));
                clip.z = 2.0 * clip.z - clip.w;
                return clip;
            }
        """
    if use_geometry_storage:
        info.storage_buf(1, "float", "geometry_positions[]", qualifiers={"READ"})
        info.storage_buf(2, "int", "geometry_indices[]", qualifiers={"READ"})
        helpers += VERTEX_GEOMETRY_SOURCE
        position_code = """
            int corner = gl_VertexID % 3;
            ivec3 ids = buffer_triangle(gl_VertexID / 3);
            vec3 p0 = buffer_position(ids.x);
            vec3 p1 = buffer_position(ids.y);
            vec3 p2 = buffer_position(ids.z);
            vec3 center = (p0 + p1 + p2) / 3.0;
            vec3 world = corner == 0 ? p0 : (corner == 1 ? p1 : p2);
            int source_vertex = ids[corner];
        """
    elif project_on_gpu and screen_space:
        info.vertex_in(0, "INT", "source_vertex")
        info.sampler(1, "FLOAT_2D", "mesh_positions")
        info.sampler(2, "FLOAT_2D", "mesh_triangles")
        helpers += """
            ivec2 mesh_point(int index) {
                int width = textureSize(mesh_positions, 0).x;
            #ifdef SH_ITEM_STRIDE
                int slots = width / SH_ITEM_STRIDE;
                return ivec2((index % slots) * SH_ITEM_STRIDE, index / slots);
            #else
                return ivec2(index % width, index / width);
            #endif
            }
            vec3 model_position(int index) {
                return texelFetch(mesh_positions, mesh_point(index), 0).xyz;
            }
        """
        position_code = """
            int triangle = gl_VertexID / 3;
            int width = textureSize(mesh_triangles, 0).x;
            ivec3 ids = ivec3(texelFetch(mesh_triangles, ivec2(triangle % width, triangle / width), 0).xyz);
            vec3 center = (model_position(ids.x) + model_position(ids.y) + model_position(ids.z)) / 3.0;
            vec3 world = model_position(source_vertex);
        """
    elif project_on_gpu:
        info.vertex_in(0, "VEC3", "model_position_in")
        position_code = "gl_Position = project(model_position_in);"
    else:
        info.vertex_in(0, "VEC4", "clip_position")
        position_code = "gl_Position = clip_position;"
    if project_on_gpu and screen_space:
        position_code += """
            vec4 center_clip = project(center);
            vec4 clip = project(world);
            if (center_clip.w <= 0.2) {
                clip = vec4(2.0, 2.0, 2.0, 1.0);
            } else {
                clip.z = (center_clip.z / center_clip.w) * clip.w;
            }
            gl_Position = clip;
        """

    if vertex_sh_degree is not None and not use_geometry_storage:
        if sh_layout == "contiguous":
            info.define("SH_ITEM_STRIDE", str((vertex_sh_degree + 1)**2 + 1))
        elif vertex_sh_mode in ("full", "fetch"):
            info.push_constant("INT", "sh_rows")
    if use_geometry_storage:
        info.push_constant("VEC3", "sh_camera_position")
        info.define("SH_REST_COUNT", str((vertex_sh_degree + 1)**2 - 1))
        info.storage_buf(0, "float", "sh_storage[]", qualifiers={"READ"})
        helpers += VERTEX_SH_STORAGE_SOURCE + VERTEX_SH_UNROLLED_SOURCE
        color_code = """
            vec3 delta = world - sh_camera_position;
            vec3 direction = delta / max(length(delta), 1.17549435e-38);
            vertex_color = evaluate_buffer_sh(source_vertex, direction);
        """
    elif vertex_sh_degree is not None and vertex_sh_mode in ("fixed", "raster_limited"):
        color_code = "vertex_color = vec3(0.5);"
    elif vertex_sh_degree is not None:
        if vertex_sh_mode == "fetch":
            info.define("FETCH_SH_ONLY", "1")
        else:
            info.push_constant("VEC3", "sh_camera_position")
        info.define("SH_REST_COUNT", str((vertex_sh_degree + 1)**2 - 1))
        if use_sh_storage:
            info.define("SH_STORAGE_BUFFER", "1")
            info.storage_buf(0, "float", "sh_storage[]", qualifiers={"READ"})
            helpers += VERTEX_SH_STORAGE_SOURCE
        helpers += """
            vec3 coefficient(int item, ivec2 point, int index) {
            #if defined(SH_STORAGE_BUFFER)
                return read_sh_storage(item, index);
            #elif defined(SH_ITEM_STRIDE)
                return texelFetch(mesh_positions, point + ivec2(index + 1, 0), 0).rgb;
            #else
                return texelFetch(mesh_positions, point + ivec2(0, (index + 1) * sh_rows), 0).rgb;
            #endif
            }
            vec3 evaluate_vertex_sh(int index, vec3 world) {
                ivec2 point = mesh_point(index);
            #ifdef FETCH_SH_ONLY
                // Route every coefficient to the output so its load must remain live.
                vec3 sum_rgb = coefficient(index, point, 0);
                for (int i = 0; i < SH_REST_COUNT; ++i) {
                    sum_rgb += coefficient(index, point, i + 1);
                }
                return clamp(0.5 + 0.03125 * sum_rgb, 0.0, 1.0);
            #else
                vec3 delta = world - sh_camera_position;
                vec3 direction = delta / max(length(delta), 1.17549435e-38);
                float x = direction.x, y = direction.y, z = direction.z;
                float xx = x*x, yy = y*y, zz = z*z;
                float basis[15] = float[15](
                    -0.4886025119029199*y, 0.4886025119029199*z, -0.4886025119029199*x,
                    1.0925484305920792*x*y, -1.0925484305920792*y*z,
                    0.31539156525252005*(2*zz-xx-yy), -1.0925484305920792*x*z,
                    0.5462742152960396*(xx-yy),
                    -0.5900435899266435*y*(3*xx-yy), 2.890611442640554*x*y*z,
                    -0.4570457994644658*y*(4*zz-xx-yy), 0.3731763325901154*z*(2*zz-3*xx-3*yy),
                    -0.4570457994644658*x*(4*zz-xx-yy), 1.445305721320277*z*(xx-yy),
                    -0.5900435899266435*x*(xx-3*yy)
                );
                vec3 rgb = coefficient(index, point, 0) * 0.28209479177387814;
                for (int i = 0; i < SH_REST_COUNT; ++i) {
                    rgb += basis[i] * coefficient(index, point, i + 1);
                }
                return max(rgb + 0.5, 0.0);
            #endif
            }
        """
        color_code = "vertex_color = evaluate_vertex_sh(source_vertex, world);"
    elif use_color_texture:
        if not project_on_gpu:
            info.vertex_in(1, "INT", "source_vertex")
        info.sampler(0, "FLOAT_2D", "sh_color")
        helpers += """
            vec3 vertex_sh_color(int index) {
                int width = textureSize(sh_color, 0).x;
                return texelFetch(sh_color, ivec2(index % width, index / width), 0).rgb;
            }
        """
        color_code = "vertex_color = vertex_sh_color(source_vertex);"
    else:
        info.vertex_in(1, "VEC4" if packed_color else "VEC3", "color")
        color_code = "vertex_color = color.rgb;"
    info.vertex_source(helpers + "void main() {" + position_code + color_code + "}")
    info.fragment_source("void main() { result = vec4(vertex_color, 1.0); }")
    return gpu.shader.create_from_info(info)


def limit_raster_to_center(size):
    width, height = (min(16, dimension) for dimension in size)
    gpu.state.scissor_set((size[0] - width) // 2, (size[1] - height) // 2, width, height)
    gpu.state.scissor_test_set(True)


def prepare_mesh(size, attributes, indices=None, *, screen_space=False, color_texture=None,
                 clip_rows=None, centroid_textures=None, color_format="RGBA32F", vertex_sh=None,
                 packed_color=False, sh_layout="planar", vertex_sh_mode="full", sh_storage=None,
                 geometry_storage=None):
    color = gpu.types.GPUTexture(size, format=color_format)
    depth = gpu.types.GPUTexture(size, format="DEPTH32F_STENCIL8")
    framebuffer = gpu.types.GPUFrameBuffer(color_slots=color, depth_slot=depth)
    vertex_sh_degree = vertex_sh[0] if vertex_sh is not None else None
    shader = mesh_shader(screen_space, color_texture is not None, clip_rows is not None, vertex_sh_degree,
                         packed_color=packed_color, sh_layout=sh_layout, vertex_sh_mode=vertex_sh_mode,
                         use_sh_storage=sh_storage is not None, use_geometry_storage=geometry_storage is not None)
    if geometry_storage is not None:
        batch = procedural_triangle_batch(len(indices))
    elif packed_color:
        positions = attributes["model_position_in"]
        position_format = gpu.types.GPUVertFormat()
        position_format.attr_add(id="model_position_in", comp_type="F32", len=3, fetch_mode="FLOAT")
        position_buffer = gpu.types.GPUVertBuf(position_format, len(positions))
        position_buffer.attr_fill("model_position_in", positions)
        vertex_color_format = gpu.types.GPUVertFormat()
        vertex_color_format.attr_add(id="color", comp_type="U8", len=4, fetch_mode="INT_TO_FLOAT_UNIT")
        color_buffer = gpu.types.GPUVertBuf(vertex_color_format, len(positions))
        color_buffer.attr_fill("color", attributes["color"])
        index_buffer = gpu.types.GPUIndexBuf(type="TRIS", seq=indices)
        batch = gpu.types.GPUBatch(type="TRIS", buf=position_buffer, elem=index_buffer)
        batch.vertbuf_add(color_buffer)
    else:
        batch = batch_for_shader(shader, "TRIS", attributes, indices=indices)

    def draw():
        with framebuffer.bind():
            framebuffer.viewport_set(0, 0, *size)
            framebuffer.clear(color=(0.0, 0.0, 0.0, 0.0), depth=0.0, stencil=0)
            gpu.state.blend_set("NONE")
            gpu.state.face_culling_set("NONE")
            gpu.state.depth_test_set("GREATER_EQUAL")
            gpu.state.depth_mask_set(True)
            shader.bind()
            if clip_rows is not None:
                for index, row in enumerate(clip_rows):
                    shader.uniform_float(f"clip_row{index}", row)
            if centroid_textures is not None:
                shader.uniform_sampler("mesh_positions", centroid_textures[0])
                shader.uniform_sampler("mesh_triangles", centroid_textures[1])
            if geometry_storage is not None:
                shader.storage_block("geometry_positions", geometry_storage[0])
                shader.storage_block("geometry_indices", geometry_storage[1])
            if color_texture is not None:
                shader.uniform_sampler("sh_color", color_texture)
            if sh_storage is not None:
                shader.storage_block("sh_storage", sh_storage)
            if vertex_sh is not None:
                _, rows, camera_position = vertex_sh
                if sh_layout == "planar" and vertex_sh_mode in ("full", "fetch"):
                    shader.uniform_int("sh_rows", rows)
                if vertex_sh_mode == "full":
                    shader.uniform_float("sh_camera_position", camera_position)
            if vertex_sh_mode == "raster_limited":
                limit_raster_to_center(size)
            batch.draw(shader)
            if vertex_sh_mode == "raster_limited":
                gpu.state.scissor_test_set(False)
            gpu.state.depth_mask_set(False)
            gpu.state.depth_test_set("NONE")

    return framebuffer, color, depth, draw


def prepare_area_resolve(source, size, *, color_format="RGBA32F"):
    target = gpu.types.GPUOffScreen(*size, format=color_format)
    info = gpu.types.GPUShaderCreateInfo()
    info.vertex_in(0, "VEC2", "corner")
    info.sampler(0, "FLOAT_2D", "source_image")
    info.fragment_out(0, "VEC4", "result")
    info.vertex_source("void main() { gl_Position = vec4(corner, 0.0, 1.0); }")
    info.fragment_source("""
        void main() {
            ivec2 start = ivec2(gl_FragCoord.xy) * 4;
            vec4 sum = vec4(0.0);
            for (int y = 0; y < 4; ++y) {
                for (int x = 0; x < 4; ++x) {
                    sum += texelFetch(source_image, start + ivec2(x, y), 0);
                }
            }
            result = sum / 16.0;
        }
    """)
    shader = gpu.shader.create_from_info(info)
    batch = batch_for_shader(shader, "TRIS", {"corner": ((-1, -1), (3, -1), (-1, 3))})

    def resolve():
        with target.bind():
            framebuffer = gpu.state.active_framebuffer_get()
            framebuffer.viewport_set(0, 0, *size)
            shader.uniform_sampler("source_image", source)
            batch.draw(shader)

    return target, resolve


def read_rgba(framebuffer, size):
    width, height = size
    with framebuffer.bind():
        buffer = framebuffer.read_color(0, 0, width, height, 4, 0, "FLOAT")
        return np.array(buffer, dtype=np.float32).reshape(height, width, 4)


def measure_frames(draw_frame, bind_target, size, warmup, iterations):
    def drain():
        # Blender PyGPU has no public GPU fence. Reading one pixel from the
        # final target waits for earlier draws to that target.
        with bind_target():
            framebuffer = gpu.state.active_framebuffer_get()
            framebuffer.read_color(size[0] // 2, size[1] // 2, 1, 1, 4, 0, "FLOAT")

    for _ in range(warmup):
        draw_frame()
    drain()

    stamps = [perf_counter_ns()]
    for _ in range(iterations):
        draw_frame()
        stamps.append(perf_counter_ns())
    drain()
    completed = perf_counter_ns()
    samples = [(end - start) / 1e6 for start, end in zip(stamps, stamps[1:])]
    timed_wall_ms = (stamps[-1] - stamps[0]) / 1e6
    drain_ms = (completed - stamps[-1]) / 1e6
    return {
        "warmup_frames": warmup,
        "timed_frames": len(samples),
        "submit_p50_ms": median(samples),
        "submit_p90_ms": quantiles(samples, n=10, method="inclusive")[-1],
        "timed_wall_ms": timed_wall_ms,
        "gpu_drain_ms": drain_ms,
        "wall_fps_including_drain": 1000 * len(samples) / (timed_wall_ms + drain_ms),
        "submit_frame_samples_ms": samples,
    }
