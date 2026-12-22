"""Triangle Splatting hardware rasterization using Blender's Vulkan backend."""

import ctypes
from time import perf_counter_ns

import gpu
from gpu_extras.batch import batch_for_shader
import numpy as np

from render_mesh_view import (
    VERTEX_GEOMETRY_SOURCE, VERTEX_SH_STORAGE_SOURCE, VERTEX_SH_UNROLLED_SOURCE,
    allocate_sh_atlas, geometry_texture, limit_raster_to_center, procedural_triangle_batch, upload_storage,
)


# Coverage, visibility and SH direction follow MeshSuite's
# unity/Assets/MeshSuite/Shaders/TriangleSplattingMetalBaseline.shader
# and unreal/MeshSuiteNativeUE/Plugins/MeshSuiteNativeRenderer/Shaders/UnityHardwareSplat.usf.
SH_SOURCE = """
#ifdef SH_STORAGE_BUFFER
""" + VERTEX_SH_STORAGE_SOURCE + """
#endif
#ifdef GEOMETRY_STORAGE
""" + VERTEX_GEOMETRY_SOURCE + VERTEX_SH_UNROLLED_SOURCE + """
#define evaluate_sh evaluate_buffer_sh
#endif

vec4 sample_atlas(sampler2D image, int index, int plane, int rows) {
    int width = textureSize(image, 0).x;
    return texelFetch(image, ivec2(index % width, index / width + plane * rows), 0);
}

#ifndef GEOMETRY_STORAGE
vec4 sample_face(int face, int plane) {
#ifdef FACE_ITEM_STRIDE
    int slots = textureSize(face_data, 0).x / FACE_ITEM_STRIDE;
    ivec2 point = ivec2((face % slots) * FACE_ITEM_STRIDE + plane, face / slots);
    return texelFetch(face_data, point, 0);
#else
    return sample_atlas(face_data, face, plane, face_rows);
#endif
}

vec3 face_coefficient(int face, int index) {
#ifdef SH_STORAGE_BUFFER
    return read_sh_storage(face, index);
#else
    return sample_face(face, index + 2).rgb;
#endif
}
#endif

#ifndef D2TS_SOLID
vec2 face_parameters(int face) {
#ifdef GEOMETRY_STORAGE
    return geometry_parameters[face];
#else
    return sample_face(face, 1).xy;
#endif
}
#endif

void triangle_positions(int face, out vec3 p0, out vec3 p1, out vec3 p2) {
#ifdef GEOMETRY_STORAGE
    ivec3 ids = buffer_triangle(face);
    p0 = buffer_position(ids.x);
    p1 = buffer_position(ids.y);
    p2 = buffer_position(ids.z);
#else
    ivec3 ids = ivec3(sample_face(face, 0).xyz);
    p0 = sample_atlas(positions, ids.x, 0, 0).xyz;
    p1 = sample_atlas(positions, ids.y, 0, 0).xyz;
    p2 = sample_atlas(positions, ids.z, 0, 0).xyz;
#endif
#if defined(D2TS) && !defined(D2TS_SOLID)
    if (abs(gamma_rescale - 1.0) > 1e-6) {
        vec3 center = (p0 + p1 + p2) / 3.0;
        p0 = center + (p0 - center) * gamma_rescale;
        p1 = center + (p1 - center) * gamma_rescale;
        p2 = center + (p2 - center) * gamma_rescale;
    }
#endif
}

#ifndef GEOMETRY_STORAGE
vec3 evaluate_sh(int face, vec3 direction) {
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
    vec3 rgb = 0.28209479177387814 * face_coefficient(face, 0);
    for (int i = 0; i < SH_REST_COUNT; ++i) {
        rgb += basis[i] * face_coefficient(face, i + 1);
    }
    return max(rgb + 0.5, 0.0);
}
#endif

vec3 triangle_color(int face, vec3 center) {
#if defined(FIXED_SH_COLOR)
    return vec3(0.5);
#elif defined(FETCH_SH_ONLY)
    // Use the loaded coefficients in the output without evaluating directional SH.
    vec3 sum_rgb = face_coefficient(face, 0);
    for (int i = 0; i < SH_REST_COUNT; ++i) {
        sum_rgb += face_coefficient(face, i + 1);
    }
    return clamp(0.5 + 0.03125 * sum_rgb, 0.0, 1.0);
#elif defined(D2TS)
    return evaluate_sh(face, normalize(center - camera_position));
#else
    // Preserve the scalar center.z input used by the trained native renderer.
    return evaluate_sh(face, normalize(center.zzz - camera_position));
#endif
}
"""

VERTEX_SHADER = SH_SOURCE + """
vec4 project(vec3 world) {
    vec4 p = vec4(world, 1.0);
    vec4 clip = vec4(dot(clip_row0, p), dot(clip_row1, p),
                     dot(clip_row2, p), dot(clip_row3, p));
    clip.z = 2.0 * clip.z - clip.w;
    return clip;
}

void main() {
    int corner = gl_VertexID % 3;
#if defined(D2TS_SOLID)
    int face = gl_VertexID / 3;
#elif defined(GEOMETRY_STORAGE)
    int face = geometry_order[gl_VertexID / 3];
#else
    int face = source_face;
#endif
    vec3 p0, p1, p2;
    triangle_positions(face, p0, p1, p2);
    vec3 center = (p0 + p1 + p2) / 3.0;
#ifdef D2TS_SOLID
    vec3 world = corner == 0 ? p0 : (corner == 1 ? p1 : p2);
    gl_Position = project(center + (world - center) * gamma_rescale);
#else
    barycentric = corner == 0 ? vec3(1,0,0) : (corner == 1 ? vec3(0,1,0) : vec3(0,0,1));
#ifdef D2TS
    vec3 world = corner == 0 ? p0 : (corner == 1 ? p1 : p2);
    gl_Position = project(center + (world - center) * dilation);
    splat_parameters = vec2(1.0 / (1.0 + exp(-face_parameters(face).x)), 0);
#else
    vec4 c0 = project(p0), c1 = project(p1), c2 = project(p2), cc = project(center);
    vec2 parameters = face_parameters(face);
    float opacity = 1.0 / (1.0 + exp(-parameters.x));
    splat_parameters = vec2(opacity, 0.01 + exp(clamp(parameters.y, -20.0, 20.0)));
    gl_Position = vec4(2, 2, 2, 1);
    splat_rgb = vec3(0);
    edge_scale = vec3(0);
    if (cc.w <= 0.2 || opacity < 0.01) {
        return;
    }
    vec2 scale = 0.5 * screen_size;
    vec2 s0 = (c0.xy / c0.w) * scale;
    vec2 s1 = (c1.xy / c1.w) * scale;
    vec2 s2 = (c2.xy / c2.w) * scale;
    vec2 sc = (cc.xy / cc.w) * scale;
    vec3 sides = vec3(length(s1-s2), length(s0-s2), length(s0-s1));
    float perimeter = sides.x + sides.y + sides.z;
    edge_scale = perimeter / max(sides, 1e-6);
    vec2 e1 = s1-s0, e2 = s2-s0;
    float radius = abs(e1.x*e2.y-e1.y*e2.x) / max(perimeter, 1e-6);
    float extent = max(length(s0-sc), max(length(s1-sc), length(s2-sc)));
    float cosine = abs(dot(normalize(cross(p1-p0, p2-p0)), normalize(center-camera_position)));
    if (radius < 1.0 || extent < 1.0 || extent > 1600.0 || cosine < 0.001) {
        return;
    }
    gl_Position = corner == 0 ? c0 : (corner == 1 ? c1 : c2);
#endif
#endif
#ifdef COMPUTE_SH
    splat_rgb = sample_atlas(sh_colors, face, 0, 0).rgb;
#else
    splat_rgb = triangle_color(face, center);
#endif
}
"""

COMPUTE_SHADER = SH_SOURCE + """
void main() {
    ivec2 point = ivec2(gl_GlobalInvocationID.xy);
    int width = imageSize(sh_output).x;
    int face = point.y * width + point.x;
    if (point.x >= width || face >= face_count) {
        return;
    }
    vec3 p0, p1, p2;
    triangle_positions(face, p0, p1, p2);
    vec3 center = (p0 + p1 + p2) / 3.0;
    imageStore(sh_output, point, vec4(triangle_color(face, center), 1.0));
}
"""

FRAGMENT_SHADER = """
void main() {
#ifdef D2TS_SOLID
    result = vec4(splat_rgb, 1.0);
#else
#ifdef D2TS
    float eccentricity = (1.0 - 3.0 * min(barycentric.x, min(barycentric.y, barycentric.z))) * dilation;
    float coverage = exp(-0.5 * pow(max(eccentricity, 0.0), 2.0 * max(gamma, 1e-4)));
    if (coverage < 1.0 / 255.0) {
        discard;
    }
    float alpha = min(0.99, splat_parameters.x * coverage);
#else
    vec3 scaled = barycentric * edge_scale;
    float phi = clamp(min(scaled.x, min(scaled.y, scaled.z)), 0.0, 1.0);
    float alpha = min(0.99, splat_parameters.x * pow(max(phi, 1e-6), splat_parameters.y));
    if (alpha < 1.0 / 255.0) {
        discard;
    }
#endif
    result = vec4(splat_rgb * alpha, alpha);
#endif
}
"""


def prepare_triangle_raster(size, positions, indices, dc, rest, opacity, sigma, degree,
                            clip_rows, camera_position, *, color_format="RGBA32F", sort_library=None,
                            sh_stages=("compute",), d2ts_window=None, depth_test=False, sh_layout="planar",
                            vertex_sh_mode="full", sh_storage=None, use_geometry_storage=False,
                            terminal_solid=False):
    count = len(indices)
    coeffs = (degree + 1)**2 - 1
    if use_geometry_storage:
        position_buffer = upload_storage(positions, "FLOAT")
        index_buffer = upload_storage(indices, "INT")
        if not terminal_solid:
            parameters = np.zeros((count, 2), dtype=np.float32)
            parameters[:, 0] = opacity
            if sigma is not None:
                parameters[:, 1] = sigma
            parameter_buffer = upload_storage(parameters, "FLOAT")
        order_buffer = None
    else:
        packed, data, (atlas_width, atlas_height), (width, rows) = allocate_sh_atlas(count, 3 + coeffs, sh_layout)
        data[0, :count, :3] = indices
        data[1, :count, 0] = opacity
        if sigma is not None:
            data[1, :count, 1] = sigma
        data[2, :count, :3] = dc
        data[3:, :count, :3] = rest[:, :coeffs, :].transpose(1, 0, 2)
        upload = gpu.types.Buffer("FLOAT", (atlas_height, atlas_width, 4),
                                  packed.reshape(atlas_height, atlas_width, 4))
        face_texture = gpu.types.GPUTexture((atlas_width, atlas_height), format="RGBA32F", data=upload)
        del packed, data, upload
        position_texture = geometry_texture(positions)
    if not terminal_solid:
        centers = (positions[indices[:, 0]] + positions[indices[:, 1]] + positions[indices[:, 2]]) / np.float32(3)

    uses_camera = d2ts_window is None or vertex_sh_mode == "full"

    def shader_info():
        info = gpu.types.GPUShaderCreateInfo()
        if uses_camera:
            info.push_constant("VEC3", "camera_position")
        if use_geometry_storage:
            info.define("GEOMETRY_STORAGE", "1")
            info.storage_buf(1, "float", "geometry_positions[]", qualifiers={"READ"})
            info.storage_buf(2, "int", "geometry_indices[]", qualifiers={"READ"})
            if not terminal_solid:
                info.storage_buf(3, "int", "geometry_order[]", qualifiers={"READ"})
                info.storage_buf(4, "vec2", "geometry_parameters[]", qualifiers={"READ"})
        else:
            info.sampler(0, "FLOAT_2D", "positions")
            info.sampler(1, "FLOAT_2D", "face_data")
            if sh_layout == "contiguous":
                info.define("FACE_ITEM_STRIDE", str(3 + coeffs))
            else:
                info.push_constant("INT", "face_rows")
        info.define("SH_REST_COUNT", str(coeffs))
        if sh_storage is not None:
            info.define("SH_STORAGE_BUFFER", "1")
            info.storage_buf(0, "float", "sh_storage[]", qualifiers={"READ"})
        if vertex_sh_mode == "fetch":
            info.define("FETCH_SH_ONLY", "1")
        elif vertex_sh_mode in ("fixed", "raster_limited"):
            info.define("FIXED_SH_COLOR", "1")
        if d2ts_window is not None:
            info.define("D2TS", "1")
            info.push_constant("FLOAT", "gamma_rescale")
        if terminal_solid:
            info.define("D2TS_SOLID", "1")
        return info

    def bind_scene(shader):
        shader.bind()
        if uses_camera:
            shader.uniform_float("camera_position", camera_position)
        if use_geometry_storage:
            shader.storage_block("geometry_positions", position_buffer)
            shader.storage_block("geometry_indices", index_buffer)
            if not terminal_solid:
                shader.storage_block("geometry_order", order_buffer)
                shader.storage_block("geometry_parameters", parameter_buffer)
        else:
            if sh_layout == "planar":
                shader.uniform_int("face_rows", rows)
            shader.uniform_sampler("positions", position_texture)
            shader.uniform_sampler("face_data", face_texture)
        if sh_storage is not None:
            shader.storage_block("sh_storage", sh_storage)
        if d2ts_window is not None:
            shader.uniform_float("gamma_rescale", d2ts_window[1])

    sh_colors = compute = None
    if "compute" in sh_stages:
        sh_colors = gpu.types.GPUTexture((width, rows), format="RGBA32F")
        info = shader_info()
        info.local_group_size(64, 1, 1)
        info.image(0, "RGBA32F", "FLOAT_2D", "sh_output", qualifiers={"WRITE"})
        info.push_constant("INT", "face_count")
        info.compute_source(COMPUTE_SHADER)
        compute = gpu.shader.create_from_info(info)

    shaders = {}
    for stage in sh_stages:
        info = shader_info()
        varyings = gpu.types.GPUStageInterfaceInfo("triangle_splat_varyings")
        if d2ts_window is None:
            varyings.no_perspective("VEC3", "barycentric")
            varyings.flat("VEC3", "edge_scale")
        else:
            varyings.smooth("VEC3", "barycentric")
            if not terminal_solid:
                for uniform in ("gamma", "dilation"):
                    info.push_constant("FLOAT", uniform)
        varyings.flat("VEC3", "splat_rgb")
        varyings.flat("VEC2", "splat_parameters")
        if not use_geometry_storage:
            info.vertex_in(0, "INT", "source_face")
        info.vertex_out(varyings)
        info.fragment_out(0, "VEC4", "result")
        for index in range(4):
            info.push_constant("VEC4", f"clip_row{index}")
        if d2ts_window is None:
            info.push_constant("VEC2", "screen_size")
        if stage == "compute":
            info.define("COMPUTE_SH", "1")
            info.sampler(2, "FLOAT_2D", "sh_colors")
        info.vertex_source(VERTEX_SHADER)
        info.fragment_source(FRAGMENT_SHADER)
        shaders[stage] = gpu.shader.create_from_info(info)
    target = gpu.types.GPUOffScreen(*size, format=color_format)
    batch = procedural_triangle_batch(count) if use_geometry_storage else None
    if sort_library is not None:
        library = ctypes.CDLL(str(sort_library))
        sort_faces = library.mesh_suite_draw_order
        sort_faces.argtypes = [
            np.ctypeslib.ndpointer(dtype=np.float32, ndim=1, flags="C_CONTIGUOUS"),
            np.ctypeslib.ndpointer(dtype=np.int32, ndim=1, flags="C_CONTIGUOUS"),
            ctypes.c_int,
        ]
        sort_faces.restype = ctypes.c_int

    def prepare_view(forward):
        started = perf_counter_ns()
        direction = np.asarray(forward, dtype=np.float32)
        camera = np.asarray(camera_position, dtype=np.float32)
        depths = np.sum((centers - camera) * direction, axis=1)
        keys_ready = perf_counter_ns()
        # Premultiplied over in reverse depth order gives the same composition
        # as Unity's front-to-back premultiplied under in exact arithmetic.
        if sort_library is None:
            order = np.argsort(depths, kind="stable")[::-1].astype(np.int32)
        else:
            order = np.empty(count, dtype=np.int32)
            if sort_faces(depths, order, count) != 0:
                raise RuntimeError("MeshSuite Unity-compatible depth sort failed")
        order_ready = perf_counter_ns()
        nonlocal batch, order_buffer
        if use_geometry_storage:
            order_buffer = upload_storage(order, "INT", order_buffer)
        else:
            batch_ids = np.repeat(order, 3)
            batch = batch_for_shader(shaders[sh_stages[0]], "TRIS", {"source_face": batch_ids})
        return {
            "depth_keys_ms": (keys_ready - started) / 1e6,
            "cpu_sort_ms": (order_ready - keys_ready) / 1e6,
            "batch_prepare_ms": (perf_counter_ns() - order_ready) / 1e6,
        }

    def draw(stage):
        if stage == "compute":
            bind_scene(compute)
            compute.uniform_int("face_count", count)
            compute.image("sh_output", sh_colors)
            gpu.compute.dispatch(compute, (width + 63) // 64, rows, 1)
        shader = shaders[stage]
        with target.bind():
            framebuffer = gpu.state.active_framebuffer_get()
            framebuffer.viewport_set(0, 0, *size)
            if depth_test:
                framebuffer.clear(color=(0.0, 0.0, 0.0, 0.0), depth=0.0)
            else:
                framebuffer.clear(color=(0.0, 0.0, 0.0, 0.0))
            gpu.state.face_culling_set("NONE")
            gpu.state.depth_mask_set(terminal_solid)
            gpu.state.depth_test_set("GREATER_EQUAL" if depth_test else "NONE")
            gpu.state.blend_set("NONE" if terminal_solid else "ALPHA_PREMULT")
            bind_scene(shader)
            for index, row in enumerate(clip_rows):
                shader.uniform_float(f"clip_row{index}", row)
            if d2ts_window is None:
                shader.uniform_float("screen_size", size)
            elif not terminal_solid:
                shader.uniform_float("gamma", d2ts_window[0])
                shader.uniform_float("dilation", d2ts_window[2])
            if stage == "compute":
                shader.uniform_sampler("sh_colors", sh_colors)
            if vertex_sh_mode == "raster_limited":
                limit_raster_to_center(size)
            batch.draw(shader)
            if vertex_sh_mode == "raster_limited":
                gpu.state.scissor_test_set(False)
            gpu.state.blend_set("NONE")
            if depth_test:
                gpu.state.depth_mask_set(False)
                gpu.state.depth_test_set("NONE")

    return target, None if terminal_solid else prepare_view, draw
