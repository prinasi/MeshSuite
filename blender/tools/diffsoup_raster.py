"""DiffSoup atlas deployment and per-pixel ColorMLP on Blender Vulkan."""

from types import SimpleNamespace

from gpu_extras.batch import batch_for_shader

from render_mesh_view import (
    VERTEX_GEOMETRY_SOURCE, bpy, gpu, mesh_buffer, np, procedural_triangle_batch, read_json, upload_storage,
)


# Visibility and decoder follow MeshSuite's DiffSoupMetal.shader and DiffSoupUnity.usf.
PROJECT = """
vec4 project(vec3 world) {
    vec4 p = vec4(world, 1.0);
    vec4 clip = vec4(dot(clip_row0, p), dot(clip_row1, p),
                     dot(clip_row2, p), dot(clip_row3, p));
    clip.z = 2.0 * clip.z - clip.w;
    return clip;
}
"""

LATTICE = """
vec4 load_sample(int address) {
#ifdef DIFFSOUP_BUFFERS
    return lattice_data[address];
#else
    int width = textureSize(lattice, 0).x;
    return texelFetch(lattice, ivec2(address % width, address / width), 0);
#endif
}

void triangle_samples(vec2 bary, int face, out ivec3 ids, out vec3 weights) {
    vec2 b = bary * float(RES);
    int x = clamp(int(floor(b.x)), 0, RES - 1);
    int y = clamp(int(floor(b.y)), 0, RES - 1 - x);
    b -= vec2(x, y);
    bool flip = b.x + b.y > 1.0;
    int offset = flip ? 1 : 0;
    ivec3 sx = ivec3(x + 1, x, x + offset);
    ivec3 sy = ivec3(y, y + 1, min(y + offset, RES - sx.z));
    ivec3 n = sx + sy;
    ids = face * SAMPLES + n * (n + 1) / 2 + sy;
    weights.xy = flip ? 1.0 - b.yx : b;
    weights.z = 1.0 - weights.x - weights.y;
}
"""

ALPHA_TEST = LATTICE + """
bool below_alpha_cutoff(ivec3 ids, vec3 weights) {
    return weights.x * load_sample(ids.x * 2 + 1).a
         + weights.y * load_sample(ids.y * 2 + 1).a
         + weights.z * load_sample(ids.z * 2 + 1).a < 0.5;
}
"""

COLOR_MLP = """
vec4 network_value(int group, int row) {
#ifdef DIFFSOUP_BUFFERS
    return network_data[row * 5 + group];
#else
    return texelFetch(network, ivec2(group, row), 0);
#endif
}

float layer(int row, float input_values[16]) {
    float total = network_value(4, row).r;
    for (int group = 0; group < 4; ++group) {
        int c = group * 4;
        vec4 w = network_value(group, row);
        total += w.x * input_values[c];
        total += w.y * input_values[c + 1];
        total += w.z * input_values[c + 2];
        total += w.w * input_values[c + 3];
    }
    return total;
}

vec4 decode_color(ivec3 ids, vec3 w, vec3 world) {
    vec4 a = w.x * load_sample(ids.x * 2) + w.y * load_sample(ids.y * 2) + w.z * load_sample(ids.z * 2);
    vec3 b = w.x * load_sample(ids.x * 2 + 1).rgb + w.y * load_sample(ids.y * 2 + 1).rgb
           + w.z * load_sample(ids.z * 2 + 1).rgb;
    vec3 d = normalize(camera_position - world);
    float xx = d.x*d.x, yy = d.y*d.y, zz = d.z*d.z;
    float values[16] = float[16](a.x, a.y, a.z, a.w, b.x, b.y, b.z,
        .2820947918, -.4886025119*d.y, .4886025119*d.z, -.4886025119*d.x,
        1.09254843*d.x*d.y, -1.09254843*d.y*d.z, .315391565*(2*zz-xx-yy),
        -1.09254843*d.x*d.z, .546274215*(xx-yy));
    float h0[16], h1[16];
    for (int r = 0; r < 16; ++r) {
        h0[r] = max(layer(r, values), 0.0);
    }
    for (int r = 0; r < 16; ++r) {
        h1[r] = max(layer(r + 16, h0), 0.0);
    }
    vec3 rgb;
    for (int r = 0; r < 3; ++r) {
        rgb[r] = 1.0 / (1.0 + exp(-layer(r + 32, h1)));
    }
    return vec4(clamp(mix(a.rgb, rgb, a.w), 0.0, 1.0), 1.0);
}
"""

DECODE = LATTICE + COLOR_MLP + """
void main() {
    ivec2 point = ivec2(gl_GlobalInvocationID.xy);
    if (any(greaterThanEqual(point, imageSize(output_image)))) {
        return;
    }
    vec4 hit_data = texelFetch(hits, point, 0);
    int face = int(hit_data.z) - 1;
    if (face < 0) {
        imageStore(output_image, point, vec4(0));
        return;
    }
    ivec3 ids;
    vec3 weights;
    triangle_samples(hit_data.xy, face, ids, weights);
    imageStore(output_image, point, decode_color(ids, weights, texelFetch(world_hits, point, 0).xyz));
}
"""


def raster_info(use_buffers=False):
    info = gpu.types.GPUShaderCreateInfo()
    if not use_buffers:
        info.vertex_in(0, "VEC3", "position")
    for i in range(4):
        info.push_constant("VEC4", f"clip_row{i}")
    return info


def render_target(size, color_format):
    color = gpu.types.GPUTexture(size, format=color_format)
    depth = gpu.types.GPUTexture(size, format="DEPTH32F_STENCIL8")
    return color, depth


def raster_draw(framebuffer, shader, batch, size, clip_rows, textures, *, camera_position=None, storage=()):
    with framebuffer.bind():
        framebuffer.viewport_set(0, 0, *size)
        gpu.state.blend_set("NONE")
        gpu.state.face_culling_set("NONE")
        gpu.state.depth_test_set("GREATER_EQUAL")
        gpu.state.depth_mask_set(True)
        # Clear both aspects of the depth-stencil attachment for reversed Z.
        framebuffer.clear(color=(0.0, 0.0, 0.0, 0.0), depth=0.0, stencil=0)
        shader.bind()
        for i, row in enumerate(clip_rows):
            shader.uniform_float(f"clip_row{i}", row)
        for name, texture in textures:
            shader.uniform_sampler(name, texture)
        for name, buffer in storage:
            shader.storage_block(name, buffer)
        if camera_position is not None:
            shader.uniform_float("camera_position", camera_position)
        batch.draw(shader)
        gpu.state.depth_mask_set(False)
        gpu.state.depth_test_set("NONE")


def prepare_baked(size, asset, clip_rows, color_format, *, hardware_clamp=False):
    manifest = read_json(asset / "manifest.json")
    atlas_info = manifest["rendering"]["standard_engine"]["atlas"]
    image = bpy.data.images.load(str(asset / atlas_info["file"]), check_existing=False)
    try:
        image.colorspace_settings.name = "Non-Color"
        image.alpha_mode = "STRAIGHT"
        dimensions = tuple(image.size)
        if dimensions != (atlas_info["width"], atlas_info["height"]) or image.channels != 4:
            raise ValueError("DiffSoup baked atlas size or channels differ from the manifest")
        pixels = np.empty(len(image.pixels), dtype=np.float32)
        image.pixels.foreach_get(pixels)
        atlas = gpu.types.GPUTexture(dimensions, format="RGBA8",
                                    data=gpu.types.Buffer("FLOAT", pixels.shape, pixels))
        atlas.filter_mode(True)
        if hardware_clamp:
            atlas.extend_mode("EXTEND")
    finally:
        bpy.data.images.remove(image)

    info = raster_info()
    info.vertex_in(1, "VEC2", "atlas_uv")
    interface = gpu.types.GPUStageInterfaceInfo("diffsoup_baked_interface")
    interface.smooth("VEC2", "uv")
    info.vertex_out(interface)
    info.fragment_out(0, "VEC4", "result")
    info.sampler(0, "FLOAT_2D", "atlas")
    info.vertex_source(PROJECT + "void main() { gl_Position = project(position); uv = atlas_uv; }")
    sample_atlas = "vec4 sample_rgba = texture(atlas, uv);" if hardware_clamp else """
            vec2 margin = 0.5 / vec2(textureSize(atlas, 0));
            vec4 sample_rgba = texture(atlas, clamp(uv, margin, 1.0 - margin));
    """
    info.fragment_source("void main() {\n" + sample_atlas + """
            if (sample_rgba.a < 0.5) discard;
            result = vec4(sample_rgba.rgb, 1.0);
        }
    """)
    shader = gpu.shader.create_from_info(info)
    batch = batch_for_shader(shader, "TRIS", {
        "position": mesh_buffer(asset, manifest, "positions", "<f4"),
        "atlas_uv": mesh_buffer(asset, manifest, "uvs", "<f4"),
    }, indices=mesh_buffer(asset, manifest, "indices", "<i4"))
    color, depth = render_target(size, color_format)
    fb = gpu.types.GPUFrameBuffer(color_slots=(color,), depth_slot=depth)

    def draw():
        raster_draw(fb, shader, batch, size, clip_rows, (("atlas", atlas),))

    return fb, color, depth, draw


def prepare_neural(size, positions, indices, features, alpha, layers, level,
                   clip_rows, camera_position, color_format, *, color_stage="compute", use_buffers=False):
    res = 1 << level
    samples = (res + 1) * (res + 2) // 2
    faces = len(indices)
    if features.shape != (faces, samples, 7) or alpha.shape != (faces, samples, 1):
        raise ValueError("Invalid DiffSoup lattice layout")
    texels = 2 * faces * samples
    width = min(4096, texels)
    height = (texels + width - 1) // width
    if not use_buffers and height > gpu.capabilities.max_texture_size_get():
        raise ValueError("DiffSoup lattice exceeds texture size limit")
    packed = np.zeros((texels if use_buffers else height * width, 4), dtype=np.float32)
    packed[:texels].reshape(-1, 8)[:, :7] = features.reshape(-1, 7)
    packed[1:texels:2, 3] = alpha.ravel()
    weights = np.concatenate([np.column_stack((w, b)) for w, b in layers]).astype(np.float32)
    if weights.shape != (35, 17):
        raise ValueError("Expected a 16-16-16-3 DiffSoup ColorMLP")
    packed_weights = np.zeros((35, 5, 4), dtype=np.float32)
    packed_weights.reshape(35, 20)[:, :17] = weights
    info = raster_info(use_buffers)
    storage = ()
    if use_buffers:
        info.define("DIFFSOUP_BUFFERS", "1")
        info.storage_buf(0, "vec4", "lattice_data[]", qualifiers={"READ"})
        info.storage_buf(1, "vec4", "network_data[]", qualifiers={"READ"})
        info.storage_buf(2, "float", "geometry_positions[]", qualifiers={"READ"})
        info.storage_buf(3, "int", "geometry_indices[]", qualifiers={"READ"})
        storage = (("lattice_data", upload_storage(packed, "FLOAT")),
                   ("network_data", upload_storage(packed_weights, "FLOAT")),
                   ("geometry_positions", upload_storage(positions, "FLOAT")),
                   ("geometry_indices", upload_storage(indices, "INT")))
        fragment_textures = ()
    else:
        lattice = gpu.types.GPUTexture((width, height), format="RGBA32F",
                                      data=gpu.types.Buffer("FLOAT", packed.shape, packed))
        network = gpu.types.GPUTexture((5, 35), format="RGBA32F",
                                      data=gpu.types.Buffer("FLOAT", packed_weights.shape, packed_weights))
        info.sampler(0, "FLOAT_2D", "lattice")
        fragment_textures = (("lattice", lattice), ("network", network))
    info.define("RES", str(res))
    info.define("SAMPLES", str(samples))
    interface = gpu.types.GPUStageInterfaceInfo("diffsoup_visibility_interface")
    interface.no_perspective("VEC2", "barycentric")
    interface.flat("INT", "face")
    interface.smooth("VEC3", "world_position")
    info.vertex_out(interface)
    geometry_source = VERTEX_GEOMETRY_SOURCE if use_buffers else ""
    info.vertex_source(PROJECT + geometry_source + """
        void main() {
            int corner = gl_VertexID % 3;
        #ifdef DIFFSOUP_BUFFERS
            ivec3 ids = buffer_triangle(gl_VertexID / 3);
            vec3 position = buffer_position(ids[corner]);
        #endif
            gl_Position = project(position);
            barycentric = corner == 0 ? vec2(1, 0) : (corner == 1 ? vec2(0, 1) : vec2(0));
            face = gl_VertexID / 3;
            world_position = position;
        }
    """)
    fragment_color = color_stage == "fragment"
    if fragment_color:
        if not use_buffers:
            info.sampler(1, "FLOAT_2D", "network")
        info.push_constant("VEC3", "camera_position")
        info.fragment_out(0, "VEC4", "result")
        fragment_body = "result = decode_color(ids, weights, world_position);"
    else:
        info.fragment_out(0, "VEC4", "hit")
        info.fragment_out(1, "VEC4", "world_hit")
        fragment_body = """
            hit = vec4(barycentric, float(face + 1), 0.0);
            world_hit = vec4(world_position, 1.0);
        """
    info.fragment_source(ALPHA_TEST + (COLOR_MLP if fragment_color else "") + """
        void main() {
            ivec3 ids;
            vec3 weights;
            triangle_samples(barycentric, face, ids, weights);
            if (below_alpha_cutoff(ids, weights)) discard;
    """ + fragment_body + "}")
    raster = gpu.shader.create_from_info(info)
    batch = (procedural_triangle_batch(faces) if use_buffers else
             batch_for_shader(raster, "TRIS", {"position": positions[indices.ravel()]}))
    if fragment_color:
        output, depth = render_target(size, color_format)
        framebuffer = gpu.types.GPUFrameBuffer(color_slots=(output,), depth_slot=depth)

        def draw_fragment():
            raster_draw(framebuffer, raster, batch, size, clip_rows, fragment_textures,
                        camera_position=camera_position, storage=storage)

        return SimpleNamespace(texture_color=output, bind=framebuffer.bind, depth_texture=depth), draw_fragment

    hits, depth = render_target(size, "RGBA32F")
    world_hits = gpu.types.GPUTexture(size, format="RGBA32F")
    framebuffer = gpu.types.GPUFrameBuffer(color_slots=(hits, world_hits), depth_slot=depth)

    info = gpu.types.GPUShaderCreateInfo()
    info.define("RES", str(res))
    info.define("SAMPLES", str(samples))
    info.local_group_size(8, 8, 1)
    textures = (("lattice", lattice), ("network", network), ("hits", hits), ("world_hits", world_hits))
    for slot, (name, _) in enumerate(textures):
        info.sampler(slot, "FLOAT_2D", name)
    info.image(0, color_format, "FLOAT_2D", "output_image", qualifiers={"WRITE"})
    info.push_constant("VEC3", "camera_position")
    info.compute_source(DECODE)
    compute = gpu.shader.create_from_info(info)
    output = gpu.types.GPUTexture(size, format=color_format)
    resolved = gpu.types.GPUFrameBuffer(color_slots=(output,))

    def draw():
        raster_draw(framebuffer, raster, batch, size, clip_rows, (("lattice", lattice),))
        compute.bind()
        for name, texture in textures:
            compute.uniform_sampler(name, texture)
        compute.uniform_float("camera_position", camera_position)
        compute.image("output_image", output)
        gpu.compute.dispatch(compute, (size[0] + 7) // 8, (size[1] + 7) // 8, 1)

    # Keep the visibility depth texture alive alongside the resolved color.
    return SimpleNamespace(texture_color=output, bind=resolved.bind, depth_texture=depth), draw
