"""One MeshSuite draw per Blender viewport redraw, with a window swap."""

from statistics import median, quantiles
from time import perf_counter_ns

import bpy
import gpu
from gpu_extras.batch import batch_for_shader


class ViewportFps:
    def __init__(self, *, expected_size=None, present_output=True):
        if bpy.app.background:
            raise RuntimeError("Viewport timing requires a Blender window")
        self.window = bpy.context.window_manager.windows[0]
        # Use a dedicated empty scene without changing the user's saved file.
        self.window.scene = bpy.data.scenes.new("MeshSuite viewport benchmark")
        area = next(area for area in self.window.screen.areas if area.type == "VIEW_3D")
        region = next(region for region in area.regions if region.type == "WINDOW")
        with bpy.context.temp_override(window=self.window, area=area, region=region):
            bpy.ops.screen.screen_full_area(use_hide_panels=True)
        self.area = next(area for area in self.window.screen.areas if area.type == "VIEW_3D")
        self.region = next(region for region in self.area.regions if region.type == "WINDOW")
        space = self.area.spaces.active
        space.overlay.show_overlays = False
        space.show_gizmo = False
        space.shading.type = "SOLID"
        self.present_output = present_output
        if present_output:
            with bpy.context.temp_override(window=self.window, area=self.area, region=self.region):
                self.shader = gpu.shader.from_builtin("IMAGE")
        self.quad = None
        self.dimensions = None
        self.expected_size = expected_size

    def redraw(self, draw, texture, iterations, *, timed=False):
        stamps = []
        error = []

        def on_draw():
            if bpy.context.window != self.window or bpy.context.region != self.region or error:
                return
            stamps.append(perf_counter_ns())
            try:
                size = self.region.width, self.region.height
                if self.expected_size is not None and size != self.expected_size:
                    raise RuntimeError(f"Viewport is {size}, expected {self.expected_size}")
                if self.dimensions is not None and timed and size != self.dimensions:
                    raise RuntimeError("Viewport was resized during timing")
                viewport = gpu.state.viewport_get() if self.present_output else None
                # The final callback closes the last sample without another model draw.
                if draw is not None and (not timed or len(stamps) < iterations):
                    draw()
                if not self.present_output:
                    self.dimensions = size
                    return
                gpu.state.viewport_set(*viewport)
                gpu.state.depth_test_set("NONE")
                gpu.state.depth_mask_set(False)
                gpu.state.blend_set("NONE")
                if size != self.dimensions:
                    width, height = size
                    self.quad = batch_for_shader(self.shader, "TRI_FAN", {
                        "pos": ((0, 0), (width, 0), (width, height), (0, height)),
                        "texCoord": ((0, 0), (1, 0), (1, 1), (0, 1)),
                    })
                    self.dimensions = size
                self.shader.bind()
                self.shader.uniform_sampler("image", texture)
                self.quad.draw(self.shader)
            except Exception as exc:
                error.append(exc)

        handler = bpy.types.SpaceView3D.draw_handler_add(on_draw, (), "WINDOW", "POST_PIXEL")
        try:
            with bpy.context.temp_override(window=self.window, area=self.area, region=self.region):
                result = bpy.ops.wm.redraw_timer(type="DRAW_WIN_SWAP", iterations=iterations)
        finally:
            bpy.types.SpaceView3D.draw_handler_remove(handler, "WINDOW")
        if error:
            raise RuntimeError(f"The MeshSuite viewport drawing callback failed: {error[0]}") from error[0]
        if "FINISHED" not in result or len(stamps) != iterations:
            raise RuntimeError(f"Expected {iterations} window redraws, received {len(stamps)}")
        return stamps

    def measure(self, draw, texture, bind_target, warmup, frames):
        size = (self.region.width, self.region.height)
        if self.expected_size is not None and size != self.expected_size:
            raise RuntimeError(f"Viewport is {size}, expected evaluation resolution {self.expected_size}")

        def wait_for_image():
            with bind_target():
                gpu.state.active_framebuffer_get().read_color(texture.width // 2, texture.height // 2,
                                                            1, 1, 4, 0, "UBYTE")

        diagnostics = {}
        if self.present_output:
            self.redraw(draw, texture, warmup)
            wait_for_image()
            idle = self.redraw(None, texture, frames + 1, timed=True)
            wait_for_image()
            idle_times = [(end - start) / 1e6 for start, end in zip(idle, idle[1:])]
            diagnostics["present_only_p50_ms"] = median(idle_times)

        self.redraw(draw, texture, warmup)
        if self.present_output:
            wait_for_image()
        stamps = self.redraw(draw, texture, frames + 1, timed=True)
        drain_started = perf_counter_ns()
        wait_for_image()
        drain_ms = (perf_counter_ns() - drain_started) / 1e6

        times = [(end - start) / 1e6 for start, end in zip(stamps, stamps[1:])]
        return {
            "warmup_frames": warmup,
            "timed_frames": len(times),
            "viewport_frame_samples_ms": times,
            "p50_ms": median(times),
            "p90_ms": quantiles(times, n=10, method="inclusive")[-1],
            "fps_viewport_p50": 1000 / median(times),
            "presents_render_target": self.present_output,
            "gpu_drain_after_timing_ms": drain_ms,
            "viewport_resolution": self.dimensions,
            **diagnostics,
        }
