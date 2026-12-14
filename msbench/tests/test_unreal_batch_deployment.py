"""CPU-only unit tests for Unreal batch checkpoint pairing, cleanup, and comparison."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np

TOOLS_DIR = Path(__file__).resolve().parents[2] / "unreal" / "tools"
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import batch_deployment  # noqa: E402
import input_validation  # noqa: E402
import run_deployment  # noqa: E402
import summarize_unreal_comparison  # noqa: E402


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


class UnrealBatchDeploymentTests(unittest.TestCase):
    def test_disable_default_scene_only_for_fps(self) -> None:
        self.assertEqual(run_deployment.fps_scene_args(True), [])
        self.assertEqual(run_deployment.fps_scene_args(False), ["-ExecCmds=ShowFlag.Rendering 0"])
        with tempfile.TemporaryDirectory() as tmp:
            log = Path(tmp) / "unreal.log"
            log.write_text('LogInit: Command Line: -ExecCmds=ShowFlag.Rendering 0\n[  0]ShowFlag.Rendering = "1"\n')
            with self.assertRaises(RuntimeError):
                run_deployment.verify_scene_disabled(log)
            log.write_text('[2026.12.14-19.37.26:662][  0]ShowFlag.Rendering = "0"\r\n')
            run_deployment.verify_scene_disabled(log)

    def test_fps_pair_requires_consistent_scene_rendering(self) -> None:
        key = ("mipnerf360", "bonsai", "2dts", "sha")
        standard = dict(mtime=1, frame_pacing="engine_managed", launch_surface="offscreen")
        custom = dict(standard, default_scene_rendering=False)
        candidates = {(*key, "standard"): [standard], (*key, "custom"): [custom]}
        match = summarize_unreal_comparison._match_fps_pair
        self.assertIsNone(match(candidates, *key[:3], {"checkpoint_sha256": "sha"}))
        standard["default_scene_rendering"] = False
        self.assertEqual(match(candidates, *key[:3], {"checkpoint_sha256": "sha"}), (standard, custom))

    def _write_unity_dir(
        self,
        out_dir: Path,
        mode: str,
        method: str,
        ckpt_sha: str,
        asset_dir: Path,
        *,
        manifest_sha: str | None = None,
        msaa: int = 2,
    ) -> None:
        unity_dir = out_dir / f"unity_{mode}_engine"
        unity_dir.mkdir(parents=True, exist_ok=True)
        protocol = {
            "method": method,
            "renderer_condition": f"{mode}-engine",
            "checkpoint_sha256": ckpt_sha,
            "asset": str(asset_dir),
        }
        if manifest_sha is not None:
            protocol["asset_manifest_sha256"] = manifest_sha
        (unity_dir / "msbench_run_protocol.json").write_text(json.dumps(protocol), encoding="utf-8")
        (unity_dir / "capture_settings.json").write_text(json.dumps({"msaa_samples": msaa}), encoding="utf-8")

    def test_resolve_unity_checkpoint_ignores_newer_mtime_mismatch(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp)
            ckpt30 = out_dir / "ckpt/point_cloud/iteration_30000/point_cloud_state_dict.pt"
            ckpt7 = out_dir / "ckpt/point_cloud/iteration_7000/point_cloud_state_dict.pt"
            ckpt30.parent.mkdir(parents=True)
            ckpt7.parent.mkdir(parents=True)
            ckpt30.write_bytes(b"iter30000")
            ckpt7.write_bytes(b"iter7000")
            os.utime(ckpt30, (1000, 1000))
            os.utime(ckpt7, (2000, 2000))

            sha30 = _sha256_bytes(b"iter30000")
            asset = out_dir / "unity_native/triangle-splatting.triasset"
            asset.mkdir(parents=True)
            (asset / "manifest.json").write_text(
                json.dumps({"method": "triangle-splatting", "source": {"checkpoint": str(ckpt30), "checkpoint_sha256": sha30}}),
                encoding="utf-8",
            )
            self._write_unity_dir(out_dir, "standard", "triangle-splatting", sha30, asset)
            self._write_unity_dir(out_dir, "custom", "triangle-splatting", sha30, asset)

            resolved = batch_deployment.resolve_unity_checkpoint("triangle-splatting", out_dir, ("standard", "custom"))
            self.assertEqual(resolved, ckpt30.resolve())

    def test_resolve_unity_checkpoint_rejects_standard_custom_disagreement(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp)
            ckpt = out_dir / "ckpt/point_cloud/iteration_30000/point_cloud_state_dict.pt"
            ckpt.parent.mkdir(parents=True)
            ckpt.write_bytes(b"a")
            sha_a = _sha256_bytes(b"a")
            sha_b = _sha256_bytes(b"b")
            asset = out_dir / "unity_native/triangle-splatting.triasset"
            self._write_unity_dir(out_dir, "standard", "triangle-splatting", sha_a, asset)
            self._write_unity_dir(out_dir, "custom", "triangle-splatting", sha_b, asset)

            with self.assertRaisesRegex(ValueError, "disagree on checkpoint_sha256"):
                batch_deployment.resolve_unity_checkpoint("triangle-splatting", out_dir, ("standard", "custom"))

    def test_resolve_unity_checkpoint_validates_diffsoup_bake_and_allows_missing_native_manifest(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp)
            ckpt = out_dir / "ckpt/final_params.pt"
            ckpt.parent.mkdir(parents=True)
            ckpt.write_bytes(b"diffsoup-ckpt")
            sha = _sha256_bytes(b"diffsoup-ckpt")

            baked = out_dir / "unity_baked/diffsoup.triasset"
            baked.mkdir(parents=True)
            manifest_bytes = json.dumps(
                {"method": "diffsoup", "source": {"checkpoint_sha256": sha}}
            ).encode("utf-8")
            (baked / "manifest.json").write_bytes(manifest_bytes)
            manifest_sha = _sha256_bytes(manifest_bytes)

            missing_native = out_dir / "unity_native/diffsoup.triasset"
            self._write_unity_dir(out_dir, "standard", "diffsoup", sha, baked, manifest_sha=manifest_sha)
            self._write_unity_dir(out_dir, "custom", "diffsoup", sha, missing_native)

            resolved = batch_deployment.resolve_unity_checkpoint("diffsoup", out_dir, ("standard", "custom"))
            self.assertEqual(resolved, ckpt.resolve())

            (baked / "manifest.json").write_bytes(b"{}")
            with self.assertRaisesRegex(ValueError, "baked DiffSoup manifest hash mismatch"):
                batch_deployment.resolve_unity_checkpoint("diffsoup", out_dir, ("standard", "custom"))

    def test_cleanup_helpers_remove_floats_and_mark_pruned_inputs(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp) / "asset"
            inputs = work / "input"
            (inputs / "views/00000_v").mkdir(parents=True)
            (inputs / "views/00000_v/native_rgb.npy").write_bytes(b"npy")
            (inputs / "model.triasset/buffers").mkdir(parents=True)
            (inputs / "model.triasset/buffers/pos.bin").write_bytes(b"bin")
            (inputs / "model.triasset/manifest.json").write_text("{}", encoding="utf-8")
            (inputs / "batch.json").write_text("{}", encoding="utf-8")
            (work / "replay").mkdir()
            (work / "standard_job/hash/ts").mkdir(parents=True)
            (work / "standard_job/hash/ts/job.json").write_text("{}", encoding="utf-8")
            (work / "standard_job/hash/ts/colors.bin").write_bytes(b"col")

            result = work / "custom/quality/k/attempt-1/run"
            view_dir = result / "run_01/capture/v"
            view_dir.mkdir(parents=True)
            (view_dir / "ue_rgba.f32").write_bytes(b"raw")
            (result / "run_01/capture/renders").mkdir(parents=True)
            (result / "run_01/capture/renders/v.png").write_bytes(b"png")

            batch_deployment.cleanup_stage_floats(result)
            self.assertFalse((view_dir / "ue_rgba.f32").exists())
            self.assertTrue((result / "run_01/capture/renders/v.png").is_file())

            batch_deployment.cleanup_scene_inputs(work, inputs, None, False)
            self.assertTrue((inputs / ".pruned").is_file())
            self.assertTrue((inputs / "batch.json").is_file())
            self.assertTrue((inputs / "model.triasset/manifest.json").is_file())
            self.assertFalse((inputs / "views").exists())
            self.assertFalse((inputs / "model.triasset/buffers").exists())
            self.assertFalse((work / "replay").exists())
            self.assertFalse((work / "standard_job/hash/ts/colors.bin").exists())
            self.assertTrue((work / "standard_job/hash/ts/job.json").is_file())

    def test_summarize_skips_mismatched_and_pairs_valid_receipts(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "campaign"
            out_dir = Path(tmp) / "unity_out"
            ckpt_good = "a" * 64
            ckpt_bad = "b" * 64
            self._write_unity_dir(out_dir, "standard", "2dts", ckpt_good, out_dir / "n")
            self._write_unity_dir(out_dir, "custom", "2dts", ckpt_good, out_dir / "n")

            def write_receipt(stage_key: str, mode: str, ckpt: str, ue_psnr: float, unity_psnr: float, err: str | None = None):
                stage = root / "mipnerf360/bonsai/2dts/asset" / mode / "quality" / stage_key
                cap = stage / "attempt-1/ts/run_01/capture"
                cap.mkdir(parents=True)
                (cap / "continuous_result.json").write_text(
                    json.dumps({
                        "method": "2dts",
                        "checkpoint_sha256": ckpt,
                        "color_msaa_samples": 2,
                        "depth_msaa_samples": 2,
                        "views": [{"view": "v1"}, {"view": "v2"}],
                    }),
                    encoding="utf-8",
                )
                payload = {
                    "ue_psnr": ue_psnr,
                    "ue_ssim": 0.9,
                    "ue_lpips_vgg": 0.1,
                    "unity_psnr": unity_psnr,
                    "unity_ssim": 0.9,
                    "unity_lpips_vgg": 0.1,
                    "views": 2,
                    "quality_output": str(cap.parents[1]),
                }
                if err:
                    payload["unity_comparison_error"] = err
                (stage / "complete.json").write_text(json.dumps(payload), encoding="utf-8")

            write_receipt("bad", "standard", ckpt_bad, 10.0, 10.0, err="mismatch")
            write_receipt("good_s", "standard", ckpt_good, 11.0, 11.0)
            write_receipt("good_c", "custom", ckpt_good, 31.0, 30.5)

            for mode, ue_fps_val, u_ms in (("standard", 500.0, 1.0), ("custom", 250.0, 4.0)):
                fps_dir = root / "mipnerf360/bonsai/2dts/asset" / mode / "fps/fps_1/attempt-1/ts"
                fps_dir.mkdir(parents=True)
                (fps_dir / "benchmark_summary.json").write_text(
                    json.dumps({
                        "method": "2dts",
                        "checkpoint_sha256": ckpt_good,
                        "gpu_adapter": "RTX 4090",
                        "rhi": "Vulkan",
                        "requested_adapter_index": 0,
                        "launch_surface": "offscreen",
                        "frame_pacing": "engine_managed",
                    }),
                    encoding="utf-8",
                )
                (fps_dir.parents[1] / "complete.json").write_text(
                    json.dumps({"p50_fps": ue_fps_val, "p90_fps": ue_fps_val * 0.9, "fps_output": str(fps_dir)}),
                    encoding="utf-8",
                )
                for run_id in (1, 2, 3):
                    (out_dir / f"unity_{mode}_engine" / f"runtime_profile_run_0{run_id}.json").write_text(
                        json.dumps({
                            "load_to_ready_ms": 100.0,
                            "asset_bytes": 1024,
                            "views": [{"engine_frame_samples_ms": [u_ms, u_ms], "cpu_frame_samples_ms": [u_ms], "gpu_frame_samples_ms": [u_ms]}],
                        }),
                        encoding="utf-8",
                    )

            orig_loader = summarize_unreal_comparison.load_cli_config
            orig_outdir = summarize_unreal_comparison.output_dir
            try:
                summarize_unreal_comparison.load_cli_config = lambda _p: SimpleNamespace()
                summarize_unreal_comparison.output_dir = lambda _c: str(out_dir)
                paired, skipped = summarize_unreal_comparison.collect_paired_rows([root])
                means = summarize_unreal_comparison.summarize_means(paired)
            finally:
                summarize_unreal_comparison.load_cli_config = orig_loader
                summarize_unreal_comparison.output_dir = orig_outdir

            self.assertEqual(len(skipped), 1)
            self.assertEqual(len(paired), 1)
            self.assertAlmostEqual(paired[0]["ue_psnr_custom_minus_standard"], 20.0)
            self.assertAlmostEqual(paired[0]["unity_psnr_custom_minus_standard"], 19.5)
            self.assertAlmostEqual(paired[0]["psnr_gap_ue_minus_unity"], 0.5)
            self.assertAlmostEqual(paired[0]["ue_standard_offscreen_p50_fps"], 500.0)
            self.assertAlmostEqual(paired[0]["ue_custom_offscreen_p50_fps"], 250.0)
            self.assertAlmostEqual(paired[0]["ue_custom_vs_standard_fps_ratio"], 0.5)
            self.assertAlmostEqual(paired[0]["unity_standard_p50_fps"], 1000.0)
            self.assertAlmostEqual(paired[0]["unity_custom_p50_fps"], 250.0)
            self.assertAlmostEqual(means[0]["ue_custom_offscreen_p50_fps_mean"], 250.0)
            self.assertAlmostEqual(means[0]["unity_custom_p50_fps_mean"], 250.0)
            md = summarize_unreal_comparison.format_markdown(paired, means)
            self.assertIn("UE Cst FPS", md)
            self.assertIn("250.0", md)

    def test_variant_config_and_checkpoint_resolution(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            staging = Path(tmp)
            path, cfg = batch_deployment.load_scene_config("2dts-opaque", "mipnerf360", "bonsai", staging)
            self.assertTrue(path.is_file())
            self.assertEqual(cfg["output"]["dir"], "outputs/2dts-opaque/mipnerf360/bonsai")
            self.assertEqual(cfg["adapter"]["render_params"]["ste_threshold"], 0.3)
            opaque_cfg = summarize_unreal_comparison._load_method_config("2dts-opaque", "mipnerf360", "bonsai")
            self.assertEqual(opaque_cfg["output"]["dir"], "outputs/2dts-opaque/mipnerf360/bonsai")
            ge_cfg = summarize_unreal_comparison._load_method_config("triangle-splatting-game-engine", "mipnerf360", "bicycle")
            self.assertEqual(ge_cfg["output"]["dir"], "outputs/triangle-splatting-game-engine/mipnerf360/bicycle")
            self.assertEqual(cfg["adapter"]["render_params"]["sort_level"], 2)

            path_ge, cfg_ge = batch_deployment.load_scene_config(
                "triangle-splatting-game-engine", "tandt", "truck", staging
            )
            self.assertTrue(path_ge.is_file())
            self.assertEqual(cfg_ge["output"]["dir"], "outputs/triangle-splatting-game-engine/tandt/truck")

    def test_input_validation_accepts_2dts_opaque_solid_contract(self) -> None:
        import numpy as np

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            model_dir = root / "model.triasset"
            buf = model_dir / "buffers"
            buf.mkdir(parents=True)
            np.zeros((9, 3), dtype="<f4").tofile(buf / "positions.bin")
            np.arange(9, dtype="<i4").tofile(buf / "indices.bin")
            np.full((3, 1), 10.0, dtype="<f4").tofile(buf / "opacity_logits.bin")
            np.zeros((3, 1, 3), dtype="<f4").tofile(buf / "sh_dc.bin")
            np.zeros((3, 15, 3), dtype="<f4").tofile(buf / "sh_rest.bin")

            ckpt_sha = "c" * 64
            manifest = {
                "method": "2dts",
                "source": {"checkpoint_sha256": ckpt_sha},
                "rendering": {
                    "primitive_count": 3,
                    "source_primitive_count": 5,
                    "active_sh_degree": 3,
                    "gamma": 50.0,
                    "terminal_solid_eligible": True,
                },
                "buffers": {
                    "positions": {"file": "buffers/positions.bin", "dtype": "float32", "shape": [9, 3]},
                    "indices": {"file": "buffers/indices.bin", "dtype": "int32", "shape": [3, 3]},
                    "opacity_logits": {"file": "buffers/opacity_logits.bin", "dtype": "float32", "shape": [3, 1]},
                    "sh_dc": {"file": "buffers/sh_dc.bin", "dtype": "float32", "shape": [3, 1, 3]},
                    "sh_rest": {"file": "buffers/sh_rest.bin", "dtype": "float32", "shape": [3, 15, 3]},
                },
            }
            (model_dir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

            view = root / "views/00000_v"
            view.mkdir(parents=True)
            np.save(view / "native_rgb.npy", np.zeros((4, 4, 3), dtype=np.float32))
            np.save(view / "native_alpha.npy", np.ones((4, 4), dtype=np.float32))
            (view / "native_rgb.png").write_bytes(b"png")
            (view / "gt.png").write_bytes(b"gt")

            rel_model = "../../model.triasset/manifest.json"
            eye = np.eye(4).tolist()
            files_sha = {
                name: input_validation.sha256(view / name)
                for name in ("native_rgb.npy", "native_alpha.npy", "native_rgb.png", "gt.png")
            }
            files_sha[rel_model] = input_validation.sha256(model_dir / "manifest.json")
            for p in buf.iterdir():
                files_sha[f"../../model.triasset/buffers/{p.name}"] = input_validation.sha256(p)

            ref = {
                "schema_version": 1,
                "method": "2dts",
                "view": "v",
                "checkpoint_sha256": ckpt_sha,
                "triangle_count": 3,
                "model": rel_model,
                "active_sh_degree": 3,
                "width": 4,
                "height": 4,
                "world_view_transform": eye,
                "full_proj_transform": eye,
                "projection_matrix": eye,
                "camera_center": [0.0, 0.0, 0.0],
                "background_rgb": [1.0, 1.0, 1.0],
                "native_runtime": {
                    "sort_level": 2,
                    "vertex_color": False,
                    "render_scaling": 1,
                    "primitive_count": 5,
                    "active_sh_degree": 3,
                    "gamma": 50.0,
                    "gamma_rescale": True,
                    "gamma_vertex_rescale": 0.9986786466164471,
                    "opacity_floor": 0.0,
                    "ste_threshold": 0.3,
                    "tan_fovx": 0.5,
                    "tan_fovy": 0.5,
                    "alpha_upper_bound": 0.99,
                    "gaussian_cutoff": 1.0 / 255.0,
                    "transmittance_cutoff": 1e-4,
                },
                "files_sha256": files_sha,
            }
            (view / "reference.json").write_text(json.dumps(ref), encoding="utf-8")
            validated = input_validation.validate_inputs(view, package_root=root)
            self.assertEqual(validated["triangle_count"], 3)

    def test_validate_diffsoup_flipped_output_allowed_only_for_batch(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            model_dir = root / "model.triasset"
            buf = model_dir / "buffers"
            buf.mkdir(parents=True)
            ckpt_sha = "f" * 64

            def write_bin(name: str, arr: np.ndarray) -> dict:
                p = buf / f"{name}.bin"
                arr.astype("<i4" if arr.dtype == np.int32 else "<f4", copy=False).tofile(p)
                return {"file": f"buffers/{name}.bin", "dtype": "int32" if arr.dtype == np.int32 else "float32", "shape": list(arr.shape)}

            buffers = {
                "positions": write_bin("positions", np.zeros((3, 3), dtype=np.float32)),
                "indices": write_bin("indices", np.array([[0, 1, 2]], dtype=np.int32)),
                "features": write_bin("features", np.zeros((1, 3, 7), dtype=np.float32)),
                "alpha": write_bin("alpha", np.ones((1, 3, 1), dtype=np.float32)),
                "mlp0_w": write_bin("mlp0_w", np.zeros((16, 16), dtype=np.float32)),
                "mlp0_b": write_bin("mlp0_b", np.zeros((16,), dtype=np.float32)),
                "mlp2_w": write_bin("mlp2_w", np.zeros((16, 16), dtype=np.float32)),
                "mlp2_b": write_bin("mlp2_b", np.zeros((16,), dtype=np.float32)),
                "mlp4_w": write_bin("mlp4_w", np.zeros((3, 16), dtype=np.float32)),
                "mlp4_b": write_bin("mlp4_b", np.zeros((3,), dtype=np.float32)),
            }
            manifest = {
                "method": "diffsoup",
                "source": {"checkpoint_sha256": ckpt_sha},
                "rendering": {
                    "primitive_count": 1,
                    "rmax": 0,
                    "feature_dim": 7,
                    "color_mlp_buffers": {
                        "mlp.0.weight": "mlp0_w",
                        "mlp.0.bias": "mlp0_b",
                        "mlp.2.weight": "mlp2_w",
                        "mlp.2.bias": "mlp2_b",
                        "mlp.4.weight": "mlp4_w",
                        "mlp.4.bias": "mlp4_b",
                    },
                },
                "buffers": buffers,
            }
            (model_dir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

            view = root / "views/00000_r_0"
            view.mkdir(parents=True)
            np.save(view / "native_rgb.npy", np.zeros((4, 4, 3), dtype=np.float32))
            np.save(view / "native_alpha.npy", np.ones((4, 4), dtype=np.float32))
            raster = np.zeros((4, 4, 4), dtype=np.float32)
            raster[..., 3] = 1.0
            np.save(view / "native_raster.npy", raster)
            np.save(view / "native_mlp_input.npy", np.zeros((4, 4, 16), dtype=np.float32))
            (view / "native_rgb.png").write_bytes(b"png")
            (view / "gt.png").write_bytes(b"gt")

            rel_model = "../../model.triasset/manifest.json"
            files_sha = {
                name: input_validation.sha256(view / name)
                for name in ("native_rgb.npy", "native_alpha.npy", "native_raster.npy", "native_mlp_input.npy", "native_rgb.png", "gt.png")
            }
            files_sha[rel_model] = input_validation.sha256(model_dir / "manifest.json")
            for p in buf.iterdir():
                files_sha[f"../../model.triasset/buffers/{p.name}"] = input_validation.sha256(p)

            eye = np.eye(4).tolist()
            ref = {
                "schema_version": 1,
                "method": "diffsoup",
                "view": "r_0",
                "checkpoint_sha256": ckpt_sha,
                "model": rel_model,
                "triangle_count": 1,
                "width": 4,
                "height": 4,
                "mvp": eye,
                "mvp_inverse": eye,
                "world_to_camera": eye,
                "background_rgb": [1.0, 1.0, 1.0],
                "native_runtime": {
                    "primitive_count": 1,
                    "vertex_count": 3,
                    "level": 0,
                    "feature_dim": 7,
                    "stochastic": False,
                    "output_y_flipped": True,
                    "alpha_threshold": 0.5,
                    "mlp_input_dim": 16,
                    "background_rgb": [1.0, 1.0, 1.0],
                    "color_mlp_layers": [
                        {"name": "mlp.0", "type": "Linear", "input_dim": 16, "output_dim": 16, "weight_buffer": "mlp0_w", "bias_buffer": "mlp0_b"},
                        {"name": "mlp.1", "type": "ReLU"},
                        {"name": "mlp.2", "type": "Linear", "input_dim": 16, "output_dim": 16, "weight_buffer": "mlp2_w", "bias_buffer": "mlp2_b"},
                        {"name": "mlp.3", "type": "ReLU"},
                        {"name": "mlp.4", "type": "Linear", "input_dim": 16, "output_dim": 3, "weight_buffer": "mlp4_w", "bias_buffer": "mlp4_b"},
                        {"name": "mlp.5", "type": "Sigmoid"},
                    ],
                },
                "reference_checks": {"reference_buffers_from_same_eval_pass": True},
                "files_sha256": files_sha,
            }
            (view / "reference.json").write_text(json.dumps(ref), encoding="utf-8")
            (root / "batch.json").write_text(json.dumps({
                "schema_version": 1,
                "method": "diffsoup",
                "checkpoint_sha256": ckpt_sha,
                "model": "model.triasset/manifest.json",
                "view_count": 1,
                "views": [{"index": 0, "view": "r_0", "directory": "views/00000_r_0", "reference_sha256": input_validation.sha256(view / "reference.json")}],
            }), encoding="utf-8")

            with self.assertRaisesRegex(ValueError, "unflipped"):
                input_validation.validate_inputs(view, package_root=root)
            refs = input_validation.validate_batch(root)
            self.assertEqual(len(refs), 1)
            self.assertTrue(refs[0][1]["native_runtime"]["output_y_flipped"])

    def test_collect_ue_rows_skips_stale_checkpoints_and_pairs_engine_fps(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "campaign"
            out_dir = Path(tmp) / "ms_out"
            view_names = ["000001", "000002", "000003"]
            resolution = [1280, 720]
            ckpt = out_dir / "ckpt/point_cloud/iteration_30000/point_cloud_state_dict.pt"
            ckpt.parent.mkdir(parents=True)
            ckpt.write_bytes(b"new-ckpt")
            new_sha = _sha256_bytes(b"new-ckpt")
            old_sha = _sha256_bytes(b"old-ckpt")

            (out_dir / "metrics.json").write_text(
                json.dumps({
                    "inference_fps": 73.1,
                    "primitive_count": 1000,
                    "aggregate": {"psnr_mean": 22.44, "ssim_mean": 0.80, "lpips_mean": 0.27},
                }),
                encoding="utf-8",
            )

            def write_quality(stage_key: str, mode: str, csha: str, ue_psnr: float, extra: dict | None = None):
                stage = root / "tandt/truck/mesh-splatting/asset" / mode / "quality" / stage_key
                cap = stage / "attempt-1/ts/run_01/capture"
                cap.mkdir(parents=True)
                (cap / "continuous_result.json").write_text(
                    json.dumps({
                        "method": "mesh-splatting",
                        "checkpoint_sha256": csha,
                        "color_msaa_samples": 2,
                        "depth_msaa_samples": 2,
                        "width": resolution[0],
                        "height": resolution[1],
                        "views": [{"view": name} for name in view_names],
                    }),
                    encoding="utf-8",
                )
                payload = {
                    "ue_psnr": ue_psnr,
                    "ue_ssim": 0.80,
                    "ue_lpips_vgg": 0.27,
                    "ue_vs_cuda_psnr": 43.1,
                    "views": len(view_names),
                    "quality_output": str(cap.parents[1]),
                }
                if extra:
                    payload.update(extra)
                (stage / "complete.json").write_text(json.dumps(payload), encoding="utf-8")

            def write_fps(stage_key: str, mode: str, csha: str, pacing: str, fps: float, mtime: float,
                          *, views: list[str] | None = None, size: list[int] | None = None):
                stage = root / "tandt/truck/mesh-splatting/asset" / mode / "fps" / stage_key
                fps_dir = stage / "attempt-1/ts"
                fps_dir.mkdir(parents=True)
                (fps_dir / "benchmark_summary.json").write_text(
                    json.dumps({
                        "method": "mesh-splatting",
                        "checkpoint_sha256": csha,
                        "gpu_adapter": "NVIDIA GeForce RTX 4090",
                        "rhi": "Vulkan",
                        "requested_adapter_index": 0,
                        "launch_surface": "offscreen",
                        "frame_pacing": pacing,
                        "views": view_names if views is None else views,
                        "resolution": resolution if size is None else size,
                    }),
                    encoding="utf-8",
                )
                done = stage / "complete.json"
                done.write_text(json.dumps({"p50_fps": fps, "p90_fps": fps * 0.9, "fps_output": str(fps_dir)}), encoding="utf-8")
                os.utime(done, (mtime, mtime))

            # Stale quality capture should be rejected even without Unity comparison
            write_quality("old_s", "standard", old_sha, 16.0)
            write_quality("old_c", "custom", old_sha, 17.8)
            # Active checkpoint quality without Unity captures
            write_quality("new_s", "standard", new_sha, 20.1)
            write_quality("new_c", "custom", new_sha, 22.4)
            # Prefer engine_managed over newer bounded pacing
            write_fps("eng_s", "standard", new_sha, "engine_managed", 511.9, 1000)
            write_fps("eng_c", "custom", new_sha, "engine_managed", 210.4, 1000)
            write_fps("bnd_s", "standard", new_sha, "bounded_gpu_completion", 120.0, 2000)
            write_fps("bnd_c", "custom", new_sha, "bounded_gpu_completion", 110.0, 2000)
            for mode in ("standard", "custom"):
                write_fps("wrong_views", mode, new_sha, "engine_managed", 900.0, 3000,
                          views=["000001", "000004", "000003"])
                write_fps("wrong_size", mode, new_sha, "engine_managed", 900.0, 4000,
                          size=[640, 360])

            orig_loader = summarize_unreal_comparison.load_cli_config
            orig_outdir = summarize_unreal_comparison.output_dir
            try:
                summarize_unreal_comparison.load_cli_config = lambda _p: SimpleNamespace()
                summarize_unreal_comparison.output_dir = lambda _c: str(out_dir)
                paired, _ = summarize_unreal_comparison.collect_paired_rows([root])
                ue_rows, ue_skipped = summarize_unreal_comparison.collect_ue_rows([root])
                ue_means = summarize_unreal_comparison.summarize_ue_means(ue_rows)
            finally:
                summarize_unreal_comparison.load_cli_config = orig_loader
                summarize_unreal_comparison.output_dir = orig_outdir

            self.assertEqual(paired, [])
            self.assertEqual(len(ue_skipped), 2)
            self.assertEqual(len(ue_rows), 1)
            row = ue_rows[0]
            self.assertEqual(row["checkpoint_sha256"], new_sha)
            self.assertEqual(row["unity_status"], "pending_unity_re_eval")
            self.assertAlmostEqual(row["ue_custom_psnr"], 22.4)
            self.assertAlmostEqual(row["native_psnr"], 22.44)
            self.assertAlmostEqual(row["ue_standard_offscreen_p50_fps"], 511.9)
            self.assertAlmostEqual(row["ue_custom_offscreen_p50_fps"], 210.4)
            self.assertEqual(row["ue_fps_frame_pacing"], "engine_managed")
            self.assertEqual(len(ue_means), 2)  # tandt + ALL
            md = summarize_unreal_comparison.format_ue_markdown(ue_rows, ue_means)
            self.assertIn("pending_unity_re_eval", md)
            self.assertIn("210.4", md)

            # Now stage Unity quality captures without FPS profiles and verify fallback pairing
            self._write_unity_dir(out_dir, "standard", "mesh-splatting", new_sha, out_dir / "n")
            self._write_unity_dir(out_dir, "custom", "mesh-splatting", new_sha, out_dir / "n")
            for mode, u_psnr in (("standard", 20.0), ("custom", 22.3)):
                (out_dir / f"unity_{mode}_engine" / "metrics_summary.json").write_text(
                    json.dumps({
                        "test": {"count": len(view_names), "psnr": u_psnr, "ssim": 0.80, "lpips_vgg": 0.27},
                        "per_view": [{"key": name} for name in view_names],
                    }),
                    encoding="utf-8",
                )

            try:
                summarize_unreal_comparison.load_cli_config = lambda _p: SimpleNamespace()
                summarize_unreal_comparison.output_dir = lambda _c: str(out_dir)
                paired_fb, _ = summarize_unreal_comparison.collect_paired_rows([root])
                ue_rows_fb, _ = summarize_unreal_comparison.collect_ue_rows([root])
            finally:
                summarize_unreal_comparison.load_cli_config = orig_loader
                summarize_unreal_comparison.output_dir = orig_outdir

            self.assertEqual(len(paired_fb), 1)
            self.assertAlmostEqual(paired_fb[0]["unity_custom_psnr"], 22.3)
            self.assertAlmostEqual(paired_fb[0]["unity_psnr_custom_minus_standard"], 2.3)
            self.assertEqual(paired_fb[0]["unity_custom_p50_fps"], "")
            self.assertEqual(ue_rows_fb[0]["unity_status"], "paired_quality_fps_pending")


if __name__ == "__main__":
    unittest.main()
