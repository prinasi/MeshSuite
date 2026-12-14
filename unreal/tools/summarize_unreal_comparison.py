"""Aggregate verified UE vs Unity deployment pairs across one or more campaign roots."""

from __future__ import annotations

import argparse
import csv
import hashlib
import math
from pathlib import Path
from statistics import mean
import sys

TOOLS = Path(__file__).resolve().parent
REPO = TOOLS.parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(TOOLS))

from batch_deployment import _iteration_sort_key, checkpoint_candidates  # noqa: E402
from input_validation import load_json, sha256  # noqa: E402
from msbench.cli.config import load_cli_config, output_dir  # noqa: E402
from msbench.core.config import Config, _load_config, finalize_config, merge_dicts  # noqa: E402
from msbench.methods import METHOD_VARIANTS, scene_config_inputs  # noqa: E402
from tools.format_unity_metrics_report import read_profiles  # noqa: E402
from tools.run_unity_triasset_player_profile import validate_profile  # noqa: E402

QUALITY_METRICS = ("psnr", "ssim", "lpips_vgg")
DEFAULT_ROOTS = [
    REPO / "outputs/unreal_benchmark",
    REPO / "outputs/unreal_dataset_pilot",
    REPO / "outputs/unreal_method_pilot",
    REPO / "outputs/unreal_campaign",
    REPO / "outputs/unreal_campaign_g0",
    REPO / "outputs/unreal_campaign_g1",
    REPO / "outputs/unreal_meshsplatting_v2_g0",
    REPO / "outputs/unreal_meshsplatting_v2_g1",
    REPO / "outputs/unreal_fps_5methods_g0",
    REPO / "outputs/unreal_fps_5methods_g1",
]
PAIRED_COLUMNS = [
    "dataset",
    "scene",
    "method",
    "views",
    "unity_standard_psnr",
    "unity_custom_psnr",
    "unity_psnr_custom_minus_standard",
    "ue_standard_psnr",
    "ue_custom_psnr",
    "ue_psnr_custom_minus_standard",
    "psnr_gap_ue_minus_unity",
    "unity_standard_ssim",
    "unity_custom_ssim",
    "unity_ssim_custom_minus_standard",
    "ue_standard_ssim",
    "ue_custom_ssim",
    "ue_ssim_custom_minus_standard",
    "ssim_gap_ue_minus_unity",
    "unity_standard_lpips_vgg",
    "unity_custom_lpips_vgg",
    "unity_lpips_vgg_custom_minus_standard",
    "ue_standard_lpips_vgg",
    "ue_custom_lpips_vgg",
    "ue_lpips_vgg_custom_minus_standard",
    "lpips_vgg_gap_ue_minus_unity",
    "ue_standard_capture",
    "ue_custom_capture",
    "ue_fps_default_scene_rendering",
    "ue_standard_offscreen_p50_fps",
    "ue_custom_offscreen_p50_fps",
    "unity_standard_p50_fps",
    "unity_custom_p50_fps",
    "ue_custom_vs_standard_fps_ratio",
    "unity_custom_vs_standard_fps_ratio",
    "ue_vs_unity_standard_fps_ratio",
    "ue_vs_unity_custom_fps_ratio",
]
UE_COLUMNS = [
    "dataset",
    "scene",
    "method",
    "views",
    "checkpoint_sha256",
    "native_psnr",
    "native_ssim",
    "native_lpips_vgg",
    "native_fps",
    "primitive_count",
    "ue_standard_psnr",
    "ue_custom_psnr",
    "ue_psnr_custom_minus_standard",
    "ue_standard_vs_cuda_psnr",
    "ue_custom_vs_cuda_psnr",
    "ue_standard_ssim",
    "ue_custom_ssim",
    "ue_ssim_custom_minus_standard",
    "ue_standard_lpips_vgg",
    "ue_custom_lpips_vgg",
    "ue_lpips_vgg_custom_minus_standard",
    "ue_standard_offscreen_p50_fps",
    "ue_custom_offscreen_p50_fps",
    "ue_standard_offscreen_p90_fps",
    "ue_custom_offscreen_p90_fps",
    "ue_custom_vs_standard_fps_ratio",
    "ue_fps_rhi",
    "ue_fps_gpu_adapter",
    "ue_fps_requested_adapter_index",
    "ue_fps_launch_surface",
    "ue_fps_frame_pacing",
    "ue_fps_default_scene_rendering",
    "unity_status",
    "unity_standard_psnr",
    "unity_custom_psnr",
    "unity_standard_p50_fps",
    "unity_custom_p50_fps",
    "ue_standard_capture",
    "ue_custom_capture",
]


def _base_method(method: str) -> str:
    return METHOD_VARIANTS[method][0] if method in METHOD_VARIANTS else method


def _file_sha256(path: Path, cache: dict[str, str]) -> str:
    resolved = str(path.resolve())
    if resolved not in cache:
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            while chunk := stream.read(4 * 1024 * 1024):
                digest.update(chunk)
        cache[resolved] = digest.hexdigest()
    return cache[resolved]


def _current_checkpoint_sha256(
    method: str,
    dataset: str,
    scene: str,
    out_dir: Path,
    cache: dict[str, str],
) -> str | None:
    """Return the latest active checkpoint SHA256 on disk, or None in isolated test dirs."""
    key = f"ckpt::{method}::{out_dir.resolve()}"
    if key in cache:
        return cache[key] or None
    engine_method = _base_method(method)
    candidates = checkpoint_candidates(engine_method, out_dir)
    if not candidates and engine_method != method:
        canonical = REPO / "outputs" / method / dataset / scene
        if canonical.exists() and out_dir.resolve() == canonical.resolve():
            candidates = checkpoint_candidates(engine_method, REPO / "outputs" / engine_method / dataset / scene)
    if not candidates:
        cache[key] = ""
        return None
    latest = max(candidates, key=_iteration_sort_key)
    digest = _file_sha256(latest, cache)
    cache[key] = digest
    return digest


def _load_method_config(method: str, dataset: str, scene: str):
    inputs = scene_config_inputs(REPO / "configs", method, dataset, scene)
    if not inputs or not all(path.is_file() for path in inputs):
        return None
    if len(inputs) == 1:
        return load_cli_config(inputs[0])
    merged: dict = {}
    for path in inputs:
        merged = merge_dicts(merged, _load_config(path.resolve()))
    return Config(finalize_config(merged))


def _unity_protocol_valid(method: str, out_dir: Path, deployment: str, checkpoint_sha256: str) -> bool:
    engine_method = _base_method(method)
    unity_dir = out_dir / f"unity_{deployment}_engine"
    protocol_path = unity_dir / "msbench_run_protocol.json"
    settings_path = unity_dir / "capture_settings.json"
    if not protocol_path.is_file() or not settings_path.is_file():
        return False
    receipt = load_json(protocol_path)
    settings = load_json(settings_path)
    if (
        receipt.get("checkpoint_sha256") != checkpoint_sha256
        or receipt.get("method") != engine_method
        or receipt.get("renderer_condition") != f"{deployment}-engine"
        or settings.get("msaa_samples") != 2
    ):
        return False
    if engine_method == "diffsoup" and deployment == "standard":
        manifest = out_dir / "unity_baked/diffsoup.triasset/manifest.json"
        if not manifest.is_file() or receipt.get("asset_manifest_sha256") != sha256(manifest):
            return False
    return True


def _profile_views(view_names: list[str]) -> list[str]:
    last = len(view_names) - 1
    return [Path(view_names[i]).stem.casefold() for i in (0, round(last / 2), last)]


def _mesh_unity_profiles_valid(unity_dir: Path, checkpoint_sha: str, view_names: list[str], resolution: list[int]) -> bool:
    if len(view_names) < 3:
        return False
    capture = load_json(unity_dir / "msbench_run_protocol.json")
    manifest_sha = capture.get("asset_manifest_sha256")
    if not manifest_sha:
        return False
    expected_views = _profile_views(view_names)
    for run in range(1, 4):
        path = unity_dir / f"runtime_profile_run_{run:02d}.json"
        try:
            validate_profile(path, expected_views=3, expected_frames=180, newer_than=0,
                             require_gpu_timing=True, gpu_timing_min_fraction=0.5)
            payload = load_json(path)
            protocol = payload.get("run_protocol", {})
            profile = protocol.get("profile", {})
            views = payload["views"]
            if (
                protocol.get("checkpoint_sha256") != checkpoint_sha
                or protocol.get("asset_manifest_sha256") != manifest_sha
                or protocol.get("method") != capture.get("method")
                or protocol.get("renderer_condition") != capture.get("renderer_condition")
                or profile.get("runtime") != "standalone-player"
                or profile.get("batchmode") is not False
                or profile.get("run") != run
                or payload.get("run_id") != run
                or payload.get("frame_timing_available") is not True
                or [Path(view["image"]).stem.casefold() for view in views] != expected_views
                or any(
                    [view.get("width"), view.get("height")] != resolution
                    or view.get("warmup_frames") != 60
                    or view.get("timed_frames") != 180
                    or len(view.get("engine_frame_samples_ms", [])) != 180
                    or not all(math.isfinite(ms) and ms > 0 for ms in view["engine_frame_samples_ms"])
                    for view in views
                )
            ):
                return False
        except (RuntimeError, OSError, ValueError, TypeError, KeyError):
            return False
    return True


def _unity_fps(out_dir: Path, deployment: str, method: str, checkpoint_sha: str,
               view_names: list[str], resolution: list[int]) -> float | None:
    unity_dir = out_dir / f"unity_{deployment}_engine"
    if not (unity_dir / "runtime_profile_run_01.json").is_file():
        return None
    expected_runs = None
    if method == "mesh-splatting":
        if not _mesh_unity_profiles_valid(unity_dir, checkpoint_sha, view_names, resolution):
            return None
        expected_runs = 3
    profile = read_profiles(unity_dir, expected_runs)
    fps = profile.get("fps")
    return float(fps) if isinstance(fps, (int, float)) else None


def _load_unity_quality_fallback(out_dir: Path, deployment: str, view_names: list[str]) -> dict[str, float] | None:
    """Read paired Unity quality metrics from metrics_summary.json when UE run preceded Unity capture."""
    metrics_path = out_dir / f"unity_{deployment}_engine/metrics_summary.json"
    if not metrics_path.is_file():
        return None
    data = load_json(metrics_path)
    test = data.get("test")
    per_view = data.get("per_view", [])
    if not isinstance(test, dict) or not isinstance(per_view, list):
        return None
    if test.get("count") != len(view_names):
        return None
    if not all(isinstance(test.get(k), (int, float)) for k in ("psnr", "ssim", "lpips_vgg")):
        return None
    unity_views = [str(v.get("key") or Path(str(v.get("name", ""))).stem).lower() for v in per_view if isinstance(v, dict)]
    if unity_views != [str(v).lower() for v in view_names]:
        return None
    return {
        "unity_psnr": float(test["psnr"]),
        "unity_ssim": float(test["ssim"]),
        "unity_lpips_vgg": float(test["lpips_vgg"]),
    }


def _load_native_metrics(out_dir: Path) -> dict:
    metrics_path = out_dir / "metrics.json"
    if not metrics_path.is_file():
        return {}
    data = load_json(metrics_path)
    agg = data.get("aggregate", {}) if isinstance(data.get("aggregate"), dict) else {}
    return {
        "native_psnr": agg.get("psnr_mean", ""),
        "native_ssim": agg.get("ssim_mean", ""),
        "native_lpips_vgg": agg.get("lpips_mean", ""),
        "native_fps": data.get("inference_fps", ""),
        "primitive_count": data.get("primitive_count", ""),
    }


def _load_quality_receipt(
    done_path: Path,
    dataset: str,
    scene: str,
    method: str,
    deployment: str,
    *,
    require_unity: bool = True,
    ckpt_cache: dict[str, str] | None = None,
) -> dict | None:
    engine_method = _base_method(method)
    payload = dict(load_json(done_path))
    if require_unity and "unity_comparison_error" in payload:
        return None
    required = ("ue_psnr", "ue_ssim", "ue_lpips_vgg", "views", "quality_output")
    if not all(key in payload for key in required):
        return None
    capture_dir = Path(payload["quality_output"])
    continuous_path = capture_dir / "run_01/capture/continuous_result.json"
    if not continuous_path.is_file():
        return None
    continuous = load_json(continuous_path)
    if (
        continuous.get("method") != engine_method
        or continuous.get("color_msaa_samples") != 2
        or continuous.get("depth_msaa_samples") != 2
    ):
        return None
    view_names = [entry["view"] for entry in continuous.get("views", [])]
    if len(view_names) != payload["views"]:
        return None
    cfg = _load_method_config(method, dataset, scene)
    if cfg is None:
        return None
    out_dir = Path(output_dir(cfg))
    checkpoint_sha = continuous.get("checkpoint_sha256")
    if not checkpoint_sha:
        return None
    cache = ckpt_cache if ckpt_cache is not None else {}
    current_sha = _current_checkpoint_sha256(method, dataset, scene, out_dir, cache)
    if current_sha is not None and checkpoint_sha != current_sha:
        return None
    unity_valid = _unity_protocol_valid(method, out_dir, deployment, checkpoint_sha)
    if unity_valid and "unity_comparison_error" not in payload and not all(
        f"unity_{m}" in payload for m in QUALITY_METRICS
    ):
        fallback = _load_unity_quality_fallback(out_dir, deployment, view_names)
        if fallback:
            payload.update(fallback)
    has_unity_quality = unity_valid and "unity_comparison_error" not in payload and all(
        f"unity_{m}" in payload for m in QUALITY_METRICS
    )
    if require_unity and not has_unity_quality:
        return None
    resolution = [continuous.get("width"), continuous.get("height")]
    unity_fps = _unity_fps(out_dir, deployment, method, checkpoint_sha, view_names, resolution) if unity_valid else None
    return {
        "payload": payload,
        "checkpoint_sha256": checkpoint_sha,
        "view_names": view_names,
        "resolution": resolution,
        "out_dir": out_dir,
        "unity_valid": has_unity_quality,
        "unity_p50_fps": unity_fps,
        "mtime": done_path.stat().st_mtime,
    }


def _load_fps_receipt(done_path: Path, method: str) -> dict | None:
    engine_method = _base_method(method)
    payload = load_json(done_path)
    if "p50_fps" not in payload or "fps_output" not in payload:
        return None
    summary_path = Path(payload["fps_output"]) / "benchmark_summary.json"
    if not summary_path.is_file():
        return None
    summary = load_json(summary_path)
    if summary.get("method") != engine_method or not summary.get("checkpoint_sha256"):
        return None
    return {
        "p50_fps": payload["p50_fps"],
        "p90_fps": payload.get("p90_fps", ""),
        "checkpoint_sha256": summary["checkpoint_sha256"],
        "gpu_adapter": summary.get("gpu_adapter"),
        "rhi": summary.get("rhi"),
        "requested_adapter_index": summary.get("requested_adapter_index"),
        "launch_surface": summary.get("launch_surface"),
        "frame_pacing": summary.get("frame_pacing"),
        "default_scene_rendering": summary.get("default_scene_rendering"),
        "views": summary.get("views", []),
        "resolution": summary.get("resolution"),
        "mtime": done_path.stat().st_mtime,
    }


def _match_fps_pair(
    fps_candidates: dict[tuple[str, str, str, str, str], list[dict]],
    dataset: str,
    scene: str,
    method: str,
    quality: dict,
) -> tuple[dict, dict] | None:
    ckpt = quality["checkpoint_sha256"]
    expected_views = _profile_views(quality["view_names"]) if method == "mesh-splatting" else None
    std_fps = sorted(fps_candidates.get((dataset, scene, method, ckpt, "standard"), []), key=lambda x: x["mtime"])
    cst_fps = sorted(fps_candidates.get((dataset, scene, method, ckpt, "custom"), []), key=lambda x: x["mtime"])
    cond_keys = ("gpu_adapter", "rhi", "requested_adapter_index", "launch_surface", "frame_pacing",
                 "default_scene_rendering", "views", "resolution")
    for preferred_pacing in ("engine_managed", None):
        for sf in reversed(std_fps):
            if sf.get("launch_surface") != "offscreen":
                continue
            if preferred_pacing is not None and sf.get("frame_pacing") != preferred_pacing:
                continue
            if expected_views is not None and (
                [Path(view).stem.casefold() for view in sf["views"]] != expected_views
                or sf["resolution"] != quality["resolution"]
            ):
                continue
            for cf in reversed(cst_fps):
                if all(sf.get(k) == cf.get(k) for k in cond_keys):
                    return sf, cf
    return None


def _select_quality_pair(std_list: list[dict], cst_list: list[dict]) -> tuple[dict, dict] | None:
    for std in reversed(sorted(std_list, key=lambda x: x["mtime"])):
        for cst in reversed(sorted(cst_list, key=lambda x: x["mtime"])):
            if std["checkpoint_sha256"] == cst["checkpoint_sha256"] and std["view_names"] == cst["view_names"]:
                return std, cst
    return None


def _scan_campaign_roots(
    roots: list[Path],
    *,
    require_unity: bool,
    ckpt_cache: dict[str, str] | None = None,
) -> tuple[dict[tuple[str, str, str, str], list[dict]], dict[tuple[str, str, str, str, str], list[dict]], list[str]]:
    cache = ckpt_cache if ckpt_cache is not None else {}
    quality_candidates: dict[tuple[str, str, str, str], list[dict]] = {}
    fps_candidates: dict[tuple[str, str, str, str, str], list[dict]] = {}
    skipped: list[str] = []

    for root in roots:
        if not root.is_dir():
            continue
        for done in sorted(root.glob("*/*/*/*/*/quality/*/complete.json")):
            rel = done.relative_to(root)
            dataset, scene, method, _asset_key, deployment, _stage, _stage_key, _ = rel.parts
            if deployment not in ("standard", "custom"):
                continue
            entry = _load_quality_receipt(
                done,
                dataset,
                scene,
                method,
                deployment,
                require_unity=require_unity,
                ckpt_cache=cache,
            )
            if entry is None:
                skipped.append(str(done))
                continue
            quality_candidates.setdefault((dataset, scene, method, deployment), []).append(entry)

        for done in sorted(root.glob("*/*/*/*/*/fps/*/complete.json")):
            rel = done.relative_to(root)
            dataset, scene, method, _asset_key, deployment, _stage, _stage_key, _ = rel.parts
            if deployment not in ("standard", "custom"):
                continue
            entry = _load_fps_receipt(done, method)
            if entry is None:
                continue
            fps_candidates.setdefault((dataset, scene, method, entry["checkpoint_sha256"], deployment), []).append(entry)

    return quality_candidates, fps_candidates, skipped


def _fps_ratio(custom_fps: float | str, standard_fps: float | str) -> float | str:
    if isinstance(custom_fps, (int, float)) and isinstance(standard_fps, (int, float)) and standard_fps > 0:
        return custom_fps / standard_fps
    return ""


def collect_paired_rows(roots: list[Path], ckpt_cache: dict[str, str] | None = None) -> tuple[list[dict], list[str]]:
    """Scan campaign roots and return verified Standard/Custom UE+Unity pairs."""
    quality_candidates, fps_candidates, skipped = _scan_campaign_roots(
        roots, require_unity=True, ckpt_cache=ckpt_cache
    )
    paired: list[dict] = []
    keys = sorted({(d, s, m) for d, s, m, _ in quality_candidates})
    for dataset, scene, method in keys:
        best_pair = _select_quality_pair(
            quality_candidates.get((dataset, scene, method, "standard"), []),
            quality_candidates.get((dataset, scene, method, "custom"), []),
        )
        if best_pair is None:
            continue
        std, cst = best_pair
        sp, cp = std["payload"], cst["payload"]
        row = {
            "dataset": dataset,
            "scene": scene,
            "method": method,
            "views": sp["views"],
        }
        for metric in QUALITY_METRICS:
            u_std, u_cst = sp[f"unity_{metric}"], cp[f"unity_{metric}"]
            e_std, e_cst = sp[f"ue_{metric}"], cp[f"ue_{metric}"]
            u_diff = u_cst - u_std
            e_diff = e_cst - e_std
            row[f"unity_standard_{metric}"] = u_std
            row[f"unity_custom_{metric}"] = u_cst
            row[f"unity_{metric}_custom_minus_standard"] = u_diff
            row[f"ue_standard_{metric}"] = e_std
            row[f"ue_custom_{metric}"] = e_cst
            row[f"ue_{metric}_custom_minus_standard"] = e_diff
            row[f"{metric}_gap_ue_minus_unity"] = e_diff - u_diff
        row["ue_standard_capture"] = sp["quality_output"]
        row["ue_custom_capture"] = cp["quality_output"]

        fps_pair = _match_fps_pair(fps_candidates, dataset, scene, method, std)
        row["ue_fps_default_scene_rendering"] = fps_pair[0]["default_scene_rendering"] if fps_pair else ""
        ue_std_fps = fps_pair[0]["p50_fps"] if fps_pair else ""
        ue_cst_fps = fps_pair[1]["p50_fps"] if fps_pair else ""
        row["ue_standard_offscreen_p50_fps"] = ue_std_fps
        row["ue_custom_offscreen_p50_fps"] = ue_cst_fps
        row["unity_standard_p50_fps"] = std["unity_p50_fps"] if std["unity_p50_fps"] is not None else ""
        row["unity_custom_p50_fps"] = cst["unity_p50_fps"] if cst["unity_p50_fps"] is not None else ""
        row["ue_custom_vs_standard_fps_ratio"] = _fps_ratio(ue_cst_fps, ue_std_fps)
        row["unity_custom_vs_standard_fps_ratio"] = _fps_ratio(row["unity_custom_p50_fps"], row["unity_standard_p50_fps"])
        row["ue_vs_unity_standard_fps_ratio"] = _fps_ratio(ue_std_fps, row["unity_standard_p50_fps"])
        row["ue_vs_unity_custom_fps_ratio"] = _fps_ratio(ue_cst_fps, row["unity_custom_p50_fps"])
        paired.append(row)

    return paired, skipped


def collect_ue_rows(roots: list[Path], ckpt_cache: dict[str, str] | None = None) -> tuple[list[dict], list[str]]:
    """Scan campaign roots and return verified current-checkpoint UE deployments across all methods."""
    quality_candidates, fps_candidates, skipped = _scan_campaign_roots(
        roots, require_unity=False, ckpt_cache=ckpt_cache
    )
    rows: list[dict] = []
    keys = sorted({(d, s, m) for d, s, m, _ in quality_candidates})
    for dataset, scene, method in keys:
        best_pair = _select_quality_pair(
            quality_candidates.get((dataset, scene, method, "standard"), []),
            quality_candidates.get((dataset, scene, method, "custom"), []),
        )
        if best_pair is None:
            continue
        std, cst = best_pair
        sp, cp = std["payload"], cst["payload"]
        native = _load_native_metrics(std["out_dir"])
        fps_pair = _match_fps_pair(fps_candidates, dataset, scene, method, std)
        ue_std_fps = fps_pair[0]["p50_fps"] if fps_pair else ""
        ue_cst_fps = fps_pair[1]["p50_fps"] if fps_pair else ""
        unity_paired = (
            std["unity_valid"]
            and cst["unity_valid"]
            and "unity_psnr" in sp
            and "unity_psnr" in cp
            and "unity_comparison_error" not in sp
            and "unity_comparison_error" not in cp
        )
        unity_fps_ready = unity_paired and std["unity_p50_fps"] is not None and cst["unity_p50_fps"] is not None
        unity_status = "paired" if unity_fps_ready else ("paired_quality_fps_pending" if unity_paired else "pending_unity_re_eval")
        row: dict[str, object] = {
            "dataset": dataset,
            "scene": scene,
            "method": method,
            "views": sp["views"],
            "checkpoint_sha256": std["checkpoint_sha256"],
            "native_psnr": native.get("native_psnr", ""),
            "native_ssim": native.get("native_ssim", ""),
            "native_lpips_vgg": native.get("native_lpips_vgg", ""),
            "native_fps": native.get("native_fps", ""),
            "primitive_count": native.get("primitive_count", ""),
            "ue_standard_vs_cuda_psnr": sp.get("ue_vs_cuda_psnr", ""),
            "ue_custom_vs_cuda_psnr": cp.get("ue_vs_cuda_psnr", ""),
            "ue_standard_offscreen_p50_fps": ue_std_fps,
            "ue_custom_offscreen_p50_fps": ue_cst_fps,
            "ue_standard_offscreen_p90_fps": fps_pair[0].get("p90_fps", "") if fps_pair else "",
            "ue_custom_offscreen_p90_fps": fps_pair[1].get("p90_fps", "") if fps_pair else "",
            "ue_custom_vs_standard_fps_ratio": _fps_ratio(ue_cst_fps, ue_std_fps),
            "ue_fps_rhi": fps_pair[0].get("rhi", "") if fps_pair else "",
            "ue_fps_gpu_adapter": fps_pair[0].get("gpu_adapter", "") if fps_pair else "",
            "ue_fps_requested_adapter_index": fps_pair[0].get("requested_adapter_index", "") if fps_pair else "",
            "ue_fps_launch_surface": fps_pair[0].get("launch_surface", "") if fps_pair else "",
            "ue_fps_frame_pacing": fps_pair[0].get("frame_pacing", "") if fps_pair else "",
            "ue_fps_default_scene_rendering": fps_pair[0]["default_scene_rendering"] if fps_pair else "",
            "unity_status": unity_status,
            "unity_standard_psnr": sp["unity_psnr"] if unity_paired else "",
            "unity_custom_psnr": cp["unity_psnr"] if unity_paired else "",
            "unity_standard_p50_fps": std["unity_p50_fps"] if unity_paired and std["unity_p50_fps"] is not None else "",
            "unity_custom_p50_fps": cst["unity_p50_fps"] if unity_paired and cst["unity_p50_fps"] is not None else "",
            "ue_standard_capture": sp["quality_output"],
            "ue_custom_capture": cp["quality_output"],
        }
        for metric in QUALITY_METRICS:
            e_std, e_cst = sp[f"ue_{metric}"], cp[f"ue_{metric}"]
            row[f"ue_standard_{metric}"] = e_std
            row[f"ue_custom_{metric}"] = e_cst
            row[f"ue_{metric}_custom_minus_standard"] = e_cst - e_std
        rows.append(row)
    return rows, skipped


def _mean_numeric(items: list[dict], key: str) -> float | str:
    vals = [float(item[key]) for item in items if isinstance(item.get(key), (int, float))]
    return mean(vals) if vals else ""


def summarize_means(rows: list[dict]) -> list[dict]:
    """Compute macro means per (dataset, method) and per-method across datasets."""
    groups: dict[tuple[str, str], list[dict]] = {}
    for row in rows:
        groups.setdefault((row["dataset"], row["method"]), []).append(row)
        groups.setdefault(("ALL", row["method"]), []).append(row)
    summary: list[dict] = []
    for (dataset, method), items in sorted(groups.items(), key=lambda kv: (kv[0][0] == "ALL", kv[0][0], kv[0][1])):
        fps_items = [
            item
            for item in items
            if isinstance(item.get("ue_standard_offscreen_p50_fps"), (int, float))
            and isinstance(item.get("ue_custom_offscreen_p50_fps"), (int, float))
        ]
        unity_fps_items = [
            item
            for item in items
            if isinstance(item.get("unity_standard_p50_fps"), (int, float))
            and isinstance(item.get("unity_custom_p50_fps"), (int, float))
        ]
        entry: dict[str, object] = {
            "dataset": dataset,
            "method": method,
            "scenes": len(items),
            "total_views": sum(int(item["views"]) for item in items),
        }
        for metric in QUALITY_METRICS:
            entry[f"unity_{metric}_custom_minus_standard_mean"] = mean(
                item[f"unity_{metric}_custom_minus_standard"] for item in items
            )
            entry[f"ue_{metric}_custom_minus_standard_mean"] = mean(
                item[f"ue_{metric}_custom_minus_standard"] for item in items
            )
            entry[f"{metric}_gap_ue_minus_unity_mean"] = mean(
                item[f"{metric}_gap_ue_minus_unity"] for item in items
            )
        entry["fps_scenes"] = len(fps_items)
        entry["ue_standard_offscreen_p50_fps_mean"] = _mean_numeric(fps_items, "ue_standard_offscreen_p50_fps")
        entry["ue_custom_offscreen_p50_fps_mean"] = _mean_numeric(fps_items, "ue_custom_offscreen_p50_fps")
        entry["unity_fps_scenes"] = len(unity_fps_items)
        entry["unity_standard_p50_fps_mean"] = _mean_numeric(unity_fps_items, "unity_standard_p50_fps")
        entry["unity_custom_p50_fps_mean"] = _mean_numeric(unity_fps_items, "unity_custom_p50_fps")
        entry["ue_custom_vs_standard_fps_ratio"] = _fps_ratio(
            entry["ue_custom_offscreen_p50_fps_mean"], entry["ue_standard_offscreen_p50_fps_mean"]
        )
        entry["unity_custom_vs_standard_fps_ratio"] = _fps_ratio(
            entry["unity_custom_p50_fps_mean"], entry["unity_standard_p50_fps_mean"]
        )
        matched = [item for item in fps_items if item in unity_fps_items]
        entry["cross_engine_fps_scenes"] = len(matched)
        for deployment in ("standard", "custom"):
            entry[f"ue_vs_unity_{deployment}_fps_ratio"] = _fps_ratio(
                _mean_numeric(matched, f"ue_{deployment}_offscreen_p50_fps"),
                _mean_numeric(matched, f"unity_{deployment}_p50_fps"),
            )
        summary.append(entry)
    return summary


def summarize_ue_means(rows: list[dict]) -> list[dict]:
    """Compute macro means across all UE scenes per (dataset, method) and per-method."""
    groups: dict[tuple[str, str], list[dict]] = {}
    for row in rows:
        groups.setdefault((str(row["dataset"]), str(row["method"])), []).append(row)
        groups.setdefault(("ALL", str(row["method"])), []).append(row)
    summary: list[dict] = []
    for (dataset, method), items in sorted(groups.items(), key=lambda kv: (kv[0][0] == "ALL", kv[0][0], kv[0][1])):
        fps_items = [
            item
            for item in items
            if isinstance(item.get("ue_standard_offscreen_p50_fps"), (int, float))
            and isinstance(item.get("ue_custom_offscreen_p50_fps"), (int, float))
        ]
        summary.append({
            "dataset": dataset,
            "method": method,
            "scenes": len(items),
            "fps_scenes": len(fps_items),
            "total_views": sum(int(item["views"]) for item in items),
            "native_psnr_mean": _mean_numeric(items, "native_psnr"),
            "native_ssim_mean": _mean_numeric(items, "native_ssim"),
            "native_lpips_vgg_mean": _mean_numeric(items, "native_lpips_vgg"),
            "ue_standard_psnr_mean": _mean_numeric(items, "ue_standard_psnr"),
            "ue_custom_psnr_mean": _mean_numeric(items, "ue_custom_psnr"),
            "ue_psnr_custom_minus_standard_mean": _mean_numeric(items, "ue_psnr_custom_minus_standard"),
            "ue_custom_vs_cuda_psnr_mean": _mean_numeric(items, "ue_custom_vs_cuda_psnr"),
            "ue_standard_ssim_mean": _mean_numeric(items, "ue_standard_ssim"),
            "ue_custom_ssim_mean": _mean_numeric(items, "ue_custom_ssim"),
            "ue_standard_lpips_vgg_mean": _mean_numeric(items, "ue_standard_lpips_vgg"),
            "ue_custom_lpips_vgg_mean": _mean_numeric(items, "ue_custom_lpips_vgg"),
            "ue_standard_offscreen_p50_fps_mean": _mean_numeric(fps_items, "ue_standard_offscreen_p50_fps"),
            "ue_custom_offscreen_p50_fps_mean": _mean_numeric(fps_items, "ue_custom_offscreen_p50_fps"),
            "ue_custom_vs_standard_fps_ratio_mean": _mean_numeric(fps_items, "ue_custom_vs_standard_fps_ratio"),
            "unity_standard_p50_fps_mean": _mean_numeric(items, "unity_standard_p50_fps"),
            "unity_custom_p50_fps_mean": _mean_numeric(items, "unity_custom_p50_fps"),
        })
    return summary


def _fmt_num(val: object, spec: str = ".2f", empty: str = "-") -> str:
    return f"{float(val):{spec}}" if isinstance(val, (int, float)) else empty


def write_csv(path: Path, fieldnames: list[str], rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


def format_markdown(paired: list[dict], means: list[dict]) -> str:
    lines = [
        "# Unreal vs Unity Paired Deployment Summary",
        "",
        "## MeshSplatting FPS",
        "",
        "FPS uses the median wall frame time across three runs per scene. Dataset FPS is the scene mean. "
        "Ratios divide the corresponding mean FPS over scenes with both measurements. UE uses Vulkan offscreen "
        "and Unity uses the standalone Player with a desktop display.",
        "",
        "| Dataset | UE coverage | UE Std FPS | UE Cst FPS | UE Cst/Std | Unity coverage | Unity Std FPS | Unity Cst FPS | Unity Cst/Std | UE/Unity Std | UE/Unity Cst |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for m in means:
        if m["method"] != "mesh-splatting":
            continue
        lines.append(
            f"| {m['dataset']} | {m['fps_scenes']}/{m['scenes']} | "
            f"{_fmt_num(m['ue_standard_offscreen_p50_fps_mean'], '.1f')} | "
            f"{_fmt_num(m['ue_custom_offscreen_p50_fps_mean'], '.1f')} | "
            f"{_fmt_num(m['ue_custom_vs_standard_fps_ratio'], '.1%')} | "
            f"{m['unity_fps_scenes']}/{m['scenes']} | "
            f"{_fmt_num(m['unity_standard_p50_fps_mean'], '.1f')} | "
            f"{_fmt_num(m['unity_custom_p50_fps_mean'], '.1f')} | "
            f"{_fmt_num(m['unity_custom_vs_standard_fps_ratio'], '.1%')} | "
            f"{_fmt_num(m['ue_vs_unity_standard_fps_ratio'], '.1%')} | "
            f"{_fmt_num(m['ue_vs_unity_custom_fps_ratio'], '.1%')} |"
        )
    lines.extend([
        "",
        "## Per-Scene Pairs",
        "",
        "| Dataset | Scene | Method | Views | Unity ΔPSNR | UE ΔPSNR | UE−Unity PSNR | Unity ΔSSIM | UE ΔSSIM | UE−Unity SSIM | Unity ΔLPIPS | UE ΔLPIPS | UE−Unity LPIPS | UE Std FPS | UE Cst FPS | Unity Std FPS | Unity Cst FPS |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for r in paired:
        lines.append(
            f"| {r['dataset']} | {r['scene']} | {r['method']} | {r['views']} | "
            f"{r['unity_psnr_custom_minus_standard']:+.6f} | {r['ue_psnr_custom_minus_standard']:+.6f} | {r['psnr_gap_ue_minus_unity']:+.6f} | "
            f"{r['unity_ssim_custom_minus_standard']:+.6f} | {r['ue_ssim_custom_minus_standard']:+.6f} | {r['ssim_gap_ue_minus_unity']:+.6f} | "
            f"{r['unity_lpips_vgg_custom_minus_standard']:+.6f} | {r['ue_lpips_vgg_custom_minus_standard']:+.6f} | {r['lpips_vgg_gap_ue_minus_unity']:+.6f} | "
            f"{_fmt_num(r.get('ue_standard_offscreen_p50_fps'), '.1f')} | {_fmt_num(r.get('ue_custom_offscreen_p50_fps'), '.1f')} | "
            f"{_fmt_num(r.get('unity_standard_p50_fps'), '.1f')} | {_fmt_num(r.get('unity_custom_p50_fps'), '.1f')} |"
        )
    lines.extend([
        "",
        "## Macro Means by Dataset and Method",
        "",
        "| Dataset | Method | Scenes | Unity ΔPSNR | UE ΔPSNR | UE−Unity PSNR | UE−Unity SSIM | UE−Unity LPIPS | UE Std FPS | UE Cst FPS | Unity Std FPS | Unity Cst FPS |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for m in means:
        lines.append(
            f"| {m['dataset']} | {m['method']} | {m['scenes']} | "
            f"{m['unity_psnr_custom_minus_standard_mean']:+.6f} | {m['ue_psnr_custom_minus_standard_mean']:+.6f} | "
            f"{m['psnr_gap_ue_minus_unity_mean']:+.6f} | {m['ssim_gap_ue_minus_unity_mean']:+.6f} | {m['lpips_vgg_gap_ue_minus_unity_mean']:+.6f} | "
            f"{_fmt_num(m.get('ue_standard_offscreen_p50_fps_mean'), '.1f')} | {_fmt_num(m.get('ue_custom_offscreen_p50_fps_mean'), '.1f')} | "
            f"{_fmt_num(m.get('unity_standard_p50_fps_mean'), '.1f')} | {_fmt_num(m.get('unity_custom_p50_fps_mean'), '.1f')} |"
        )
    return "\n".join(lines) + "\n"


def format_ue_markdown(rows: list[dict], means: list[dict]) -> str:
    lines = [
        "# Unreal Engine Deployment Summary (All Methods)",
        "",
        "- UE FPS protocol: Vulkan offscreen, RTX 4090, engine-managed pacing (no forced 2-frame swapchain throttle), `rgba8_unorm`, 2x MSAA, `d24_unorm_s8`, views `[0, round((N-1)/2), N-1]`, 60 warmup + 180 timed frames x 3 runs, pooled P50 median -> `1000 / p50_ms`.",
        "",
        "## Macro Means by Dataset and Method",
        "",
        "| Dataset | Method | Scenes | Native PSNR | UE Std PSNR | UE Cst PSNR | UE Cst SSIM | UE Cst LPIPS | Cst vsCUDA | UE Std FPS | UE Cst FPS | Unity Cst FPS |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for m in means:
        lines.append(
            f"| {m['dataset']} | {m['method']} | {m['scenes']} | "
            f"{_fmt_num(m.get('native_psnr_mean'), '.4f')} | {_fmt_num(m.get('ue_standard_psnr_mean'), '.4f')} | {_fmt_num(m.get('ue_custom_psnr_mean'), '.4f')} | "
            f"{_fmt_num(m.get('ue_custom_ssim_mean'), '.4f')} | {_fmt_num(m.get('ue_custom_lpips_vgg_mean'), '.4f')} | "
            f"{_fmt_num(m.get('ue_custom_vs_cuda_psnr_mean'), '.2f')} | "
            f"{_fmt_num(m.get('ue_standard_offscreen_p50_fps_mean'), '.1f')} | {_fmt_num(m.get('ue_custom_offscreen_p50_fps_mean'), '.1f')} | "
            f"{_fmt_num(m.get('unity_custom_p50_fps_mean'), '.1f')} |"
        )
    lines.extend([
        "",
        "## Per-Scene UE Deployments",
        "",
        "| Dataset | Scene | Method | Views | Native PSNR | UE Std PSNR | UE Cst PSNR | UE Cst SSIM | UE Cst LPIPS | Cst vsCUDA | UE Std FPS | UE Cst FPS | Unity Status | Unity Cst FPS |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|",
    ])
    for r in rows:
        lines.append(
            f"| {r['dataset']} | {r['scene']} | {r['method']} | {r['views']} | "
            f"{_fmt_num(r.get('native_psnr'), '.4f')} | {_fmt_num(r.get('ue_standard_psnr'), '.4f')} | {_fmt_num(r.get('ue_custom_psnr'), '.4f')} | "
            f"{_fmt_num(r.get('ue_custom_ssim'), '.4f')} | {_fmt_num(r.get('ue_custom_lpips_vgg'), '.4f')} | "
            f"{_fmt_num(r.get('ue_custom_vs_cuda_psnr'), '.2f')} | "
            f"{_fmt_num(r.get('ue_standard_offscreen_p50_fps'), '.1f')} | {_fmt_num(r.get('ue_custom_offscreen_p50_fps'), '.1f')} | "
            f"{r['unity_status']} | {_fmt_num(r.get('unity_custom_p50_fps'), '.1f')} |"
        )
    return "\n".join(lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--roots",
        nargs="+",
        type=Path,
        default=DEFAULT_ROOTS,
    )
    parser.add_argument("--output-dir", type=Path, default=REPO / "outputs/unreal_comparison")
    args = parser.parse_args()

    roots = [r.resolve() for r in args.roots]
    ckpt_cache: dict[str, str] = {}
    paired, skipped = collect_paired_rows(roots, ckpt_cache=ckpt_cache)
    means = summarize_means(paired)
    ue_rows, ue_skipped = collect_ue_rows(roots, ckpt_cache=ckpt_cache)
    ue_means = summarize_ue_means(ue_rows)

    out_dir = args.output_dir.resolve()
    write_csv(out_dir / "paired_deployments.csv", PAIRED_COLUMNS, paired)
    mean_fields = list(means[0].keys()) if means else ["dataset", "method", "scenes", "total_views"]
    write_csv(out_dir / "paired_gap_means.csv", mean_fields, means)
    (out_dir / "paired_summary.md").write_text(format_markdown(paired, means), encoding="utf-8")

    write_csv(out_dir / "ue_deployments.csv", UE_COLUMNS, ue_rows)
    ue_mean_fields = list(ue_means[0].keys()) if ue_means else ["dataset", "method", "scenes", "total_views"]
    write_csv(out_dir / "ue_method_means.csv", ue_mean_fields, ue_means)
    (out_dir / "ue_summary.md").write_text(format_ue_markdown(ue_rows, ue_means), encoding="utf-8")

    print(
        f"Verified {len(paired)} paired deployments ({len(skipped)} skipped) and "
        f"{len(ue_rows)} UE deployments ({len(ue_skipped)} skipped) -> {out_dir}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
