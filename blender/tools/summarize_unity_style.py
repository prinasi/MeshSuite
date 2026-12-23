#!/usr/bin/env python3
"""Compute Blender extra metrics (vs native PSNR/SSIM, Asset MiB) and emit Unity-style + cross-engine tables."""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import statistics
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
if str(Path(__file__).resolve().parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent))

from mipnerf360_protocol import load_json

# Match tools/summarize_deployment_metrics.py ordering and display labels.
METHODS = {
    "triangle-splatting": "Triangle-Splatting",
    "triangle-splatting-game-engine": "Triangle-Splatting (game engine, train_game_engine.py)",
    "2dts": "2DTS",
    "2dts-opaque": "2DTS (opaque)",
    "diffsoup": "DiffSoup",
    "mesh-splatting": "MeshSplatting",
}
DATASETS = {
    "mipnerf360": "Mip-NeRF 360",
    "tandt": "Tanks & Temples",
    "nerf_synthetic": "NeRF-Synthetic",
}
SCENE_ORDER = {
    "mipnerf360": ["bicycle", "flowers", "garden", "stump", "treehill", "room", "counter", "kitchen", "bonsai"],
    "tandt": ["truck", "train"],
    "nerf_synthetic": ["chair", "drums", "ficus", "hotdog", "lego", "materials", "mic", "ship"],
}
CONDITIONS = {
    "standard": ("Std.", "standard engine deployment", "standard-engine"),
    "custom": ("Cust.", "custom engine deployment", "custom-engine"),
}
UNITY_COLUMNS = (
    ("PSNR", "psnr", 2),
    ("SSIM", "ssim", 3),
    ("LPIPS", "lpips_vgg", 3),
    ("FPS", "fps", 0),
    ("GPU P50 ms", "gpu_frame_p50_ms", 2),
    ("GPU P95 ms", "gpu_frame_p95_ms", 2),
    ("Alloc. MiB", "rendering_memory_mib", 1),
    ("Asset MiB", "asset_memory_mib", 1),
    ("Load ms", "load_to_ready_ms", 0),
    ("vs native PSNR", "de_facto_psnr", 2),
    ("Submit P50 ms", "submit_p50_ms", 2),
    ("Submit P90 ms", "submit_p90_ms", 2),
)
CSV_KEYS = (
    "psnr", "ssim", "lpips_vgg", "fps", "fps_metric",
    "viewport_p50_ms", "viewport_p90_ms", "wall_fps_including_view_drain",
    "offscreen_fps", "submit_p50_ms", "submit_p90_ms",
    "gpu_frame_p50_ms", "gpu_frame_p95_ms", "rendering_memory_mib",
    "asset_memory_mib", "load_to_ready_ms",
    "de_facto_psnr", "de_facto_ssim",
    "views", "primitive_count", "width", "height", "blender_version", "gpu_uuid",
)


def finite(value: Any) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def fmt(value: Any, digits: int) -> str:
    number = finite(value)
    if number is None:
        return "N/A"
    return f"{number:,.{digits}f}" if digits == 0 else f"{number:.{digits}f}"


def fmt_md(value: Any, digits: int) -> str:
    number = finite(value)
    if number is None:
        return "—"
    return f"{number:.{digits}f}"


def dir_bytes(path: Path) -> int:
    return sum(item.stat().st_size for item in path.rglob("*") if item.is_file())


def table(headers: list[str], rows: list[list[str]]) -> list[str]:
    widths = [max(len(headers[i]), *(len(row[i]) for row in rows)) for i in range(len(headers))]

    def line(cells: list[str]) -> str:
        return "| " + " | ".join(
            cell.ljust(widths[i]) if i == 0 else cell.rjust(widths[i]) for i, cell in enumerate(cells)
        ) + " |"

    return [line(headers), "|" + "|".join("-" * (width + 2) for width in widths) + "|", *map(line, rows)]


def asset_path_for(method: str, dataset: str, scene: str, mode: str, offscreen_root: Path) -> Path:
    base = REPO / "outputs" / method / dataset / scene
    if method == "diffsoup" and mode == "standard":
        return base / "unity_baked/diffsoup.triasset"
    native = base / "unity_native"
    if native.is_dir():
        matches = sorted(native.glob("*.triasset"))
        if matches:
            return matches[0]
    fallback = offscreen_root / dataset / scene / method / "exported" / f"{method}.triasset"
    if fallback.is_dir():
        return fallback
    raise FileNotFoundError(f"Missing TriAsset for {method}/{dataset}/{scene} ({mode})")


def compute_extras(args: argparse.Namespace) -> None:
    from tools.evaluate_deployment_images import image_index, native_gaussian_ssim, psnr, read_rgb

    with args.reference.open(newline="") as stream:
        references = list(csv.DictReader(stream))
    device = args.device
    results: dict[str, Any] = {
        "protocol": {
            "evaluator": "tools.evaluate_deployment_images (raw RGB [0,1], 11x11 sigma-1.5 Gaussian SSIM)",
            "device": device,
            "generated": datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds"),
        },
        "cases": {},
    }
    cache_path = args.extras
    if cache_path.is_file() and not args.overwrite_extras:
        existing = json.loads(cache_path.read_text(encoding="utf-8"))
        results["cases"].update(existing.get("cases", {}))

    for idx, row in enumerate(references, 1):
        dataset, scene, method = row["dataset"], row["scene"], row["method"]
        key = f"{dataset}/{scene}/{method}"
        if key in results["cases"] and not args.overwrite_extras:
            continue
        q_session_file = args.offscreen_root / dataset / scene / method / "quality/session.txt"
        if not q_session_file.is_file():
            raise FileNotFoundError(f"Missing quality session for {key}: {q_session_file}")
        q_session = Path(q_session_file.read_text().strip())
        native_dir = REPO / "outputs" / method / dataset / scene / "renders/test/renders"
        native_idx = image_index(native_dir)
        expected_views = int(row["views"])
        entry: dict[str, Any] = {}
        for mode in ("standard", "custom"):
            pred_dir = q_session / "quality" / mode
            pred_idx = image_index(pred_dir)
            if set(pred_idx) != set(native_idx) or len(pred_idx) != expected_views:
                raise ValueError(
                    f"Native view mismatch for {key} ({mode}): pred={len(pred_idx)} native={len(native_idx)} expected={expected_views}"
                )
            psnrs = []
            ssims = []
            for img_key in sorted(pred_idx):
                pred = read_rgb(pred_idx[img_key])
                ref = read_rgb(native_idx[img_key])
                if pred.shape != ref.shape:
                    raise ValueError(f"Shape mismatch for {key}/{mode}/{img_key}: {pred.shape} vs {ref.shape}")
                psnrs.append(psnr(pred, ref))
                ssims.append(native_gaussian_ssim(pred, ref, device=device))
            asset_dir = asset_path_for(method, dataset, scene, mode, args.offscreen_root)
            abytes = dir_bytes(asset_dir)
            entry[mode] = {
                "views": len(psnrs),
                "de_facto_psnr": statistics.fmean(psnrs),
                "de_facto_ssim": statistics.fmean(ssims),
                "asset_bytes": abytes,
                "asset_memory_mib": abytes / (1024.0 * 1024.0),
                "asset_path": str(asset_dir.relative_to(REPO)),
                "native_dir": str(native_dir.relative_to(REPO)),
            }
        results["cases"][key] = entry
        if idx % 10 == 0 or idx == len(references):
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            cache_path.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
            print(f"[{idx}/{len(references)}] computed extras ({key})", flush=True)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(f"Saved extras: {cache_path} ({len(results['cases'])} cases)", flush=True)


def load_case_data(
    ref_row: dict[str, str],
    offscreen_root: Path,
    viewport_root: Path | None,
    extras_cases: dict[str, Any],
) -> dict[str, dict[str, Any]]:
    dataset, scene, method = ref_row["dataset"], ref_row["scene"], ref_row["method"]
    case_key = f"{dataset}/{scene}/{method}"
    off_case = offscreen_root / dataset / scene / method
    vp_case = (viewport_root / dataset / scene / method) if viewport_root else None
    extra = extras_cases.get(case_key, {})

    out: dict[str, dict[str, Any]] = {}
    q_file = off_case / "quality/session.txt"
    q_receipt = None
    q_metrics: dict[str, Any] = {}
    if q_file.is_file():
        q_dir = Path(q_file.read_text().strip())
        q_receipt = load_json(q_dir / "quality/capture.json")
        for mode in ("standard", "custom"):
            q_metrics[mode] = load_json(q_dir / f"{mode}_metrics.json")["test"]

    off_fps: dict[str, dict[str, Any]] = {}
    off_meta: dict[str, Any] = {}
    off_f_file = off_case / "fps/session.txt"
    if off_f_file.is_file():
        off_dir = Path(off_f_file.read_text().strip())
        off_summary = load_json(off_dir / "benchmark_summary.json")
        off_meta = {
            "gpu_uuid": off_summary.get("nvidia_gpu_uuid", ""),
            "blender_version": off_summary.get("blender", ""),
            "renderer": off_summary.get("gpu_renderer", ""),
        }
        for stat in off_summary["summary"]:
            mode = stat["deployment"]
            trials = [load_json(off_dir / trial) for trial in off_summary["runs"][mode]]
            off_fps[mode] = {
                "offscreen_fps": stat.get("fps_including_drain"),
                "submit_p50_ms": statistics.median(t["submit_p50_ms"] for t in trials),
                "submit_p90_ms": statistics.median(t["submit_p90_ms"] for t in trials),
            }

    vp_fps: dict[str, dict[str, Any]] = {}
    vp_meta: dict[str, Any] = {}
    if vp_case is not None:
        vp_f_file = vp_case / "fps/session.txt"
        if vp_f_file.is_file():
            vp_dir = Path(vp_f_file.read_text().strip())
            vp_summary = load_json(vp_dir / "benchmark_summary.json")
            vp_meta = {
                "gpu_uuid": vp_summary.get("nvidia_gpu_uuid", ""),
                "blender_version": vp_summary.get("blender", ""),
                "renderer": vp_summary.get("gpu_renderer", ""),
            }
            for stat in vp_summary["summary"]:
                mode = stat["deployment"]
                vp_fps[mode] = {
                    "viewport_fps": stat.get("fps_viewport_p50"),
                    "viewport_p50_ms": stat.get("p50_ms"),
                    "viewport_p90_ms": stat.get("p90_ms"),
                    "wall_fps_including_view_drain": stat.get("wall_fps_including_view_drain"),
                }

    for mode in ("standard", "custom"):
        row: dict[str, Any] = {
            "dataset": dataset,
            "scene": scene,
            "method": method,
            "mode": mode,
            "views": int(ref_row["views"]),
            "gpu_frame_p50_ms": None,
            "gpu_frame_p95_ms": None,
            "rendering_memory_mib": None,
            "load_to_ready_ms": None,
        }
        if q_receipt is not None:
            row.update(
                psnr=q_metrics[mode]["psnr"],
                ssim=q_metrics[mode]["ssim"],
                lpips_vgg=q_metrics[mode]["lpips_vgg"],
                primitive_count=q_receipt["triangle_count"],
                width=q_receipt["resolution"][0],
                height=q_receipt["resolution"][1],
                blender_version=q_receipt["blender"],
            )
        if mode in off_fps:
            row.update(off_fps[mode])
            row.setdefault("blender_version", off_meta.get("blender_version"))
        if mode in vp_fps:
            row.update(vp_fps[mode])
            row["gpu_uuid"] = vp_meta.get("gpu_uuid", "")
            row["fps"] = vp_fps[mode]["viewport_fps"]
            row["fps_metric"] = "fps_viewport_p50"
        elif mode in off_fps:
            row["gpu_uuid"] = off_meta.get("gpu_uuid", "")
            row["fps"] = off_fps[mode]["offscreen_fps"]
            row["fps_metric"] = "fps_including_drain"
        if mode in extra:
            row["de_facto_psnr"] = extra[mode]["de_facto_psnr"]
            row["de_facto_ssim"] = extra[mode]["de_facto_ssim"]
            row["asset_memory_mib"] = extra[mode]["asset_memory_mib"]
        out[mode] = row
    return out


def macro_mean(rows: list[dict[str, Any]]) -> dict[str, Any]:
    mean_row: dict[str, Any] = {"views": sum(int(r.get("views") or 0) for r in rows)}
    keys = {k for r in rows for k in r} - {"dataset", "scene", "method", "mode", "views", "fps_metric", "blender_version", "gpu_uuid"}
    for key in keys:
        vals = [v for r in rows if (v := finite(r.get(key))) is not None]
        mean_row[key] = statistics.fmean(vals) if vals else None
    return mean_row


def write_unity_style_report(
    output_txt: Path,
    output_csv: Path,
    all_cases: dict[tuple[str, str, str], dict[str, dict[str, Any]]],
    *,
    title_mode: str,
    primary_fps_desc: str,
    source_desc: str,
) -> None:
    overview: list[list[str]] = []
    sections: list[str] = []
    csv_rows: list[dict[str, Any]] = []

    for method in METHODS:
        method_name = f"{METHODS[method]} [{method}]"
        for dataset in DATASETS:
            scenes = SCENE_ORDER[dataset]
            for mode in ("standard", "custom"):
                short, long_name, condition_id = CONDITIONS[mode]
                setting = f"{short} ({long_name})"
                if method == "diffsoup" and mode == "standard":
                    setting += ", baked RGBA texture atlas with alpha cutout"
                title = f"{method_name} | {setting} | {DATASETS[dataset]}"
                sections += ["", "=" * len(title), title, "=" * len(title)]
                present = [
                    all_cases[(dataset, s, method)][mode]
                    for s in scenes
                    if (dataset, s, method) in all_cases and finite(all_cases[(dataset, s, method)][mode].get("psnr")) is not None
                ]
                fps_done = sum(finite(r.get("fps")) is not None for r in present)
                missing = [
                    s for s in scenes
                    if (dataset, s, method) not in all_cases or finite(all_cases[(dataset, s, method)][mode].get("psnr")) is None
                ]
                status = "complete" if (not missing and fps_done == len(scenes)) else (
                    f"INCOMPLETE (q={len(present)}/{len(scenes)}, fps={fps_done}/{len(scenes)})"
                )
                sections.append(f"source: {source_desc}")
                table_rows = [
                    [r["scene"], *(fmt(r.get(k), d) for _, k, d in UNITY_COLUMNS)]
                    for r in present
                ]
                agg = macro_mean(present)
                table_rows.append([f"Mean ({len(present)}/{len(scenes)})", *(fmt(agg.get(k), d) for _, k, d in UNITY_COLUMNS)])
                sections += table(["Scene", *(h for h, _, _ in UNITY_COLUMNS)], table_rows)
                overview.append([method, short, dataset, f"{len(present)}/{len(scenes)}", *(fmt(agg.get(k), d) for _, k, d in UNITY_COLUMNS), status])
                for r in [*present, {**agg, "scene": "MEAN", "method": method, "dataset": dataset, "mode": mode}]:
                    csv_rows.append({
                        "method": method, "setting": short, "condition": condition_id,
                        "dataset": dataset, "scene": r["scene"],
                        **{k: r.get(k) for k in CSV_KEYS},
                    })

    protocol = [
        f"MeshSuite engine deployment metrics (Blender 5.3.1, {title_mode})",
        f"Generated: {datetime.now(timezone.utc).astimezone().isoformat(timespec='seconds')}",
        f"Sources: {source_desc}",
        "",
        "Protocol (aligned with tools/summarize_deployment_metrics.py):",
        "- Std. = standard engine deployment: conventional opaque vertex-colored mesh (RGBA8 UNORM);",
        "  DiffSoup Std. is the same-checkpoint training-view baked RGBA texture atlas with alpha cutout.",
        "- Cust. = custom engine deployment: method-specific Blender Vulkan shader path (Vertex SH +",
        "  contiguous storage buffers; 4x area-resolved SSAA for MeshSplatting; fragment ColorMLP for DiffSoup;",
        "  terminal-solid depth-buffered pass for 2dts-opaque).",
        "- Blender uses Vulkan, single sampling (MSAA=1) and D32F+S8. UE and Unity used 2x MSAA.",
        "- PSNR/SSIM/LPIPS: held-out test views vs retained UE GT (raw RGB [0,1], 11x11 Gaussian SSIM,",
        "  full-frame LPIPS-VGG). vs native PSNR: Blender frames vs each method's de facto (CUDA) renders.",
        f"- FPS: {primary_fps_desc}",
        "- GPU P50/P95 ms, Alloc. MiB, Load ms: N/A (not instrumented by Blender's Python GPU path).",
        "- Submit P50/P90 ms: median CPU submission frame time from Blender offscreen timing runs (shown as supplement).",
        "- Asset MiB: serialized TriAsset directory bytes (DiffSoup Std. uses unity_baked; DiffSoup Cust. and",
        "  all other variants use unity_native, matching Unity's table).",
        "- Mean rows: macro mean of per-scene values (FPS is the mean of per-scene FPS).",
        "- Rounding: PSNR 2 dp, SSIM/LPIPS 3 dp, FPS integer, ms 2 dp, MiB 1 dp; means computed from unrounded values.",
        "",
    ]
    head = ["Method", "Setting", "Dataset", "Scenes", *(h for h, _, _ in UNITY_COLUMNS), "Status"]
    body = ["OVERVIEW: dataset means (macro mean over scenes)", "", *table(head, overview), "", "PER-SCENE TABLES", *sections]
    output_txt.parent.mkdir(parents=True, exist_ok=True)
    output_txt.write_text("\n".join([*protocol, *body]) + "\n", encoding="utf-8")

    output_csv.parent.mkdir(parents=True, exist_ok=True)
    with output_csv.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=["method", "setting", "condition", "dataset", "scene", *CSV_KEYS])
        writer.writeheader()
        writer.writerows(csv_rows)
    print(f"Unity-style summary: {output_txt}")
    print(f"Unity-style CSV: {output_csv}")


def write_cross_engine_report(
    output_md: Path,
    output_csv: Path,
    references: list[dict[str, str]],
    paired_map: dict[tuple[str, str, str], dict[str, str]],
    vp_cases: dict[tuple[str, str, str], dict[str, dict[str, Any]]],
    off_cases: dict[tuple[str, str, str], dict[str, dict[str, Any]]],
) -> None:
    rows: list[dict[str, Any]] = []
    for ref in references:
        key = (ref["dataset"], ref["scene"], ref["method"])
        pair = paired_map[key]
        vp = vp_cases[key]
        off = off_cases[key]
        row: dict[str, Any] = {
            "dataset": ref["dataset"],
            "scene": ref["scene"],
            "method": ref["method"],
            "views": int(ref["views"]),
            "primitive_count": vp["standard"].get("primitive_count") or int(ref["primitive_count"]),
        }
        for mode in ("standard", "custom"):
            for metric in ("psnr", "ssim", "lpips_vgg"):
                row[f"blender_{mode}_{metric}"] = vp[mode].get(metric)
                row[f"ue_{mode}_{metric}"] = finite(ref.get(f"ue_{mode}_{metric}"))
                row[f"unity_{mode}_{metric}"] = finite(pair.get(f"unity_{mode}_{metric}"))
            row[f"blender_{mode}_vs_native_psnr"] = vp[mode].get("de_facto_psnr")
            row[f"ue_{mode}_vs_native_psnr"] = finite(ref.get(f"ue_{mode}_vs_cuda_psnr"))
            row[f"blender_{mode}_asset_mib"] = vp[mode].get("asset_memory_mib")
            row[f"blender_{mode}_viewport_p50_fps"] = vp[mode].get("viewport_fps")
            row[f"blender_{mode}_offscreen_fps"] = off[mode].get("offscreen_fps")
            row[f"blender_{mode}_submit_p50_ms"] = off[mode].get("submit_p50_ms")
            row[f"ue_{mode}_offscreen_p50_fps"] = finite(ref.get(f"ue_{mode}_offscreen_p50_fps"))
            row[f"unity_{mode}_p50_fps"] = finite(pair.get(f"unity_{mode}_p50_fps"))
        for metric in ("psnr", "ssim", "lpips_vgg"):
            if finite(row[f"blender_custom_{metric}"]) is not None and finite(row[f"blender_standard_{metric}"]) is not None:
                row[f"blender_delta_{metric}"] = row[f"blender_custom_{metric}"] - row[f"blender_standard_{metric}"]
                row[f"ue_delta_{metric}"] = row[f"ue_custom_{metric}"] - row[f"ue_standard_{metric}"]
                row[f"unity_delta_{metric}"] = row[f"unity_custom_{metric}"] - row[f"unity_standard_{metric}"]
                row[f"delta_{metric}_blender_minus_ue"] = row[f"blender_delta_{metric}"] - row[f"ue_delta_{metric}"]
                row[f"delta_{metric}_blender_minus_unity"] = row[f"blender_delta_{metric}"] - row[f"unity_delta_{metric}"]
        rows.append(row)

    groups: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        for ds in (row["dataset"], "ALL"):
            groups[(ds, row["method"])].append(row)

    macro_rows: list[dict[str, Any]] = []
    for ds in (*DATASETS, "ALL"):
        for method in METHODS:
            grp = groups.get((ds, method))
            if not grp:
                continue
            m: dict[str, Any] = {"dataset": ds, "method": method, "scenes": len(grp)}
            num_keys = {k for r in grp for k in r} - {"dataset", "scene", "method", "views", "primitive_count"}
            for k in num_keys:
                vals = [v for r in grp if (v := finite(r.get(k))) is not None]
                m[k] = statistics.fmean(vals) if vals else None
            macro_rows.append(m)

    cols = list(rows[0].keys())
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    with output_csv.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=cols)
        writer.writeheader()
        writer.writerows(rows)

    macro_csv = output_csv.with_name(output_csv.stem + "_macro.csv")
    mcols = ["dataset", "method", "scenes", *[k for k in cols if k not in {"dataset", "scene", "method", "views", "primitive_count"}]]
    with macro_csv.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=mcols, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(macro_rows)

    lines = [
        "# Blender / UE / Unity Cross-Engine Deployment Comparison",
        "",
        f"Generated: {datetime.now(timezone.utc).astimezone().isoformat(timespec='seconds')}",
        "",
        "- **Blender 5.3.1 (Vulkan, MSAA 1×, D32F+S8)**: Viewport P50 FPS on RTX 4090 GPU 0 (`DISPLAY=:1`, `--no-window-frame`, `--gpu-vsync off`); Offscreen FPS (`fps_including_drain`) on RTX 4090 GPU 1.",
        "- **UE (Vulkan offscreen, MSAA 2×, D24+S8)**: RTX 4090, engine-managed pacing, `fps` = pooled P50 median → `1000 / p50_ms`.",
        "- **Unity (Standalone Player, MSAA 2×)**: RTX 4090, `fps` = pooled engine frame time P50 → `1000 / p50_ms` (MeshSplatting Unity FPS pending in paired baseline).",
        "- **Δ = Custom − Standard**. Quality uses retained UE GT and shared PSNR/SSIM/LPIPS-VGG evaluator.",
        "",
        "## Macro Means by Dataset and Method (Standard & Custom)",
        "",
        "| Dataset | Method | n | Setting | Blender PSNR | UE PSNR | Unity PSNR | Blender SSIM | UE SSIM | Unity SSIM | Blender LPIPS | UE LPIPS | Unity LPIPS | Blender vsNative | UE vsNative | Blender VP FPS | Blender Off FPS | UE Off FPS | Unity FPS |",
        "|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for m in macro_rows:
        for mode, label in (("standard", "Std."), ("custom", "Cust.")):
            lines.append("| " + " | ".join([
                m["dataset"], m["method"], str(m["scenes"]), label,
                fmt_md(m.get(f"blender_{mode}_psnr"), 2),
                fmt_md(m.get(f"ue_{mode}_psnr"), 2),
                fmt_md(m.get(f"unity_{mode}_psnr"), 2),
                fmt_md(m.get(f"blender_{mode}_ssim"), 3),
                fmt_md(m.get(f"ue_{mode}_ssim"), 3),
                fmt_md(m.get(f"unity_{mode}_ssim"), 3),
                fmt_md(m.get(f"blender_{mode}_lpips_vgg"), 3),
                fmt_md(m.get(f"ue_{mode}_lpips_vgg"), 3),
                fmt_md(m.get(f"unity_{mode}_lpips_vgg"), 3),
                fmt_md(m.get(f"blender_{mode}_vs_native_psnr"), 2),
                fmt_md(m.get(f"ue_{mode}_vs_native_psnr"), 2),
                fmt_md(m.get(f"blender_{mode}_viewport_p50_fps"), 1),
                fmt_md(m.get(f"blender_{mode}_offscreen_fps"), 1),
                fmt_md(m.get(f"ue_{mode}_offscreen_p50_fps"), 1),
                fmt_md(m.get(f"unity_{mode}_p50_fps"), 1),
            ]) + " |")

    lines += [
        "",
        "## Custom − Standard Gap Consistency (Macro Means)",
        "",
        "| Dataset | Method | n | Blender ΔPSNR | UE ΔPSNR | Unity ΔPSNR | Blender−UE ΔPSNR | Blender−Unity ΔPSNR | Blender ΔSSIM | UE ΔSSIM | Unity ΔSSIM | Blender ΔLPIPS | UE ΔLPIPS | Unity ΔLPIPS |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for m in macro_rows:
        lines.append("| " + " | ".join([
            m["dataset"], m["method"], str(m["scenes"]),
            fmt_md(m.get("blender_delta_psnr"), 4),
            fmt_md(m.get("ue_delta_psnr"), 4),
            fmt_md(m.get("unity_delta_psnr"), 4),
            fmt_md(m.get("delta_psnr_blender_minus_ue"), 4),
            fmt_md(m.get("delta_psnr_blender_minus_unity"), 4),
            fmt_md(m.get("blender_delta_ssim"), 4),
            fmt_md(m.get("ue_delta_ssim"), 4),
            fmt_md(m.get("unity_delta_ssim"), 4),
            fmt_md(m.get("blender_delta_lpips_vgg"), 4),
            fmt_md(m.get("ue_delta_lpips_vgg"), 4),
            fmt_md(m.get("unity_delta_lpips_vgg"), 4),
        ]) + " |")

    lines += [
        "",
        "## Gap Direction Reversals & Worst Differences (All 114 Cases)",
        "",
        "| Comparison | Metric | Paired cases | Direction reversals | Largest absolute gap difference |",
        "|---|---|---:|---:|---:|",
    ]
    for engine, label in (("ue", "UE"), ("unity", "Unity")):
        for metric in ("psnr", "ssim", "lpips_vgg"):
            gap_k = f"delta_{metric}_blender_minus_{engine}"
            paired = [r for r in rows if finite(r.get(gap_k)) is not None]
            reversals = sum(r[f"blender_delta_{metric}"] * r[f"{engine}_delta_{metric}"] < 0 for r in paired)
            worst = max(paired, key=lambda r: abs(r[gap_k]))
            lines.append(
                f"| Blender vs {label} | {metric} | {len(paired)} | {reversals} | "
                f"{abs(worst[gap_k]):.6f} ({worst['scene']}, {worst['method']}) |"
            )

    lines += [
        "",
        "## Per-Scene Cross-Engine Summary (114 Cases)",
        "",
        "| Dataset | Scene | Method | Std B/U/Un PSNR | Cust B/U/Un PSNR | Blender Std/Cust VP FPS | Blender Std/Cust Off FPS | UE Std/Cust Off FPS | Unity Std/Cust FPS | B ΔPSNR | UE ΔPSNR | Unity ΔPSNR |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        lines.append("| " + " | ".join([
            r["dataset"], r["scene"], r["method"],
            f"{fmt_md(r['blender_standard_psnr'], 2)}/{fmt_md(r['ue_standard_psnr'], 2)}/{fmt_md(r['unity_standard_psnr'], 2)}",
            f"{fmt_md(r['blender_custom_psnr'], 2)}/{fmt_md(r['ue_custom_psnr'], 2)}/{fmt_md(r['unity_custom_psnr'], 2)}",
            f"{fmt_md(r['blender_standard_viewport_p50_fps'], 1)}/{fmt_md(r['blender_custom_viewport_p50_fps'], 1)}",
            f"{fmt_md(r['blender_standard_offscreen_fps'], 1)}/{fmt_md(r['blender_custom_offscreen_fps'], 1)}",
            f"{fmt_md(r['ue_standard_offscreen_p50_fps'], 1)}/{fmt_md(r['ue_custom_offscreen_p50_fps'], 1)}",
            f"{fmt_md(r['unity_standard_p50_fps'], 1)}/{fmt_md(r['unity_custom_p50_fps'], 1)}",
            fmt_md(r.get("blender_delta_psnr"), 2),
            fmt_md(r.get("ue_delta_psnr"), 2),
            fmt_md(r.get("unity_delta_psnr"), 2),
        ]) + " |")

    output_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Cross-engine summary: {output_md}")
    print(f"Cross-engine CSV: {output_csv} (+ {macro_csv.name})")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, default=REPO / "outputs/unreal_comparison/ue_deployments.csv")
    parser.add_argument("--paired", type=Path, default=REPO / "outputs/unreal_comparison/paired_deployments.csv")
    parser.add_argument("--offscreen-root", type=Path, default=REPO / "outputs/blender_benchmark")
    parser.add_argument("--viewport-root", type=Path, default=REPO / "outputs/blender_benchmark_viewport")
    parser.add_argument("--extras", type=Path, default=REPO / "outputs/blender_benchmark/blender_extras.json")
    parser.add_argument("--compute-extras", action="store_true")
    parser.add_argument("--overwrite-extras", action="store_true")
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()

    if args.compute_extras:
        compute_extras(args)
        return 0

    with args.reference.open(newline="") as stream:
        references = list(csv.DictReader(stream))
    with args.paired.open(newline="") as stream:
        paired_map = {(r["dataset"], r["scene"], r["method"]): r for r in csv.DictReader(stream)}
    extras_cases = json.loads(args.extras.read_text(encoding="utf-8")).get("cases", {}) if args.extras.is_file() else {}

    off_cases = {
        (r["dataset"], r["scene"], r["method"]): load_case_data(r, args.offscreen_root, None, extras_cases)
        for r in references
    }
    vp_cases = {
        (r["dataset"], r["scene"], r["method"]): load_case_data(r, args.offscreen_root, args.viewport_root, extras_cases)
        for r in references
    }

    write_unity_style_report(
        args.offscreen_root / "blender_offscreen_deployment_metrics_summary.txt",
        args.offscreen_root / "blender_offscreen_deployment_metrics_summary.csv",
        off_cases,
        title_mode="Offscreen Throughput",
        primary_fps_desc="offscreen batch throughput (fps_including_drain, 60 warmup + 180 timed x 3 runs on first/mid/last views, GPU 1, includes GPU drain).",
        source_desc=f"{args.offscreen_root}",
    )
    write_unity_style_report(
        args.viewport_root / "blender_viewport_deployment_metrics_summary.txt",
        args.viewport_root / "blender_viewport_deployment_metrics_summary.csv",
        vp_cases,
        title_mode="Windowed Viewport P50",
        primary_fps_desc="windowed redraw+swap P50 FPS (1000 / median over 3 runs of pooled P50 callback interval; DISPLAY=:1, --no-window-frame, --gpu-vsync off, GPU 0, 60 warmup + 180 timed x 3 runs on first/mid/last views).",
        source_desc=f"quality={args.offscreen_root}, viewport_fps={args.viewport_root}",
    )
    write_cross_engine_report(
        args.viewport_root / "cross_engine_summary.md",
        args.viewport_root / "cross_engine_summary.csv",
        references,
        paired_map,
        vp_cases,
        off_cases,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
