#!/usr/bin/env python3
"""Build scene tables and macro means from completed Blender deployment runs."""

import argparse
from collections import defaultdict
import csv
from pathlib import Path
from statistics import mean, median
from uuid import uuid4

from mipnerf360_protocol import load_json, sha256


METRICS = ("psnr", "ssim", "lpips_vgg")
MODES = ("standard", "custom")
KEY = ("dataset", "scene", "method")


def read_table(path):
    with path.open(newline="") as stream:
        return {tuple(row[k] for k in KEY): row for row in csv.DictReader(stream)}


def write_table(path, rows):
    cols = list(dict.fromkeys(col for row in rows for col in row))
    tmp = path.with_suffix(f".{uuid4().hex}.tmp")
    with tmp.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=cols)
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


def quality(case, reference, historical, row):
    run_file = case / "quality/session.txt"
    if not run_file.is_file():
        return
    run = Path(run_file.read_text().strip())
    receipt = load_json(run / "quality/capture.json")
    if (receipt["checkpoint_sha256"] != reference["checkpoint_sha256"]
            or len(receipt["views"]) != int(reference["views"])
            or receipt["camera_job_sha256"] != sha256(case / "input/camera_job.json")):
        raise ValueError(f"Quality receipt does not match the UE comparison: {run}")
    row.update(blender_quality_run=str(run), blender_version=receipt["blender"], width=receipt["resolution"][0],
               height=receipt["resolution"][1], primitive_count=receipt["triangle_count"],
               blender_msaa_samples=receipt["msaa_samples"], blender_depth_format=receipt["standard_depth_format"])
    for mode in MODES:
        stat = load_json(run / f"{mode}_metrics.json")["test"]
        if stat["count"] != len(receipt["views"]):
            raise ValueError(f"Incomplete metrics for {run}/{mode}")
        for metric in METRICS:
            row[f"blender_{mode}_{metric}"] = stat[metric]
    for metric in METRICS:
        gap = row[f"blender_custom_{metric}"] - row[f"blender_standard_{metric}"]
        row[f"blender_{metric}_custom_minus_standard"] = gap
        for engine, source in (("ue", reference), ("unity", historical)):
            key = f"{engine}_{metric}_custom_minus_standard"
            if source.get(key) not in ("", None):
                row[key] = float(source[key])
                row[f"{metric}_gap_blender_minus_{engine}"] = gap - row[key]
        for engine, source in (("ue", reference), ("unity", historical), ("native", reference)):
            for key in (f"{engine}_{metric}", *(f"{engine}_{mode}_{metric}" for mode in MODES)):
                if source.get(key) not in ("", None):
                    row[key] = float(source[key])


def timing(case, reference, row):
    run_file = case / "fps/session.txt"
    if not run_file.is_file():
        return
    run = Path(run_file.read_text().strip())
    receipt = load_json(run / "benchmark_summary.json")
    if (receipt["checkpoint_sha256"] != reference["checkpoint_sha256"]
            or receipt["camera_job_sha256"] != sha256(case / "input/camera_job.json")):
        raise ValueError(f"FPS receipt does not match the UE comparison: {run}")
    metric = receipt["comparison_metric"]
    row.update(blender_fps_run=str(run), blender_fps_metric=metric,
               blender_gpu_process_log=str(case / "fps/gpu_processes.log"),
               blender_fps_renderer=receipt["gpu_renderer"], blender_fps_views=";".join(receipt["views"]),
               blender_fps_gpu_uuid=receipt.get("nvidia_gpu_uuid", ""))
    for stat in receipt["summary"]:
        mode = stat["deployment"]
        row[f"blender_{mode}_{metric}"] = stat[metric]
        for k in ("p50_ms", "p90_ms", "wall_fps_including_view_drain"):
            if k in stat:
                row[f"blender_{mode}_{k}"] = stat[k]
        if metric == "fps_including_drain":
            trials = [load_json(run / trial) for trial in receipt["runs"][mode]]
            for k in ("submit_p50_ms", "submit_p90_ms"):
                row[f"blender_{mode}_{k}"] = median(trial[k] for trial in trials)
    row["blender_custom_vs_standard_fps_ratio"] = (
        row[f"blender_custom_{metric}"] / row[f"blender_standard_{metric}"]
    )
    for engine, suffix in (("ue", "offscreen_p50_fps"), ("unity", "p50_fps")):
        for mode in MODES:
            key = f"{engine}_{mode}_{suffix}"
            if reference.get(key):
                row[key] = float(reference[key])
    if reference.get("native_fps"):
        row["native_fps"] = float(reference["native_fps"])


def means(rows):
    groups = defaultdict(list)
    for row in rows:
        for dataset in (row["dataset"], "ALL"):
            groups[dataset, row["method"]].append(row)
    for (dataset, method), group in sorted(groups.items()):
        merged = dict(dataset=dataset, method=method, scenarios=len(group),
                      quality_scenes=sum("blender_quality_run" in r for r in group),
                      fps_scenes=sum("blender_fps_run" in r for r in group))
        values = defaultdict(list)
        for row in group:
            for key, value in row.items():
                if isinstance(value, float):
                    values[key].append(value)
        for key, seq in values.items():
            merged[key] = mean(seq)
        yield merged


def markdown(path, rows, macro):
    def fmt(row, col, precision=4):
        return f"{row[col]:.{precision}f}" if col in row else "—"

    def table(stream, group, is_macro):
        cols = ("Dataset", "Method", "Quality n", "FPS n") if is_macro else ("Dataset", "Scene", "Method", "Views")
        keys = ("dataset", "method", "quality_scenes", "fps_scenes") if is_macro else (*KEY, "views")
        metrics = [f"blender_{mode}_{metric}" for metric in METRICS for mode in MODES]
        fields = (*cols, "Std PSNR", "Custom PSNR", "Std SSIM", "Custom SSIM", "Std LPIPS", "Custom LPIPS",
                  "Std FPS", "Custom FPS", "Blender ΔPSNR", "UE ΔPSNR", "Unity ΔPSNR")
        stream.write("| " + " | ".join(fields) + " |\n")
        stream.write("|" + "|".join("---" for _ in fields) + "|\n")
        for row in group:
            if not is_macro and not (row.get("blender_quality_run") or row.get("blender_fps_run")):
                continue
            fps_key = "fps_viewport_p50" if "blender_standard_fps_viewport_p50" in row else "fps_including_drain"
            values = [*(str(row[key]) for key in keys), *(fmt(row, field) for field in metrics),
                      *(fmt(row, f"blender_{mode}_{fps_key}", 2) for mode in MODES),
                      *(fmt(row, f"{engine}_psnr_custom_minus_standard") for engine in ("blender", "ue", "unity"))]
            stream.write("| " + " | ".join(values) + " |\n")

    def paired_table(stream):
        stream.write("| Dataset | Scene | Method | Blender−UE ΔPSNR | Blender−UE ΔSSIM | Blender−UE ΔLPIPS | "
                     "Blender−Unity ΔPSNR | Blender−Unity ΔSSIM | Blender−Unity ΔLPIPS |\n")
        stream.write("|---|---|---|---:|---:|---:|---:|---:|---:|\n")
        for row in rows:
            if "blender_quality_run" not in row:
                continue
            values = [*(str(row[key]) for key in KEY),
                      *(fmt(row, f"{metric}_gap_blender_minus_{engine}", 6)
                        for engine in ("ue", "unity") for metric in METRICS)]
            stream.write("| " + " | ".join(values) + " |\n")

    def comparison_totals(stream):
        stream.write("| Comparison | Metric | Paired cases | Direction reversals | Largest absolute gap difference |\n"
                     "|---|---|---:|---:|---:|\n")
        for engine, label in (("ue", "UE"), ("unity", "Unity")):
            for metric in METRICS:
                gap = f"{metric}_gap_blender_minus_{engine}"
                paired = [row for row in rows if gap in row]
                if not paired:
                    continue
                reversals = sum(
                    row[f"blender_{metric}_custom_minus_standard"] * row[f"{engine}_{metric}_custom_minus_standard"] < 0
                    for row in paired
                )
                worst = max(paired, key=lambda row: abs(row[gap]))
                stream.write(f"| Blender vs {label} | {metric} | {len(paired)} | {reversals} | "
                             f"{abs(worst[gap]):.6f} ({worst['scene']}, {worst['method']}) |\n")
    tmp = path.with_suffix(f".{uuid4().hex}.tmp")
    with tmp.open("w", encoding="utf-8") as f:
        f.write("# Blender deployment results\n\n")
        f.write(f"Completed {sum('blender_quality_run' in r for r in rows)}/{len(rows)} quality and "
                f"{sum('blender_fps_run' in r for r in rows)}/{len(rows)} FPS cases.\n\n")
        f.write("Blender uses Vulkan, single sampling and D32F+S8. UE and Unity used 2× MSAA. "
                "Quality uses retained UE GT and camera jobs, checkpoint-matched Unity asset buffers "
                "and the shared PSNR/SSIM/LPIPS-VGG evaluator. The archived UE buffer manifests did not "
                "always record checksums, so the match uses checkpoint and buffer metadata in those cases.\n\n")
        f.write("FPS uses three trials per deployment, with 60 warmup and 180 timed frames per view. "
                "Offscreen FPS includes GPU drain. Windowed FPS uses the P50 window callback interval. "
                "Historical UE and Unity FPS use their own timing protocols. ΔPSNR = Custom − Standard.\n\n")
        table(f, rows, False)
        f.write("\n## Macro means\n\n")
        table(f, macro, True)
        f.write("\n## Difference in the Custom − Standard gap across engines\n\n")
        comparison_totals(f)
        f.write("\n")
        paired_table(f)
        if (path.parent / "gpu_inventory.csv").is_file():
            f.write("\n[GPU and driver inventory](gpu_inventory.csv) · [Blender build](blender_version.txt)\n")
    tmp.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--reference", type=Path, default=Path("outputs/unreal_comparison/ue_deployments.csv"))
    parser.add_argument("--paired", type=Path, default=Path("outputs/unreal_comparison/paired_deployments.csv"))
    args = parser.parse_args()
    reference, historical = read_table(args.reference), read_table(args.paired)
    rows = []
    for key, baseline in reference.items():
        case = args.output.joinpath(*key)
        row = {col: baseline[col] for col in (*KEY, "views", "checkpoint_sha256")}
        quality(case, baseline, historical.get(key, {}), row)
        timing(case, baseline, row)
        rows.append(row)
    macro = list(means(rows))
    write_table(args.output / "blender_deployments.csv", rows)
    write_table(args.output / "blender_method_means.csv", macro)
    markdown(args.output / "blender_summary.md", rows, macro)
    print(f"Report: {args.output / 'blender_summary.md'}")


if __name__ == "__main__":
    main()
