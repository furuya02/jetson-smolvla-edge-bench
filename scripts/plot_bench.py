"""Generate matplotlib figures from bench JSON files.

Reads `results/bench_*.json` and emits PNGs under `results/figs/`:
- latency_box.png    box-and-whisker per power mode
- power_bar.png      mean GPU/CPU/system power per power mode
- gpu_util_hist.png  GR3D_FREQ histogram
- summary_table.png  text-only summary table

Usage (host or container):
    python3 scripts/plot_bench.py [--results results] [--out results/figs]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def _load_runs(results_dir: Path) -> list[dict[str, Any]]:
    runs: list[dict[str, Any]] = []
    for p in sorted(results_dir.glob("bench_*.json")):
        with p.open() as f:
            data = json.load(f)
        data["_path"] = str(p)
        runs.append(data)
    return runs


def _infer_mode(run: dict[str, Any]) -> str:
    """Infer power mode from explicit field or throughput heuristic."""
    pm = run.get("power_mode") or ""
    if "MAXN" in pm:
        return "MAXN"
    if "30W" in pm or "MODE_30W" in pm:
        return "30W"
    if "15W" in pm:
        return "15W"
    hz = run.get("throughput_hz", 0.0)
    if hz >= 1.2:
        return "MAXN (inferred)"
    if hz >= 0.8:
        return "30W (inferred)"
    return "unknown"


def _label_for(run: dict[str, Any]) -> str:
    mode = _infer_mode(run)
    has_teg = bool(run.get("tegrastats", {}).get("available"))
    iters = run.get("measure_iters", "?")
    return f"{mode}{' +tegra' if has_teg else ''} (n={iters})"


def _select_canonical_runs(runs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Pick one run per inferred mode, preferring (tegrastats, larger iters)."""
    by_mode: dict[str, dict[str, Any]] = {}
    for r in runs:
        mode = _infer_mode(r).split()[0]  # canonicalize "MAXN (inferred)" -> "MAXN"
        cur = by_mode.get(mode)
        if cur is None:
            by_mode[mode] = r
            continue
        score_new = (bool(r.get("tegrastats", {}).get("available")), r.get("measure_iters", 0))
        score_cur = (bool(cur.get("tegrastats", {}).get("available")), cur.get("measure_iters", 0))
        if score_new > score_cur:
            by_mode[mode] = r
    # Order: 30W first, MAXN second
    order = ["30W", "MAXN", "15W", "unknown"]
    return [by_mode[m] for m in order if m in by_mode]


def plot_latency_box(runs: list[dict[str, Any]], out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(7, 4.5))
    data = []
    labels = []
    for r in runs:
        raw = r.get("latencies_ms_raw", [])
        if not raw:
            continue
        data.append(raw)
        labels.append(_label_for(r))
    if not data:
        return
    bp = ax.boxplot(data, tick_labels=labels, showmeans=True, meanline=True)
    ax.set_ylabel("Per-iter latency [ms]")
    ax.set_title("SmolVLA inference latency on Jetson AGX Orin")
    ax.grid(axis="y", linestyle=":", alpha=0.5)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_power_bar(runs: list[dict[str, Any]], out_path: Path) -> None:
    keys = [
        ("vdd_gpu_soc_mw", "VDD_GPU_SOC"),
        ("vdd_cpu_cv_mw", "VDD_CPU_CV"),
        ("vin_sys_5v0_mw", "VIN_SYS_5V0"),
    ]
    labels: list[str] = []
    series: dict[str, list[float]] = {label: [] for _, label in keys}
    for r in runs:
        teg = r.get("tegrastats", {})
        if not teg.get("available"):
            continue
        labels.append(_label_for(r))
        for k, label in keys:
            entry = teg.get(k)
            if isinstance(entry, dict):
                series[label].append(entry.get("mean", 0.0) / 1000.0)
            else:
                series[label].append(0.0)
    if not labels:
        return
    fig, ax = plt.subplots(figsize=(7, 4.5))
    x = np.arange(len(labels))
    width = 0.25
    for i, (_, label) in enumerate(keys):
        ax.bar(x + (i - 1) * width, series[label], width, label=label)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("Mean power [W]")
    ax.set_title("Mean power draw during SmolVLA inference")
    ax.legend()
    ax.grid(axis="y", linestyle=":", alpha=0.5)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_summary_table(runs: list[dict[str, Any]], out_path: Path) -> None:
    rows: list[list[str]] = []
    headers = ["mode", "n", "tegra", "median ms", "mean ms", "p95 ms", "Hz", "GPU W", "CPU W", "GR3D %"]
    for r in runs:
        teg = r.get("tegrastats", {})
        gpu_w = teg.get("vdd_gpu_soc_mw", {}).get("mean", 0.0) / 1000.0 if isinstance(teg.get("vdd_gpu_soc_mw"), dict) else float("nan")
        cpu_w = teg.get("vdd_cpu_cv_mw", {}).get("mean", 0.0) / 1000.0 if isinstance(teg.get("vdd_cpu_cv_mw"), dict) else float("nan")
        gr3d = teg.get("gr3d_freq_pct", {}).get("mean", 0.0) if isinstance(teg.get("gr3d_freq_pct"), dict) else float("nan")
        lat = r.get("latency_ms", {})
        mode_short = _infer_mode(r).split()[0]
        rows.append([
            mode_short,
            str(r.get("measure_iters", "?")),
            "Y" if teg.get("available") else "N",
            f"{lat.get('median_ms', 0):.1f}",
            f"{lat.get('mean_ms', 0):.1f}",
            f"{lat.get('p95_ms', 0):.1f}",
            f"{r.get('throughput_hz', 0):.2f}",
            f"{gpu_w:.2f}" if not np.isnan(gpu_w) else "-",
            f"{cpu_w:.2f}" if not np.isnan(cpu_w) else "-",
            f"{gr3d:.1f}" if not np.isnan(gr3d) else "-",
        ])
    fig, ax = plt.subplots(figsize=(11, 0.7 + 0.42 * (len(rows) + 1)))
    ax.axis("off")
    if rows:
        col_widths = [0.08, 0.05, 0.06, 0.10, 0.10, 0.10, 0.08, 0.09, 0.09, 0.09]
        table = ax.table(
            cellText=rows,
            colLabels=headers,
            loc="center",
            cellLoc="center",
            colWidths=col_widths,
        )
        table.auto_set_font_size(False)
        table.set_fontsize(10)
        table.scale(1, 1.5)
    ax.set_title("Bench summary across runs")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", default="results")
    parser.add_argument("--out", default="results/figs")
    args = parser.parse_args()

    results_dir = Path(args.results)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    runs = _load_runs(results_dir)
    if not runs:
        print(f"No bench_*.json files in {results_dir}")
        return

    print(f"Loaded {len(runs)} run files:")
    for r in runs:
        print(f"  {r['_path']} | {_label_for(r)} | iters={r.get('measure_iters', '?')}")

    canonical = _select_canonical_runs(runs)
    print(f"\nCanonical runs (one per power mode, prefer tegrastats):")
    for r in canonical:
        print(f"  -> {_label_for(r)}: {r['_path']}")

    plot_latency_box(canonical, out_dir / "latency_box.png")
    plot_power_bar(canonical, out_dir / "power_bar.png")
    plot_summary_table(runs, out_dir / "summary_table.png")
    print(f"\nWrote figures to {out_dir}/:")
    for p in sorted(out_dir.glob("*.png")):
        print(f"  {p}")


if __name__ == "__main__":
    main()
