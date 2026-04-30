"""SmolVLA inference latency / throughput benchmark on Jetson AGX Orin.

Measures the cost of one full VLM forward (action-chunk recomputation)
because that is what the robot sees when it asks for a fresh plan.

Notes:
- SmolVLA caches an action chunk of 50 steps; subsequent select_action calls
  pop from that cache without re-running the VLM. We call ``policy.reset()``
  before every iteration so each measurement covers one real VLM forward.
- Inputs are random tensors of the shapes declared by ``policy.config``;
  no LeRobot dataset is required.
- Output JSON goes to ``results/bench_<timestamp>.json`` for later plotting.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import statistics
import subprocess
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import torch


_TEGRASTATS_PATTERNS: dict[str, re.Pattern[str]] = {
    "vdd_gpu_soc_mw": re.compile(r"VDD_GPU_SOC (\d+)mW"),
    "vdd_cpu_cv_mw": re.compile(r"VDD_CPU_CV (\d+)mW"),
    "vin_sys_5v0_mw": re.compile(r"VIN_SYS_5V0 (\d+)mW"),
    "cpu_temp_c": re.compile(r"cpu@([\d.]+)C"),
    "gpu_temp_c": re.compile(r"gpu@([\d.]+)C"),
    "tj_temp_c": re.compile(r"tj@([\d.]+)C"),
    "gr3d_freq_pct": re.compile(r"GR3D_FREQ (\d+)%"),
}


class TegrastatsRecorder:
    """Run tegrastats in a subprocess and capture stdout lines with timestamps."""

    def __init__(self, interval_ms: int = 100) -> None:
        self.interval_ms = interval_ms
        self.proc: subprocess.Popen | None = None
        self.samples: list[tuple[float, str]] = []
        self._reader: threading.Thread | None = None
        self.available: bool = shutil.which("tegrastats") is not None

    def __enter__(self) -> "TegrastatsRecorder":
        if not self.available:
            return self
        self.proc = subprocess.Popen(
            ["tegrastats", "--interval", str(self.interval_ms)],
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            bufsize=1,
        )
        assert self.proc.stdout is not None
        stdout = self.proc.stdout

        def _read() -> None:
            for line in stdout:
                self.samples.append((time.perf_counter(), line.rstrip()))

        self._reader = threading.Thread(target=_read, daemon=True)
        self._reader.start()
        return self

    def __exit__(self, *exc: Any) -> None:
        if self.proc is None:
            return
        self.proc.terminate()
        try:
            self.proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            self.proc.kill()
        if self._reader is not None:
            self._reader.join(timeout=2)

    def aggregate(self, t_start: float, t_end: float) -> dict[str, Any]:
        """Aggregate parsed metrics within [t_start, t_end] (perf_counter seconds)."""
        if not self.available:
            return {"available": False, "reason": "tegrastats binary not found"}

        in_window = [line for ts, line in self.samples if t_start <= ts <= t_end]
        results: dict[str, list[float]] = {k: [] for k in _TEGRASTATS_PATTERNS}
        for line in in_window:
            for key, pat in _TEGRASTATS_PATTERNS.items():
                m = pat.search(line)
                if m is not None:
                    results[key].append(float(m.group(1)))

        agg: dict[str, Any] = {"available": True, "n_samples": len(in_window)}
        for key, vals in results.items():
            if not vals:
                agg[key] = None
                continue
            agg[key] = {
                "mean": statistics.fmean(vals),
                "max": max(vals),
                "min": min(vals),
            }
        return agg


def _build_dummy_batch(policy: Any, device: torch.device, instruction: str) -> dict:
    cfg = policy.config
    batch: dict = {}
    for key, feature in cfg.input_features.items():
        feat_type = getattr(feature, "type", None)
        type_name = getattr(feat_type, "name", str(feat_type)).upper()
        shape = tuple(feature.shape)
        if "VISUAL" in type_name:
            tensor = torch.rand(1, *shape, device=device)
        else:
            tensor = torch.randn(1, *shape, device=device)
        batch[key] = tensor

    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(cfg.vlm_model_name)
    tokens = tokenizer(
        instruction + "\n",
        padding="max_length",
        truncation=True,
        max_length=cfg.tokenizer_max_length,
        return_tensors="pt",
    )
    batch["observation.language.tokens"] = tokens["input_ids"].to(device)
    batch["observation.language.attention_mask"] = tokens["attention_mask"].to(device).bool()
    batch["task"] = [instruction]
    return batch


def _read_power_mode() -> str:
    """Best-effort: read NV power mode from `nvpmodel -q` if available."""
    if shutil.which("nvpmodel") is None:
        return "unknown (nvpmodel not in container)"
    try:
        out = subprocess.run(["nvpmodel", "-q"], capture_output=True, text=True, timeout=2)
        for line in out.stdout.splitlines():
            if "NV Power Mode" in line:
                return line.strip()
    except Exception as e:
        return f"error: {e}"
    return "unknown"


def _percentile(sorted_vals: list[float], pct: float) -> float:
    if not sorted_vals:
        return float("nan")
    k = (len(sorted_vals) - 1) * (pct / 100.0)
    lo = int(k)
    hi = min(lo + 1, len(sorted_vals) - 1)
    frac = k - lo
    return sorted_vals[lo] * (1 - frac) + sorted_vals[hi] * frac


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--iters", type=int, default=100)
    parser.add_argument("--model", default="lerobot/smolvla_base")
    parser.add_argument("--instruction", default="pick up the cube")
    parser.add_argument("--output-dir", default="results")
    parser.add_argument("--with-tegrastats", action="store_true", help="Sample tegrastats during measurement")
    parser.add_argument("--tegrastats-interval-ms", type=int, default=100)
    args = parser.parse_args()

    try:
        from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
    except ImportError:
        from lerobot.common.policies.smolvla.modeling_smolvla import SmolVLAPolicy

    if not torch.cuda.is_available():
        raise SystemExit("CUDA not available — this benchmark requires a Jetson GPU.")
    device = torch.device("cuda")

    print(f"=== Loading {args.model} ===")
    t0 = time.perf_counter()
    policy = SmolVLAPolicy.from_pretrained(args.model)
    policy = policy.to(device)
    policy.eval()
    torch.cuda.synchronize()
    load_time_s = time.perf_counter() - t0
    print(f"  load + to(cuda) : {load_time_s:.2f} s")

    batch = _build_dummy_batch(policy, device, args.instruction)
    print("=== Dummy batch keys/shapes ===")
    for k, v in batch.items():
        if isinstance(v, torch.Tensor):
            print(f"  {k}: shape={tuple(v.shape)} dtype={v.dtype}")
        else:
            print(f"  {k}: {type(v).__name__} = {v}")

    torch.cuda.reset_peak_memory_stats()

    print(f"\n=== Warmup ({args.warmup} iters) ===")
    with torch.inference_mode():
        for i in range(args.warmup):
            if hasattr(policy, "reset"):
                policy.reset()
            policy.select_action(batch)
        torch.cuda.synchronize()
    print("  warmup done")

    print(f"\n=== Measure ({args.iters} iters) ===")
    latencies_ms: list[float] = []
    recorder = TegrastatsRecorder(interval_ms=args.tegrastats_interval_ms) if args.with_tegrastats else None

    def _measure_loop() -> tuple[float, float, float]:
        with torch.inference_mode():
            t_start = time.perf_counter()
            for _ in range(args.iters):
                if hasattr(policy, "reset"):
                    policy.reset()
                torch.cuda.synchronize()
                t_iter = time.perf_counter()
                policy.select_action(batch)
                torch.cuda.synchronize()
                latencies_ms.append((time.perf_counter() - t_iter) * 1000.0)
            t_end = time.perf_counter()
        return t_start, t_end, t_end - t_start

    if recorder is not None:
        with recorder:
            time.sleep(0.3)  # let tegrastats warm up so the first sample is in-window
            measure_start, measure_end, bench_total_s = _measure_loop()
            time.sleep(0.3)  # let one more sample land
        tegrastats_summary = recorder.aggregate(measure_start, measure_end)
    else:
        measure_start, measure_end, bench_total_s = _measure_loop()
        tegrastats_summary = {"available": False, "reason": "not requested"}

    sorted_lat = sorted(latencies_ms)
    stats = {
        "mean_ms": statistics.fmean(latencies_ms),
        "median_ms": statistics.median(latencies_ms),
        "stddev_ms": statistics.pstdev(latencies_ms),
        "min_ms": sorted_lat[0],
        "max_ms": sorted_lat[-1],
        "p50_ms": _percentile(sorted_lat, 50),
        "p95_ms": _percentile(sorted_lat, 95),
        "p99_ms": _percentile(sorted_lat, 99),
    }
    throughput_hz = args.iters / bench_total_s
    peak_alloc_mib = torch.cuda.max_memory_allocated(device) / 1024**2
    peak_reserved_mib = torch.cuda.max_memory_reserved(device) / 1024**2

    print("\n=== Latency (ms) ===")
    for k, v in stats.items():
        print(f"  {k:<10}: {v:8.2f}")
    print(f"\n=== Throughput ===")
    print(f"  total_time : {bench_total_s:.2f} s for {args.iters} iters")
    print(f"  iters/sec  : {throughput_hz:.2f} Hz")
    print(f"\n=== Peak GPU memory ===")
    print(f"  allocated  : {peak_alloc_mib:.1f} MiB")
    print(f"  reserved   : {peak_reserved_mib:.1f} MiB")
    if tegrastats_summary.get("available"):
        print(f"\n=== Tegrastats ({tegrastats_summary['n_samples']} samples in window) ===")
        for key, val in tegrastats_summary.items():
            if isinstance(val, dict) and "mean" in val:
                print(f"  {key:<18}: mean={val['mean']:8.1f}  max={val['max']:8.1f}  min={val['min']:8.1f}")

    result = {
        "model": args.model,
        "device": torch.cuda.get_device_name(0),
        "torch_version": torch.__version__,
        "warmup_iters": args.warmup,
        "measure_iters": args.iters,
        "load_time_s": load_time_s,
        "bench_total_s": bench_total_s,
        "throughput_hz": throughput_hz,
        "latency_ms": stats,
        "latencies_ms_raw": latencies_ms,
        "peak_alloc_mib": peak_alloc_mib,
        "peak_reserved_mib": peak_reserved_mib,
        "input_shapes": {k: list(v.shape) for k, v in batch.items() if isinstance(v, torch.Tensor)},
        "tegrastats": tegrastats_summary,
        "power_mode": _read_power_mode(),
        "timestamp": datetime.now().isoformat(timespec="seconds"),
    }
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"bench_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
    out_path.write_text(json.dumps(result, indent=2, ensure_ascii=False))
    print(f"\nResult written to: {out_path}")


if __name__ == "__main__":
    main()
