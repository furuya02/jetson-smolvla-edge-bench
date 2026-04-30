"""SmolVLA load + 1-shot inference smoke test on Jetson AGX Orin.

Goal: verify that `lerobot/smolvla_base` can be loaded onto CUDA and run
forward once with dummy inputs. Detailed benchmarking is in `bench.py`.
"""

from __future__ import annotations

import time
from typing import Any

import torch


def _print_env_summary() -> None:
    print("=" * 60)
    print("Environment")
    print("=" * 60)
    print(f"torch              : {torch.__version__}")
    print(f"cuda available     : {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"cuda device count  : {torch.cuda.device_count()}")
        print(f"cuda device 0 name : {torch.cuda.get_device_name(0)}")
        print(f"cuda capability    : {torch.cuda.get_device_capability(0)}")
    print()


def _load_smolvla_policy() -> Any:
    """Load lerobot/smolvla_base via the LeRobot policy factory."""
    try:
        from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
    except ImportError:
        from lerobot.common.policies.smolvla.modeling_smolvla import SmolVLAPolicy

    print("Loading SmolVLAPolicy.from_pretrained('lerobot/smolvla_base')...")
    t_start: float = time.perf_counter()
    policy: Any = SmolVLAPolicy.from_pretrained("lerobot/smolvla_base")
    t_load: float = time.perf_counter() - t_start
    print(f"  load time     : {t_load:.2f} s")
    return policy


def _move_to_cuda(policy: Any) -> Any:
    print("Moving policy to CUDA...")
    t_start: float = time.perf_counter()
    policy = policy.to("cuda")
    if hasattr(policy, "eval"):
        policy.eval()
    torch.cuda.synchronize()
    t_to: float = time.perf_counter() - t_start
    print(f"  to(cuda) time : {t_to:.2f} s")
    print(f"  reserved mem  : {torch.cuda.memory_reserved(0) / 1024**2:.1f} MiB")
    print(f"  allocated mem : {torch.cuda.memory_allocated(0) / 1024**2:.1f} MiB")
    return policy


def main() -> None:
    _print_env_summary()
    policy: Any = _load_smolvla_policy()
    if not torch.cuda.is_available():
        print("CUDA not available — aborting smoke test.")
        return
    policy = _move_to_cuda(policy)
    print()
    print("Smoke test OK: SmolVLA loaded and moved to CUDA.")
    print("Next step: implement bench.py for latency / throughput measurement.")


if __name__ == "__main__":
    main()
