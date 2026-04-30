"""Print key library versions and SmolVLA importability inside the container."""

from __future__ import annotations

import importlib
import sys
from typing import Optional


def _v(pkg: str) -> Optional[str]:
    try:
        m = importlib.import_module(pkg)
        return getattr(m, "__version__", "(no __version__)")
    except Exception as e:
        return f"(import failed: {type(e).__name__}: {e})"


def main() -> None:
    print(f"python              : {sys.version.split()[0]}")
    for pkg in [
        "torch",
        "torchvision",
        "transformers",
        "huggingface_hub",
        "diffusers",
        "lerobot",
        "safetensors",
        "tokenizers",
        "accelerate",
        "av",
        "cv2",
    ]:
        print(f"{pkg:<19} : {_v(pkg)}")

    print()
    print("=== SmolVLA importability ===")
    try:
        from lerobot.common.policies.smolvla.modeling_smolvla import SmolVLAPolicy  # noqa: F401

        print("OK: SmolVLAPolicy import succeeded (legacy path).")
    except Exception as e1:
        print(f"NG: legacy path failed: {type(e1).__name__}: {e1}")
        try:
            from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy  # noqa: F401

            print("OK: SmolVLAPolicy import succeeded (new path lerobot.policies.smolvla).")
        except Exception as e2:
            print(f"NG: new path failed: {type(e2).__name__}: {e2}")

    print()
    print("=== torch CUDA ===")
    try:
        import torch

        print(f"torch.cuda.is_available : {torch.cuda.is_available()}")
        if torch.cuda.is_available():
            print(f"device 0 name           : {torch.cuda.get_device_name(0)}")
    except Exception as e:
        print(f"torch check failed: {e}")


if __name__ == "__main__":
    main()
