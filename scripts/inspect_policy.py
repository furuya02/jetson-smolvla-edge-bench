"""Print SmolVLA policy config / input-output features.

This is a one-shot probe to figure out what dummy tensors `bench.py` should
construct for inference timing.
"""

from __future__ import annotations

import json
from dataclasses import asdict, is_dataclass
from typing import Any


def _to_jsonable(obj: Any) -> Any:
    if is_dataclass(obj) and not isinstance(obj, type):
        return _to_jsonable(asdict(obj))
    if isinstance(obj, dict):
        return {str(k): _to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_jsonable(v) for v in obj]
    if hasattr(obj, "value") and hasattr(type(obj), "__members__"):
        return obj.value  # IntEnum / StrEnum
    if isinstance(obj, (str, int, float, bool, type(None))):
        return obj
    return repr(obj)


def main() -> None:
    try:
        from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
    except ImportError:
        from lerobot.common.policies.smolvla.modeling_smolvla import SmolVLAPolicy

    print("Loading SmolVLAPolicy.from_pretrained('lerobot/smolvla_base')...")
    policy = SmolVLAPolicy.from_pretrained("lerobot/smolvla_base")
    cfg = policy.config

    print("\n=== type(policy.config) ===")
    print(type(cfg).__name__)

    print("\n=== input_features ===")
    if hasattr(cfg, "input_features"):
        for k, v in cfg.input_features.items():
            print(f"  {k} -> type={getattr(v, 'type', '?')}, shape={getattr(v, 'shape', '?')}")
    else:
        print("  (no input_features attribute)")

    print("\n=== output_features ===")
    if hasattr(cfg, "output_features"):
        for k, v in cfg.output_features.items():
            print(f"  {k} -> type={getattr(v, 'type', '?')}, shape={getattr(v, 'shape', '?')}")
    else:
        print("  (no output_features attribute)")

    print("\n=== policy.config (jsonable) ===")
    try:
        print(json.dumps(_to_jsonable(cfg), indent=2, ensure_ascii=False, default=repr)[:4000])
    except Exception as e:
        print(f"  jsonable failed: {e}")
        print(repr(cfg)[:2000])

    print("\n=== select_action / predict_action signature ===")
    for name in ("select_action", "predict_action", "forward"):
        if hasattr(policy, name):
            method = getattr(policy, name)
            doc = (method.__doc__ or "").strip().splitlines()
            print(f"  policy.{name}: doc head = {doc[0] if doc else '(no doc)'}")


if __name__ == "__main__":
    main()
