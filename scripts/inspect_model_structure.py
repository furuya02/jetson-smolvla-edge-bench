"""Print SmolVLA's internal nn.Module hierarchy for export planning."""

from __future__ import annotations

from typing import Any


def _print_tree(module: Any, depth: int = 0, max_depth: int = 3, prefix: str = "") -> None:
    name = type(module).__name__
    n_params = sum(p.numel() for p in module.parameters() if p.requires_grad)
    n_params_total = sum(p.numel() for p in module.parameters())
    print(f"{'  ' * depth}{prefix}{name}  (params {n_params_total/1e6:.2f}M, trainable {n_params/1e6:.2f}M)")
    if depth >= max_depth:
        return
    for child_name, child in module.named_children():
        _print_tree(child, depth + 1, max_depth, prefix=f"{child_name}: ")


def main() -> None:
    try:
        from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
    except ImportError:
        from lerobot.common.policies.smolvla.modeling_smolvla import SmolVLAPolicy

    print("Loading SmolVLAPolicy...")
    policy = SmolVLAPolicy.from_pretrained("lerobot/smolvla_base")

    print("\n=== Top-level policy ===")
    _print_tree(policy, max_depth=2)

    print("\n=== policy.model deep tree ===")
    if hasattr(policy, "model"):
        _print_tree(policy.model, max_depth=4)

    print("\n=== policy public attributes ===")
    for name in sorted(dir(policy)):
        if name.startswith("_"):
            continue
        obj = getattr(policy, name)
        if callable(obj) and not isinstance(obj, type):
            try:
                kind = "method"
            except Exception:
                kind = "?"
            print(f"  {name:<30} {kind}")
        elif hasattr(obj, "__class__") and not isinstance(obj, (str, int, float, bool, list, dict, tuple, type(None))):
            print(f"  {name:<30} attr: {type(obj).__name__}")


if __name__ == "__main__":
    main()
