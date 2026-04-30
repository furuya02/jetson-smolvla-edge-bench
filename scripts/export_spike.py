"""L1 spike: probe whether SmolVLA's key submodules can be exported to ONNX.

We don't need a runnable engine — only "does the export complete?". If both
the vision encoder and the LM-expert export, TensorRT-LLM-style optimization
is viable for the heavy parts of SmolVLA on Jetson.
"""

from __future__ import annotations

import io
import time
import traceback
from typing import Any

import torch


def _try(name: str, fn: Any) -> dict:
    print(f"\n=== TRY: {name} ===")
    t0 = time.perf_counter()
    try:
        result = fn()
        dt = time.perf_counter() - t0
        print(f"  OK in {dt:.1f}s. {result if result else ''}")
        return {"name": name, "ok": True, "seconds": dt, "note": str(result) if result else ""}
    except Exception as e:
        dt = time.perf_counter() - t0
        print(f"  FAIL in {dt:.1f}s: {type(e).__name__}: {e}")
        tb = traceback.format_exc()
        print(tb[:1500])
        return {"name": name, "ok": False, "seconds": dt, "error": f"{type(e).__name__}: {e}", "traceback_head": tb[:1500]}


def main() -> None:
    try:
        from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
    except ImportError:
        from lerobot.common.policies.smolvla.modeling_smolvla import SmolVLAPolicy

    print("Loading policy + moving to CUDA...")
    policy = SmolVLAPolicy.from_pretrained("lerobot/smolvla_base").to("cuda").eval()

    vision_model = policy.model.vlm_with_expert.vlm.model.vision_model
    lm_expert = policy.model.vlm_with_expert.lm_expert
    text_model = policy.model.vlm_with_expert.vlm.model.text_model

    print(f"vision_model: {type(vision_model).__name__}")
    print(f"text_model:   {type(text_model).__name__}")
    print(f"lm_expert:    {type(lm_expert).__name__}, layers={len(lm_expert.layers)}")

    results: list[dict] = []

    # ---- Vision encoder (SmolVLM SigLIP-style) ----
    img = torch.rand(1, 3, 512, 512, device="cuda", dtype=next(vision_model.parameters()).dtype)

    def _onnx_vision() -> str:
        buf = io.BytesIO()
        torch.onnx.export(
            vision_model,
            (img,),
            buf,
            input_names=["pixel_values"],
            output_names=["last_hidden_state"],
            opset_version=17,
            dynamo=False,
        )
        return f"{len(buf.getvalue()) / 1024**2:.1f} MiB ONNX"

    results.append(_try("vision_model -> ONNX (legacy tracer)", _onnx_vision))

    def _dynamo_vision() -> str:
        ep = torch.export.export(vision_model, (img,))
        return f"torch.export.ExportedProgram OK, {len(list(ep.graph.nodes))} graph nodes"

    results.append(_try("vision_model -> torch.export()", _dynamo_vision))

    # ---- LM expert (a Llama-style action expert) ----
    # forward signature: (inputs_embeds, attention_mask, position_ids) → loosely
    hidden_size = lm_expert.config.hidden_size
    seq_len = 64
    inputs_embeds = torch.randn(1, seq_len, hidden_size, device="cuda", dtype=next(lm_expert.parameters()).dtype)
    attention_mask = torch.ones(1, seq_len, device="cuda", dtype=torch.long)

    def _dynamo_expert() -> str:
        ep = torch.export.export(
            lm_expert,
            args=(),
            kwargs={"inputs_embeds": inputs_embeds, "attention_mask": attention_mask},
        )
        return f"torch.export.ExportedProgram OK, {len(list(ep.graph.nodes))} graph nodes"

    results.append(_try("lm_expert (LlamaModel 16-layer) -> torch.export()", _dynamo_expert))

    def _onnx_expert() -> str:
        buf = io.BytesIO()
        torch.onnx.export(
            lm_expert,
            (),
            buf,
            kwargs={"inputs_embeds": inputs_embeds, "attention_mask": attention_mask},
            input_names=["inputs_embeds", "attention_mask"],
            opset_version=17,
            dynamo=False,
        )
        return f"{len(buf.getvalue()) / 1024**2:.1f} MiB ONNX"

    results.append(_try("lm_expert -> ONNX (legacy tracer)", _onnx_expert))

    # ---- Summary ----
    print("\n" + "=" * 60)
    print("L1 SUMMARY")
    print("=" * 60)
    for r in results:
        flag = "OK   " if r["ok"] else "FAIL "
        print(f"  [{flag}] {r['name']}  ({r['seconds']:.1f}s)")
        if not r["ok"]:
            print(f"          -> {r['error']}")


if __name__ == "__main__":
    main()
