"""Combined encoder + decoder ONNX Runtime sessions with a greedy decode loop.

This is new code written for this repo: the source notebook never got its manual session-based generation
working (see LEGACY_NOTES.md). The decoder used is ``decoder_model.onnx`` (no KV cache), so every step
re-runs the full decoder on the tokens generated so far. Input names are discovered from the sessions.
"""
from __future__ import annotations

import copy
import json
import time
from pathlib import Path
from typing import Any

import numpy as np

from ort_common.config import get_nested
from ort_common.providers import select_providers
from ort_common.stats import latency_stats, set_seed, time_callable


def greedy_decode_step_inputs(session_input_names: list[str], **candidates: Any) -> dict[str, Any]:
    """Pick the subset of ``candidates`` the session actually declares as inputs."""
    return {k: v for k, v in candidates.items() if k in session_input_names}


def checked_inputs(role: str, session_input_names: list[str], required: tuple[str, ...],
                   **candidates: Any) -> dict[str, Any]:
    """Like :func:`greedy_decode_step_inputs` but fail loudly.

    Raises if a required input is not declared by the session, or if the session declares an input we
    cannot supply (which ONNX Runtime would otherwise reject with a less helpful error).
    """
    missing_required = [n for n in required if n not in session_input_names]
    if missing_required:
        raise ValueError(f"{role} session lacks required inputs {missing_required}; declared: {session_input_names}")
    unsupplied = [n for n in session_input_names if n not in candidates]
    if unsupplied:
        raise ValueError(
            f"{role} session declares inputs we cannot supply: {unsupplied}; supplied: {sorted(candidates)}"
        )
    return greedy_decode_step_inputs(session_input_names, **candidates)


def read_special_token_ids(onnx_dir: str | Path) -> dict[str, int | None]:
    """Read decoder_start / eos / pad token ids from the exported ``config.json``."""
    cfg_path = Path(onnx_dir) / "config.json"
    if not cfg_path.exists():
        raise FileNotFoundError(f"{cfg_path} not found: pass token ids explicitly or export the model first")
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    return {k: cfg.get(k) for k in ("decoder_start_token_id", "eos_token_id", "pad_token_id")}


class CombinedSeq2SeqSession:
    def __init__(self, onnx_dir: str | Path, providers: list[str], tokenizer: Any,
                 decoder_start_token_id: int | None = None, eos_token_id: int | None = None,
                 pad_token_id: int | None = None):
        import onnxruntime as ort

        d = Path(onnx_dir)
        if decoder_start_token_id is None or eos_token_id is None:
            ids = read_special_token_ids(d)
            if decoder_start_token_id is None:
                decoder_start_token_id = ids["decoder_start_token_id"]
            if eos_token_id is None:
                eos_token_id = ids["eos_token_id"]
            if pad_token_id is None:
                pad_token_id = ids["pad_token_id"]
        if decoder_start_token_id is None or eos_token_id is None:
            raise ValueError("decoder_start_token_id / eos_token_id missing from model config; pass them explicitly")
        self.encoder = ort.InferenceSession(str(d / "encoder_model.onnx"), providers=providers)
        self.decoder = ort.InferenceSession(str(d / "decoder_model.onnx"), providers=providers)
        self.tokenizer = tokenizer
        self.decoder_start_token_id = int(decoder_start_token_id)
        self.eos_token_id = int(eos_token_id)
        self.pad_token_id = pad_token_id
        self._enc_inputs = [i.name for i in self.encoder.get_inputs()]
        self._dec_inputs = [i.name for i in self.decoder.get_inputs()]
        out_names = [o.name for o in self.decoder.get_outputs()]
        if "logits" not in out_names:
            raise ValueError(f"decoder has no output named 'logits'; outputs: {out_names}")
        self._logits_idx = out_names.index("logits")
        for n in ("input_ids", "encoder_hidden_states"):
            if n not in self._dec_inputs:
                raise ValueError(f"decoder session lacks required input {n!r}; declared: {self._dec_inputs}")
        if "input_ids" not in self._enc_inputs:
            raise ValueError(f"encoder session lacks required input 'input_ids'; declared: {self._enc_inputs}")

    def _tokenizer_for(self, src_lang: str) -> Any:
        """Per-call shallow copy so the shared tokenizer's ``src_lang`` is never mutated."""
        tok = copy.copy(self.tokenizer)
        tok.src_lang = src_lang
        if hasattr(tok, "set_src_lang_special_tokens"):
            tok.set_src_lang_special_tokens(src_lang)
        return tok

    def translate_timed(self, text: str, src_lang: str, tgt_lang: str,
                        max_new_tokens: int = 64) -> tuple[str, dict[str, Any]]:
        """Greedy translation; returns (text, per-stage timings in ms and token counts)."""
        t0 = time.perf_counter()
        tok = self._tokenizer_for(src_lang)
        enc = tok(text, return_tensors="np")
        ids = enc["input_ids"].astype(np.int64)
        mask = enc["attention_mask"].astype(np.int64)
        t1 = time.perf_counter()
        enc_feed = checked_inputs("encoder", self._enc_inputs, ("input_ids",), input_ids=ids, attention_mask=mask)
        hidden = self.encoder.run(None, enc_feed)[0]
        t2 = time.perf_counter()

        forced_bos = tok.get_lang_id(tgt_lang)
        out = [self.decoder_start_token_id, forced_bos]
        steps = 0
        for _ in range(max_new_tokens):
            dec_feed = checked_inputs(
                "decoder", self._dec_inputs, ("input_ids", "encoder_hidden_states"),
                input_ids=np.array([out], dtype=np.int64),
                encoder_hidden_states=hidden,
                encoder_attention_mask=mask,
            )
            logits = self.decoder.run(None, dec_feed)[self._logits_idx]
            steps += 1
            nxt = int(np.argmax(logits[0, -1]))
            out.append(nxt)
            if nxt == self.eos_token_id:
                break
        t3 = time.perf_counter()
        text_out = tok.decode(out, skip_special_tokens=True)
        t4 = time.perf_counter()
        return text_out, {
            "tokenize_ms": (t1 - t0) * 1000, "encoder_ms": (t2 - t1) * 1000, "decoder_loop_ms": (t3 - t2) * 1000,
            "detokenize_ms": (t4 - t3) * 1000, "total_ms": (t4 - t0) * 1000,
            "input_tokens": int(ids.shape[1]), "generated_tokens": len(out) - 2, "decoder_steps": steps,
        }

    def translate(self, text: str, src_lang: str, tgt_lang: str, max_new_tokens: int = 64) -> str:
        return self.translate_timed(text, src_lang, tgt_lang, max_new_tokens)[0]


def load_tokenizer(cfg: dict[str, Any]):
    from transformers import M2M100Tokenizer

    local = get_nested(cfg, "model.tokenizer_dir")
    return M2M100Tokenizer.from_pretrained(local if local else cfg["model"]["id"])


def build_session(cfg: dict[str, Any]) -> CombinedSeq2SeqSession:
    providers = select_providers(get_nested(cfg, "runtime.providers", []))
    return CombinedSeq2SeqSession(cfg["paths"]["onnx_dir"], providers, load_tokenizer(cfg))


def hf_greedy_reference(cfg: dict[str, Any], tokenizer: Any) -> tuple[str | None, str | None]:
    """Greedy ``generate(num_beams=1)`` output of the PyTorch model, or (None, reason) if unavailable."""
    t = cfg["translate"]
    try:
        import torch
        from transformers import M2M100ForConditionalGeneration
    except ImportError as exc:
        return None, f"torch/transformers not available: {exc}"
    tok = copy.copy(tokenizer)
    tok.src_lang = t["src_lang"]
    tok.set_src_lang_special_tokens(t["src_lang"])
    model = M2M100ForConditionalGeneration.from_pretrained(cfg["model"]["id"]).eval()
    with torch.no_grad():
        gen = model.generate(**tok(t["smoke_text"], return_tensors="pt"),
                             forced_bos_token_id=tok.get_lang_id(t["tgt_lang"]), num_beams=1, do_sample=False,
                             max_new_tokens=t["max_new_tokens"])
    return tok.batch_decode(gen, skip_special_tokens=True)[0], None


def smoke_test(cfg: dict[str, Any]) -> dict[str, Any]:
    t = cfg["translate"]
    sess = build_session(cfg)
    out, timing = sess.translate_timed(t["smoke_text"], t["src_lang"], t["tgt_lang"], t["max_new_tokens"])
    hf_out, skip_reason = None, "disabled by translate.compare_with_hf=false"
    if t.get("compare_with_hf", True):
        hf_out, skip_reason = hf_greedy_reference(cfg, sess.tokenizer)
    ref = t.get("notebook_reference_output")
    return {
        "input": t["smoke_text"],
        "output": out,
        "non_empty": bool(out.strip()),
        "hf_greedy_output": hf_out,
        "matches_hf_greedy": None if hf_out is None else out.strip() == hf_out.strip(),
        "hf_comparison_skipped_reason": skip_reason,
        "notebook_reference_output": ref,
        "matches_notebook_reference_informational": out.strip() == (ref or "").strip(),
        "notebook_reference_note": "notebook used beam search (num_beams=5); a mismatch with greedy is not a failure",
        "timing": timing,
        "providers": sess.encoder.get_providers(),
    }


def benchmark(cfg: dict[str, Any]) -> dict[str, Any]:
    b, t = cfg["benchmark"], cfg["translate"]
    set_seed(b["seed"])
    sess = build_session(cfg)
    runs: list[dict[str, Any]] = []

    def one() -> None:
        runs.append(sess.translate_timed(t["smoke_text"], t["src_lang"], t["tgt_lang"], t["max_new_tokens"])[1])

    time_callable(one, b["warmup"], b["repeats"])
    measured = runs[b["warmup"]:]
    stages = {k: latency_stats([r[k] for r in measured])
              for k in ("total_ms", "tokenize_ms", "encoder_ms", "decoder_loop_ms", "detokenize_ms")}
    return {"seed": b["seed"], "warmup": b["warmup"], "repeats": b["repeats"],
            "providers": sess.encoder.get_providers(),
            "input_tokens": measured[0]["input_tokens"],
            "generated_tokens": sorted({r["generated_tokens"] for r in measured}),
            "decoder_steps": sorted({r["decoder_steps"] for r in measured}),
            "stages": stages, "stats": stages["total_ms"]}
