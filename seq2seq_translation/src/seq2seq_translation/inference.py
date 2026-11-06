"""Combined encoder + decoder ONNX Runtime sessions with a greedy decode loop.

This is new code written for this repo: the source notebook never got its manual session-based generation
working (see LEGACY_NOTES.md). The decoder used is ``decoder_model.onnx`` (no KV cache), so every step
re-runs the full decoder on the tokens generated so far. Input names are discovered from the sessions.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from ort_common.config import get_nested
from ort_common.providers import select_providers
from ort_common.stats import latency_stats, set_seed, time_callable


def greedy_decode_step_inputs(session_input_names: list[str], **candidates: Any) -> dict[str, Any]:
    """Pick the subset of ``candidates`` the session actually declares as inputs."""
    return {k: v for k, v in candidates.items() if k in session_input_names}


class CombinedSeq2SeqSession:
    def __init__(self, onnx_dir: str | Path, providers: list[str], tokenizer: Any,
                 decoder_start_token_id: int = 2, eos_token_id: int = 2):
        import onnxruntime as ort

        d = Path(onnx_dir)
        self.encoder = ort.InferenceSession(str(d / "encoder_model.onnx"), providers=providers)
        self.decoder = ort.InferenceSession(str(d / "decoder_model.onnx"), providers=providers)
        self.tokenizer = tokenizer
        self.decoder_start_token_id = decoder_start_token_id
        self.eos_token_id = eos_token_id
        self._enc_inputs = [i.name for i in self.encoder.get_inputs()]
        self._dec_inputs = [i.name for i in self.decoder.get_inputs()]

    def translate(self, text: str, src_lang: str, tgt_lang: str, max_new_tokens: int = 64) -> str:
        self.tokenizer.src_lang = src_lang
        enc = self.tokenizer(text, return_tensors="np")
        ids = enc["input_ids"].astype(np.int64)
        mask = enc["attention_mask"].astype(np.int64)
        enc_feed = greedy_decode_step_inputs(self._enc_inputs, input_ids=ids, attention_mask=mask)
        hidden = self.encoder.run(None, enc_feed)[0]

        forced_bos = self.tokenizer.get_lang_id(tgt_lang)
        out = [self.decoder_start_token_id, forced_bos]
        for _ in range(max_new_tokens):
            dec_feed = greedy_decode_step_inputs(
                self._dec_inputs,
                input_ids=np.array([out], dtype=np.int64),
                encoder_hidden_states=hidden,
                encoder_attention_mask=mask,
            )
            logits = self.decoder.run(None, dec_feed)[0]
            nxt = int(np.argmax(logits[0, -1]))
            out.append(nxt)
            if nxt == self.eos_token_id:
                break
        return self.tokenizer.decode(out, skip_special_tokens=True)


def load_tokenizer(cfg: dict[str, Any]):
    from transformers import M2M100Tokenizer

    local = get_nested(cfg, "model.tokenizer_dir")
    return M2M100Tokenizer.from_pretrained(local if local else cfg["model"]["id"])


def build_session(cfg: dict[str, Any]) -> CombinedSeq2SeqSession:
    providers = select_providers(get_nested(cfg, "runtime.providers", []))
    return CombinedSeq2SeqSession(cfg["paths"]["onnx_dir"], providers, load_tokenizer(cfg))


def smoke_test(cfg: dict[str, Any]) -> dict[str, Any]:
    t = cfg["translate"]
    sess = build_session(cfg)
    out = sess.translate(t["smoke_text"], t["src_lang"], t["tgt_lang"], t["max_new_tokens"])
    return {
        "input": t["smoke_text"],
        "output": out,
        "non_empty": bool(out.strip()),
        "notebook_reference_output": t.get("notebook_reference_output"),
        "matches_notebook_reference": out.strip() == (t.get("notebook_reference_output") or "").strip(),
        "providers": sess.encoder.get_providers(),
    }


def benchmark(cfg: dict[str, Any]) -> dict[str, Any]:
    b, t = cfg["benchmark"], cfg["translate"]
    set_seed(b["seed"])
    sess = build_session(cfg)
    samples = time_callable(
        lambda: sess.translate(t["smoke_text"], t["src_lang"], t["tgt_lang"], t["max_new_tokens"]),
        b["warmup"], b["repeats"],
    )
    return {"seed": b["seed"], "warmup": b["warmup"], "repeats": b["repeats"],
            "providers": sess.encoder.get_providers(), "stats": latency_stats(samples)}
