"""ONNX Runtime sessions for the encoder / decoder / decoder_with_past triplet and greedy loops.

Input names are discovered from the sessions; dtypes (fp32 or fp16 graphs) are taken from the session metadata.
The input-selection helper comes from ``seq2seq_translation.inference`` (the repo's existing greedy-session code).
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from seq2seq_translation.inference import checked_inputs

_DTYPES = {"tensor(float)": np.float32, "tensor(float16)": np.float16, "tensor(double)": np.float64,
           "tensor(int64)": np.int64, "tensor(int32)": np.int32, "tensor(bool)": np.bool_,
           "tensor(uint8)": np.uint8, "tensor(int8)": np.int8}


def np_dtype(onnx_type: str) -> np.dtype:
    if onnx_type not in _DTYPES:
        raise ValueError(f"unsupported ONNX tensor type {onnx_type!r}")
    return np.dtype(_DTYPES[onnx_type])


def find_model_file(model_dir: str | Path, role: str, override: str | None = None) -> Path:
    d = Path(model_dir)
    names = [override] if override else [f"{role}_model.onnx", f"{role}.onnx"]
    for n in names:
        if (d / n).exists():
            return d / n
    raise FileNotFoundError(f"no {role} ONNX file in {d} (tried {names})")


def open_session(path: str | Path, providers: list[str]):
    import onnxruntime as ort

    so = ort.SessionOptions()
    so.log_severity_level = 3
    return ort.InferenceSession(str(path), sess_options=so, providers=providers)


class CaptionSessions:
    """Encoder + decoder (+ optional decoder_with_past) with greedy generation with and without KV cache."""

    def __init__(self, model_dir: str | Path, providers: list[str], files: dict[str, str] | None = None,
                 decoder_start_token_id: int = 0, eos_token_id: int | None = None):
        files = files or {}
        self.model_dir = Path(model_dir)
        self.decoder_start_token_id = int(decoder_start_token_id)
        self.eos_token_id = eos_token_id
        self.encoder = open_session(find_model_file(self.model_dir, "encoder", files.get("encoder")), providers)
        self.decoder = open_session(find_model_file(self.model_dir, "decoder", files.get("decoder")), providers)
        self.decoder_past = None
        try:
            past_path = find_model_file(self.model_dir, "decoder_with_past", files.get("decoder_with_past"))
        except FileNotFoundError:
            past_path = None
        if past_path is not None:
            self.decoder_past = open_session(past_path, providers)
        self._enc_in = {i.name: i for i in self.encoder.get_inputs()}
        self._dec_in = [i.name for i in self.decoder.get_inputs()]
        self._dec_out = [o.name for o in self.decoder.get_outputs()]
        if "logits" not in self._dec_out:
            raise ValueError(f"decoder has no 'logits' output; outputs: {self._dec_out}")
        self._dec_dtypes = {i.name: np_dtype(i.type) for i in self.decoder.get_inputs()}
        if self.decoder_past is not None:
            self._past_in = [i.name for i in self.decoder_past.get_inputs()]
            self._past_out = [o.name for o in self.decoder_past.get_outputs()]
            self._past_dtypes = {i.name: np_dtype(i.type) for i in self.decoder_past.get_inputs()}
            for n in self._past_in:
                if n.startswith("past_key_values.") and self._present_name(n) not in self._dec_out:
                    raise ValueError(f"decoder_with_past input {n!r} has no matching decoder output "
                                     f"{self._present_name(n)!r}; decoder outputs: {self._dec_out}")

    @staticmethod
    def _present_name(past_input: str) -> str:
        return "present." + past_input[len("past_key_values."):]

    @property
    def providers(self) -> list[str]:
        return self.encoder.get_providers()

    def encode(self, pixel_values: np.ndarray) -> np.ndarray:
        if "pixel_values" in self._enc_in:
            name = "pixel_values"
        elif len(self._enc_in) == 1:
            name = next(iter(self._enc_in))
        else:
            raise ValueError(f"cannot pick the image input of the encoder; declared: {list(self._enc_in)}")
        x = pixel_values.astype(np_dtype(self._enc_in[name].type), copy=False)
        return self.encoder.run(None, {name: x})[0]

    @staticmethod
    def _cast(dtypes: dict[str, np.dtype], **arrays: np.ndarray) -> dict[str, np.ndarray]:
        return {k: (v.astype(dtypes[k], copy=False) if k in dtypes else v) for k, v in arrays.items()}

    def _decoder_feed(self, ids: np.ndarray, hidden: np.ndarray, mask: np.ndarray) -> dict[str, Any]:
        cand = self._cast(self._dec_dtypes, input_ids=ids, encoder_hidden_states=hidden,
                          encoder_attention_mask=mask)
        return checked_inputs("decoder", self._dec_in, ("input_ids",), **cand)

    def generate_no_cache(self, hidden: np.ndarray, steps: int) -> list[int]:
        """Greedy; every step re-runs the decoder on all tokens so far. Stops early at ``eos_token_id`` if set."""
        mask = np.ones(hidden.shape[:2], dtype=np.int64)
        out = [self.decoder_start_token_id]
        for _ in range(steps):
            feed = self._decoder_feed(np.array([out], dtype=np.int64), hidden, mask)
            logits = self.decoder.run(["logits"], feed)[0]
            nxt = int(np.argmax(logits[0, -1].astype(np.float32)))
            out.append(nxt)
            if self.eos_token_id is not None and nxt == self.eos_token_id:
                break
        return out[1:]

    def generate_cached(self, hidden: np.ndarray, steps: int) -> list[int]:
        """Greedy; first step with ``decoder``, the rest with ``decoder_with_past`` (one token per step)."""
        if self.decoder_past is None:
            raise RuntimeError("no decoder_with_past model available")
        mask = np.ones(hidden.shape[:2], dtype=np.int64)
        feed = self._decoder_feed(np.array([[self.decoder_start_token_id]], dtype=np.int64), hidden, mask)
        res = dict(zip(self._dec_out, self.decoder.run(None, feed), strict=True))
        state = {k: v for k, v in res.items() if k.startswith("present.")}
        out = [int(np.argmax(res["logits"][0, -1].astype(np.float32)))]
        while len(out) < steps and not (self.eos_token_id is not None and out[-1] == self.eos_token_id):
            cand = self._cast(self._past_dtypes, input_ids=np.array([[out[-1]]], dtype=np.int64),
                              encoder_hidden_states=hidden, encoder_attention_mask=mask)
            for n in self._past_in:
                if n.startswith("past_key_values."):
                    cand[n] = state[self._present_name(n)]
            feed = checked_inputs("decoder_with_past", self._past_in, ("input_ids",), **cand)
            res = dict(zip(self._past_out, self.decoder_past.run(None, feed), strict=True))
            state.update({k: v for k, v in res.items() if k.startswith("present.")})
            out.append(int(np.argmax(res["logits"][0, -1].astype(np.float32))))
        return out
