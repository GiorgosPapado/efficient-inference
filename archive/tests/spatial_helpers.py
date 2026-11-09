"""Tiny synthetic ONNX graphs standing in for the captioner / VQA models (no network, no downloads).

Toy captioner: encoder = mean-pool image -> linear -> hidden (B,3,4). Decoder logits for the next token depend on the
mean of all "decoder keys" (token embeddings so far) plus the mean encoder key, so the KV-cache path (concatenate the
new embedding to the past key) is mathematically identical to the full re-run.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto as T
from onnx import helper as h
from onnx import numpy_helper as nh

V, H, S = 11, 4, 3


def _weights(seed: int = 0, noise: float = 0.0) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    w = {"Wenc": rng.standard_normal((1, H)), "E": rng.standard_normal((V, H)), "Wout": rng.standard_normal((H, V))}
    pert = np.random.default_rng(seed + 100)
    return {k: (v + noise * pert.standard_normal(v.shape)).astype(np.float32) for k, v in w.items()}


def _init(name: str, arr: np.ndarray, half: bool):
    """Weights stored fp16 (then Cast to fp32) for the 'fp16' variant, so the graph needs only Cast + fp32 ops."""
    if not half:
        return [nh.from_array(arr, name)], []
    raw = nh.from_array(arr.astype(np.float16), name + "_h")
    return [raw], [h.make_node("Cast", [name + "_h"], [name], to=T.FLOAT)]


def _model(nodes, inputs, outputs, inits, name):
    g = h.make_graph(nodes, name, inputs, outputs, inits)
    m = h.make_model(g, opset_imports=[h.make_opsetid("", 18)])
    m.ir_version = 8
    onnx.checker.check_model(m)
    return m


def _vi(name, ty, shape):
    return h.make_tensor_value_info(name, ty, shape)


def build_encoder(weights, half=False):
    io_t = T.FLOAT16 if half else T.FLOAT
    inits, casts = _init("Wenc", weights["Wenc"], half)
    inits.append(nh.from_array(np.array([0, 3, 1], dtype=np.int64), "shape3"))
    inits.append(nh.from_array(np.array([2, 3], dtype=np.int64), "ax"))
    nodes = [h.make_node("Cast", ["pixel_values"], ["pix32"], to=T.FLOAT), *casts,
             h.make_node("ReduceMean", ["pix32", "ax"], ["pooled"], keepdims=1),
             h.make_node("Reshape", ["pooled", "shape3"], ["p3"]),
             h.make_node("MatMul", ["p3", "Wenc"], ["hid32"]),
             h.make_node("Cast", ["hid32"], ["last_hidden_state"], to=io_t)]
    return _model(nodes, [_vi("pixel_values", io_t, ["b", 3, "h", "w"])],
                  [_vi("last_hidden_state", io_t, ["b", S, H])], inits, "enc")


def _decoder(weights, half, with_past):
    hid_t = T.FLOAT16 if half else T.FLOAT
    inits, casts = [], []
    for k in ("E", "Wout"):
        i, c = _init(k, weights[k], half)
        inits += i
        casts += c
    inits.append(nh.from_array(np.array([1], dtype=np.int64), "ax1"))
    nodes = list(casts)
    nodes.append(h.make_node("Gather", ["E", "input_ids"], ["emb"], axis=0))
    inputs = [_vi("input_ids", T.INT64, ["b", 1 if with_past else "t"])]
    if with_past:
        inputs += [_vi("past_key_values.0.decoder.key", T.FLOAT, ["b", "p", H]),
                   _vi("past_key_values.0.encoder.key", T.FLOAT, ["b", S, H])]
        nodes += [h.make_node("Concat", ["past_key_values.0.decoder.key", "emb"], ["keys"], axis=1),
                  h.make_node("Identity", ["past_key_values.0.encoder.key"], ["enc_keys"])]
    else:
        inputs += [_vi("encoder_hidden_states", hid_t, ["b", S, H])]
        nodes += [h.make_node("Identity", ["emb"], ["keys"]),
                  h.make_node("Cast", ["encoder_hidden_states"], ["enc_keys"], to=T.FLOAT)]
    nodes += [h.make_node("ReduceMean", ["keys", "ax1"], ["km"], keepdims=1),
              h.make_node("ReduceMean", ["enc_keys", "ax1"], ["em"], keepdims=1),
              h.make_node("Add", ["km", "em"], ["ctx"]),
              h.make_node("MatMul", ["ctx", "Wout"], ["logits"])]
    outputs = [_vi("logits", T.FLOAT, ["b", 1, V]), _vi("present.0.decoder.key", T.FLOAT, ["b", "q", H])]
    nodes.append(h.make_node("Identity", ["keys"], ["present.0.decoder.key"]))
    if not with_past:
        outputs.append(_vi("present.0.encoder.key", T.FLOAT, ["b", S, H]))
        nodes.append(h.make_node("Identity", ["enc_keys"], ["present.0.encoder.key"]))
    return _model(nodes, inputs, outputs, inits, "dec_past" if with_past else "dec")


def write_caption_variant(d: Path, weights, half=False, with_past=True, start=1, with_pre=True) -> Path:
    d.mkdir(parents=True, exist_ok=True)
    onnx.save(build_encoder(weights, half), str(d / "encoder_model.onnx"))
    onnx.save(_decoder(weights, half, False), str(d / "decoder_model.onnx"))
    if with_past:
        onnx.save(_decoder(weights, half, True), str(d / "decoder_with_past_model.onnx"))
    (d / "config.json").write_text(json.dumps({"decoder_start_token_id": start, "eos_token_id": V - 1}))
    if with_pre:
        write_preprocessor_config(d)
    return d


def write_preprocessor_config(d: Path, **over) -> None:
    cfg = {"do_resize": True, "size": {"height": 8, "width": 8}, "resample": 2, "do_rescale": True,
           "rescale_factor": 1 / 255, "do_normalize": True, "image_mean": [0.5, 0.5, 0.5],
           "image_std": [0.5, 0.5, 0.5], **over}
    (d / "preprocessor_config.json").write_text(json.dumps(cfg))


def write_vqa(d: Path) -> Path:
    d.mkdir(parents=True, exist_ok=True)
    inits = [nh.from_array(np.array([2, 3], dtype=np.int64), "ax"),
             nh.from_array(np.random.default_rng(1).standard_normal((3, 5)).astype(np.float32), "W")]
    nodes = [h.make_node("ReduceMean", ["pixel_values", "ax"], ["pooled"], keepdims=0),
             h.make_node("MatMul", ["pooled", "W"], ["img_logits"]),
             h.make_node("Cast", ["input_ids"], ["ids_f"], to=T.FLOAT),
             h.make_node("ReduceMean", ["ids_f"], ["id_mean"], keepdims=1),
             h.make_node("Add", ["img_logits", "id_mean"], ["logits"])]
    m = _model(nodes, [_vi("pixel_values", T.FLOAT, ["b", 3, 8, 8]), _vi("input_ids", T.INT64, ["b", "seq"])],
               [_vi("logits", T.FLOAT, ["b", 5])], inits, "vqa")
    onnx.save(m, str(d / "model.onnx"))
    write_preprocessor_config(d)
    return d
