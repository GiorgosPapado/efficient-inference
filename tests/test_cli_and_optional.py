import numpy as np
import pytest

from bert_qa.cli import build_parser as bert_parser
from bert_qa.pipeline import benchmark_markdown, evaluation_markdown
from seq2seq_translation.cli import build_parser as s2s_parser
from seq2seq_translation.inference import greedy_decode_step_inputs


def test_bert_cli_parser():
    args = bert_parser().parse_args(["benchmark", "--set", "evaluate.subset_size=5", "--set", "benchmark.repeats=2"])
    assert args.step == "benchmark" and args.overrides == ["evaluate.subset_size=5", "benchmark.repeats=2"]
    with pytest.raises(SystemExit):
        bert_parser().parse_args(["nonsense"])


def test_seq2seq_cli_parser():
    assert s2s_parser().parse_args(["smoke"]).step == "smoke"


def test_bert_markdown_formatters():
    bench = {"seed": 1, "warmup": 2, "repeats": 3, "providers_used": ["CPUExecutionProvider"],
             "rows": [{"variant": "onnx", "tokens": 1, "realised_tokens": 8, "median_ms": 1.0, "p95_ms": 2.0,
                       "mean_ms": 1.5, "file_mb": 3.0}]}
    md = benchmark_markdown(bench)
    assert "CPUExecutionProvider" in md and "| onnx | 1 | 8 | 1.000 |" in md
    ev = {"dataset": "squad_v2", "split": "validation", "seed": 1, "subset_size": 10, "provider_used": "CPU",
          "rows": [{"variant": "onnx", "best_f1": 80.0, "best_exact": 70.0, "latency_in_seconds": 0.01}]}
    assert "subset_size=10" in evaluation_markdown(ev)


def test_step_input_selection():
    out = greedy_decode_step_inputs(["input_ids", "encoder_hidden_states"], input_ids=1, encoder_attention_mask=2,
                                    encoder_hidden_states=3)
    assert out == {"input_ids": 1, "encoder_hidden_states": 3}


def test_checked_inputs_raises_on_missing_required():
    from seq2seq_translation.inference import checked_inputs

    ok = checked_inputs("decoder", ["input_ids", "encoder_hidden_states"], ("input_ids", "encoder_hidden_states"),
                        input_ids=1, encoder_hidden_states=2, encoder_attention_mask=3)
    assert ok == {"input_ids": 1, "encoder_hidden_states": 2}
    with pytest.raises(ValueError, match="required"):
        checked_inputs("decoder", ["input_ids"], ("input_ids", "encoder_hidden_states"), input_ids=1,
                       encoder_hidden_states=2)
    with pytest.raises(ValueError, match="cannot supply"):
        checked_inputs("decoder", ["input_ids", "mystery"], ("input_ids",), input_ids=1)


def test_annotate_f1_status_flags_unverified():
    from bert_qa.pipeline import annotate_f1_status

    rows = [{"variant": "onnx_optimized", "best_f1": 80.0},
            {"variant": "onnx_optimized_int8", "best_f1": 78.5},
            {"variant": "onnx_optimized_fp16", "best_f1": 79.9}]
    with pytest.warns(UserWarning, match="UNVERIFIED"):
        annotate_f1_status(rows, 1.0)
    assert rows[1]["status"] == "UNVERIFIED" and rows[2]["status"] == "ok"
    failed = [{"variant": "onnx_optimized", "best_f1": 80.0}, {"variant": "onnx_optimized_int8", "error": "boom"}]
    with pytest.warns(UserWarning):
        annotate_f1_status(failed, 1.0)
    assert failed[1]["status"] == "UNVERIFIED"


def test_custom_onnx_config_outputs():
    pytest.importorskip("optimum.exporters.onnx")
    from seq2seq_translation.onnx_config import CustomOnnxConfig

    assert CustomOnnxConfig.NORMALIZED_CONFIG_CLASS is not None


def test_combined_session_with_tiny_graph(tmp_path):
    onnx = pytest.importorskip("onnx")
    pytest.importorskip("onnxruntime")
    from onnx import TensorProto, helper

    from seq2seq_translation.inference import CombinedSeq2SeqSession

    def save(name, inputs, outputs, nodes):
        g = helper.make_graph(nodes, name, inputs, outputs)
        m = helper.make_model(g, opset_imports=[helper.make_opsetid("", 13)])
        m.ir_version = 8
        onnx.save(m, str(tmp_path / f"{name}.onnx"))

    i64 = TensorProto.INT64
    f32 = TensorProto.FLOAT
    # Encoder: attention_mask -> float hidden states (identity-like cast).
    save("encoder_model",
         [helper.make_tensor_value_info("input_ids", i64, [1, None]),
          helper.make_tensor_value_info("attention_mask", i64, [1, None])],
         [helper.make_tensor_value_info("h", f32, [1, None])],
         [helper.make_node("Cast", ["attention_mask"], ["h"], to=f32)])
    # Decoder: always predicts token 2 (EOS) via one-hot logits of vocab 4.
    table = helper.make_tensor("table", f32, [4, 4], np.eye(4, dtype=np.float32).flatten().tolist())
    idx = helper.make_tensor("idx", i64, [1], [2])
    g = helper.make_graph(
        [helper.make_node("Constant", [], ["table_c"], value=table),
         helper.make_node("Constant", [], ["idx_c"], value=idx),
         helper.make_node("Gather", ["table_c", "idx_c"], ["row"], axis=0),
         helper.make_node("Unsqueeze", ["row", "axes"], ["logits"])],
        "decoder_model",
        [helper.make_tensor_value_info("input_ids", i64, [1, None]),
         helper.make_tensor_value_info("encoder_hidden_states", f32, [1, None])],
        [helper.make_tensor_value_info("logits", f32, [1, 1, 4])],
        initializer=[helper.make_tensor("axes", i64, [1], [0])],
    )
    m = helper.make_model(g, opset_imports=[helper.make_opsetid("", 13)])
    m.ir_version = 8
    onnx.save(m, str(tmp_path / "decoder_model.onnx"))

    class Tok:
        src_lang = None

        def __call__(self, text, return_tensors=None):
            return {"input_ids": np.array([[5, 6]]), "attention_mask": np.array([[1, 1]])}

        def get_lang_id(self, lang):
            return 3

        def decode(self, ids, skip_special_tokens=True):
            return " ".join(str(i) for i in ids if i not in (2,)) if skip_special_tokens else str(ids)

    s = CombinedSeq2SeqSession(tmp_path, ["CPUExecutionProvider"], Tok(), decoder_start_token_id=2, eos_token_id=2)
    # start=2, forced bos=3, then the stub decoder emits 2 (EOS) -> decoded "3".
    assert s.translate("x", "el", "en", max_new_tokens=5) == "3"
    assert Tok.src_lang is None  # shared tokenizer class not mutated
    _, timing = s.translate_timed("x", "el", "en", max_new_tokens=5)
    assert timing["input_tokens"] == 2 and timing["decoder_steps"] == 1 and timing["generated_tokens"] == 1
    asked = []
    real = s.decoder.run

    class Spy:
        def __getattr__(self, n):
            return getattr(s.decoder, n)

        def run(self, names, feed):
            asked.append(names)
            return real(names, feed)

    s.decoder = Spy()
    s.translate("x", "el", "en", max_new_tokens=5)
    assert asked and all(a == ["logits"] for a in asked)  # only logits are computed per step
    with pytest.raises(FileNotFoundError):  # ids not given and no config.json
        CombinedSeq2SeqSession(tmp_path, ["CPUExecutionProvider"], Tok())
    (tmp_path / "config.json").write_text('{"decoder_start_token_id": 2, "eos_token_id": 2, "pad_token_id": 1}')
    s2 = CombinedSeq2SeqSession(tmp_path, ["CPUExecutionProvider"], Tok())
    assert s2.pad_token_id == 1 and s2.eos_token_id == 2
