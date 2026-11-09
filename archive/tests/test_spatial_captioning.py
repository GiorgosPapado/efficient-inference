import json

import numpy as np
import pytest

pytest.importorskip("onnx")
pytest.importorskip("onnxruntime")
pytest.importorskip("PIL")

from spatial_captioning import bench  # noqa: E402
from spatial_captioning.cli import build_parser, main  # noqa: E402
from spatial_captioning.preprocess import load_preprocessor_config, preprocess_image  # noqa: E402
from spatial_captioning.runtime import CaptionSessions  # noqa: E402
from spatial_helpers import _weights, write_caption_variant, write_preprocessor_config, write_vqa  # noqa: E402

CPU = ["CPUExecutionProvider"]


def make_cfg(tmp_path, variants, vqa_dir=None):
    return {"paths": {"results_dir": str(tmp_path / "out")}, "runtime": {"providers": []},
            "caption": {"variants": {k: str(v) for k, v in variants.items()}, "reference": "fp32", "steps": 6},
            "data": {"images": [], "n_synthetic": 2, "synthetic_size": 20},
            "vqa": {"model_dir": str(vqa_dir) if vqa_dir else "", "dynamic_dim": 4},
            "benchmark": {"seed": 3, "warmup": 1, "repeats": 2}}


def test_preprocess_uses_model_config(tmp_path):
    write_preprocessor_config(tmp_path, size={"height": 6, "width": 4}, image_mean=[1, 0, 0], image_std=[1, 2, 4],
                              rescale_factor=0.5)
    cfg = load_preprocessor_config(tmp_path)
    img = np.full((10, 10, 3), 8, dtype=np.uint8)
    out = preprocess_image(img, cfg)
    assert out.shape == (1, 3, 6, 4) and out.dtype == np.float32
    np.testing.assert_allclose(out[0, :, 0, 0], [(4 - 1) / 1, 4 / 2, 4 / 4], rtol=1e-5)
    assert not np.allclose(out, 8 / 255)  # not the /255-only path


def test_preprocess_errors(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_preprocessor_config(tmp_path)
    with pytest.raises(ValueError):
        preprocess_image(np.zeros((4, 4, 3), np.uint8), {"do_resize": True, "size": {"weird": 1}})
    with pytest.raises(ValueError):
        preprocess_image(np.zeros((4, 4, 3), np.uint8), {"do_resize": False, "do_normalize": True})


def test_shortest_edge_and_center_crop():
    cfg = {"size": {"shortest_edge": 8}, "do_center_crop": True, "crop_size": {"height": 8, "width": 8},
           "do_normalize": False}
    out = preprocess_image(np.zeros((16, 32, 3), np.uint8), cfg)
    assert out.shape == (1, 3, 8, 8)


def test_cache_and_no_cache_agree_and_handle_fp16(tmp_path):
    w = _weights()
    d32 = write_caption_variant(tmp_path / "fp32", w)
    d16 = write_caption_variant(tmp_path / "fp16", w, half=True)
    pix = bench.load_pixel_inputs(make_cfg(tmp_path, {"fp32": d32}), d32)[0]
    for d, dt in ((d32, np.float32), (d16, np.float16)):
        s = CaptionSessions(d, CPU, decoder_start_token_id=1)
        hidden = s.encode(pix)
        assert hidden.dtype == dt
        assert s.generate_no_cache(hidden, 6) == s.generate_cached(hidden, 6)
        assert len(s.generate_cached(hidden, 6)) == 6


def test_eos_stops(tmp_path):
    d = write_caption_variant(tmp_path / "m", _weights())
    s = CaptionSessions(d, CPU, decoder_start_token_id=1, eos_token_id=None)
    pix = bench.load_pixel_inputs(make_cfg(tmp_path, {"fp32": d}), d)[0]
    hid = s.encode(pix)
    first = s.generate_no_cache(hid, 1)[0]
    s2 = CaptionSessions(d, CPU, decoder_start_token_id=1, eos_token_id=first)
    assert s2.generate_no_cache(hid, 6) == [first] and s2.generate_cached(hid, 6) == [first]


def test_cache_requires_past_model(tmp_path):
    d = write_caption_variant(tmp_path / "m", _weights(), with_past=False)
    s = CaptionSessions(d, CPU, decoder_start_token_id=1)
    assert s.decoder_past is None
    with pytest.raises(RuntimeError):
        s.generate_cached(np.zeros((1, 3, 4), np.float32), 2)


def test_token_agreement():
    assert bench.token_agreement([1, 2, 3], [1, 2, 3]) == {"exact": True, "token_agreement": 1.0,
                                                           "first_divergence": None}
    r = bench.token_agreement([1, 2, 3], [1, 9, 3, 4])
    assert not r["exact"] and r["first_divergence"] == 1 and r["token_agreement"] == pytest.approx(0.5)
    assert bench.token_agreement([1, 2], [1, 2, 3])["first_divergence"] == 2


def test_compare_variants_detects_agreement_and_difference(tmp_path):
    w = _weights()
    dirs = {"fp32": write_caption_variant(tmp_path / "fp32", w),
            "fp16": write_caption_variant(tmp_path / "fp16", w, half=True),
            "noisy": write_caption_variant(tmp_path / "noisy", _weights(noise=5.0))}
    cfg = make_cfg(tmp_path, {**dirs, "int8": tmp_path / "absent"})
    pix = bench.load_pixel_inputs(cfg, dirs["fp32"])
    res = bench.compare_variants(cfg, pix)["variants"]
    assert res["fp32"]["cache_matches_no_cache"] is True
    assert res["fp16"]["encoder_max_abs_diff"] < 1e-1 and res["fp16"]["encoder_min_cosine"] > 0.99
    assert res["noisy"]["encoder_max_abs_diff"] > res["fp16"]["encoder_max_abs_diff"]
    assert res["noisy"]["all_sequences_exact"] is False
    assert res["int8"]["status"] == "missing"


def test_benchmark_caption_rows(tmp_path):
    d = write_caption_variant(tmp_path / "m", _weights())
    cfg = make_cfg(tmp_path, {"fp32": d})
    res = bench.benchmark_caption(cfg, str(d), bench.load_pixel_inputs(cfg, d))
    assert {"encoder", "decode_no_cache", "decode_with_cache", "cache_speedup_median"} <= set(res["rows"])
    assert res["rows"]["decode_with_cache"]["n"] == 2 and res["rows"]["decode_no_cache"]["steps"] == 6


def test_token_ids_need_config(tmp_path):
    with pytest.raises(ValueError):
        bench.resolve_token_ids(make_cfg(tmp_path, {}), tmp_path)


def test_token_ids_partial_yaml_reads_config(tmp_path):
    import json
    (tmp_path / "config.json").write_text(json.dumps({"decoder_start_token_id": 7, "eos_token_id": 9}))
    cfg = make_cfg(tmp_path, {})
    cfg.setdefault("caption", {})["decoder_start_token_id"] = 3
    assert bench.resolve_token_ids(cfg, tmp_path) == (3, 9)
    cfg["caption"] = {"eos_token_id": 4}
    assert bench.resolve_token_ids(cfg, tmp_path) == (7, 4)


def test_vqa_benchmark(tmp_path):
    v = write_vqa(tmp_path / "vqa")
    res = bench.benchmark_vqa(make_cfg(tmp_path, {}, v))
    names = {i["name"]: i for i in res["inputs"]}
    assert names["pixel_values"]["source"] == "preprocessed synthetic image"
    assert names["input_ids"]["shape"] == [1, 4]
    assert res["outputs"][0]["shape"] == [1, 5] and res["stats"]["n"] == 2 and res["used_model_preprocessing"]


def test_vqa_input_override(tmp_path):
    v = write_vqa(tmp_path / "vqa")
    cfg = make_cfg(tmp_path, {}, v)
    cfg["vqa"]["inputs"] = {"input_ids": {"shape": [1, 7], "fill": 2}}
    res = bench.benchmark_vqa(cfg)
    assert [i for i in res["inputs"] if i["name"] == "input_ids"][0]["shape"] == [1, 7]


def test_cli_end_to_end(tmp_path):
    w = _weights()
    dirs = {"fp32": write_caption_variant(tmp_path / "fp32", w), "fp16": write_caption_variant(tmp_path / "f", w, True)}
    v = write_vqa(tmp_path / "vqa")
    cfg = make_cfg(tmp_path, dirs, v)
    import yaml

    p = tmp_path / "c.yaml"
    p.write_text(yaml.safe_dump(cfg))
    for step in ("bench-caption", "compare-variants", "bench-vqa"):
        assert main([step, "--config", str(p)]) == 0
    out = tmp_path / "out"
    assert json.loads((out / "compare_variants.json").read_text())["reference"] == "fp32"
    assert "KV-cache" in (out / "bench_caption.md").read_text()
    assert "VQA" in (out / "bench_vqa.md").read_text()
    with pytest.raises(SystemExit):
        build_parser().parse_args(["nonsense"])
