import functools

import pytest

from ofa_transformer import cli, paths
from ofa_transformer.elastic import SearchSpace


def test_default_configs_resolve_from_other_cwd(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    for name in ("data", "train", "search", "latency", "search_space"):
        assert paths.resolve_config(f"ofa_transformer/configs/{name}.yaml").exists()
    assert SearchSpace.from_yaml("ofa_transformer/configs/search_space.yaml").max_layers > 0


def test_cli_default_config_from_other_cwd(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    seen = []
    monkeypatch.setattr(cli, "prepare_data", lambda cfg: seen.append(cfg) or {"splits": {}, "warnings": []})
    assert cli.main(["prepare-data"]) == 0
    assert seen


def test_explicit_and_missing_config(tmp_path):
    f = tmp_path / "x.yaml"
    f.write_text("a: 1\n")
    assert paths.resolve_config(f) == f
    with pytest.raises(FileNotFoundError, match="pass an explicit --config"):
        paths.resolve_config(tmp_path / "nope.yaml")


def test_accepts_kwarg_signature():
    torch = pytest.importorskip("torch")  # export.py imports torch
    del torch
    from ofa_transformer import export

    def with_kw(model, dynamo=True): ...
    def without(model): ...
    def var_kw(model, **kw): ...

    assert export._accepts_kwarg(with_kw, "dynamo")
    assert not export._accepts_kwarg(without, "dynamo")
    assert export._accepts_kwarg(var_kw, "dynamo")

    @functools.wraps(with_kw)
    def wrapper(*a, **k): ...

    assert export._accepts_kwarg(wrapper, "dynamo")
