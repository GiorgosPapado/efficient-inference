import pytest

pytest.importorskip("PIL")

from thermal_detection import cli
from thermal_detection.config import DEFAULT_CONFIG, load_config
from thermal_detection.quantize import ImageCalibrationReader, calibration_paths
from thermal_helpers import make_yolo_dataset


def test_default_config_loads_and_overrides():
    cfg = load_config(DEFAULT_CONFIG, ["train.batch_size=4", "subset=full"])
    assert cfg["train"]["batch_size"] == 4 and cfg["subset"] == "full"
    assert cfg["export"]["opset"] == 17 and cfg["model"]["input_size"] == 320
    assert cfg["data_dir"] is None  # the dataset location is never committed


def test_config_validation(tmp_path):
    with pytest.raises(ValueError):
        load_config(DEFAULT_CONFIG, ["model.input_size=300"])
    with pytest.raises(ValueError):
        load_config(DEFAULT_CONFIG, ["subset=tiny"])
    with pytest.raises(ValueError):
        load_config(DEFAULT_CONFIG, ["train.batch_size=0"])
    with pytest.raises(ValueError):
        load_config(DEFAULT_CONFIG, ["roboflow.api_key=abc"])
    bad = tmp_path / "c.yaml"
    bad.write_text("seed: 1\n", encoding="utf-8")
    with pytest.raises(ValueError, match="missing required key"):
        load_config(bad)


@pytest.mark.parametrize("cmd", cli.COMMANDS)
def test_parser_accepts_every_command(cmd):
    args = cli.build_parser().parse_args([cmd, "--set", "seed=3", "--set", "subset=short"])
    assert args.command == cmd and args.overrides == ["seed=3", "subset=short"]
    assert args.config == DEFAULT_CONFIG


def test_parser_rejects_unknown_and_flags():
    with pytest.raises(SystemExit):
        cli.build_parser().parse_args(["bogus"])
    assert cli.build_parser().parse_args(["export", "--with-nms"]).with_nms is True
    assert cli.build_parser().parse_args(["evaluate", "--no-pytorch"]).no_pytorch is True


def test_prepare_check_cli(tmp_path, monkeypatch, capsys):
    root = make_yolo_dataset(tmp_path / "ds")
    monkeypatch.setenv("THERMAL_DATA_DIR", str(root))
    assert cli.main(["prepare-check", "--set", "subset=short"]) == 0
    assert "OK: True" in capsys.readouterr().out
    assert cli.main(["prepare-check", "--set", "expected_counts={train: 9}"]) == 1


def test_calibration_reader(tmp_path):
    root = make_yolo_dataset(tmp_path / "ds")
    paths = calibration_paths(root, 3)
    assert len(paths) == 3
    reader = ImageCalibrationReader(paths, 32, "images")
    batches = []
    while (b := reader.get_next()) is not None:
        batches.append(b)
    assert len(batches) == 3 and batches[0]["images"].shape == (1, 3, 32, 32)
    assert batches[0]["images"].dtype.name == "float32"
    reader.rewind()
    assert reader.get_next() is not None
    with pytest.raises(ValueError):
        ImageCalibrationReader([], 32)
