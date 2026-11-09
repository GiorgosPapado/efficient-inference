import numpy as np
import pytest

pytest.importorskip("PIL")

from thermal_detection import data
from thermal_detection.augment import augment, hflip
from thermal_helpers import COUNTS, make_yolo_dataset


@pytest.fixture()
def root(tmp_path):
    return make_yolo_dataset(tmp_path / "ds")


def test_validate_ok_and_counts(root):
    rep = data.validate_dataset(root, 1, expected=COUNTS)
    assert rep["ok"], rep
    assert rep["splits"]["train"]["images"] == 5
    assert rep["splits"]["train"]["empty_images"] == 1
    assert rep["splits"]["test"]["boxes"] == 3
    assert "train" in data.format_report(rep)


def test_count_mismatch_is_reported(root):
    rep = data.validate_dataset(root, 1, expected={"train": 6})
    assert not rep["ok"]
    assert rep["count_errors"] == ["train: expected 6 images, found 5"]


def test_missing_and_orphan_labels_and_bad_class(root):
    (root / "train" / "labels" / "train_0.txt").unlink()
    (root / "train" / "labels" / "ghost.txt").write_text("0 0.5 0.5 0.1 0.1", encoding="utf-8")
    (root / "valid" / "labels" / "valid_0.txt").write_text("3 0.5 0.5 0.1 0.1", encoding="utf-8")
    rep = data.validate_dataset(root, 1)
    assert rep["splits"]["train"]["missing_labels"] == 1
    assert rep["splits"]["train"]["orphan_labels"] == 1
    assert rep["splits"]["valid"]["bad_classes"] == 1
    assert not rep["ok"]


def test_malformed_label_lines(tmp_path):
    f = tmp_path / "a.txt"
    f.write_text("0 0.5 0.5 0.2\n0 x 0.5 0.2 0.2\n0 0.5 0.5 2.0 0.2\n0 0.5 0.5 0.2 0.4\n", encoding="utf-8")
    boxes, classes, problems = data.parse_label_file(f)
    assert len(problems) == 3
    np.testing.assert_allclose(boxes, [[0.4, 0.3, 0.6, 0.7]], atol=1e-6)
    assert classes.tolist() == [0]


def test_list_split_limit_and_load(root):
    all_s = data.list_split(root, "train")
    assert len(all_s) == 5
    two = data.list_split(root, "train", limit=2)
    assert len(two) == 2 and two[0].image == all_s[0].image
    img = data.load_image(all_s[0].image, 32)
    assert img.shape == (32, 32, 3) and img.dtype == np.uint8
    x = data.to_input(img)
    assert x.shape == (1, 3, 32, 32) and x.dtype == np.float32 and x.max() <= 1.0
    with pytest.raises(FileNotFoundError):
        data.list_split(root, "nope")


def test_resolve_data_dir(tmp_path, monkeypatch, root):
    monkeypatch.delenv(data.DATA_DIR_ENV, raising=False)
    with pytest.raises(ValueError):
        data.resolve_data_dir(None)
    assert data.resolve_data_dir(str(root)) == root
    assert data.resolve_data_dir(str(root), "short") == root  # already contains train/
    assert data.resolve_data_dir(str(tmp_path), "short") == tmp_path / "thermal_recognition_short"
    monkeypatch.setenv(data.DATA_DIR_ENV, str(root))
    assert data.resolve_data_dir("ignored") == root


def test_hflip_boxes_and_augment_is_seeded():
    img = np.arange(4 * 4 * 3, dtype=np.uint8).reshape(4, 4, 3)
    boxes = np.array([[0.1, 0.2, 0.4, 0.6]], np.float32)
    fimg, fb = hflip(img, boxes)
    np.testing.assert_allclose(fb, [[0.6, 0.2, 0.9, 0.6]], atol=1e-6)
    assert (fimg[:, 0] == img[:, -1]).all()
    cfg = {"hflip": 0.5, "brightness": 0.3, "contrast": 0.3}
    a = augment(img, boxes, np.random.default_rng(1), cfg)
    b = augment(img, boxes, np.random.default_rng(1), cfg)
    assert (a[0] == b[0]).all() and (a[1] == b[1]).all()
