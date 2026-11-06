"""Tests for ofa_transformer.data using a synthetic fixture that mimics the real UCI EMG layout (no network)."""
import json
import zipfile

import numpy as np
import pytest

from ofa_transformer import data
from ofa_transformer.cli import build_parser, prepare_data

N_SUBJECTS = 10
SEG = 400   # samples (= ms at 1 kHz) per gesture hold
GAP = 300   # samples of class 0 between gestures


def _write_series(path, subject, series, with_class7, anomalies=False):
    """Tab separated, CRLF, header line, 1 ms steps: 0-block, then for each class a held block followed by a 0-block."""
    rng = np.random.default_rng(subject * 10 + series)
    classes = [1, 2, 3, 4, 5, 6] + ([7] if with_class7 else [])
    labels = [0] * GAP
    for c in classes:
        labels += [c] * SEG + [0] * GAP
    n = len(labels)
    x = rng.normal(loc=subject, scale=1.0 + 0.1 * subject, size=(n, 8)) * 1e-3
    lines = ["time\tchannel1\tchannel2\tchannel3\tchannel4\tchannel5\tchannel6\tchannel7\tchannel8\tclass"]
    for i in range(n):
        lines.append("\t".join([str(i + 1), *(f"{v:.6g}" for v in x[i]), str(labels[i])]))
    if anomalies:
        lines.insert(10, lines[9])                       # duplicate timestamp
        lines.append("99999\t1\t2\t3")                    # truncated last line
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(("\r\n".join(lines) + "\r\n").encode())


@pytest.fixture(scope="module")
def emg_root(tmp_path_factory):
    root = tmp_path_factory.mktemp("emg") / "EMG_data_for_gestures-master"
    for s in range(1, N_SUBJECTS + 1):
        for series in (1, 2):
            _write_series(root / f"{s:02d}" / f"{series}_raw_data_x.txt", s, series, with_class7=s in (3, 4),
                          anomalies=(s == 1 and series == 1))
    (root / "README.txt").write_text("not data\n")
    return root


@pytest.fixture(scope="module")
def recs(emg_root):
    return data.load_recordings(emg_root)


def test_find_and_parse(emg_root, recs):
    assert len(data.find_recordings(emg_root)) == 2 * N_SUBJECTS   # README ignored
    r = next(r for r in recs if r.subject == 1 and r.series == 1)
    assert r.x.shape[1] == 8 and r.x.dtype == np.float32
    assert r.anomalies["header_lines"] == 1
    assert r.anomalies["malformed_rows"] == 1
    assert r.anomalies["duplicate_or_backwards_time"] == 1
    assert np.all(np.diff(r.time_ms) > 0)
    clean = next(r for r in recs if r.subject == 2 and r.series == 1)
    assert sum(clean.anomalies.values()) == 1               # only the header line
    assert set(np.unique(clean.cls)) == {0, 1, 2, 3, 4, 5, 6}
    assert 7 in next(r for r in recs if r.subject == 3).cls


def test_parse_headerless_space_separated(tmp_path):
    p = tmp_path / "1_a.txt"
    p.write_text("1 0.1 0.2 0.3 0.4 0.5 0.6 0.7 0.8 1\n2 0.1 0.2 0.3 0.4 0.5 0.6 0.7 0.8 1\n")
    r = data.parse_recording_file(p, 1, 1)
    assert len(r.time_ms) == 2 and r.anomalies["header_lines"] == 0


def test_sampling_rate(recs):
    assert data.measure_sampling_rate(recs)["rate_hz"] == pytest.approx(1000.0, rel=1e-3)


def test_windowing_purity_and_class0_dropping(recs):
    r = next(r for r in recs if r.subject == 2 and r.series == 1)
    X, y, drops = data.window_recording(r, window_len=100, stride=30, classes=[1, 2, 3, 4, 5, 6])
    assert X.shape[1:] == (100, 8) and len(X) == len(y) > 0
    # every kept window lies entirely inside one held block: recompute the label of its first and last sample
    for i in (0, len(X) // 2, len(X) - 1):
        first = np.flatnonzero(np.all(r.x[:, :] == X[i][0], axis=1))
        assert len(first) >= 1
        start = first[0]
        assert np.all(r.cls[start:start + 100] == y[i]) and y[i] != 0
    assert drops["unmarked_or_unselected_majority"] > 0 and drops["impure"] > 0
    # lower purity admits boundary windows (more windows), still never labels a window 0
    X2, y2, _ = data.window_recording(r, 100, 30, [1, 2, 3, 4, 5, 6], purity=0.6)
    assert len(X2) > len(X) and 0 not in y2


def test_unselected_class_dropped(recs):
    r = next(r for r in recs if r.subject == 3 and r.series == 1)
    _, y_all, _ = data.window_recording(r, 100, 50, [1, 2, 3, 4, 5, 6, 7])
    _, y_six, _ = data.window_recording(r, 100, 50, [1, 2, 3, 4, 5, 6])
    assert 7 in y_all and 7 not in y_six


def test_windows_do_not_span_time_gaps():
    n = 600
    t = np.concatenate([np.arange(300), np.arange(300) + 5000]).astype(float)
    rec = data.Recording(1, 1, t, np.ones((n, 8), np.float32), np.ones(n, np.int16))
    X, _, _ = data.window_recording(rec, 200, 100, [1], gap_ms=100)
    assert len(X) == 4          # 2 windows in each 300-sample block
    X_nogap, _, _ = data.window_recording(rec, 200, 100, [1], gap_ms=1e9)
    assert len(X_nogap) == 5    # unbroken, windows would also straddle the jump


def test_resample_target_hz(recs):
    r = next(r for r in recs if r.subject == 2 and r.series == 1)
    ds, info = data.build_windows([r], 200, 100, [1, 2, 3, 4, 5, 6], target_hz=500.0, rate_hz=1000.0)
    assert ds.X.shape[1] == 100 and info["effective_rate_hz"] == 500.0 and len(ds) > 0


def test_build_windows_labels_and_subjects(recs):
    ds, info = data.build_windows(recs, 100, 50, [1, 2, 3, 4, 5, 6])
    assert info["window_len"] == 100 and ds.X.shape[2] == 8
    assert set(np.unique(ds.y)) == set(range(6)) and set(np.unique(ds.subject)) == set(range(1, N_SUBJECTS + 1))
    assert ds.class_names[0] == "rest"


def test_subject_split_disjoint_and_seeded():
    subs = np.repeat(np.arange(1, 21), 3)
    a = data.split_subjects(subs, {"train": 0.7, "val": 0.15, "test": 0.15}, seed=1)
    b = data.split_subjects(subs, {"train": 0.7, "val": 0.15, "test": 0.15}, seed=1)
    c = data.split_subjects(subs, {"train": 0.7, "val": 0.15, "test": 0.15}, seed=2)
    assert a == b and a != c
    assert [len(a[k]) for k in data.SPLITS] == [14, 3, 3]
    assert not set(a["train"]) & set(a["val"]) and not set(a["train"]) & set(a["test"])
    assert sorted(a["train"] + a["val"] + a["test"]) == list(range(1, 21))
    counts = data.split_subjects(subs, {"train": 10, "val": 5, "test": 5})
    assert [len(counts[k]) for k in data.SPLITS] == [10, 5, 5]
    with pytest.raises(ValueError):
        data.split_subjects(subs, {"train": 15, "val": 5, "test": 5})


def test_split_all_windows_of_subject_together_and_train_only_norm(recs):
    ds, _ = data.build_windows(recs, 100, 50, [1, 2, 3, 4, 5, 6])
    parts, info = data.split_and_normalise(ds, {"train": 6, "val": 2, "test": 2}, seed=0)
    for name, p in parts.items():
        assert set(np.unique(p.subject)) == set(info["subjects"][name])
    assert not set(parts["train"].subject) & set(parts["val"].subject)
    train_subjects = info["subjects"]["train"]
    raw_train = ds.X[np.isin(ds.subject, train_subjects)]
    raw_train_mean = raw_train.mean(axis=(0, 1))
    np.testing.assert_allclose(info["norm_mean"], raw_train_mean, rtol=1e-4, atol=1e-9)
    # normalised train is ~N(0,1) per channel; val/test are not (subject means differ), proving train-only statistics
    assert np.abs(parts["train"].X.mean(axis=(0, 1))).max() < 1e-3
    assert np.abs(parts["train"].X.std(axis=(0, 1)) - 1).max() < 1e-3
    held = np.concatenate([parts["val"].X, parts["test"].X])
    held_s = np.concatenate([parts["val"].subject, parts["test"].subject])
    per_subject = [np.abs(held[held_s == s].mean(axis=(0, 1))).max() for s in np.unique(held_s)]
    assert max(per_subject) > 0.1


def test_npz_round_trip(tmp_path):
    rng = np.random.default_rng(0)
    ds = data.WindowDataset(rng.normal(size=(5, 7, 3)), np.arange(5), np.arange(5) // 2, ["a", "b", "c", "d", "e"],
                            {"sampling_rate_hz": 123.0})
    p, mp = data.save_npz(tmp_path / "x.npz", ds)
    assert mp.name == "x.meta.json" and json.loads(mp.read_text())["n_channels"] == 3
    back = data.load_npz(p)
    np.testing.assert_array_equal(back.X, ds.X.astype(np.float32))
    np.testing.assert_array_equal(back.y, ds.y)
    np.testing.assert_array_equal(back.subject, ds.subject)
    assert back.class_names == ds.class_names and back.meta["sampling_rate_hz"] == 123.0
    # subject and meta are optional
    np.savez(tmp_path / "bare.npz", X=np.zeros((2, 4, 1), np.float32), y=np.array([0, 1]))
    bare = data.load_npz(tmp_path / "bare.npz")
    assert bare.subject is None and bare.meta == {}
    with pytest.raises(ValueError):
        data.WindowDataset(np.zeros((2, 3)), np.zeros(2))
    np.savez(tmp_path / "bad.npz", X=np.zeros((2, 4, 1)))
    with pytest.raises(ValueError, match="'X' and 'y'"):
        data.load_npz(tmp_path / "bad.npz")


def test_zip_path_traversal_refused(tmp_path):
    for evil in ("../escape.txt", "a/../../escape.txt", "/abs.txt", "C:\\abs.txt", "..\\escape.txt"):
        z = tmp_path / "evil.zip"
        with zipfile.ZipFile(z, "w") as zf:
            zf.writestr("ok.txt", "fine")
            zf.writestr(evil, "bad")
        out = tmp_path / "out"
        with pytest.raises(ValueError, match="Refusing"):
            data.safe_extract(z, out)
        assert not (out / "ok.txt").exists()          # validation happens before anything is written
    assert not (tmp_path / "escape.txt").exists()
    good = tmp_path / "good.zip"
    with zipfile.ZipFile(good, "w") as zf:
        zf.writestr("top/01/1_a.txt", "x")
    assert [p.name for p in data.safe_extract(good, tmp_path / "ok")] == ["1_a.txt"]


def test_download_zip_uses_existing_file_and_records_sha(tmp_path):
    z = tmp_path / data.UCI_ZIP_NAME
    z.write_bytes(b"abc")
    info = data.download_zip("http://invalid.invalid/none", tmp_path, expected_size=3)
    assert info["size_bytes"] == 3 and not info["downloaded_now"]
    assert info["sha256"] == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
    assert json.loads((tmp_path / (data.UCI_ZIP_NAME + ".json")).read_text())["sha256"] == info["sha256"]
    z.write_bytes(b"abcd")                          # wrong size -> tries to re-download -> fails offline
    with pytest.raises(OSError):
        data.download_zip("http://invalid.invalid/none", tmp_path, expected_size=3, timeout_s=5)


def test_default_data_dir_env(monkeypatch, tmp_path):
    monkeypatch.setenv("EFFICIENT_INFERENCE_DATA", str(tmp_path))
    assert data.default_data_dir() == tmp_path


def test_prepare_data_end_to_end_from_zip(emg_root, tmp_path):
    zpath = tmp_path / "cache" / data.UCI_ZIP_NAME
    zpath.parent.mkdir()
    with zipfile.ZipFile(zpath, "w") as zf:
        for f in emg_root.rglob("*.txt"):
            zf.write(f, f.relative_to(emg_root.parent).as_posix())
    cfg = {"data": {"data_dir": str(zpath.parent), "expected_size": zpath.stat().st_size},
           "windowing": {"window_ms": 100, "stride_ms": 50},
           "split": {"train": 6, "val": 2, "test": 2, "seed": 3}, "output": {"out_dir": str(tmp_path / "out")}}
    report = prepare_data(cfg)
    out = tmp_path / "out"
    assert (out / "data_report.json").is_file() and "Measured sampling rate" in (out / "data_report.md").read_text()
    assert report["sampling"]["rate_hz"] == pytest.approx(1000.0, rel=1e-3)
    assert [report["splits"][k]["n_subjects"] for k in data.SPLITS] == [6, 2, 2]
    assert any("class 7" in w for w in report["warnings"])
    assert report["anomalies"]["counts"]["malformed_rows"] == 1
    tr = data.load_npz(out / "windows_train.npz")
    assert tr.X.shape[1:] == (100, 8) and tr.subject is not None and tr.meta["split"] == "train"


def test_cli_parser():
    args = build_parser().parse_args(["prepare-data", "--set", "split.seed=3"])
    assert args.command == "prepare-data" and args.overrides == ["split.seed=3"]
    with pytest.raises(SystemExit):
        build_parser().parse_args([])
