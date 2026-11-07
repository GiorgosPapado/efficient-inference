"""Binding checkpoints to the data they were trained on, and the append-only test-scoring ledger (numpy/stdlib only).

Training never opens ``windows_test.npz``: the test hash and test subjects come from ``data_manifest.json`` (written by
``prepare-data``). ``evaluate`` recomputes everything from the files and compares it with the identity stored in the
checkpoint, so re-splitting (another ``split.seed``) or editing the npz files makes an old checkpoint unusable.
"""
from __future__ import annotations

import hashlib
import json
import os
import time
from pathlib import Path
from typing import Any

from . import data


class DataMismatchError(ValueError):
    """The data directory does not match the identity recorded in a checkpoint (or splits overlap)."""


class LedgerError(RuntimeError):
    """The test ledger refuses the request (already scored, over the arch cap, tampered, misplaced)."""


def assert_disjoint(subjects: dict[str, list[int]], what: str = "splits") -> None:
    names = list(subjects)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            both = set(subjects[a]) & set(subjects[b])
            if both:
                raise DataMismatchError(f"{what}: '{a}' and '{b}' share subjects {sorted(both)}")


def _read_meta_stats(data_dir: Path) -> dict[str, Any]:
    mp = data.split_file(data_dir, "train").with_name("windows_train.meta.json")
    meta = json.loads(mp.read_text(encoding="utf-8"))
    return {"norm_mean": meta.get("norm_mean"), "norm_std": meta.get("norm_std"), "split_seed": meta.get("split_seed")}


def training_identity(data_dir: str | Path, splits: tuple[str, ...] = ("train", "val")) -> dict[str, Any]:
    """Identity for a training run. Hashes/subjects of ``splits`` are recomputed from the files; those of every other
    split (test, search_val) are taken from ``data_manifest.json`` WITHOUT opening them. Asserts disjointness."""
    d = Path(data_dir)
    mp = d / data.MANIFEST_NAME
    if not mp.is_file():
        raise DataMismatchError(f"{mp} is missing: re-run `ofa-transformer prepare-data` (it writes the manifest the "
                                "checkpoints are bound to)")
    man = json.loads(mp.read_text(encoding="utf-8"))
    sha, subs = {}, {}
    for name, h in man["npz_sha256"].items():
        if name in splits:
            actual = data.sha256_file(data.split_file(d, name))
            if actual != h:
                raise DataMismatchError(f"windows_{name}.npz does not match data_manifest.json (file changed after "
                                        "prepare-data); re-run prepare-data")
            sha[name], subs[name] = actual, data.npz_subjects(data.split_file(d, name))
            if subs[name] != man["subjects"][name]:
                raise DataMismatchError(f"subjects of windows_{name}.npz differ from data_manifest.json")
        else:
            sha[name], subs[name] = h, list(man["subjects"][name])
    for need in splits:
        if need not in sha:
            raise DataMismatchError(f"{d} has no '{need}' split")
    assert_disjoint(subs, "data splits")
    stats = _read_meta_stats(d)
    return {"npz_sha256": sha, "subjects": subs, "norm_mean": stats["norm_mean"], "norm_std": stats["norm_std"],
            "split_seed": stats["split_seed"], "verified_splits": list(splits)}


def full_identity(data_dir: str | Path) -> dict[str, Any]:
    """Identity recomputed from every npz file on disk (including test). Used by ``evaluate``."""
    d = Path(data_dir)
    sha, subs = {}, {}
    for name in data.ALL_SPLITS:
        p = data.split_file(d, name)
        if p.is_file():
            sha[name], subs[name] = data.sha256_file(p), data.npz_subjects(p)
    stats = _read_meta_stats(d)
    return {"npz_sha256": sha, "subjects": subs, "norm_mean": stats["norm_mean"], "norm_std": stats["norm_std"],
            "split_seed": stats["split_seed"]}


def check_identity(ck_identity: dict[str, Any] | None, actual: dict[str, Any]) -> None:
    """Refuse (DataMismatchError) unless the files on disk are exactly the ones the checkpoint was trained on."""
    if not ck_identity:
        raise DataMismatchError("checkpoint carries no data identity (trained before provenance was recorded); "
                                "retrain it, it cannot be bound to a data split")
    for key in data.ALL_SPLITS:
        want, have = ck_identity["npz_sha256"].get(key), actual["npz_sha256"].get(key)
        if want != have:
            raise DataMismatchError(
                f"windows_{key}.npz sha256 differs from the checkpoint's data ({str(have)[:12]} on disk vs "
                f"{str(want)[:12]} in the checkpoint); the data was regenerated or edited after training")
    for key in data.ALL_SPLITS:
        if ck_identity["subjects"].get(key) != actual["subjects"].get(key):
            raise DataMismatchError(f"'{key}' subjects differ from the checkpoint: {actual['subjects'].get(key)} on "
                                    f"disk vs {ck_identity['subjects'].get(key)} in the checkpoint")
    if ck_identity.get("norm_mean") != actual["norm_mean"] or ck_identity.get("norm_std") != actual["norm_std"]:
        raise DataMismatchError("normaliser statistics differ from the checkpoint's")
    ck_subs = ck_identity["subjects"]
    for other in ("val", "search_val", "test"):
        if other in ck_subs and set(ck_subs[other]) & set(ck_subs["train"]):
            raise DataMismatchError(f"the checkpoint's '{other}' subjects intersect its train subjects")
    if set(actual["subjects"]["test"]) & set(ck_subs["train"]):
        raise DataMismatchError("test subjects intersect the checkpoint's train subjects")


# ----------------------------------------------------------------------------------------------- test ledger
GENESIS = "0" * 64


def _line_hash(line: str) -> str:
    return hashlib.sha256(line.encode("utf-8")).hexdigest()


def read_ledger(path: str | Path) -> list[dict[str, Any]]:
    """Read and verify the hash chain (each entry stores the sha256 of the previous raw line)."""
    p = Path(path)
    if not p.is_file():
        return []
    entries, prev = [], GENESIS
    for n, line in enumerate(p.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            e = json.loads(line)
        except json.JSONDecodeError as exc:
            raise LedgerError(f"{p} line {n} is not valid JSON; the ledger was edited") from exc
        if e.get("prev") != prev:
            raise LedgerError(f"{p} line {n}: hash chain broken; the ledger was edited (entry removed or changed)")
        entries.append(e)
        prev = _line_hash(line)
    return entries


def append_ledger(path: str | Path, entry: dict[str, Any]) -> dict[str, Any]:
    """Append one chained JSON line (flushed and fsynced) and return the stored entry."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    prev = GENESIS
    if p.is_file():
        lines = [ln for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip()]
        if lines:
            read_ledger(p)
            prev = _line_hash(lines[-1])
    full = {"ts": time.strftime("%Y-%m-%dT%H:%M:%S%z"), **entry, "prev": prev}
    with open(p, "a", encoding="utf-8", newline="\n") as fh:
        fh.write(json.dumps(full, sort_keys=True, default=str) + "\n")
        fh.flush()
        os.fsync(fh.fileno())
    return full


def check_ledger_placement(ledger: str | Path, run_dir: str | Path) -> None:
    """The ledger must not live inside the run directory (deleting a run would erase its test history)."""
    lp, rd = Path(ledger).resolve(), Path(run_dir).resolve()
    if rd == lp.parent or rd in lp.parents:
        raise LedgerError(f"ledger {lp} is inside the run directory {rd}; use a path outside it (test.ledger)")


def find_prior_scoring(entries: list[dict[str, Any]], ckpt_sha: str, weights_sha: str) -> dict[str, Any] | None:
    for e in entries:
        if e.get("event") == "start" and (e.get("checkpoint_sha256") == ckpt_sha
                                          or e.get("weights_sha256") == weights_sha):
            return e
    return None
