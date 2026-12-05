"""Tests for LocalDataSource and path normalization."""

import io
import tarfile
from pathlib import Path

import pytest

from eval_viewer.datasource import LocalDataSource, normalize_rel_path
from eval_viewer.datasource.ssh import extract_tar_texts, parse_gnu_find_index


def test_normalize_rel_path():
    assert normalize_rel_path("") == ""
    assert normalize_rel_path(".") == ""
    assert normalize_rel_path("a/b/c.json") == "a/b/c.json"
    assert normalize_rel_path("a\\b\\c.json") == "a/b/c.json"
    with pytest.raises(ValueError):
        normalize_rel_path("../secret.txt")


def test_local_datasource_operations(tmp_path: Path):
    (tmp_path / "run1").mkdir()
    (tmp_path / "run1" / "metrics.json").write_text('{"ok": true}', encoding="utf-8")
    (tmp_path / ".hidden").write_text("ignored", encoding="utf-8")

    ds = LocalDataSource(tmp_path)
    entries = ds.list_dir("")
    assert [e.name for e in entries] == ["run1"]
    assert ds.exists("run1/metrics.json")
    assert ds.is_dir("run1")
    assert ds.read_text("run1/metrics.json") == '{"ok": true}'
    assert ds.materialize_local("run1/metrics.json") == (tmp_path / "run1" / "metrics.json").resolve()


def test_parse_gnu_find_index():
    sample = (
        "d\tpart1/seg_1\t4096\t1700000000.0\n"
        "f\tpart1/seg_1/metrics.json\t256\t1700000005.5\n"
        "f\tpart1/.hidden\t10\t1700000000.0\n"
    )
    by_parent, by_path = parse_gnu_find_index(sample)
    assert "part1/.hidden" not in by_path
    assert "part1/seg_1/metrics.json" in by_path
    assert by_path["part1/seg_1/metrics.json"].size == 256
    assert [e.name for e in by_parent["part1/seg_1"]] == ["metrics.json"]


def test_extract_tar_texts_and_local_batch(tmp_path: Path):
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:") as tf:
        payload = b'{"trial": 1, "reward": 1.0}'
        info = tarfile.TarInfo(name="./seg/turn_timings/trial_1.json")
        info.size = len(payload)
        tf.addfile(info, io.BytesIO(payload))

    extracted = extract_tar_texts(buf.getvalue())
    assert extracted == {"seg/turn_timings/trial_1.json": '{"trial": 1, "reward": 1.0}'}

    (tmp_path / "a.txt").write_text("hello", encoding="utf-8")
    ds = LocalDataSource(tmp_path)
    assert ds.read_texts_batch(["a.txt", "missing.txt"]) == {"a.txt": "hello"}
