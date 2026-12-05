"""Tests for LocalDataSource and path normalization."""

from pathlib import Path

import pytest

from eval_viewer.datasource import LocalDataSource, normalize_rel_path
from eval_viewer.datasource.ssh import parse_gnu_find_index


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
