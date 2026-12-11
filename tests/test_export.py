"""Export round-trips over the REAL dev-data, parametrized across the
script-diverse subset. Content equality is the contract: dump/csv/parquet/
txtgz must all give back the canonical articles exactly."""
import csv
import gzip
import io
import json
import os
import sys

import pytest

import export as export_mod
from conftest import DIVERSE, body_articles, canonical_bytes

csv.field_size_limit(sys.maxsize)  # consumers must raise this (REVIEW.md)
pytestmark = pytest.mark.usefixtures("dev_datasets")


def _canonical_bytes(ds):
    return canonical_bytes(ds)


@pytest.mark.parametrize("key", DIVERSE)
def test_dump_roundtrip(dev_datasets, key, tmp_path):
    ds = dev_datasets[key]
    arts = body_articles(ds)
    out = os.path.join(tmp_path, "o.txt")
    export_mod.export_dump(arts, out)
    with open(out, "rb") as fh:
        assert fh.read() == _canonical_bytes(ds)


@pytest.mark.parametrize("key", DIVERSE)
def test_csv_roundtrip(dev_datasets, key, tmp_path):
    ds = dev_datasets[key]
    arts = body_articles(ds)
    out = os.path.join(tmp_path, "o.csv")
    export_mod.export_csv(arts, out)
    with open(out, newline="", encoding="utf-8") as fh:
        rows = list(csv.reader(fh))
    assert rows[0] == ["title", "url", "text"]
    assert len(rows) - 1 == len(arts)
    for row, a in zip(rows[1:], arts):
        assert row[0] == (a["title"] or "")
        assert row[1] == (a["url"] or "")
        assert row[2] == a["body"]


@pytest.mark.parametrize("key", ["inuktitut", "gothic", "tigre", "xhosa"])
def test_parquet_roundtrip(dev_datasets, key, tmp_path):
    pq = pytest.importorskip("pyarrow.parquet")
    ds = dev_datasets[key]
    arts = body_articles(ds)
    out = os.path.join(tmp_path, "o.parquet")
    export_mod.export_parquet(arts, out)
    t = pq.read_table(out).to_pydict()
    assert t["title"] == [a["title"] for a in arts]
    assert t["text"] == [a["body"] for a in arts]
    assert t["url"] == [a["url"] for a in arts]


@pytest.mark.parametrize("key", DIVERSE)
def test_txtgz_roundtrip(dev_datasets, key, tmp_path):
    ds = dev_datasets[key]
    arts = body_articles(ds)
    shards = export_mod.export_txtgz(arts, str(tmp_path), key, 500)
    assert shards
    rejoined = b""
    for i, (name, _data) in enumerate(shards):
        with gzip.open(os.path.join(tmp_path, name), "rb") as fh:
            chunk = fh.read()
        if i:
            rejoined += b"\n"
        rejoined += chunk
    assert rejoined == _canonical_bytes(ds)


def test_export_via_adapter_cli(dev_datasets, tmp_path):
    """The --dataset path (through dataset.py) matches the direct path."""
    import subprocess
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    r = subprocess.run(
        [sys.executable, os.path.join(root, "export.py"), "--dataset",
         "inuktitut", "--format", "dump", "--out", str(tmp_path)],
        capture_output=True, text=True, cwd=root)
    assert r.returncode == 0, r.stderr
    with open(os.path.join(tmp_path, "inuktitut.dump.txt"), "rb") as fh:
        assert fh.read() == _canonical_bytes(dev_datasets["inuktitut"])
