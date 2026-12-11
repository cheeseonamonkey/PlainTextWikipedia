"""Edge cases: empty corpora, sha-less indexes, missing URLs, pool_pack and
package_languages regressions from the audit."""
import hashlib
import json
import os
import subprocess
import sys

import pytest

import dataset as dataset_mod
import export as export_mod
from conftest import write_canonical

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def run_cli(args, **kw):
    return subprocess.run([sys.executable] + args, capture_output=True,
                          text=True, cwd=ROOT, **kw)


# ---- empty corpus ------------------------------------------------------------

def test_empty_corpus_txtgz_no_crash(tmp_path):
    """Audit H1: 0 articles + txtgz used to IndexError."""
    text, index = write_canonical(tmp_path, "empty", [])
    out = str(tmp_path / "out")
    r = run_cli(["export.py", "--text", text, "--index", index,
                 "--format", "txtgz", "--out", out])
    assert r.returncode == 0, r.stderr
    assert os.path.exists(os.path.join(out, "txtgz",
                                       "empty.txtgz.manifest.json"))


def test_empty_corpus_all_formats(tmp_path):
    text, index = write_canonical(tmp_path, "empty", [])
    out = str(tmp_path / "out")
    r = run_cli(["export.py", "--text", text, "--index", index,
                 "--format", "dump", "--out", out])
    assert r.returncode == 0, r.stderr
    assert os.path.getsize(os.path.join(out, "empty.dump.txt")) == 0


def test_shard_articles_zero_clean_error(tmp_path):
    """Audit H2."""
    text, index = write_canonical(
        tmp_path, "x", [{"title": "t", "url": None, "text": "body"}])
    r = run_cli(["export.py", "--text", text, "--index", index,
                 "--format", "txtgz", "--shard-articles", "0",
                 "--out", str(tmp_path / "o")])
    assert r.returncode != 0
    assert "must be >= 1" in r.stderr
    assert "ZeroDivisionError" not in r.stderr


# ---- sha-less index ------------------------------------------------------------

def test_shaless_index_accepted(tmp_path):
    """Indexes without sha256 are accepted (verified when present only)."""
    text, index = write_canonical(
        tmp_path, "nosha", [{"title": "t", "url": None, "text": "abc"}])
    idx = json.load(open(index))
    for e in idx["articles"]:
        del e["sha256"]
    json.dump(idx, open(index, "w"))
    arts = dataset_mod.read_canonical(text, index)
    assert arts[0]["text"] == "abc"
    out = os.path.join(tmp_path, "o.txt")
    _s, _i, loaded = export_mod.load_canonical(text, index)
    export_mod.export_dump(loaded, out)
    assert open(out, encoding="utf-8").read() == "abc"


def test_corrupt_index_hash_detected(tmp_path):
    text, index = write_canonical(
        tmp_path, "bad", [{"title": "t", "url": None, "text": "abc"}])
    idx = json.load(open(index))
    idx["articles"][0]["sha256"] = "0" * 64
    json.dump(idx, open(index, "w"))
    with pytest.raises(dataset_mod.DatasetUnavailable):
        dataset_mod.read_canonical(text, index)


# ---- missing URLs ---------------------------------------------------------------

def test_missing_urls_column_not_invented(tmp_path):
    """A corpus whose index carries no URLs: CSV must not invent a url column."""
    text, index = write_canonical(tmp_path, "nourl", [
        {"title": "a", "url": None, "text": "one"},
        {"title": "b", "url": None, "text": "two"},
    ])
    _s, _i, arts = export_mod.load_canonical(text, index)
    assert export_mod.columns_for(arts) == ["title", "text"]
    out = os.path.join(tmp_path, "o.csv")
    export_mod.export_csv(arts, out)
    assert open(out, encoding="utf-8").readline().strip() == "title,text"


def test_empty_text_article_roundtrip(tmp_path):
    text, index = write_canonical(tmp_path, "et", [
        {"title": "full", "url": None, "text": "body"},
        {"title": "empty", "url": None, "text": ""},
    ])
    arts = dataset_mod.read_canonical(text, index)
    assert [a["text"] for a in arts] == ["body", ""]
    out = os.path.join(tmp_path, "o.txt")
    _s, _i, loaded = export_mod.load_canonical(text, index)
    export_mod.export_dump(loaded, out)
    with open(text, "rb") as a, open(out, "rb") as b:
        assert a.read() == b.read()


# ---- pool_pack regressions --------------------------------------------------------

def test_pool_block_avg_validation(tmp_path):
    """Audit M5: non-power-of-two / tiny avg is a clean error, and small
    averages actually produce small blocks now."""
    import pool_pack
    with pytest.raises(SystemExit):
        list(pool_pack.cdc_blocks(b"x" * 100, avg=1000))  # generator: force it
    with pytest.raises(SystemExit):
        list(pool_pack.cdc_blocks(b"x" * 100, avg=0))
    blocks = list(pool_pack.cdc_blocks(b"abcdefgh" * 5000, avg=64))
    assert blocks and max(len(b) for _o, b in blocks) <= 256


def test_pool_pack_unpack_roundtrip_and_errors(tmp_path):
    src = tmp_path / "src"
    src.mkdir()
    (src / "a.txt").write_bytes(b"hello world " * 100)
    (src / "b.txt").write_bytes(b"hello world " * 100)  # duplicate content
    pool = str(tmp_path / "pool")
    r = run_cli(["pool_pack.py", "pack", str(src), pool,
                 "--block-avg", "1024"])
    assert r.returncode == 0, r.stderr
    out = str(tmp_path / "a.out")
    r = run_cli(["pool_pack.py", "unpack", pool, "a.txt", out])
    assert r.returncode == 0, r.stderr
    assert open(out, "rb").read() == b"hello world " * 100
    r = run_cli(["pool_pack.py", "unpack", pool, "nosuch.txt", out])
    assert r.returncode != 0 and "Traceback" not in r.stderr  # audit L4


def test_pool_pack_empty_dir_no_blob(tmp_path):
    src = tmp_path / "empty"
    src.mkdir()
    pool = str(tmp_path / "pool")
    r = run_cli(["pool_pack.py", "pack", str(src), pool])
    assert r.returncode == 0, r.stderr
    assert not os.path.exists(os.path.join(pool, "blob-0000.bin"))  # audit L4


# ---- package_languages regressions ----------------------------------------------

def test_chunk_suffix_any_length():
    """Audit L2: suffixes stay alphabetic + unique at any index."""
    import package_languages as pkg
    s = [pkg.chunk_suffix(i) for i in range(50000)]
    assert len(set(s)) == 50000
    assert all(x.isalpha() and x.islower() for x in s)
    assert s[0] == "aa" and s[675] == "zz" and s[676] == "aaa"
    assert s[18252] == "aaaa"  # used to be '{aa'


def test_registry_wiki_codes_complete():
    """Audit H4: no null wiki_code anywhere in the rebuilt registry."""
    reg = json.load(open(os.path.join(ROOT, "registry.json")))
    assert all(e["wiki_code"] for e in reg["languages"])
    codes = {e["key"]: e["wiki_code"] for e in reg["languages"]}
    assert codes["portuguese"] == "pt" and codes["french"] == "fr"
    assert codes["german"] == "de" and codes["spanish"] == "es"
    pub = json.load(open(os.path.join(ROOT, "publish", "registry.json")))
    assert all(e["wiki_code"] for e in pub["languages"])
