"""Store reader tests: the block store is the dev fleet's source of
truth. Round-trip a script/size-diverse set of packed languages
through store_reader and check the rebuilt canonical stream against
the pack manifest's recorded sha256 (the independent anchor, hashed
from the original files at pack time)."""
import json
import os
import shutil

import pytest

import dataset as dataset_mod
import pack_store
import store_reader

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
STORE = os.path.join(ROOT, "store")

# amis (Latin, small), greek (Greek script), thai (Thai script,
# 70 MB-cap fleet), chechen (Cyrillic stub farm, 78x ratio),
# urdu (Arabic script, original-cap fleet), tamil (Tamil script)
ROUNDTRIP = ["amis", "greek", "thai", "chechen", "urdu", "tamil"]


@pytest.mark.parametrize("key", ROUNDTRIP)
def test_reader_roundtrip_matches_manifest(key):
    rdr = store_reader.StoreReader(os.path.join(STORE, key))
    assert rdr.canonical_sha256() == rdr.manifest["canonical_sha256"]
    arts = list(rdr.iter_articles())
    assert len(arts) == rdr.manifest["articles"]
    assert [a["ordinal"] for a in arts] == list(range(len(arts)))
    # canonical layout: bodies joined by single \n separators
    rebuilt = len(arts) - 1 + sum(len(a["body"]) for a in arts)
    assert rebuilt == rdr.manifest["canonical_bytes"]


def test_store_dataset_serves_dev_fleet(dev_datasets):
    ds = dev_datasets["amis"]  # canonical.txt deleted; store-backed
    assert isinstance(ds, store_reader.StoreDataset)
    assert ds.availability == "dev"
    arts = ds.articles()
    assert len(arts) == 1909
    assert ds.capabilities()["has_text"] is True


def test_reader_rejects_corrupt_block(tmp_path):
    src = os.path.join(STORE, "amis")
    dst = os.path.join(tmp_path, "amis")
    shutil.copytree(src, dst)
    victim = os.path.join(dst, "block-0000.zst")
    with open(victim, "r+b") as fh:
        fh.seek(100)
        fh.write(b"X")
    rdr = store_reader.StoreReader(dst)
    with pytest.raises(dataset_mod.DatasetUnavailable):
        list(rdr.iter_articles())


def test_reader_rejects_unverified_pack(tmp_path):
    src = os.path.join(STORE, "amis")
    dst = os.path.join(tmp_path, "amis")
    shutil.copytree(src, dst)
    mpath = os.path.join(dst, "pack-manifest.json")
    man = json.load(open(mpath))
    man["verification"]["round_trip_pass"] = False
    with open(mpath, "w") as fh:
        json.dump(man, fh)
    with pytest.raises(dataset_mod.DatasetUnavailable):
        store_reader.StoreReader(dst)


# -- index layout v2: per-block shards --------------------------------

@pytest.mark.parametrize("key", ROUNDTRIP)
def test_manifest_declares_sharded_index(key):
    lang_dir = os.path.join(STORE, key)
    man = json.load(open(os.path.join(lang_dir, "pack-manifest.json")))
    field = man["index"]
    assert field["layout"] == "shards-v2"
    shards = field["shards"]
    # one or more parts per block (stub-farm blocks split at the part
    # cap); parts cover every block exactly, in order
    assert [s["block"] for s in shards] == sorted(s["block"] for s in shards)
    assert {s["block"] for s in shards} == set(range(len(man["blocks"])))
    for b in range(len(man["blocks"])):
        parts = [s["part"] for s in shards if s["block"] == b]
        assert parts == list(range(len(parts)))
    assert sum(s["articles"] for s in shards) == man["articles"]
    # shard files on disk, under the part cap, ordinal ranges
    # contiguous and gapless across the whole record sequence
    expect = 0
    for s in shards:
        assert os.path.isfile(os.path.join(lang_dir, "index", s["name"]))
        assert s["size"] <= pack_store.SHARD_PART_CAP + 4096
        assert s["first_ordinal"] == expect
        expect = s["last_ordinal"] + 1
    assert expect == man["articles"]
    assert not os.path.exists(os.path.join(lang_dir, "index.json"))


@pytest.mark.parametrize("key", ["amis", "greek", "tamil"])
def test_shards_reassemble_to_reader_records(key):
    """The reassembled shard records are exactly the records the
    reader serves per article (title/url/block/offset/length/sha)."""
    lang_dir = os.path.join(STORE, key)
    records = list(pack_store.iter_store_index(lang_dir))
    rdr = store_reader.StoreReader(lang_dir)
    arts = list(rdr.iter_articles())
    assert len(records) == len(arts) == rdr.manifest["articles"]
    for rec, art in zip(records, arts):
        assert rec["ordinal"] == art["ordinal"]
        assert rec["title"] == art["title"]
        assert rec["url"] == art["url"]
        assert rec["block"] == art["block"]
        assert rec["offset"] == art["offset"]
        assert rec["length"] == art["length"] == len(art["body"])
        assert rec["sha256"] == art["sha256"]


def test_reader_falls_back_to_monolithic_index(tmp_path):
    """A pack in the legacy layout (monolithic index.json, no 'index'
    manifest field) stays readable — mid-migration states must not
    break the reader."""
    src = os.path.join(STORE, "amis")
    dst = os.path.join(tmp_path, "amis")
    shutil.copytree(src, dst)
    records = list(pack_store.iter_store_index(dst))  # via shards
    with open(os.path.join(dst, "index.json"), "w", encoding="utf-8") as fh:
        fh.write('{"language": "amis", "articles": [')
        for j, rec in enumerate(records):
            fh.write(("," if j else "") + json.dumps(rec, ensure_ascii=False))
        fh.write("]}")
    shutil.rmtree(os.path.join(dst, "index"))
    mpath = os.path.join(dst, "pack-manifest.json")
    man = json.load(open(mpath))
    del man["index"]
    with open(mpath, "w") as fh:
        json.dump(man, fh)
    rdr = store_reader.StoreReader(dst)
    assert rdr.canonical_sha256() == man["canonical_sha256"]
    assert len(list(rdr.iter_articles())) == man["articles"]


def test_no_store_file_over_github_limit():
    """The point of layout v2: no single file in any verified pack may
    exceed GitHub's 100 MB per-file push limit."""
    limit = 100 * 1024 * 1024
    for name in sorted(os.listdir(STORE)):
        lang_dir = os.path.join(STORE, name)
        if not os.path.isfile(os.path.join(lang_dir, "pack-manifest.json")):
            continue
        for dirpath, _dirs, files in os.walk(lang_dir):
            for f in files:
                size = os.path.getsize(os.path.join(dirpath, f))
                assert size < limit, f"{name}/{f} is {size} B"
