"""Attribution plumbing: the shared _credit header (dataset.credit_header)
reaches every generated artifact — package manifests, block-pool
manifests, publish data files, catalogs — and the release-prep staging
never invents a DOI. See ATTRIBUTION.md."""
import json
import os
import re
import subprocess
import sys

import dataset as dataset_mod

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ORCID = "0009-0005-9369-1297"


def _load(rel):
    with open(os.path.join(ROOT, rel), encoding="utf-8") as f:
        return json.load(f)


def _registry():
    return {e["key"]: e for e in _load("registry.json")["languages"]}


# ------------------------------------------------------------- the header

def test_credit_header_shape():
    h = dataset_mod.credit_header(generated_by="test-suite",
                                  source_files=["a.txt"],
                                  extra={"language": "amis"})
    assert h["project"] == "Plain Text Wikipedia"
    assert h["author"] == "Alexander Huso"
    assert h["orcid"] == ORCID
    assert h["generated_by"] == "test-suite"
    assert h["source_files"] == ["a.txt"]
    assert h["language"] == "amis"
    # generated_at is an ISO UTC stamp
    assert re.fullmatch(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z",
                        h["generated_at"])


def test_collection_doi_placeholder_consistency():
    # Until the author mints it, the collection DOI is the literal
    # placeholder from the ONE constant — never an invented DOI.
    assert dataset_mod.COLLECTION_DOI == "PENDING" or \
        re.fullmatch(r"10\.5281/zenodo\.\d+", dataset_mod.COLLECTION_DOI)
    import package_languages as pkg
    att = pkg.manifest_attribution("amis", ["10.5281/zenodo.24192916"])
    assert att["collection_doi"] == dataset_mod.COLLECTION_DOI
    assert att["author"] == "Alexander Huso"
    assert att["orcid"] == ORCID
    assert att["language"] == "amis"
    assert att["zenodo_dois"] == ["10.5281/zenodo.24192916"]
    assert att["generated_by"] == "package_languages.py"


# ------------------------------------------------- catalogs tolerate _credit

def test_catalog_tolerates_credit_key(portal):
    assert "_credit" in _load("dev-catalog.json")
    # Portal already parsed dev-catalog.json (with its _credit block)
    # in the session fixture: every real language, no phantom "_credit"
    # dataset, no DatasetUnavailable. (Count follows the catalog — it
    # grew 62 -> 192 across fetch waves; a hard-coded size went stale.)
    assert len(portal.dev) == len(
        [k for k in _load("dev-catalog.json") if not k.startswith("_")])
    assert "_credit" not in portal.dev
    raw = {"_credit": {"author": "Alexander Huso"},
           "amis": _load("dev-catalog.json")["amis"]}
    out = dataset_mod.datasets_from_catalog(raw, base_dir=ROOT)
    assert list(out) == ["amis"]


# ------------------------------------------------------- on-disk artifacts

def test_on_disk_manifests_carry_attribution():
    reg = _registry()
    # includes the four no-Zenodo-record languages (honest empty DOI list)
    for key in ("amis", "abkhaz", "english", "french", "german",
                "spanish", "toki-pona"):
        man = _load(os.path.join("languages", key, "data",
                                 "manifest.json"))
        att = man["attribution"]
        assert att["author"] == "Alexander Huso", key
        assert att["orcid"] == ORCID, key
        assert att["language"] == key, key
        expected = reg[key].get("zenodo_dois") or []
        assert att["zenodo_dois"] == expected, key


def test_links_and_readme_credit():
    links = _load(os.path.join("languages", "amis", "links.json"))
    assert links["author"] == "Alexander Huso"
    assert links["orcid"] == ORCID
    readme = open(os.path.join(ROOT, "languages", "amis", "README.md"),
                  encoding="utf-8").read()
    assert f"Dataset by Alexander Huso — ORCID: https://orcid.org/{ORCID}" \
        in readme


def test_publish_data_files_carry_credit():
    for rel in ("publish/facets.json", "publish/stats.json",
                "publish/manifests.json", "article-map.sample.json",
                "charset_profiles.json"):
        hdr = _load(rel)["_credit"]
        assert hdr["author"] == "Alexander Huso", rel
        assert hdr["orcid"] == ORCID, rel
        assert hdr["generated_by"], rel
    for rel in ("registry.json", "publish/registry.json",
                "publish/dois.json"):
        author = _load(rel)["author"]
        assert author["name"] == "Alexander Huso", rel
        assert author["orcid"] == ORCID, rel


# ------------------------------------------------------------ block pools

def test_pool_pack_manifest_credit(tmp_path):
    import pool_pack
    src = tmp_path / "src"
    src.mkdir()
    (src / "a.txt").write_text("hello attribution\n" * 50,
                               encoding="utf-8")
    pool = str(tmp_path / "pool")
    pool_pack.pack(str(src), pool, block_avg=1024)
    man = json.load(open(os.path.join(pool, "pool-manifest.json")))
    assert man["_credit"]["author"] == "Alexander Huso"
    assert man["_credit"]["orcid"] == ORCID
    assert man["_credit"]["generated_by"] == "pool_pack.py"
    assert man["_credit"]["source_files"] == ["a.txt"]


def _zstd_python():
    """A python with `zstandard` for mutate_pack's worker, or None.
    Candidates: $MUTATE_PYTHON, then the interpreter running the suite."""
    import pytest
    for cand in (os.environ.get("MUTATE_PYTHON"), sys.executable):
        if not cand:
            continue
        r = subprocess.run([cand, "-c", "import zstandard"],
                           capture_output=True)
        if r.returncode == 0:
            return cand
    pytest.skip("no zstandard-capable python available "
                "(set MUTATE_PYTHON to one)")


def test_mutate_pack_stamp_credit(tmp_path):
    # The stamping itself, without the zstd worker: a worker-shaped
    # manifest gains the shared _credit header, hashes untouched.
    import mutate_pack
    man = {"language": "amis", "blob_max": 1024,
           "files": [{"name": "one.txt", "sha256": "ab" * 32}],
           "categories": {}}
    with open(tmp_path / "manifest.json", "w") as fh:
        json.dump(man, fh)
    mutate_pack.stamp_credit(str(tmp_path), "amis", ["one.txt"])
    out = json.load(open(tmp_path / "manifest.json"))
    assert out["_credit"]["author"] == "Alexander Huso"
    assert out["_credit"]["orcid"] == ORCID
    assert out["_credit"]["generated_by"] == "mutate_pack.py"
    assert out["_credit"]["language"] == "amis"
    assert out["_credit"]["source_files"] == ["one.txt"]
    assert out["files"][0]["sha256"] == "ab" * 32


def test_mutate_pack_manifest_credit(tmp_path):
    zpy = _zstd_python()
    txtdir = tmp_path / "txt"
    txtdir.mkdir()
    (txtdir / "one.txt").write_text("Amis text with ’ a letter.\n" * 20,
                                    encoding="utf-8")
    out = str(tmp_path / "pool")
    r = subprocess.run(
        [sys.executable, os.path.join(ROOT, "mutate_pack.py"), "pack",
         "--txt-dir", str(txtdir), "--language", "amis", "--out", out,
         "--zstd-python", zpy],
        capture_output=True, text=True, cwd=ROOT)
    assert r.returncode == 0, r.stderr
    man = json.load(open(os.path.join(out, "manifest.json")))
    assert man["_credit"]["author"] == "Alexander Huso"
    assert man["_credit"]["orcid"] == ORCID
    assert man["_credit"]["generated_by"] == "mutate_pack.py"
    assert man["_credit"]["language"] == "amis"
    assert man["_credit"]["source_files"] == ["one.txt"]
    # the per-file hashes the manifest exists for are still there
    assert man["files"][0]["sha256"]


# ----------------------------------------------------------- release prep

def test_release_prep_staging():
    prep = os.path.join(ROOT, "release-prep")
    staged = _load(os.path.join("release-prep", ".zenodo.json"))
    assert staged == _load(".zenodo.json")
    assert staged["creators"][0]["orcid"] == ORCID
    cff = open(os.path.join(prep, "CITATION.cff"),
               encoding="utf-8").read()
    assert cff == open(os.path.join(ROOT, "CITATION.cff"),
                       encoding="utf-8").read()
    badge = open(os.path.join(prep, "DOI-BADGE.md"),
                 encoding="utf-8").read()
    assert "10.5281/zenodo.XXXXXXXX" in badge  # marked placeholder
    # and NO real-looking Zenodo DOI anywhere in the badge snippet
    assert not re.search(r"10\.5281/zenodo\.\d", badge)
    checklist = open(os.path.join(prep, "CHECKLIST.md"),
                     encoding="utf-8").read()
    for needle in ("COLLECTION_DOI", "P356", "repositoryIdentifier",
                   "FAIRsharing", "DataCite"):
        assert needle in checklist, needle
