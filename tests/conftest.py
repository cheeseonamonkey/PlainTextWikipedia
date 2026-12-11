"""Shared fixtures for the portal test suite.

Run with a python that has pyarrow + pytest + zstandard (the fasttext
venv; zstandard is the store reader's codec):
  ~/workspace/plaintext-wikipedia-fasttext-v2/.venv/bin/python -m pytest tests/

dev-data/ is READ-ONLY test input. Everything a test writes goes to
pytest tmp dirs.
"""
import gzip
import hashlib
import json
import os
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import dataset as dataset_mod  # noqa: E402

# Script-diverse subset mandated for the export round-trips:
# inuktitut (syllabics), aramaic-syriac (RTL), gothic (split script),
# toki-pona (charset tail), xhosa (1 MB article), emilian-romagnol
# (stub farm), tigre (386 articles — sampling rounding), chamorro
# (template residue in bodies).
DIVERSE = ["inuktitut", "aramaic-syriac", "gothic", "toki-pona",
           "xhosa", "emilian-romagnol", "tigre", "chamorro"]


@pytest.fixture(scope="session")
def portal():
    return dataset_mod.Portal(ROOT)


@pytest.fixture(scope="session")
def dev_datasets(portal):
    return portal.dev  # {key: DevDataset} from dev-catalog.json


def body_articles(ds):
    """Adapter articles -> the {ordinal,title,url,body} shape export.py uses."""
    return [{"ordinal": a["ordinal"], "title": a["title"], "url": a["url"],
             "body": a["text"]} for a in ds.articles()]


def canonical_bytes(ds):
    """The dataset's canonical stream bytes, from whichever backing the
    fleet uses: the loose canonical.txt when it exists, else the
    verified block store via the dataset's own reader (block + article
    sha256 are checked on the way out — the pack manifest, recorded
    from the original files, is the independent anchor)."""
    text_path = getattr(ds, "text_path", None)
    if text_path and os.path.exists(text_path):
        with open(text_path, "rb") as fh:
            return fh.read()
    return b"".join(ds.canonical_chunks())


def write_canonical(tmp_path, name, articles):
    """Write a canonical text+index pair from [{title,url,text}] dicts.
    Returns (text_path, index_path). sha256 included unless sha=False."""
    stream = bytearray()
    entries = []
    for i, a in enumerate(articles):
        if i:
            stream += b"\n"
        body = a["text"].encode("utf-8")
        entries.append({
            "ordinal": i, "title": a.get("title"), "url": a.get("url"),
            "offset": len(stream), "length": len(body),
            "sha256": hashlib.sha256(body).hexdigest(),
        })
        stream += body
    text_path = os.path.join(tmp_path, f"{name}.txt")
    index_path = os.path.join(tmp_path, f"{name}.json")
    with open(text_path, "wb") as fh:
        fh.write(bytes(stream))
    with open(index_path, "w", encoding="utf-8") as fh:
        json.dump({"language": name, "articles": entries}, fh,
                  ensure_ascii=False)
    return text_path, index_path


# ---------------------------------------------------------------- CI fixture

CI_PARQUET_COLUMNS = ["text", "title", "article_url", "char_count", "counts",
                      "ratios", "diversity", "tfidf_stats", "word_counts",
                      "tfidf", "keywords", "fasttext", "source"]


def build_ci_bundle(tmp_path, articles, code="en"):
    """A synthetic CI RELEASE BUNDLE in the exact layout CI-COMPAT.md
    documents: flat {articles.parquet, corpus-profile.json, manifest.json},
    manifest schema v8, parquet columns in the CI's exact order."""
    import pyarrow as pa
    import pyarrow.parquet as pq
    d = os.path.join(tmp_path, "bundle")
    os.makedirs(d)
    cols = {
        "text": pa.array([a["text"] for a in articles], type=pa.large_string()),
        "title": pa.array([a.get("title") for a in articles], type=pa.large_string()),
        "article_url": pa.array([a.get("url") for a in articles], type=pa.large_string()),
        "char_count": pa.array([len(a["text"]) for a in articles], type=pa.int64()),
        "counts": pa.array(['{"word_count": 1}'] * len(articles), type=pa.large_string()),
        "ratios": pa.array(["{}"] * len(articles), type=pa.large_string()),
        "diversity": pa.array(["{}"] * len(articles), type=pa.large_string()),
        "tfidf_stats": pa.array(["{}"] * len(articles), type=pa.large_string()),
        "word_counts": pa.array(["{}"] * len(articles), type=pa.large_string()),
        "tfidf": pa.array(["{}"] * len(articles), type=pa.large_string()),
        "keywords": pa.array(["{}"] * len(articles), type=pa.large_string()),
        "fasttext": pa.array([[0.0] * 4 for _ in articles],
                             type=pa.list_(pa.float32())),
        "source": pa.array(['{"file": "enwiki_01_of_01.txt.gz", "ordinal": 1}']
                           * len(articles), type=pa.large_string()),
    }
    table = pa.table({k: cols[k] for k in CI_PARQUET_COLUMNS})
    pq_path = os.path.join(d, "articles.parquet")
    pq.write_table(table, pq_path, compression="zstd", compression_level=3,
                   use_dictionary=False)
    profile = {"documents": len(articles), "fields": {}, "vocabulary": []}
    prof_path = os.path.join(d, "corpus-profile.json")
    with open(prof_path, "w") as fh:
        json.dump(profile, fh)
    def meta(p):
        b = open(p, "rb").read()
        return {"bytes": len(b), "sha256": hashlib.sha256(b).hexdigest()}
    manifest = {
        "version": 8, "language": code, "documents": len(articles),
        "raw_tokens": sum(len(a["text"].split()) for a in articles),
        "average_document_tokens": 1.0,
        "raw_vocabulary": 42, "vocabulary_size": 12000,
        "fasttext": {"dim": 180, "algorithm": "cbow"},
        "primary_table": "articles.parquet",
        "corpus_profile": "corpus-profile.json",
        "files": {"articles.parquet": meta(pq_path),
                  "corpus-profile.json": meta(prof_path)},
    }
    with open(os.path.join(d, "manifest.json"), "w") as fh:
        json.dump(manifest, fh, indent=2)
    return d


def build_ci_sources(tmp_path, articles, project="enwiki"):
    """A synthetic CI SOURCES dir: {project}_01_of_01.txt.gz with records in
    the exact dewiki format 'title\\nbody\\n\\n' (+ build-manifest.json)."""
    d = os.path.join(tmp_path, "sources")
    os.makedirs(d)
    raw = "".join(f"{a.get('title') or ''}\n{a['text']}\n\n" for a in articles)
    with gzip.open(os.path.join(d, f"{project}_01_of_01.txt.gz"), "wb") as fh:
        fh.write(raw.encode("utf-8"))
    with open(os.path.join(d, "build-manifest.json"), "w") as fh:
        json.dump({"language": project, "complete": True,
                   "expected_shards": 1, "published_shards": 1,
                   "present_shards": [f"{project}_01_of_01.txt.gz"],
                   "missing_shards": []}, fh)
    return d


def build_staged(tmp_path, articles, key="testlang"):
    """A synthetic package_languages.py staged dir: languages/<key>/data/
    with a chunked parquet + manifest.json (chunk + whole-file sha256)."""
    import pyarrow as pa
    import pyarrow.parquet as pq
    d = os.path.join(tmp_path, "languages", key, "data")
    os.makedirs(d)
    table = pa.table({
        "text": pa.array([a["text"] for a in articles], type=pa.large_string()),
        "title": pa.array([a.get("title") for a in articles], type=pa.large_string()),
        "article_url": pa.array([a.get("url") for a in articles], type=pa.large_string()),
    })
    raw_path = os.path.join(tmp_path, "orig.parquet")
    pq.write_table(table, raw_path)
    data = open(raw_path, "rb").read()
    half = len(data) // 2
    chunks = []
    for i, part in enumerate((data[:half], data[half:])):
        name = f"articles.parquet.part-a{chr(ord('a') + i)}"
        with open(os.path.join(d, name), "wb") as fh:
            fh.write(part)
        chunks.append({"name": name, "size": len(part),
                       "sha256": hashlib.sha256(part).hexdigest()})
    manifest = {"language": key, "files": [{
        "filename": "articles.parquet", "size": len(data),
        "sha256": hashlib.sha256(data).hexdigest(), "format": "parquet",
        "chunked": True, "chunks": chunks}]}
    with open(os.path.join(d, "manifest.json"), "w") as fh:
        json.dump(manifest, fh)
    return d
