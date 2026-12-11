"""Adapter contract tests: every source type behind dataset.py's ONE
interface — language -> articles (title, url|None, text), stats, availability."""
import json
import os

import pytest

import dataset as dataset_mod
from conftest import build_ci_bundle, build_ci_sources, build_staged

ARTS = [
    {"title": "Alpha", "url": "https://en.wikipedia.org/wiki/Alpha",
     "text": "First body."},
    {"title": "Beta", "url": "https://en.wikipedia.org/wiki/Beta",
     "text": "Second body, with trailing space "},
    {"title": "Gamma", "url": None, "text": ""},   # empty-text article
]


# ---- source 1: dev-data catalog -------------------------------------------

def test_dev_dataset_contract(dev_datasets):
    ds = dev_datasets["amis"]
    assert ds.availability == "dev"
    arts = ds.articles()
    assert len(arts) == 1909
    assert all(set(a) == {"ordinal", "title", "url", "text"} for a in arts[:5])
    assert all(a["url"] and a["url"].startswith("https://ami.wikipedia.org/")
               for a in arts[:5])
    caps = ds.capabilities()
    assert caps["has_text"] is True and caps["has_urls"] is True


@pytest.mark.parametrize("key,count", [("tigre", 386), ("inuktitut", 619),
                                       ("xhosa", 3097), ("chamorro", 639)])
def test_dev_article_counts_match_facets(dev_datasets, key, count):
    assert len(dev_datasets[key].articles()) == count


def test_dev_stats_from_facets(dev_datasets):
    st = dev_datasets["amis"].stats()
    assert st["articles"] == 1909 and st["words"] == 1163616
    assert st["characters"] == 6338027  # the fleet's only character count


# ---- source 2: HF planned manifests (metadata only) ------------------------

def test_planned_dataset_is_honest(portal):
    ds = portal.dataset("english")
    assert ds.availability == "planned"
    assert ds.capabilities()["has_text"] is False
    assert ds.stats()["articles"] == 7245301  # facets, not invented
    with pytest.raises(dataset_mod.DatasetUnavailable):
        ds.articles()


def test_planned_unknown_language(portal):
    with pytest.raises(dataset_mod.DatasetUnavailable):
        portal.dataset("not-a-language")


# ---- source 3: CI layout (bundle + sources) --------------------------------

def test_ci_bundle_contract(tmp_path):
    d = build_ci_bundle(tmp_path, ARTS)
    ds = dataset_mod.CIDataset("english", d, wiki_code="en")
    arts = ds.articles()
    assert [a["title"] for a in arts] == ["Alpha", "Beta", "Gamma"]
    assert arts[0]["url"] == "https://en.wikipedia.org/wiki/Alpha"
    assert arts[2]["text"] == ""  # empty text survives
    st = ds.stats()
    assert st["articles"] == 3 and st["vocab"] == 42
    caps = ds.capabilities()
    assert caps["has_urls"] is True and caps["article_count"] == 3


def test_ci_sources_contract_urls_honestly_none(tmp_path):
    d = build_ci_sources(tmp_path, ARTS)
    ds = dataset_mod.CIDataset("english", d, wiki_code="en")
    arts = ds.articles()
    assert [a["title"] for a in arts] == ["Alpha", "Beta", "Gamma"]
    assert all(a["url"] is None for a in arts)  # sources carry no URLs
    assert arts[1]["text"] == "Second body, with trailing space "
    assert ds.capabilities()["has_urls"] is False


def test_ci_neither_form_is_clean_error(tmp_path):
    d = os.path.join(tmp_path, "empty")
    os.makedirs(d)
    ds = dataset_mod.CIDataset("english", d)
    with pytest.raises(dataset_mod.DatasetUnavailable):
        ds.articles()


# ---- source 4: locally staged (package_languages layout) -------------------

def test_staged_dataset_contract(tmp_path):
    d = build_staged(tmp_path, ARTS)
    ds = dataset_mod.StagedDataset("testlang", d)
    assert ds.availability == "packaged"
    arts = ds.articles()
    assert [a["title"] for a in arts] == ["Alpha", "Beta", "Gamma"]
    assert arts[0]["url"] == "https://en.wikipedia.org/wiki/Alpha"


def test_staged_corrupt_chunk_detected(tmp_path):
    d = build_staged(tmp_path, ARTS)
    victim = os.path.join(d, "articles.parquet.part-aa")
    with open(victim, "r+b") as fh:
        fh.write(b"X")
    ds = dataset_mod.StagedDataset("testlang", d)
    with pytest.raises(dataset_mod.DatasetUnavailable):
        ds.articles()


# ---- catalog shapes ---------------------------------------------------------

def test_catalog_accepts_dev_catalog_shape(tmp_path):
    cat = json.load(open(os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        "dev-catalog.json")))
    out = dataset_mod.datasets_from_catalog(
        cat, base_dir=os.path.dirname(os.path.dirname(
            os.path.abspath(__file__))))
    # every catalog language loads (the count follows the catalog, not a
    # hard-coded wave size — it grew 62 -> 192 across fetch waves)
    assert len(out) == len([k for k in cat if not k.startswith("_")]) \
        and "amis" in out
    # dev-catalog carries no wiki codes; they arrive via the registry hint
    assert out["amis"].wiki_code is None
    hinted = dataset_mod.datasets_from_catalog(
        cat, base_dir=os.path.dirname(os.path.dirname(
            os.path.abspath(__file__))), wiki_codes={"amis": "ami"})
    assert hinted["amis"].wiki_code == "ami"


def test_catalog_bad_entry_is_clean_error():
    with pytest.raises(dataset_mod.DatasetUnavailable):
        dataset_mod.datasets_from_catalog({"x": {"nope": 1}})
    with pytest.raises(dataset_mod.DatasetUnavailable):
        dataset_mod.datasets_from_catalog([1, 2])
