"""Compose scenarios A/B/C re-run through the adapter-backed compose.py,
plus the regression tests for the audit's compose findings."""
import hashlib
import json
import os
import re
import sqlite3
import subprocess
import sys
import zipfile

import pytest

import compose as compose_mod

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
COMPOSE = os.path.join(ROOT, "compose.py")
MAP = os.path.join(ROOT, "article-map.sample.json")


@pytest.fixture(scope="module")
def catalog(tmp_path_factory):
    """A compose catalog over the real dev-data for amis + portuguese,
    with wiki codes — built from dev-catalog.json entries."""
    dev = json.load(open(os.path.join(ROOT, "dev-catalog.json")))
    langs = {}
    for key, code in (("amis", "ami"), ("portuguese-sample", "pt")):
        e = dev[key]
        langs["amis" if key == "amis" else "portuguese"] = {
            "text": os.path.join(ROOT, e["text_path"]),
            "index": os.path.join(ROOT, e["index_path"]),
            "wiki_code": code,
        }
    cat = {"languages": langs, "article_map": MAP}
    p = tmp_path_factory.mktemp("cat") / "catalog.json"
    p.write_text(json.dumps(cat))
    return str(p)


def run_compose(spec, catalog_path, out, extra=()):
    spec_path = os.path.join(out, "spec.json")
    os.makedirs(out, exist_ok=True)
    with open(spec_path, "w") as fh:
        json.dump(spec, fh)
    r = subprocess.run([sys.executable, COMPOSE, spec_path, "--catalog",
                        catalog_path, "--out", out, *extra],
                       capture_output=True, text=True, cwd=ROOT)
    return r


def report(out):
    with open(os.path.join(out, "compose-report.json")) as fh:
        return json.load(fh)


BASE = {"languages": ["amis", "portuguese"], "layout": "collated",
        "article_selection": {"mode": "all"},
        "fields": ["title", "url", "text"], "format": "json",
        "container": "none", "files": "single"}


def spec(**kw):
    s = dict(BASE)
    s.update(kw)
    return s


# ---- Scenario A: dimensional, JSON, .json.xz --------------------------------

def test_scenario_a(catalog, tmp_path):
    out = str(tmp_path / "a")
    r = run_compose(spec(layout="dimensional", container="xz"), catalog, out)
    assert r.returncode == 0, r.stderr
    rep = report(out)
    assert rep["records_total"] == 2468
    assert rep["outputs"][0]["file"] == "composed.json.xz"
    assert rep["outputs"][0]["bytes"] == 5621332  # proven pre-refactor size
    cov = rep["coverage"]
    # the map sample has no pt sitelinks (built while the registry code was
    # null) — the executor must REPORT that, not hide it
    assert cov["map_has_no_sitelinks_for"] == ["portuguese"]
    assert cov["concepts_from_map"] == 17


# ---- Scenario B: 25% sampling, SQLite, .sql.zip ------------------------------

def test_scenario_b_wordfreq(catalog, tmp_path):
    out = str(tmp_path / "b")
    s = spec(article_selection={"mode": "fraction", "pct": 25,
                                "strategy": "wordfreq", "seed": 42},
             format="sqlite", container="zip")
    r = run_compose(s, catalog, out)
    assert r.returncode == 0, r.stderr
    rep = report(out)
    assert rep["records_total"] == 617
    with zipfile.ZipFile(os.path.join(out, "composed.sql.zip")) as z:
        sql = z.read("composed.sql").decode("utf-8")
    db = sqlite3.connect(":memory:")
    db.executescript(sql)
    assert db.execute("SELECT COUNT(*) FROM articles").fetchone()[0] == 617


def test_scenario_b_random_reproducible(catalog, tmp_path):
    s = spec(article_selection={"mode": "fraction", "pct": 25,
                                "strategy": "random", "seed": 42},
             format="json")
    hashes = []
    for i in (1, 2):
        out = str(tmp_path / f"b{i}")
        r = run_compose(s, catalog, out)
        assert r.returncode == 0, r.stderr
        hashes.append(report(out)["outputs"][0]["sha256"])
    assert hashes[0] == hashes[1]


# ---- Scenario C: per-language CSV (title,text) in a zip ----------------------

def test_scenario_c(catalog, tmp_path):
    import csv as csvmod
    csvmod.field_size_limit(sys.maxsize)
    out = str(tmp_path / "c")
    s = spec(fields=["title", "text"], format="csv", container="zip",
             files="per_language")
    r = run_compose(s, catalog, out)
    assert r.returncode == 0, r.stderr
    with zipfile.ZipFile(os.path.join(out, "composed.zip")) as z:
        assert sorted(z.namelist()) == ["CITATION.txt", "amis.csv",
                                        "portuguese.csv", "provenance.json"]
        for name, n in (("amis.csv", 1909), ("portuguese.csv", 559)):
            rows = list(csvmod.reader(z.read(name).decode("utf-8").splitlines()))
            assert rows[0] == ["title", "text"]
            assert len(rows) - 1 == n


# ---- Regressions from the audit ----------------------------------------------

def test_dev_catalog_accepted_directly(tmp_path):
    """Audit M1: compose must read the repo's own dev-catalog.json."""
    out = str(tmp_path / "dc")
    s = {"languages": ["inuktitut"], "layout": "collated",
         "article_selection": {"mode": "all"}, "fields": ["title", "text"],
         "format": "json", "container": "none", "files": "single"}
    r = run_compose(s, os.path.join(ROOT, "dev-catalog.json"), out)
    assert r.returncode == 0, r.stderr
    assert "Traceback" not in r.stderr
    assert report(out)["records_total"] == 619


def test_duplicate_language_rejected(catalog, tmp_path):
    """Audit H3."""
    out = str(tmp_path / "dup")
    r = run_compose(spec(languages=["amis", "amis"]), catalog, out)
    assert r.returncode != 0
    assert "duplicates" in r.stderr


def test_pct_bool_rejected(catalog, tmp_path):
    """Audit M7: JSON true is not pct=1."""
    out = str(tmp_path / "bool")
    s = spec(article_selection={"mode": "fraction", "pct": True,
                                "strategy": "random"})
    r = run_compose(s, catalog, out)
    assert r.returncode != 0


def test_malformed_spec_clean_error(catalog, tmp_path):
    """Audit M6: no tracebacks for type-shape errors."""
    out = str(tmp_path / "bad")
    r = run_compose([1, 2], catalog, out)
    assert r.returncode != 0 and "Traceback" not in r.stderr


def test_tiny_fraction_warns(tmp_path):
    """Audit M4: 0.1% of tigre (386) selects 0 — must warn in the report."""
    out = str(tmp_path / "tiny")
    s = {"languages": ["tigre"], "layout": "collated",
         "article_selection": {"mode": "fraction", "pct": 0.1,
                               "strategy": "random", "seed": 1},
         "fields": ["title", "text"], "format": "json",
         "container": "none", "files": "single"}
    r = run_compose(s, os.path.join(ROOT, "dev-catalog.json"), out)
    assert r.returncode == 0, r.stderr
    rep = report(out)
    assert rep["records_total"] == 0
    assert rep["warnings"] and "tigre" in rep["warnings"][0]


def test_fraction_100_is_all(tmp_path):
    out = str(tmp_path / "full")
    s = {"languages": ["tigre"], "layout": "collated",
         "article_selection": {"mode": "fraction", "pct": 100,
                               "strategy": "wordfreq"},
         "fields": ["title", "text"], "format": "json",
         "container": "none", "files": "single"}
    r = run_compose(s, os.path.join(ROOT, "dev-catalog.json"), out)
    assert r.returncode == 0, r.stderr
    assert report(out)["records_total"] == 386


def test_dimensional_sqlite_hyphenated_loads(tmp_path):
    """Audit C1 (critical): dimensional SQLite for hyphenated keys."""
    out = str(tmp_path / "dim")
    s = {"languages": ["emilian-romagnol", "toki-pona"],
         "layout": "dimensional", "article_selection": {"mode": "all"},
         "fields": ["title", "url", "text"], "format": "sqlite",
         "container": "none", "files": "single"}
    r = run_compose(s, os.path.join(ROOT, "dev-catalog.json"), out,
                    extra=("--map", MAP))
    assert r.returncode == 0, r.stderr
    sql = open(os.path.join(out, "composed.sql"), encoding="utf-8").read()
    db = sqlite3.connect(":memory:")
    db.executescript(sql)  # used to die: near "-": syntax error
    n = db.execute("SELECT COUNT(*) FROM concepts").fetchone()[0]
    assert n == report(out)["records_total"] > 0


def test_per_language_zip_single_language_name(tmp_path):
    """Audit L1: per_language + zip is always composed.zip, even for N=1."""
    out = str(tmp_path / "one")
    s = {"languages": ["tigre"], "layout": "collated",
         "article_selection": {"mode": "all"}, "fields": ["title", "text"],
         "format": "json", "container": "zip", "files": "per_language"}
    r = run_compose(s, os.path.join(ROOT, "dev-catalog.json"), out)
    assert r.returncode == 0, r.stderr
    assert os.path.exists(os.path.join(out, "composed.zip"))
    with zipfile.ZipFile(os.path.join(out, "composed.zip")) as z:
        assert sorted(z.namelist()) == ["CITATION.txt", "provenance.json",
                                        "tigre.json"]


def test_per_language_similar_names_no_collision(tmp_path):
    """tok-pisin vs toki-pona: similar names, distinct per-language files."""
    out = str(tmp_path / "sim")
    s = {"languages": ["tok-pisin", "toki-pona"], "layout": "collated",
         "article_selection": {"mode": "all"}, "fields": ["title", "text"],
         "format": "csv", "container": "zip", "files": "per_language"}
    r = run_compose(s, os.path.join(ROOT, "dev-catalog.json"), out)
    assert r.returncode == 0, r.stderr
    with zipfile.ZipFile(os.path.join(out, "composed.zip")) as z:
        assert sorted(z.namelist()) == ["CITATION.txt", "provenance.json",
                                        "tok-pisin.csv", "toki-pona.csv"]


def test_missing_language_clean_error(catalog, tmp_path):
    out = str(tmp_path / "missing")
    r = run_compose(spec(languages=["klingon"]), catalog, out)
    assert r.returncode != 0 and "Traceback" not in r.stderr


# ---- Refine axes: filters -> sampling -> sort -> limit -----------------------

def _arts():
    return [{"ordinal": i, "title": t, "url": u, "body": b}
            for i, (t, u, b) in enumerate([
                ("Alpha", "https://x/1", "12345"),
                ("alpine", None, "12"),
                ("Beta", "https://x/3", "1234567"),
                ("Alp", None, "123"),
                ("Gamma", "https://x/5", "1"),
            ])]


def _titles(sel, **kw):
    selected, detail = compose_mod.select_articles(_arts(), {"mode": "all", **kw})
    return [a["title"] for a in selected], detail


def test_refine_filters():
    assert _titles({}, filters={"title_prefix": "alp"})[0] == \
        ["Alpha", "alpine", "Alp"]  # case-insensitive prefix
    assert _titles({}, filters={"has_url": True})[0] == ["Alpha", "Beta", "Gamma"]
    assert _titles({}, filters={"min_chars": 2, "max_chars": 5})[0] == \
        ["Alpha", "alpine", "Alp"]
    assert _titles({}, filters={"ordinal_range": [1, 3]})[0] == ["alpine", "Beta"]
    # conditions AND together
    assert _titles({}, filters={"title_prefix": "alp", "has_url": True})[0] == ["Alpha"]


def test_refine_sort_and_limit():
    assert _titles({}, sort="longest")[0] == \
        ["Beta", "Alpha", "Alp", "alpine", "Gamma"]
    assert _titles({}, sort="shortest")[0] == \
        ["Gamma", "alpine", "Alp", "Alpha", "Beta"]
    assert _titles({}, sort="title")[0] == \
        ["Alp", "Alpha", "alpine", "Beta", "Gamma"]
    assert _titles({}, sort="title", limit=2)[0] == ["Alp", "Alpha"]
    assert _titles({}, limit=0)[0] == []          # limit 0 is a real limit
    assert len(_titles({}, limit=999)[0]) == 5    # oversize limit clamps


def test_refine_empty_and_out_of_range():
    selected, detail = _titles({}, filters={"title_prefix": "zzz"})
    assert selected == [] and detail["of"] == 0 and detail["of_total"] == 5
    assert _titles({}, filters={"ordinal_range": [3, 9999]})[0] == ["Alp", "Gamma"]
    assert _titles({}, filters={"ordinal_range": [50, 60]})[0] == []


def test_refine_fraction_samples_the_filtered_pool():
    selected, detail = compose_mod.select_articles(
        _arts(), {"mode": "fraction", "pct": 50, "strategy": "longest",
                  "filters": {"title_prefix": "alp"}})
    # pool is Alpha(5) alpine(2) Alp(3); 50% -> 2 longest, ordinal order kept
    assert [a["title"] for a in selected] == ["Alpha", "Alp"]
    assert detail["of"] == 3 and detail["of_total"] == 5


def test_refine_validation():
    def bad(sel):
        with pytest.raises(SystemExit):
            compose_mod.validate_spec({"languages": ["amis"],
                                       "article_selection": sel})
    bad({"mode": "all", "limit": True})       # bool is not an int
    bad({"mode": "all", "limit": -1})
    bad({"mode": "all", "sort": "bogus"})
    bad({"mode": "all", "filters": {"bogus": 1}})
    bad({"mode": "all", "filters": {"min_chars": 9, "max_chars": 2}})
    bad({"mode": "all", "filters": {"ordinal_range": [5, 2]}})
    bad({"mode": "all", "filters": {"has_url": "yes"}})
    # open-ended ordinal range is legal
    compose_mod.validate_spec({"languages": ["amis"], "article_selection":
                               {"mode": "all",
                                "filters": {"ordinal_range": [2, None]}}})


def test_refine_end_to_end_dev_language(tmp_path):
    """Refine through the real executor on a real dev language (tigre)."""
    out = str(tmp_path / "ref")
    s = {"languages": ["tigre"], "layout": "collated",
         "article_selection": {"mode": "all",
                               "filters": {"ordinal_range": [0, 10]},
                               "sort": "title", "limit": 3},
         "fields": ["title", "text"], "format": "json",
         "container": "none", "files": "single"}
    r = run_compose(s, os.path.join(ROOT, "dev-catalog.json"), out)
    assert r.returncode == 0, r.stderr
    rep = report(out)
    assert rep["records_total"] == 3
    assert rep["selection"]["tigre"]["of"] == 10
    recs = json.load(open(os.path.join(out, "composed.json")))
    titles = [x["title"] for x in recs]
    assert titles == sorted(titles, key=lambda t: (t or "").casefold())


# ---- Snippet parity for a refine spec -----------------------------------------

def _slice_js_function(src, name):
    """Slice `function name(...){...}` out of JS source with a small
    string/comment-aware brace scanner (the generated-Python strings
    inside pythonSnippet are full of braces, so naive counting fails)."""
    i = src.index("function " + name)
    j = src.index("{", i)
    depth, k, quote, esc, line_c, block_c = 0, j, None, False, False, False
    while k < len(src):
        c = src[k]
        nxt = src[k + 1] if k + 1 < len(src) else ""
        if line_c:
            if c == "\n":
                line_c = False
        elif block_c:
            if c == "*" and nxt == "/":
                block_c = False
                k += 1
        elif quote:
            if esc:
                esc = False
            elif c == "\\":
                esc = True
            elif c == quote:
                quote = None
        elif c == "/" and nxt == "/":
            line_c = True
        elif c == "/" and nxt == "*":
            block_c = True
        elif c in "'\"`":
            quote = c
        elif c == "{":
            depth += 1
        elif c == "}":
            depth -= 1
            if depth == 0:
                return src[i:k + 1]
        k += 1
    raise AssertionError("unbalanced " + name)


def test_snippet_parity_refine_spec(tmp_path):
    """The page's generated snippet and compose.py must produce the SAME
    bytes for a spec using the new refine axes (filters + sort + limit)."""
    import shutil
    node = shutil.which("node")
    if node is None:
        pytest.skip("node not available")
    from conftest import write_canonical
    arts = [{"title": t, "url": u, "text": b} for t, u, b in [
        ("Alpha", "https://x/1", "12345"), ("alpine", None, "12"),
        ("Beta", "https://x/3", "1234567"), ("Alp", None, "123"),
        ("Gamma", "https://x/5", "1")]]
    work = tmp_path / "snip"
    canon = work / "canonical"
    canon.mkdir(parents=True)
    text, index = write_canonical(canon, "testlang", arts)
    refine_spec = {"languages": ["testlang"], "layout": "collated",
                   "article_selection": {"mode": "all",
                                         "filters": {"min_chars": 2},
                                         "sort": "title", "limit": 3},
                   "fields": ["title", "url", "text"], "format": "json",
                   "container": "none", "files": "single"}
    # reference: compose.py on the same canonical files
    cat = {"languages": {"testlang": {"text": text, "index": index,
                                      "wiki_code": None}}}
    cat_path = tmp_path / "cat.json"
    cat_path.write_text(json.dumps(cat))
    out = str(tmp_path / "refout")
    r = run_compose(refine_spec, str(cat_path), out)
    assert r.returncode == 0, r.stderr
    want = open(os.path.join(out, "composed.json"), "rb").read()
    # snippet: extract pythonSnippet from the real page and run it in node
    html = open(os.path.join(ROOT, "publish", "index.html"),
                encoding="utf-8").read()
    main = next(s for s in re.findall(
        r"<script(?![^>]*src)[^>]*>(.*?)</script>", html, re.S)
        if "function pythonSnippet" in s)
    manifest = {"compose": refine_spec, "operations": [],
                "normalization": {"level": "pure", "alphabet_size": None,
                                  "replacement_char": "�"},
                "languages": [{"key": "testlang"}]}
    driver = tmp_path / "driver.js"
    driver.write_text(
        "const DATA=[{key:'testlang',wiki_code:null}];\n"
        + _slice_js_function(main, "pythonSnippet")
        + "\nconst M = " + json.dumps(manifest) + ";\n"
        + "process.stdout.write(pythonSnippet(M));\n", encoding="utf-8")
    r = subprocess.run([node, str(driver)], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    snippet = tmp_path / "snippet.py"
    snippet.write_text(r.stdout, encoding="utf-8")
    r = subprocess.run([sys.executable, str(snippet)], capture_output=True,
                       text=True, cwd=str(work))
    assert r.returncode == 0, r.stderr + r.stdout
    got = open(work / "composed-out" / "composed.json", "rb").read()
    assert got == want
