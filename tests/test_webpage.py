"""Regression tests for the portal WEB PAGE (publish/index.html,
publish/live.js, publish/dois.html) from the 2026-12-08 QA pass.

The bugs were found by driving the real page in a jsdom harness with a
stubbed fetch (HF success and HF failure modes). These tests lock the
fixes in whatever form runs in this suite: executable node unit tests
for live.js behaviour, and structural/data contracts for the HTML.

Bugs covered:
  W1 (High)   Recorded-data init (stats/facets/manifests) was nested in
              refreshLive's HF-success callback: any HF failure left the
              fleet-stats line stuck on 'loading', availability badges
              empty, and ALL manifest/facet capability gating dead.
  W2 (Low)    Search-engine verification metas shipped LIVE with the
              literal content PASTE_TOKEN_HERE (index + dois).
  W3 (Medium) live.js fetchJSON threw 'HTTP 304' when a 304 arrived with
              no cached body to reuse (audit suspicion S2, reproduced).
  W4 (Low)    live.js fetchFile refused a legitimately 0-byte file with a
              misleading 'unknown size' (audit suspicion S1, reproduced).
  W5 (Low)    Language router retried every 200 ms FOREVER when
              registry.json failed to load.
  UX1         Single-language-first: the language table now precedes the
              compose section (browse is the front door).
  UX2         Cascading dimensions: the dimension selector presents the
              nine sets as numbered cascade stages, values unchanged.
"""
import json
import os
import re
import shutil
import subprocess

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PUB = os.path.join(ROOT, "publish")
INDEX = os.path.join(PUB, "index.html")
DOIS = os.path.join(PUB, "dois.html")
LIVE = os.path.join(PUB, "live.js")

NODE = shutil.which("node")
needs_node = pytest.mark.skipif(NODE is None, reason="node not available")


def read(path):
    with open(path, encoding="utf-8") as fh:
        return fh.read()


def inline_scripts(html):
    return re.findall(r"<script(?![^>]*src)[^>]*>(.*?)</script>", html, re.S)


def main_script(html):
    return next(s for s in inline_scripts(html) if "let DATA" in s)


def router_script(html):
    return next(s for s in inline_scripts(html) if "langView" in s)


def function_body(src, name):
    """Slice a top-level `function name(...){ ... }` body by brace balance."""
    i = src.index("function " + name)
    j = src.index("{", i)
    depth = 0
    for k in range(j, len(src)):
        if src[k] == "{":
            depth += 1
        elif src[k] == "}":
            depth -= 1
            if depth == 0:
                return src[j:k + 1]
    raise AssertionError("unbalanced function " + name)


# ---------------------------------------------------------------- W1
def test_recorded_data_init_is_independent_of_hf_refresh():
    src = main_script(read(INDEX))
    assert "function initRecordedData()" in src
    init = function_body(src, "initRecordedData")
    for needle in ("loadManifests()", "loadFacets()", "fetch('stats.json')"):
        assert needle in init, needle + " must load inside initRecordedData"
    live = function_body(src, "refreshLive")
    for needle in ("loadManifests()", "loadFacets()", "fetch('stats.json')"):
        assert needle not in live, \
            needle + " must not be hostage to the HF refresh (W1)"
    # called from the registry-load handler, unconditionally
    assert "initRecordedData();" in src
    # and the live re-render must refill badges it wipes (hf-ok race)
    assert "fillAvailBadges(); renderCompose();" in live


# ---------------------------------------------------------------- W2
@pytest.mark.parametrize("page", [INDEX, DOIS])
def test_verification_placeholders_are_not_live_meta(page):
    html = read(page)
    stripped = re.sub(r"<!--.*?-->", "", html, flags=re.S)
    assert "PASTE_TOKEN_HERE" not in stripped, \
        "verification placeholder must stay inside an HTML comment (W2)"
    assert "PASTE_TOKEN_HERE" in html  # the commented instructions remain


# ---------------------------------------------------------------- W5
def test_router_retry_is_bounded():
    src = router_script(read(INDEX))
    assert "route._tries" in src, "router DATA-wait retry must be bounded (W5)"
    assert "route._tries <= 50" in src


# ---------------------------------------------------------------- UX1
def test_browse_precedes_compose():
    html = read(INDEX)
    assert html.index('id="browse"') < html.index('id="compose"'), \
        "single-language browse is the front door and must come first (UX1)"
    browse = html[html.index('id="browse"'):html.index('id="compose"')]
    assert 'id="rows"' in browse and 'id="q"' in browse


# ---------------------------------------------------------------- UX2
def test_dimselect_is_a_numbered_cascade():
    html = read(INDEX)
    m = re.search(r'<select id="dimSelect">(.*?)</select>', html, re.S)
    opts = re.findall(r'<option value="([^"]+)">([^<]+)</option>', m.group(1))
    assert [v for v, _ in opts] == ["language", "article", "format",
                                    "operations", "normalization", "layout",
                                    "sampling", "fields", "output"]
    for n, (_, label) in enumerate(opts, start=1):
        assert label.startswith("%d · " % n), \
            "stage %d must be numbered in the cascade (UX2)" % n


# ------------------------------------------------- refine axes (page side)
def test_refine_axes_controls_and_spec_emission():
    """The Refine stage (filters / order / limit) must exist in the page,
    feed composeSpec via refineSpec, and reach the generated snippet —
    the three surfaces compose.py parity depends on."""
    html = read(INDEX)
    for el_id in ("refPrefix", "refHasUrl", "refMinChars", "refMaxChars",
                  "refOrdStart", "refOrdEnd", "refSort", "refLimit"):
        assert 'id="%s"' % el_id in html, el_id
    src = main_script(html)
    assert "function refineSpec()" in src
    assert "ordinal_range" in src and "Object.assign" in src
    # snippet side: the refine pool + sort/limit tail must be generated
    for needle in ("_refine_pool", 'sel.get("filters")',
                   'sel.get("limit")', '"shortest"'):
        assert needle in src, needle


# ------------------------------------------------------- data contracts
def test_dois_html_matches_dois_json():
    with open(os.path.join(PUB, "dois.json"), encoding="utf-8") as fh:
        dj = json.load(fh)
    dois = set()

    def walk(o):
        if isinstance(o, dict):
            for v in o.values():
                walk(v)
        elif isinstance(o, list):
            for v in o:
                walk(v)
        elif isinstance(o, str) and o.startswith("10."):
            dois.add(o)

    walk(dj)
    links = set(re.findall(r'href="https://doi\.org/([^"]+)"', read(DOIS)))
    assert links == dois and len(links) == 290


def test_static_index_covers_registry():
    html = read(INDEX)
    sec = html[html.index("BEGIN GENERATED:static-index"):
               html.index("END GENERATED:static-index")]
    lis = dict(re.findall(r'<li id="lang-([^"]+)">(.*?)</li>', sec, re.S))
    with open(os.path.join(PUB, "registry.json"), encoding="utf-8") as fh:
        reg = {e["key"]: e for e in json.load(fh)["languages"]}
    assert set(lis) == set(reg) and len(lis) == 218
    for key, body in lis.items():
        e = reg[key]
        for url in (e.get("hf_url"), e.get("kaggle_url")):
            if url:
                assert url in body, (key, url)
        if e.get("zenodo_doi"):
            assert "doi.org/" + e["zenodo_doi"] in body, key


def test_map_codes_match_article_map_sample():
    html = read(INDEX)
    m = re.search(r"const MAP_CODES = new Set\(\[(.*?)\]\)", html, re.S)
    page_codes = set(re.findall(r'"([^"]+)"', m.group(1)))
    with open(os.path.join(ROOT, "article-map.sample.json"),
              encoding="utf-8") as fh:
        sample = json.load(fh)
    sample_codes = set()
    for a in sample["articles"]:
        sample_codes.update(a["titles"].keys())
    assert page_codes == sample_codes, \
        "gating oracle MAP_CODES must match the shipped map sample"


# ------------------------------------- 2026-12-09 compose polish pass
def test_url_gating_suppresses_without_erasing_user_state():
    """F1: URL gating used to uncheck the box and delete 'url' from
    CS.fields — deselecting the offending language never restored it,
    silently editing the user's spec. Suppression is now a view flag."""
    src = main_script(read(INDEX))
    avail = function_body(src, "updateAvailability")
    assert "CS.fields.delete('url')" not in avail
    assert "CS.urlSuppressed" in avail
    assert "function effFields()" in src
    assert "fields: effFields()" in src  # composeSpec emits effective fields


def _decl(src, name):
    """Full `function name(...){...}` declaration text. function_body is
    naive brace counting — safe for refineSpec / effFields / composeSpec,
    whose string literals contain no braces."""
    i = src.index("function " + name)
    return src[i:src.index("{", i)] + function_body(src, name)


@needs_node
def test_efffields_probe_url_suppression(tmp_path):
    """Executable: composeSpec drops 'url' only while suppressed, and
    restores it when suppression lifts (the F1 regression, live)."""
    src = main_script(read(INDEX))
    driver = tmp_path / "driver.js"
    driver.write_text(
        "const DATA=[];\n"
        "const CS={languages:new Set(['amis']),layout:'collated',"
        "sampling:{mode:'all',pct:25,strategy:'random',seed:42},"
        "refine:{filters:{title_prefix:'',has_url:false,min_chars:'',"
        "max_chars:'',ord_start:'',ord_end:''},sort:'original',limit:''},"
        "fields:new Set(['title','url','text']),urlSuppressed:true,"
        "outFormat:'json',container:'none',filesMode:'single'};\n"
        + "\n".join(_decl(src, n) for n in
                    ("refineSpec", "effFields", "composeSpec"))
        + "\nlet s = composeSpec();"
        + "\nif (JSON.stringify(s.fields) !== '[\"title\",\"text\"]')"
        + " { console.error('suppressed', s.fields); process.exit(1); }"
        + "\nCS.urlSuppressed = false; s = composeSpec();"
        + "\nif (JSON.stringify(s.fields) !== '[\"title\",\"url\",\"text\"]')"
        + " { console.error('restored', s.fields); process.exit(1); }"
        + "\nconsole.log('effFields probe OK');\n",
        encoding="utf-8")
    r = subprocess.run([NODE, str(driver)], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr + r.stdout


def test_dump_and_per_language_gating_present():
    """F2/F3: compose.py rejects dump-without-text and
    per_language+dimensional outright — the page now gates both."""
    avail = function_body(main_script(read(INDEX)), "updateAvailability")
    assert 'input[name="outfmt"][value="dump"]' in avail
    assert "CS.fields.has('text')" in avail
    assert 'input[name="filesmode"][value="per_language"]' in avail
    assert "CS.layout === 'dimensional'" in avail


def test_spec_validity_disables_action_buttons():
    """F4: empty field list / inverted refine ranges disable the
    manifest, copy and download buttons instead of emitting a spec
    compose.py would reject."""
    avail = function_body(main_script(read(INDEX)), "updateAvailability")
    assert "effFields().length" in avail
    for btn in ("copyBtn", "dlBtn", "msdlBtn"):
        assert btn in avail, btn


def test_article_files_pruned_on_language_change():
    """F5: file picks for a deselected language used to linger in
    CS.articleFiles and leak into the manifest; renderCompose prunes."""
    body = function_body(main_script(read(INDEX)), "renderCompose")
    assert "CS.articleFiles.delete(id)" in body
    src = main_script(read(INDEX))
    assert "loadArticleSet._seq" in src  # stale-load race guard


def test_stage_rail_is_built_from_the_select():
    """UX: the numbered rail is a second rendering of the select's own
    options (one list, no hand-synced duplicate), and one showStage
    function serves both controls."""
    html = read(INDEX)
    assert 'id="stageRail"' in html and 'id="cascadeBar"' in html
    src = main_script(html)
    assert "function showStage(v)" in src
    assert "[...$('#dimSelect').options]" in src  # rail built from options
    assert "showStage($('#dimSelect').value)" in src
    assert 'id="langFilter"' in html  # language-stage filter input


def test_store_index_matches_reality():
    """F7: the shipped store index must agree with the registry and
    only claim verified packs; the page must actually consume it."""
    path = os.path.join(PUB, "store-index.json")
    assert os.path.isfile(path), "run gen_store_index.py"
    idx = json.load(open(path, encoding="utf-8"))
    assert "_credit" in idx
    reg = {e["key"] for e in
           json.load(open(os.path.join(PUB, "registry.json"),
                          encoding="utf-8"))["languages"]}
    langs = idx["languages"]
    assert len(langs) >= 179 and set(langs) <= reg
    assert all(v["round_trip_pass"] for v in langs.values())
    assert langs["portuguese"]["sample"] is True  # 559-article sample pack
    assert langs["amis"]["articles"] == 1909
    src = main_script(read(INDEX))
    assert "loadStoreIndex" in src and "packed in repo store" in src
    assert "store-index.json" in read(os.path.join(PUB, "pages.yml"))


@needs_node
def test_snippet_zip_embeds_credit(tmp_path):
    """F6: compose.py zip outputs embed CITATION.txt + provenance.json
    at the archive root; the page's snippet used to omit both while the
    cite box claimed they were embedded. Member names must match."""
    import sys
    import zipfile
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from conftest import write_canonical
    from test_compose import _slice_js_function, run_compose
    arts = [{"title": "Alpha", "url": "https://x/1", "text": "body one"},
            {"title": "Beta", "url": None, "text": "body two"}]
    work = tmp_path / "snip"
    canon = work / "canonical"
    canon.mkdir(parents=True)
    text, index = write_canonical(canon, "testlang", arts)
    spec = {"languages": ["testlang"], "layout": "collated",
            "article_selection": {"mode": "all"},
            "fields": ["title", "url", "text"], "format": "json",
            "container": "zip", "files": "single"}
    cat = {"languages": {"testlang": {"text": text, "index": index,
                                      "wiki_code": None}}}
    cat_path = tmp_path / "cat.json"
    cat_path.write_text(json.dumps(cat))
    out = str(tmp_path / "refout")
    r = run_compose(spec, str(cat_path), out)
    assert r.returncode == 0, r.stderr
    with zipfile.ZipFile(os.path.join(out, "composed.json.zip")) as z:
        want = sorted(z.namelist())
    html = read(INDEX)
    main = next(s for s in inline_scripts(html)
                if "function pythonSnippet" in s)
    manifest = {"compose": spec, "operations": [],
                "normalization": {"level": "pure", "alphabet_size": None,
                                  "replacement_char": "�"},
                "languages": [{"key": "testlang", "language": "Testlang",
                               "urls": {"hf": "https://example.test/x"}}]}
    driver = tmp_path / "driver.js"
    driver.write_text(
        "const DATA=[{key:'testlang',wiki_code:null}];\n"
        + _slice_js_function(main, "pythonSnippet")
        + "\nconst M = " + json.dumps(manifest) + ";\n"
        + "process.stdout.write(pythonSnippet(M));\n", encoding="utf-8")
    r = subprocess.run([NODE, str(driver)], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    snippet = tmp_path / "snippet.py"
    snippet.write_text(r.stdout, encoding="utf-8")
    r = subprocess.run([sys.executable, str(snippet)], capture_output=True,
                       text=True, cwd=str(work))
    assert r.returncode == 0, r.stderr + r.stdout
    with zipfile.ZipFile(work / "composed-out" / "composed.json.zip") as z:
        got = sorted(z.namelist())
        cite = z.read("CITATION.txt").decode("utf-8")
    assert got == want == ["CITATION.txt", "composed.json",
                           "provenance.json"]
    assert "Alexander Huso" in cite


# ------------------------------------------------- executable live.js
@needs_node
def test_live_js_parses_and_inline_scripts_parse(tmp_path):
    scripts = [LIVE]
    for i, s in enumerate(inline_scripts(read(INDEX))):
        if s.strip().startswith("{"):  # JSON-LD, not JS
            continue
        p = tmp_path / ("inline%d.js" % i)
        p.write_text(s, encoding="utf-8")
        scripts.append(str(p))
    for s in scripts:
        r = subprocess.run([NODE, "--check", s], capture_output=True, text=True)
        assert r.returncode == 0, (s, r.stderr)


@needs_node
def test_live_js_304_recovery_and_zero_byte_file(tmp_path):
    """W3 + W4, executed against the real live.js with stubbed fetch."""
    probe = tmp_path / "probe.js"
    probe.write_text(r"""
const fs = require('fs');
const { webcrypto } = require('crypto');
global.window = { crypto: webcrypto };
global.navigator = {};
let impl = async () => { throw new Error('no stub'); };
global.fetch = (...a) => impl(...a);
eval(fs.readFileSync(process.argv[2], 'utf8'));
const PTW = global.window.PTWLive;
(async () => {
  // W3: spurious 304 with no cached body -> one unconditional retry wins.
  let calls = 0;
  impl = async () => {
    calls++;
    if (calls === 1) return { status: 304, ok: false,
      headers: { get: () => null }, json: async () => { throw new Error('no body'); } };
    return { status: 200, ok: true, headers: { get: () => null },
             json: async () => ({ hello: 'world' }) };
  };
  const body = await PTW.fetchJSON('https://example.test/meta.json');
  if (!body || body.hello !== 'world' || calls !== 2) {
    console.error('W3 FAIL', JSON.stringify(body), calls); process.exit(1);
  }
  // W4: a known 0-byte file resolves to an empty blob, no fetch needed.
  impl = async () => { throw new Error('must not fetch for 0 ranges'); };
  const f = new PTW.MultiSourceFetcher({});
  const res = await f.fetchFile({ filename: 'empty.txt', size: 0, sha256: null,
    sources: { hf: { url: 'https://example.test/empty.txt', sha256: null } } });
  if (!res.blob || res.blob.size !== 0) { console.error('W4 FAIL'); process.exit(1); }
  // Guard: a genuinely unknown size is still refused.
  let refused = false;
  try {
    await f.fetchFile({ filename: 'm.bin', size: null,
      sources: { hf: { url: 'https://example.test/m.bin', sha256: null } } });
  } catch (e) { refused = /unknown size/.test(e.message); }
  if (!refused) { console.error('GUARD FAIL'); process.exit(1); }
  console.log('live.js probes OK');
})().catch(e => { console.error('PROBE ERROR', e); process.exit(2); });
""", encoding="utf-8")
    r = subprocess.run([NODE, str(probe), LIVE], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr + r.stdout
