"""Credit & provenance at compose/export time: every output carries the
citation block; DOIs match registry.json; model attribution is data-driven
from facets.json; BibTeX is field-checked against the registry."""
import json
import os
import subprocess
import sys
import zipfile

import dataset as dataset_mod

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _registry():
    return {e["key"]: e for e in
            json.load(open(os.path.join(ROOT, "registry.json")))["languages"]}


def test_citation_block_matches_registry(portal=None):
    p = dataset_mod.Portal(ROOT)
    reg = _registry()
    block = dataset_mod.build_citation_block(
        p, ["amis", "english"], action="composed via the portal: test",
        includes_embeddings=True)
    by_key = {s["key"]: s for s in block["sources"]}
    for key in ("amis", "english"):
        assert by_key[key]["zenodo_dois"] == reg[key]["zenodo_dois"]
        assert by_key[key]["license"] == reg[key]["license"]
        assert f"https://doi.org/{reg[key]['zenodo_dois'][0]}" \
            in block["suggested_citation"]
    assert block["collection"]["doi"] == "PENDING"  # never invented
    # model attribution, data-driven from facets:
    joined = "\n".join(block["model_attribution"])
    assert "fastText article embeddings by Alexander Huso" in joined
    assert "kaggle.com/models/ffatty/plaintext-wikipedia-fasttext" in joined \
        # English standalone model, cited by URL (no DOI)


def test_bibtex_fields_against_registry():
    p = dataset_mod.Portal(ROOT)
    reg = _registry()["amis"]
    block = dataset_mod.build_citation_block(
        p, ["amis"], action="composed via the portal: test",
        includes_embeddings=False)
    bib = block["bibtex"]
    assert "@dataset{ptw_amis," in bib
    assert "author = {Huso, Alexander}" in bib
    assert "Plain Text Wikipedia — Amis" in bib
    assert f"doi = {{{reg['zenodo_dois'][0]}}}" in bib
    assert "year = {2026}" in bib  # from the manifest's hf_last_modified


def test_export_sidecar_carries_provenance(tmp_path):
    r = subprocess.run(
        [sys.executable, os.path.join(ROOT, "export.py"), "--dataset",
         "amis", "--format", "csv", "--out", str(tmp_path)],
        capture_output=True, text=True, cwd=ROOT)
    assert r.returncode == 0, r.stderr
    side = json.load(open(os.path.join(tmp_path,
                                       "amis.csv.manifest.json")))
    prov = side["provenance"]
    assert prov is not None
    assert prov["sources"][0]["zenodo_dois"] == \
        _registry()["amis"]["zenodo_dois"]
    # canonical-text export: NO embedding attribution claimed
    assert prov["model_attribution"] == []


def test_compose_zip_embeds_citation(tmp_path):
    spec = {"languages": ["amis"], "layout": "collated",
            "article_selection": {"mode": "all"},
            "fields": ["title", "text"], "format": "csv",
            "container": "zip", "files": "per_language"}
    sp = tmp_path / "spec.json"
    sp.write_text(json.dumps(spec))
    out = str(tmp_path / "out")
    r = subprocess.run(
        [sys.executable, os.path.join(ROOT, "compose.py"), str(sp),
         "--catalog", os.path.join(ROOT, "dev-catalog.json"),
         "--out", out], capture_output=True, text=True, cwd=ROOT)
    assert r.returncode == 0, r.stderr
    with zipfile.ZipFile(os.path.join(out, "composed.zip")) as z:
        cit = z.read("CITATION.txt").decode("utf-8")
        prov = json.loads(z.read("provenance.json"))
    doi = _registry()["amis"]["zenodo_dois"][0]
    assert f"https://doi.org/{doi}" in cit
    assert "fastText article embeddings by Alexander Huso" in cit
    assert prov["suggested_citation"] == \
        json.load(open(os.path.join(out, "compose-report.json")))[
            "provenance"]["suggested_citation"]


def test_compose_bare_output_report_has_provenance(tmp_path):
    spec = {"languages": ["tigre"], "layout": "collated",
            "article_selection": {"mode": "all"},
            "fields": ["title", "text"], "format": "json",
            "container": "none", "files": "single"}
    sp = tmp_path / "spec.json"
    sp.write_text(json.dumps(spec))
    out = str(tmp_path / "out")
    r = subprocess.run(
        [sys.executable, os.path.join(ROOT, "compose.py"), str(sp),
         "--catalog", os.path.join(ROOT, "dev-catalog.json"),
         "--out", out], capture_output=True, text=True, cwd=ROOT)
    assert r.returncode == 0, r.stderr
    rep = json.load(open(os.path.join(out, "compose-report.json")))
    assert rep["provenance"]["sources"][0]["key"] == "tigre"
    assert "Derived from Plain Text Wikipedia" in \
        rep["provenance"]["suggested_citation"]
