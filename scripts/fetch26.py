#!/usr/bin/env python3
"""fetch26.py — fetch, canonicalize and pack the final 26 Plain Text
Wikipedia languages, ONE at a time (user instruction, 2026-12-10).

Pipeline per language (all steps reuse the project's own machinery):
  1. download his published dataset — Kaggle CLI first (single-file
     download of articles.parquet + manifest.json), Hugging Face as
     fallback / for german (no Kaggle dataset) and spanish (txt.gz
     only upstream). HF downloads are segmented-range curls with
     resume; Kaggle's CLI keeps its own .kaggle-partial resume state.
  2. canonicalize to dev-data/<key>/canonical.txt + index.json in the
     exact wave-1/2 format (validated byte-for-byte against the amis
     parquet pack and the norwegian txt.gz pack, 2026-12-10):
       parquet: body = `text` column verbatim, title, url=article_url
       txt(.gz): records split by b"\\n\\n", first line title, rest
                 body, url=None — shards in filename order
     canonical stream = bodies joined by a single b"\\n".
  3. sanity gate: article count vs the dataset's own manifest.json
     `documents` (else publish/facets.json). >1% unexplained mismatch
     -> GATE-FAIL, the whole run stops.
  4. dev-catalog.json entry, then pack via pack_parallel.py with
     PTW_PACK_CAP: 70 MB for all, 50 MB for the top-3 by HF 30-day
     downloads (chinese 1560, english 1182, japanese 645 —
     publish/stats.json). Manifest must record round_trip_pass and
     spot_pass, no exceptions.
  5. only after verification: delete the raw download and
     canonical.txt (index.json stays), regenerate
     publish/store-index.json + store/_fleet.json, append a line to
     FETCH-LOG.md (the recovery map; skip decisions are made from the
     store manifests themselves, which are authoritative).

Usage:
  fetch26.py run-all            # every unfinished language, in order
  fetch26.py run <key>          # one language
  fetch26.py canon-parquet <key> <parquet> <outdir>   (pyarrow venv)
  fetch26.py canon-txt <key> <outdir> <shard...>      (stdlib only)
"""
import gzip
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

PORTAL = Path("/home/hatch/workspace/plaintext-wikipedia-portal")
WORK = Path("/home/hatch/t/ptw-fetch")
KAGGLE = "/home/hatch/t/kaggle-venv/bin/kaggle"
VENV_PY = "/home/hatch/workspace/plaintext-wikipedia-fasttext-v2/.venv/bin/python"
ZVENV_PY = "/home/hatch/t/zvenv/bin/python"
SYS_PY = sys.executable

WAVE3 = ["romanian", "turkish", "finnish", "spanish", "indonesian",
         "vietnamese", "serbian", "hungarian", "hebrew", "persian", "czech"]
GIANTS = ["korean", "catalan", "swedish", "arabic", "dutch", "polish",
          "cebuano", "ukrainian", "italian", "russian", "french",
          "german", "japanese", "chinese", "english"]  # en+zh last
ORDER = WAVE3 + GIANTS
TOP3 = {"chinese", "english", "japanese"}
CAP_70 = 70 * 1024 * 1024
CAP_50 = 50 * 1024 * 1024
NO_KAGGLE = {"german"}


def slug(key):
    return f"ffatty/plaintext-wikipedia-full-{key}"


def say(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


# ---------------------------------------------------------------- download

def kaggle_files(key):
    out = subprocess.run([KAGGLE, "datasets", "files", slug(key)],
                         capture_output=True, text=True, timeout=120)
    files = {}
    for line in out.stdout.splitlines():
        parts = line.split()
        if len(parts) >= 2 and parts[1].isdigit():
            files[parts[0]] = int(parts[1])
    return files


def kaggle_get(key, fname, dest_dir):
    dest = dest_dir / fname
    subprocess.run([KAGGLE, "datasets", "download", "-q", "-d", slug(key),
                    "-f", fname, "-p", str(dest_dir)],
                   check=True, timeout=86400)
    return dest


def hf_tree(key):
    url = (f"https://huggingface.co/api/datasets/{slug(key)}"
           "/tree/main?recursive=true")
    with urllib.request.urlopen(url, timeout=60) as fh:
        return [(f["path"], f.get("size") or 0) for f in json.load(fh)]


def hf_get(key, path, dest):
    """Segmented, resumable download of one HF file. Parts are kept
    beside the destination as <name>.part<i>; a part at full size is
    reused on re-run, so a VM reset loses at most the in-flight parts'
    tails (each part is one curl range request, retried whole)."""
    url = f"https://huggingface.co/datasets/{slug(key)}/resolve/main/{path}"
    if dest.exists() and dest.stat().st_size > 0:
        # verify against tree size at call site; here just resume-check
        pass
    head = subprocess.run(["curl", "-sIL", url], capture_output=True,
                          text=True, timeout=120)
    total = None
    for line in head.stdout.splitlines():
        if line.lower().startswith("content-length:"):
            total = int(line.split(":")[1].strip())
    if dest.exists() and total and dest.stat().st_size == total:
        return dest
    if not total:
        subprocess.run(["curl", "-sL", "-C", "-", "-o", str(dest), url],
                       check=True, timeout=86400)
        return dest
    seg_target = 256 * 1024 * 1024
    nseg = max(1, (total + seg_target - 1) // seg_target)
    if nseg == 1:
        subprocess.run(["curl", "-sL", "--retry", "5", "--retry-all-errors",
                        "-C", "-", "-o", str(dest), url],
                       check=True, timeout=86400)
        return dest
    seg = (total + nseg - 1) // nseg
    parts = []
    for i in range(nseg):
        s, e = i * seg, min(total, (i + 1) * seg) - 1
        part = dest.with_suffix(dest.suffix + f".part{i}")
        parts.append((part, s, e, e - s + 1))

    def fetch_part(part, s, e, want):
        if part.exists():
            part.unlink()
        p = subprocess.run(
            ["curl", "-sL", "--retry", "3", "--retry-all-errors",
             "-r", f"{s}-{e}", "-o", str(part), url], timeout=86400)
        return p.returncode == 0 and part.exists() \
            and part.stat().st_size == want

    todo = [t for t in parts
            if not (t[0].exists() and t[0].stat().st_size == t[3])]
    # first pass: 4 concurrent curls; failures retried sequentially
    for i in range(0, len(todo), 4):
        batch = todo[i:i + 4]
        procs = []
        for part, s, e, want in batch:
            if part.exists():
                part.unlink()
            procs.append((part, s, e, want, subprocess.Popen(
                ["curl", "-sL", "--retry", "3", "--retry-all-errors",
                 "-r", f"{s}-{e}", "-o", str(part), url])))
        failed = []
        for part, s, e, want, p in procs:
            rc = p.wait()
            if not (rc == 0 and part.exists()
                    and part.stat().st_size == want):
                failed.append((part, s, e, want))
        for part, s, e, want in failed:
            for attempt in range(5):
                if fetch_part(part, s, e, want):
                    break
            else:
                raise RuntimeError(f"segment {part} failed after retries")
    with open(dest, "wb") as out:
        for part, s, e, want in parts:
            with open(part, "rb") as fh:
                shutil.copyfileobj(fh, out, 1 << 23)
            part.unlink()
    if dest.stat().st_size != total:
        raise RuntimeError(f"{dest} size != {total}")
    return dest


def download(key):
    """Return (source_label, workdir, parquet_or_None, [txt shards],
    manifest_json_or_None)."""
    wd = WORK / key
    wd.mkdir(parents=True, exist_ok=True)
    s = slug(key)
    # ---- Kaggle first (except german, which has no Kaggle dataset)
    if key not in NO_KAGGLE:
        try:
            files = kaggle_files(key)
        except Exception as exc:
            say(f"{key}: kaggle files failed ({exc}); HF fallback")
            files = {}
        if "articles.parquet" in files:
            pq = wd / "articles.parquet"
            if not (pq.exists() and pq.stat().st_size == files["articles.parquet"]):
                kaggle_get(key, "articles.parquet", wd)
            man = None
            if "manifest.json" in files:
                kaggle_get(key, "manifest.json", wd)
                man = wd / "manifest.json"
            return f"kaggle parquet", wd, pq, [], man
        if files:
            say(f"{key}: kaggle has no parquet ({len(files)} files); "
                "using HF for txt shards")
    # ---- HF: parquet if present, else txt.gz shards
    tree = dict(hf_tree(key))
    man = None
    if "manifest.json" in tree:
        man = hf_get(key, "manifest.json", wd / "manifest.json")
    if "articles.parquet" in tree:
        pq = hf_get(key, "articles.parquet", wd / "articles.parquet")
        return "huggingface parquet", wd, pq, [], man
    shards = sorted(p for p in tree if p.endswith(".txt.gz"))
    if not shards:
        raise RuntimeError(f"{key}: no parquet and no txt.gz on HF")
    got = [hf_get(key, p, wd / Path(p).name) for p in shards]
    return "huggingface txt.gz", wd, None, got, man


# ------------------------------------------------------------ canonicalize

def _write_index_head(fh, key):
    fh.write('{\n "language": %s,\n "articles": [\n' % json.dumps(key))


def canon_parquet(key, pq_path, outdir):
    import pyarrow.parquet as pq
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    f = pq.ParquetFile(str(pq_path))
    cols = set(f.schema_arrow.names)
    want = ["text", "title"] + (["article_url"] if "article_url" in cols
                                 else [])
    n = off = 0
    with open(outdir / "canonical.txt", "wb") as txt, \
            open(outdir / "index.json", "w", encoding="utf-8") as idx:
        _write_index_head(idx, key)
        first = True
        for batch in f.iter_batches(columns=want, batch_size=512):
            for r in batch.to_pylist():
                body = r["text"].encode("utf-8")
                if n:
                    txt.write(b"\n")
                txt.write(body)
                e = {"ordinal": n, "title": r["title"],
                     "url": r.get("article_url"), "offset": off,
                     "length": len(body),
                     "sha256": hashlib.sha256(body).hexdigest()}
                idx.write((",\n" if not first else "")
                          + json.dumps(e, ensure_ascii=False))
                first = False
                off += len(body) + 1
                n += 1
        idx.write("\n ]\n}\n")
    return n, off - 1 if n else 0


def canon_txt(key, outdir, shards):
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    n = off = 0
    with open(outdir / "canonical.txt", "wb") as txt, \
            open(outdir / "index.json", "w", encoding="utf-8") as idx:
        _write_index_head(idx, key)
        first = True

        def emit(rec):
            nonlocal n, off, first
            if not rec.strip():
                return
            title, sep, body = rec.partition(b"\n")
            if not sep:
                raise ValueError(f"{key}: record {n} has no title/body split")
            if n:
                txt.write(b"\n")
            txt.write(body)
            e = {"ordinal": n, "title": title.decode("utf-8"),
                 "url": None, "offset": off, "length": len(body),
                 "sha256": hashlib.sha256(body).hexdigest()}
            idx.write((",\n" if not first else "")
                      + json.dumps(e, ensure_ascii=False))
            first = False
            off += len(body) + 1
            n += 1

        for shard in shards:
            opener = gzip.open if str(shard).endswith(".gz") else open
            buf = b""
            with opener(shard, "rb") as fh:
                while True:
                    chunk = fh.read(1 << 23)
                    if not chunk:
                        break
                    buf += chunk
                    parts = buf.split(b"\n\n")
                    buf = parts.pop()
                    for rec in parts:
                        emit(rec)
            if buf.strip():
                emit(buf)
        idx.write("\n ]\n}\n")
    return n, off - 1 if n else 0


# ------------------------------------------------------------------- gates

class GateFail(Exception):
    pass


def expected_counts(key, manifest_path):
    exp = {}
    if manifest_path and Path(manifest_path).exists():
        try:
            m = json.loads(Path(manifest_path).read_text())
            if m.get("documents"):
                exp["manifest"] = int(m["documents"])
        except Exception:
            pass
    facets = json.loads((PORTAL / "publish" / "facets.json").read_text())
    f = (facets.get("languages") or {}).get(key) or {}
    v = ((f.get("stats") or {}).get("articles") or {}).get("value")
    if v:
        exp["facets"] = int(v)
    return exp


def gate(key, articles, manifest_path):
    exp = expected_counts(key, manifest_path)
    for src, want in exp.items():
        if want and abs(articles - want) / want > 0.01:
            raise GateFail(
                f"{key}: canonicalized {articles} articles vs {src} "
                f"expectation {want} (>1% mismatch)")
    return exp


# -------------------------------------------------------------------- pack

def update_catalog(key, articles, nbytes, source_format):
    path = PORTAL / "dev-catalog.json"
    cat = json.loads(path.read_text())
    cat[key] = {"text_path": f"dev-data/{key}/canonical.txt",
                "index_path": f"dev-data/{key}/index.json",
                "articles": articles, "bytes": nbytes,
                "source_format": source_format}
    path.write_text(json.dumps(cat, ensure_ascii=False, indent=1))


def pack(key, cap):
    env = dict(os.environ, PTW_PACK_CAP=str(cap))
    t0 = time.time()
    r = subprocess.run([ZVENV_PY, "pack_parallel.py", key],
                       cwd=PORTAL, env=env, timeout=86400)
    if r.returncode != 0:
        raise RuntimeError(f"{key}: pack_parallel exited {r.returncode}")
    man = json.loads((PORTAL / "store" / key / "pack-manifest.json")
                     .read_text())
    ver = man.get("verification") or {}
    if not (ver.get("round_trip_pass") and ver.get("spot_pass")):
        raise RuntimeError(f"{key}: pack verification failed: {ver}")
    return man, time.time() - t0


def regen_indexes():
    subprocess.run([SYS_PY, "gen_store_index.py"], cwd=PORTAL, check=True,
                   capture_output=True, timeout=3600)
    langs, blocks, packed = 0, 0, 0
    store = PORTAL / "store"
    for d in sorted(store.iterdir()):
        mp = d / "pack-manifest.json"
        if not mp.is_file():
            continue
        m = json.loads(mp.read_text())
        if (m.get("verification") or {}).get("round_trip_pass"):
            langs += 1
            blocks += len(m.get("blocks") or [])
            packed += m.get("packed_bytes") or 0
    cat_sha = hashlib.sha256((PORTAL / "dev-catalog.json")
                              .read_bytes()).hexdigest()
    fleet = {"languages_packed_or_verified": langs, "languages_failed": [],
             "total_blocks": blocks, "total_packed_bytes": packed,
             "total_seconds": 0.0, "catalog_sha256": cat_sha}
    (store / "_fleet.json").write_text(json.dumps(fleet, indent=1))


def fetch_log(line):
    p = PORTAL / "FETCH-LOG.md"
    if not p.exists():
        p.write_text("# FETCH-LOG — final 26 languages (fetch26.py)\n\n"
                     "One line per completed language. Recovery: a "
                     "language counts as done iff store/<key>/"
                     "pack-manifest.json verifies; this log is the "
                     "human-readable map.\n\n")
    with open(p, "a", encoding="utf-8") as fh:
        fh.write(line + "\n")


def already_done(key):
    mp = PORTAL / "store" / key / "pack-manifest.json"
    if not mp.is_file():
        return False
    try:
        m = json.loads(mp.read_text())
        return bool((m.get("verification") or {}).get("round_trip_pass"))
    except Exception:
        return False


# --------------------------------------------------------------------- run

def parquet_columns(path):
    out = subprocess.run(
        [VENV_PY, "-c",
         "import pyarrow.parquet as pq, sys; "
         "print(' '.join(pq.ParquetFile(sys.argv[1]).schema_arrow.names))",
         str(path)], capture_output=True, text=True, timeout=300)
    if out.returncode != 0:
        raise RuntimeError(
            f"parquet schema read failed: {out.stderr[-500:]}")
    return out.stdout.split()


def run_language(key):
    t0 = time.time()
    cap = CAP_50 if key in TOP3 else CAP_70
    say(f"=== {key} (cap {cap}) ===")
    source, wd, pq, shards, man = download(key)
    say(f"{key}: downloaded via {source}")
    if pq is not None and "article_url" not in parquet_columns(pq):
        # a few Kaggle parquets are a stripped export (text/title/
        # source only, no article_url); the HF copy has the full one.
        alt = wd / "articles-hf.parquet"
        try:
            tree = dict(hf_tree(key))
            if "articles.parquet" in tree:
                hf_get(key, "articles.parquet", alt)
                if "article_url" in parquet_columns(alt):
                    say(f"{key}: kaggle parquet lacks article_url; "
                        f"using the HF parquet instead")
                    pq.unlink()
                    pq = alt
                    source = "huggingface parquet"
                else:
                    alt.unlink(missing_ok=True)
        except Exception as e:
            say(f"{key}: HF schema fallback failed ({e}); "
                f"continuing with url=None")
    outdir = PORTAL / "dev-data" / key
    if pq is not None:
        r = subprocess.run([VENV_PY, os.path.abspath(__file__),
                            "canon-parquet", key, str(pq), str(outdir)],
                           capture_output=True, text=True, timeout=86400)
        if r.returncode != 0:
            raise RuntimeError(f"{key}: canon-parquet failed: {r.stderr[-2000:]}")
        articles, nbytes = json.loads(r.stdout.strip().splitlines()[-1])
        source_format = f"parquet ({source.split()[0]})"
    else:
        r = subprocess.run([SYS_PY, os.path.abspath(__file__),
                            "canon-txt", key, str(outdir)]
                           + [str(s) for s in shards],
                           capture_output=True, text=True, timeout=86400)
        if r.returncode != 0:
            raise RuntimeError(f"{key}: canon-txt failed: {r.stderr[-2000:]}")
        articles, nbytes = json.loads(r.stdout.strip().splitlines()[-1])
        source_format = f"txt.gz ({source.split()[0]})"
    say(f"{key}: canonicalized {articles} articles, {nbytes} B")
    exp = gate(key, articles, man)
    say(f"{key}: gate ok (expectations {exp})")
    update_catalog(key, articles, nbytes, source_format)
    man_pack, pack_secs = pack(key, cap)
    say(f"{key}: packed+verified in {pack_secs:.0f}s")
    # cleanup only after verification
    shutil.rmtree(wd, ignore_errors=True)
    (outdir / "canonical.txt").unlink()
    regen_indexes()
    total = time.time() - t0
    fetch_log(
        f"- {key} | source={source} | articles={articles} | "
        f"canonical={nbytes} | packed={man_pack['packed_bytes']} | "
        f"blocks={len(man_pack['blocks'])} | cap={cap} | "
        f"pack_seconds={pack_secs:.0f} | total_seconds={total:.0f} | "
        f"gate={exp} | verified ✓")
    say(f"=== {key} DONE in {total:.0f}s ===")


def main():
    args = sys.argv[1:]
    if args[0] == "canon-parquet":
        print(json.dumps(list(canon_parquet(args[1], args[2], args[3]))))
        return
    if args[0] == "canon-txt":
        print(json.dumps(list(canon_txt(args[1], args[2], args[3:]))))
        return
    keys = ORDER if args[0] == "run-all" else [args[1]]
    for key in keys:
        if already_done(key):
            say(f"{key}: already packed+verified, skipping")
            continue
        try:
            run_language(key)
        except GateFail as exc:
            fetch_log(f"- {key} | GATE-FAIL | {exc}")
            say(f"STOP: {exc}")
            sys.exit(3)
        except Exception as exc:
            fetch_log(f"- {key} | FAILED | {type(exc).__name__}: {exc}")
            say(f"STOP: {key} failed: {exc}")
            sys.exit(1)


if __name__ == "__main__":
    main()
