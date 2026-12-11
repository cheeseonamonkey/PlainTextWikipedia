#!/usr/bin/env python3
"""pack_store.py — pack the dev fleet's canonical text into the canonical
block store (POOL-DESIGN.md round 2b, as decided 2026-12-08):

    store/<lang>/
      block-0000.zst …   independent zstd-19 frames, each ≤ 90 MiB
                         (94,371,840 B hard cap), each holding a contiguous
                         span of WHOLE articles (never split an article)
      index/             index layout v2 (POOL-DESIGN.md): one shard per
        block-NNNN.json  block, {"language":…, "block":N, "articles":[…]}
                         holding exactly block N's records
                         {ordinal,title,url,block,offset,length,sha256}
                         in stream order; offset/length address the
                         article body inside the decompressed block.
                         (Layout v1 was a single monolithic index.json;
                         readers still accept it as a fallback.)
      pack-manifest.json per-block size+sha256, totals, canonical-text
                         sha256, compression stats, _credit, verification

The packed byte stream is exactly the language's canonical.txt: article
bodies joined by a single "\\n" (the separator travels with the following
article's record, so block boundaries fall only between articles and the
blocks concatenate to the canonical stream byte-for-byte).

Reads go through dataset.py's adapter (DevDataset.iter_article_bytes —
streaming, one article in memory at a time). Every language is verified
after packing: full round-trip (decompress all blocks in order, sha256
must equal a fresh streaming sha256 of dev-data/canonical.txt) plus
first/middle/last spot extraction byte-compared against dev-data.

Requires the zstandard module (~/t/zvenv). Snapshot semantics: the
language list is dev-catalog.json AS READ AT START; languages added to
the catalog later are not chased. Idempotent: a language whose manifest
already records a passing verification for the same catalog snapshot is
skipped. Resumable: every closed block is journaled (fsync'd) to
<lang>/.pack-journal.jsonl; a restart validates the journaled blocks by
sha256, keeps them, and resumes after them, so an interruption loses at
most the one block in flight. The journal is removed once the language
verifies and its manifest is written.

Usage: pack_store.py [--workers 4] [--keys amis,xhosa] [--store store]
"""
import argparse, hashlib, json, os, shutil, sys, time
from multiprocessing import Pool

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

CAP = 94_371_840          # 90 MiB hard cap per block file
MARGIN = 2 * 1024 * 1024  # close a block this far under the cap: the
                          # compressobj's un-emitted tail + flush epilogue
                          # are bounded well below this
LEVEL = 19

ROOT = os.path.dirname(os.path.abspath(__file__))
STORE = os.path.join(ROOT, "store")
SNAPSHOT = {}             # key -> catalog entry (set in main / initializer)
CATALOG_SHA = None


def _sha256_stream(chunks):
    h = hashlib.sha256()
    for c in chunks:
        h.update(c)
    return h


def _journal_prefix(lang_dir, journal_path):
    """Validate the block journal left by an interrupted run and return
    the longest prefix of closed blocks whose files still hash to the
    journaled sha256. The journal is truncated to that prefix; anything
    beyond it (a partial block, a torn write) is treated as never
    written, so a restart costs at most the one in-flight block."""
    if not os.path.exists(journal_path):
        return []
    try:
        lines = open(journal_path, encoding="utf-8").read().splitlines()
    except OSError:
        return []
    kept = []
    for i, line in enumerate(lines):
        try:
            rec = json.loads(line)
            path = os.path.join(lang_dir, rec["name"])
            if (rec["block"] != i or rec["name"] != f"block-{i:04d}.zst"
                    or os.path.getsize(path) != rec["size"]):
                break
            with open(path, "rb") as fh:
                digest = _sha256_stream(
                    iter(lambda: fh.read(1 << 23), b"")).hexdigest()
            if digest != rec["sha256"]:
                break
        except Exception:
            break
        kept.append(rec)
    if len(kept) < len(lines):
        with open(journal_path, "w", encoding="utf-8") as jf:
            for rec in kept:
                jf.write(json.dumps(rec, ensure_ascii=False) + "\n")
    return kept


def _store_dirname(key):
    # The Portuguese dev entry is the 559-article SAMPLE (key
    # 'portuguese-sample'); it packs under store/portuguese/ and its
    # manifest says so. The full staged Portuguese set is a separate
    # source and is never touched here.
    return "portuguese" if key == "portuguese-sample" else key


# ---- index layout v2: per-block shards --------------------------------
# The v1 monolithic index.json reaches 382 MB for the largest languages
# (one record per article), over GitHub's 100 MB per-file push limit.
# Sharding by block ties shard size to the capped block size, so no
# shard can approach the limit for any language. Producer (here and
# pack_parallel.py), migration (split_index.py) and readers all go
# through these helpers so the layouts cannot drift.

INDEX_DIRNAME = "index"
INDEX_LAYOUT = "shards-v2"
# A block's records are split into parts of at most this many bytes:
# articles-per-block is unbounded (a 90 MiB block of tiny stub articles
# holds ~1.6M records ≈ 300 MB of index), so the block byte cap alone
# does NOT bound shard size. Parts split between records, in ordinal
# order, strictly within their block.
SHARD_PART_CAP = 48 * 1024 * 1024


def index_shard_name(block_no):
    return f"block-{block_no:04d}.json"


def write_index_shard(lang_dir, dirname, block_no, entries):
    """Write block N's index shard: one or more self-contained
    index-shaped documents ({"language":…, "block":N, "part":P,
    "articles":[…]}) holding exactly block N's records in stream
    order, so dataset._iter_index_entries reads a part exactly like
    the old monolithic index.json. Part 0 is named block-NNNN.json,
    later parts block-NNNN.part-PPPP.json (plain filename sort keeps
    stream order). `entries` may be any iterable. Returns the list of
    manifest records, one per part, in order."""
    idir = os.path.join(lang_dir, INDEX_DIRNAME)
    os.makedirs(idir, exist_ok=True)
    records = []
    st = {"fh": None, "h": None, "size": 0, "count": 0,
          "first": None, "last": None, "part": -1, "name": None}

    def emit(s):
        b = s.encode("utf-8")
        st["h"].update(b)
        st["fh"].write(s)
        st["size"] += len(b)

    def part_open():
        st["part"] += 1
        p = st["part"]
        st["name"] = (index_shard_name(block_no) if p == 0 else
                      f"block-{block_no:04d}.part-{p:04d}.json")
        st["fh"] = open(os.path.join(idir, st["name"]), "w",
                        encoding="utf-8")
        st["h"] = hashlib.sha256()
        st["size"], st["count"] = 0, 0
        st["first"] = st["last"] = None
        emit('{"language": %s, "block": %d, "part": %d, "articles": ['
             % (json.dumps(dirname), block_no, p))

    def part_close():
        emit("]}")
        st["fh"].flush()
        os.fsync(st["fh"].fileno())
        st["fh"].close()
        records.append({"name": st["name"], "block": block_no,
                        "part": st["part"], "articles": st["count"],
                        "first_ordinal": st["first"],
                        "last_ordinal": st["last"],
                        "size": st["size"],
                        "sha256": st["h"].hexdigest()})

    part_open()
    for e in entries:
        rec = json.dumps(e, ensure_ascii=False)
        if st["count"] and st["size"] + len(rec.encode("utf-8")) + 2 \
                > SHARD_PART_CAP:
            part_close()
            part_open()
        emit(("," if st["count"] else "") + rec)
        if st["first"] is None:
            st["first"] = e["ordinal"]
        st["last"] = e["ordinal"]
        st["count"] += 1
    part_close()
    return records


def index_manifest_field(shard_records):
    """The additive pack-manifest.json 'index' field describing the
    sharded layout (records in block order)."""
    return {"layout": INDEX_LAYOUT, "dir": INDEX_DIRNAME,
            "shards": list(shard_records)}


def iter_store_index(lang_dir):
    """Yield a store language's index entries in stream order from
    whichever layout is on disk. The manifest is the switch: a pack
    whose manifest declares layout shards-v2 is read from its shards
    (they are complete before the manifest is written); anything else
    falls back to the legacy monolithic index.json."""
    from dataset import _iter_index_entries
    idir = os.path.join(lang_dir, INDEX_DIRNAME)
    man_path = os.path.join(lang_dir, "pack-manifest.json")
    declared = None
    if os.path.exists(man_path):
        try:
            declared = json.load(open(man_path)).get("index", {}).get("layout")
        except Exception:
            declared = None
    if declared == INDEX_LAYOUT and os.path.isdir(idir):
        names = sorted(f for f in os.listdir(idir) if f.endswith(".json"))
        if names:
            for name in names:
                yield from _iter_index_entries(os.path.join(idir, name))
            return
    mono = os.path.join(lang_dir, "index.json")
    if os.path.exists(mono):
        yield from _iter_index_entries(mono)
        return
    if os.path.isdir(idir):  # defensive: shards but no manifest switch
        for name in sorted(f for f in os.listdir(idir)
                           if f.endswith(".json")):
            yield from _iter_index_entries(os.path.join(idir, name))
        return
    raise FileNotFoundError(f"no index (shards or index.json) in {lang_dir}")


def pack_language(key):
    import zstandard
    from dataset import DevDataset, credit_header

    entry = SNAPSHOT[key]
    started = time.time()
    result = {"key": key, "status": "failed", "reason": None}
    lang_dir = os.path.join(STORE, _store_dirname(key))
    man_path = os.path.join(lang_dir, "pack-manifest.json")

    if os.path.exists(man_path):
        try:
            old = json.load(open(man_path))
            if (old.get("catalog_sha256") == CATALOG_SHA
                    and old.get("verification", {}).get("round_trip_pass")):
                result.update(status="skipped-verified",
                              blocks=len(old["blocks"]),
                              packed_bytes=old["packed_bytes"])
                return result
        except Exception:
            pass

    os.makedirs(lang_dir, exist_ok=True)
    journal_path = os.path.join(lang_dir, ".pack-journal.jsonl")
    kept = _journal_prefix(lang_dir, journal_path)
    kept_names = {r["name"] for r in kept}
    for f in os.listdir(lang_dir):  # clear partial work past the journal
        if f in ("index.json", "pack-manifest.json"):
            os.remove(os.path.join(lang_dir, f))
        elif f == INDEX_DIRNAME:
            # shards are rewritten below: kept blocks' from the journal,
            # new blocks' at block_close
            shutil.rmtree(os.path.join(lang_dir, f))
        elif f.startswith("block-") and f not in kept_names:
            os.remove(os.path.join(lang_dir, f))
    if not kept and os.path.exists(journal_path):
        os.remove(journal_path)

    text_path = os.path.join(ROOT, entry["text_path"])
    index_path = os.path.join(ROOT, entry["index_path"])
    ds = DevDataset(key, text_path, index_path)
    expected_n = entry.get("articles")

    spot_ordinals = {0}
    if expected_n:
        spot_ordinals |= {expected_n // 2, expected_n - 1}
    spots = {}            # ordinal -> {dev: {...}, store: {...}}

    canon_h = hashlib.sha256()
    blocks = []
    shard_records = {}    # block_no -> [manifest records] (write_index_shard)

    state = {"block_no": -1, "fh": None, "comp": None, "emitted": 0,
             "raw": 0, "arts": 0, "hash": None, "path": None, "entries": []}

    def block_open():
        state["block_no"] += 1
        state["path"] = os.path.join(
            lang_dir, f"block-{state['block_no']:04d}.zst")
        state["fh"] = open(state["path"], "wb")
        state["comp"] = zstandard.ZstdCompressor(level=LEVEL).compressobj()
        state["emitted"] = 0
        state["raw"] = 0
        state["arts"] = 0
        state["entries"] = []
        state["hash"] = hashlib.sha256()

    def feed(data):
        out = state["comp"].compress(data)
        if out:
            state["fh"].write(out)
            state["hash"].update(out)
            state["emitted"] += len(out)

    def block_close():
        tail = state["comp"].flush()
        if tail:
            state["fh"].write(tail)
            state["hash"].update(tail)
            state["emitted"] += len(tail)
        state["fh"].flush()
        os.fsync(state["fh"].fileno())
        state["fh"].close()
        size = os.path.getsize(state["path"])
        if size > CAP:
            raise ValueError(f"block {state['path']} is {size} B > cap {CAP}")
        rec = {"name": os.path.basename(state["path"]), "size": size,
               "sha256": state["hash"].hexdigest(),
               "articles": state["arts"], "raw_bytes": state["raw"]}
        blocks.append(rec)
        # journal the closed block (fsync'd) so a reset loses at most
        # the block currently being written, never the finished ones
        with open(journal_path, "a", encoding="utf-8") as jf:
            jf.write(json.dumps({"block": state["block_no"], **rec,
                                 "entries": state["entries"]},
                                ensure_ascii=False) + "\n")
            jf.flush()
            os.fsync(jf.fileno())
        shard_records[state["block_no"]] = write_index_shard(
            lang_dir, _store_dirname(key), state["block_no"],
            state["entries"])

    try:
        n = 0
        if kept:
            # Resume from the journal: rebuild the index and the
            # canonical hash over the already-packed prefix instead of
            # recompressing finished blocks.
            n = sum(r["articles"] for r in kept)
            blocks.extend({k: r[k] for k in ("name", "size", "sha256",
                                             "articles", "raw_bytes")}
                          for r in kept)
            want_spots = {o for o in spot_ordinals if o < n}
            for i, r in enumerate(kept):
                shard_records[i] = write_index_shard(
                    lang_dir, _store_dirname(key), i, r["entries"])
                for e in r["entries"]:
                    if e["ordinal"] in want_spots:
                        spots[e["ordinal"]] = {
                            "store": e, "dev_offset_hint": None}
            remaining = sum(r["raw_bytes"] for r in kept)
            with open(text_path, "rb") as fh:
                while remaining:
                    chunk = fh.read(min(1 << 23, remaining))
                    if not chunk:
                        break
                    canon_h.update(chunk)
                    remaining -= len(chunk)
            state["block_no"] = len(kept) - 1
            print(f"{key}: resuming after {len(kept)} journaled blocks "
                  f"({n} articles)", flush=True)
        block_open()
        seen = 0
        for art in ds.iter_article_bytes():
            if seen < n:
                seen += 1
                continue
            seen += 1
            body = art["body"]
            prefix = b"\n" if n > 0 else b""
            offset_in_block = state["raw"] + len(prefix)
            feed(prefix)
            feed(body)
            canon_h.update(prefix)
            canon_h.update(body)
            state["raw"] += len(prefix) + len(body)
            state["arts"] += 1
            store_entry = {"ordinal": art["ordinal"], "title": art["title"],
                           "url": art["url"], "block": state["block_no"],
                           "offset": offset_in_block, "length": len(body),
                           "sha256": art["sha256"]}
            state["entries"].append(store_entry)
            if art["ordinal"] in spot_ordinals:
                spots[art["ordinal"]] = {
                    "store": store_entry,
                    "dev_offset_hint": None}  # filled during verify from dev index
            n += 1
            if state["arts"] >= 1 and state["emitted"] >= CAP - MARGIN:
                block_close()
                block_open()
        if state["arts"] > 0 or not blocks:
            block_close()
        elif state["fh"] is not None:
            # a fresh empty block was opened but never filled (the last
            # article exactly filled the previous block, or a resume
            # found nothing left): leave no stray unlisted block file
            state["fh"].close()
            if os.path.exists(state["path"]):
                os.remove(state["path"])
    except Exception as exc:
        result["reason"] = f"pack: {type(exc).__name__}: {exc}"
        _progress(result)
        return result

    canonical_sha = canon_h.hexdigest()
    packed_bytes = sum(b["size"] for b in blocks)

    # ---------------- verification ----------------
    verify = {"round_trip_pass": False, "spot_checks": []}
    try:
        # fresh streaming sha256 of the canonical source file
        with open(text_path, "rb") as fh:
            src_h = _sha256_stream(iter(lambda: fh.read(1 << 23), b""))
        if src_h.hexdigest() != canonical_sha:
            result["reason"] = ("pack: canonical sha256 from adapter stream "
                                "!= file sha256 (adapter/index mismatch)")
            _progress(result)
            return result
        # full round-trip through the blocks
        rt_h = hashlib.sha256()
        rt_bytes = 0
        dctx = zstandard.ZstdDecompressor()
        for b in blocks:
            with open(os.path.join(lang_dir, b["name"]), "rb") as fh:
                with dctx.stream_reader(fh) as rdr:
                    for chunk in iter(lambda: rdr.read(1 << 23), b""):
                        rt_h.update(chunk)
                        rt_bytes += len(chunk)
        verify["round_trip_pass"] = (
            rt_h.hexdigest() == canonical_sha and rt_bytes == entry["bytes"])
        verify["round_trip_bytes"] = rt_bytes
        # spot extraction: dev bodies (via dev index offsets) vs block slices
        from dataset import _iter_index_entries
        dev_entries = {}
        want = set(spots)
        for e in _iter_index_entries(index_path):
            if e.get("ordinal") in want:
                dev_entries[e["ordinal"]] = e
                if len(dev_entries) == len(want):
                    break
        with open(text_path, "rb") as fh:
            for ordinal in sorted(spots):
                se = spots[ordinal]["store"]
                de = dev_entries[ordinal]
                fh.seek(int(de["offset"]))
                dev_body = fh.read(int(de["length"]))
                with open(os.path.join(
                        lang_dir, f"block-{se['block']:04d}.zst"), "rb") as bf:
                    with dctx.stream_reader(bf) as rdr:
                        got = b""
                        need = se["offset"] + se["length"]
                        while len(got) < need:
                            chunk = rdr.read(min(1 << 23, need - len(got)))
                            if not chunk:
                                break
                            got += chunk
                got_body = got[se["offset"]:se["offset"] + se["length"]]
                ok = (got_body == dev_body
                      and hashlib.sha256(got_body).hexdigest() == se["sha256"])
                verify["spot_checks"].append(
                    {"ordinal": ordinal, "block": se["block"], "pass": ok})
        verify["spot_pass"] = all(c["pass"] for c in verify["spot_checks"])
    except Exception as exc:
        result["reason"] = f"verify: {type(exc).__name__}: {exc}"
        _progress(result)
        return result

    if not (verify["round_trip_pass"] and verify.get("spot_pass")):
        result["reason"] = f"verification failed: {verify}"
        _progress(result)
        return result

    manifest = {
        "kind": "ptw-canonical-block-store",
        "language": _store_dirname(key),
        "catalog_key": key,
        "sample": key == "portuguese-sample",
        **({"sample_note": "559-article Portuguese SAMPLE from the dev "
                           "catalog (first 2 row groups of the local full "
                           "Parquet). The full staged Portuguese set is a "
                           "separate source and is NOT this store."}
           if key == "portuguese-sample" else {}),
        "articles": n,
        "canonical_bytes": entry["bytes"],
        "canonical_sha256": canonical_sha,
        "packed_bytes": packed_bytes,
        "compression": {"codec": "zstd", "level": LEVEL,
                        "block_cap_bytes": CAP,
                        "ratio": (entry["bytes"] / packed_bytes
                                  if packed_bytes else None)},
        "blocks": blocks,
        "index": index_manifest_field(
            r for i in sorted(shard_records) for r in shard_records[i]),
        "catalog_sha256": CATALOG_SHA,
        "verification": verify,
        "_credit": credit_header(
            generated_by="pack_store.py",
            source_files=[entry["text_path"], entry["index_path"]],
            extra={"language": _store_dirname(key)}),
    }
    with open(man_path, "w", encoding="utf-8") as fh:
        json.dump(manifest, fh, ensure_ascii=False, indent=1)
    if os.path.exists(journal_path):
        os.remove(journal_path)

    result.update(status="packed", blocks=len(blocks),
                  packed_bytes=packed_bytes, articles=n,
                  canonical_bytes=entry["bytes"],
                  seconds=round(time.time() - started, 1))
    _progress(result)
    return result


def _progress(result):
    line = json.dumps(result) + "\n"
    with open(os.path.join(STORE, "_progress.jsonl"), "a") as fh:
        fh.write(line)


def _init(snapshot, catalog_sha, store):
    global SNAPSHOT, CATALOG_SHA, STORE
    SNAPSHOT, CATALOG_SHA, STORE = snapshot, catalog_sha, store


def main():
    global STORE
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--keys", help="comma-separated subset (default: all)")
    ap.add_argument("--store", default=STORE)
    a = ap.parse_args()

    STORE = a.store
    os.makedirs(STORE, exist_ok=True)

    with open(os.path.join(ROOT, "dev-catalog.json"), "rb") as fh:
        raw = fh.read()
    catalog_sha = hashlib.sha256(raw).hexdigest()
    catalog = json.loads(raw)
    snapshot = {k: v for k, v in catalog.items()
                if isinstance(v, dict) and "text_path" in v}
    keys = sorted(snapshot, key=lambda k: snapshot[k]["bytes"])
    if a.keys:
        want = a.keys.split(",")
        keys = [k for k in keys if k in want]
    with open(os.path.join(STORE, "_snapshot.json"), "w") as fh:
        json.dump({"catalog_sha256": catalog_sha,
                   "catalog_bytes": len(raw),
                   "languages": keys,
                   "taken_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())},
                  fh, indent=1)
    print(f"snapshot: {len(keys)} languages, catalog sha256 {catalog_sha[:12]}…",
          flush=True)

    t0 = time.time()
    results = []
    with Pool(a.workers, initializer=_init,
              initargs=(snapshot, catalog_sha, STORE)) as pool:
        for i, r in enumerate(pool.imap_unordered(pack_language, keys), 1):
            results.append(r)
            print(f"[{i}/{len(keys)}] {r['key']}: {r['status']}"
                  f"{' — ' + str(r['reason']) if r.get('reason') else ''}",
                  flush=True)

    packed = [r for r in results if r["status"] in ("packed", "skipped-verified")]
    failed = [r for r in results if r["status"] == "failed"]
    fleet = {
        "languages_packed_or_verified": len(packed),
        "languages_failed": [r["key"] for r in failed],
        "total_blocks": sum(r.get("blocks", 0) for r in packed),
        "total_packed_bytes": sum(r.get("packed_bytes", 0) for r in packed),
        "total_seconds": round(time.time() - t0, 1),
        "catalog_sha256": catalog_sha,
    }
    with open(os.path.join(STORE, "_fleet.json"), "w") as fh:
        json.dump(fleet, fh, indent=1)
    print(json.dumps(fleet, indent=1), flush=True)


if __name__ == "__main__":
    main()
