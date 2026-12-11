#!/usr/bin/env python3
"""pack_parallel.py — segment-parallel packing for ONE language at a
time, a thin wrapper over pack_store.pack_language (format, per-segment
verification and credit are the stock code's). The article list is
split into SEGMENTS byte-balanced contiguous ranges; each range's
canonical slice (starting at the article's "\\n" separator, so slices
concatenate byte-for-byte) is packed by stock pack_language under a
synthetic key in a work dir, where the stock block journal makes it
resumable. The merge renumbers blocks, rebases index entries (ordinal
+ block only), re-runs the stock full round-trip check over the merged
blocks, and writes the stock-shaped manifest.
Usage: pack_parallel.py <key> [<key> ...]  (languages run in order)"""
import hashlib, json, os, shutil, sys, time
from multiprocessing import Pool

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import zstandard
import pack_store
from dataset import _iter_index_entries, credit_header

ROOT, STORE, SEGMENTS = pack_store.ROOT, pack_store.STORE, 4
# SEGMENTS experiment (user steer, 2026-12-10): hungarian ran with 6
# segments -> 1.174 MB/s vs the 4-segment cohort's 1.04-1.52 MB/s
# (mean 1.26). Not >10% faster -> reverted to 4. See FETCH-LOG.md.
# Block cap for languages packed through this wrapper (user decisions,
# 2026-12-09): 70 MB by default (armenian…tamil); the final four
# (tatar, telugu, thai, urdu) run with PTW_PACK_CAP=94371840, the stock
# 90 MiB fleet cap. The close logic is unchanged (a block closes at
# CAP - MARGIN emitted, MARGIN staying the stock 2 MiB tail
# allowance). The cap is self-describing: every manifest records
# compression.block_cap_bytes. Forked Pool workers inherit this.
pack_store.CAP = int(os.environ.get("PTW_PACK_CAP", 70 * 1024 * 1024))


def _ranges(entry):
    spans = [(int(e["ordinal"]), int(e["offset"]), int(e["length"]))
             for e in _iter_index_entries(os.path.join(ROOT, entry["index_path"]))]
    target, out, cur, acc = sum(s[2] for s in spans) / SEGMENTS, [], [], 0
    for s in spans:
        cur.append(s)
        acc += s[2]
        if acc >= target and len(out) < SEGMENTS - 1:
            out.append(cur)
            cur, acc = [], 0
    if cur:
        out.append(cur)
    return [(r[0][0], len(r), r[0][1] - (1 if r[0][0] > 0 else 0),
             r[-1][1] + r[-1][2]) for r in out]


def _write_segment(workdir, i, entry, rng):
    """Materialise range i's canonical slice + rebased index (reused
    when already present at the right size, e.g. on a resume); return
    its synthetic catalog entry."""
    start_ord, count, s, e = rng
    text_path = os.path.join(workdir, f"seg{i}.txt")
    if not (os.path.exists(text_path) and os.path.getsize(text_path) == e - s):
        with open(os.path.join(ROOT, entry["text_path"]), "rb") as src, \
                open(text_path, "wb") as dst:
            src.seek(s)
            left = e - s
            while left:
                chunk = src.read(min(1 << 23, left))
                if not chunk:
                    break
                dst.write(chunk)
                left -= len(chunk)
    idx_path = os.path.join(workdir, f"seg{i}.json")
    dummy = start_ord > 0  # the slice opens with the article's "\n"
    if not os.path.exists(idx_path):
        with open(idx_path, "w", encoding="utf-8") as fh:
            fh.write('{"language": %s, "articles": [' % json.dumps(f"seg{i}"))
            first = True
            if dummy:
                # A zero-length first article absorbs the stock rule
                # "no separator before article 0", so every real
                # article in the slice keeps its "\n" prefix and the
                # segment stream equals the slice byte-for-byte.
                fh.write(json.dumps(
                    {"ordinal": 0, "title": "", "url": None, "offset": 0,
                     "length": 0, "sha256": hashlib.sha256(b"").hexdigest()},
                    ensure_ascii=False))
                first = False
            for en in _iter_index_entries(os.path.join(ROOT, entry["index_path"])):
                if start_ord <= int(en["ordinal"]) < start_ord + count:
                    en = {**en, "ordinal": int(en["ordinal"]) - start_ord
                          + (1 if dummy else 0),
                          "offset": int(en["offset"]) - s}
                    fh.write(("," if not first else "")
                             + json.dumps(en, ensure_ascii=False))
                    first = False
            fh.write("]}")
    return {"text_path": os.path.relpath(text_path, ROOT),
            "index_path": os.path.relpath(idx_path, ROOT),
            "articles": count + (1 if dummy else 0), "bytes": e - s}


def _work(arg):
    skey, sentry, sstore, sha = arg
    pack_store._init({skey: sentry}, sha, sstore)
    return pack_store.pack_language(skey)


def _merge(key, entry, ranges, workdir, catalog_sha):
    dirname = pack_store._store_dirname(key)
    lang_dir = os.path.join(STORE, dirname)
    os.makedirs(lang_dir, exist_ok=True)
    for f in os.listdir(lang_dir):
        if f.startswith("block-") or f in (
                "index.json", "pack-manifest.json", ".pack-journal.jsonl"):
            os.remove(os.path.join(lang_dir, f))
        elif f == pack_store.INDEX_DIRNAME:
            shutil.rmtree(os.path.join(lang_dir, f))
    blocks, articles, spots = [], [], []
    for i, (start_ord, _n, _s, _e) in enumerate(ranges):
        sdir = os.path.join(workdir, "store", f"{key}__seg{i}")
        sman = json.load(open(os.path.join(sdir, "pack-manifest.json")))
        # segment packs carry the store index in whichever layout the
        # stock packer wrote (shards v2, or a legacy monolithic file
        # for a segment resumed from before the layout change)
        seg_entries = list(pack_store.iter_store_index(sdir))
        off = len(blocks)
        for b in sman["blocks"]:
            name = f"block-{len(blocks):04d}.zst"
            shutil.copyfile(os.path.join(sdir, b["name"]),
                            os.path.join(lang_dir, name))
            blocks.append({**b, "name": name})
        shift = start_ord - (1 if start_ord > 0 else 0)  # drop the dummy
        articles += [{**en, "ordinal": en["ordinal"] + shift,
                      "block": en["block"] + off}
                     for en in seg_entries
                     if not (start_ord > 0 and en["ordinal"] == 0)]
        spots += [{"ordinal": c["ordinal"] + shift,
                   "block": c["block"] + off, "pass": c["pass"]}
                  for c in sman["verification"]["spot_checks"]
                  if not (start_ord > 0 and c["ordinal"] == 0)]
    from itertools import groupby
    shard_records = [rec for bno, grp in groupby(
        articles, key=lambda en: en["block"])
        for rec in pack_store.write_index_shard(lang_dir, dirname, bno, grp)]
    # a block with no articles (only possible for an empty language)
    # still gets its (empty) shard, one per block file
    have = {r["block"] for r in shard_records}
    for bno in range(len(blocks)):
        if bno not in have:
            shard_records += pack_store.write_index_shard(
                lang_dir, dirname, bno, [])
    shard_records.sort(key=lambda r: (r["block"], r["part"]))
    rt_h, rt_bytes = hashlib.sha256(), 0
    dctx = zstandard.ZstdDecompressor()
    for b in blocks:
        with open(os.path.join(lang_dir, b["name"]), "rb") as fh:
            with dctx.stream_reader(fh) as rdr:
                for chunk in iter(lambda: rdr.read(1 << 23), b""):
                    rt_h.update(chunk)
                    rt_bytes += len(chunk)
    with open(os.path.join(ROOT, entry["text_path"]), "rb") as fh:
        src_h = pack_store._sha256_stream(iter(lambda: fh.read(1 << 23), b""))
    verify = {"round_trip_pass": rt_h.hexdigest() == src_h.hexdigest()
              and rt_bytes == entry["bytes"],
              "spot_checks": spots, "round_trip_bytes": rt_bytes,
              "spot_pass": bool(spots) and all(c["pass"] for c in spots)}
    if not (verify["round_trip_pass"] and verify["spot_pass"]):
        return {"key": key, "status": "failed",
                "reason": f"merged verification failed: {verify}"}
    packed_bytes = sum(b["size"] for b in blocks)
    manifest = {
        "kind": "ptw-canonical-block-store", "language": dirname,
        "catalog_key": key, "sample": key == "portuguese-sample",
        **({"sample_note": "559-article Portuguese SAMPLE from the dev "
                           "catalog (first 2 row groups of the local full "
                           "Parquet). The full staged Portuguese set is a "
                           "separate source and is NOT this store."}
           if key == "portuguese-sample" else {}),
        "articles": len(articles), "canonical_bytes": entry["bytes"],
        "canonical_sha256": src_h.hexdigest(), "packed_bytes": packed_bytes,
        "compression": {"codec": "zstd", "level": pack_store.LEVEL,
                        "block_cap_bytes": pack_store.CAP,
                        "ratio": (entry["bytes"] / packed_bytes
                                  if packed_bytes else None)},
        "blocks": blocks,
        "index": pack_store.index_manifest_field(shard_records),
        "catalog_sha256": catalog_sha,
        "verification": verify,
        "_credit": credit_header(
            generated_by="pack_parallel.py",
            source_files=[entry["text_path"], entry["index_path"]],
            extra={"language": dirname}),
    }
    with open(os.path.join(lang_dir, "pack-manifest.json"), "w",
              encoding="utf-8") as fh:
        json.dump(manifest, fh, ensure_ascii=False, indent=1)
    shutil.rmtree(workdir)
    return {"key": key, "status": "packed", "blocks": len(blocks),
            "packed_bytes": packed_bytes, "articles": len(articles),
            "canonical_bytes": entry["bytes"]}


def pack_one(key, catalog, catalog_sha):
    started, entry = time.time(), catalog[key]
    man_path = os.path.join(
        STORE, pack_store._store_dirname(key), "pack-manifest.json")
    if os.path.exists(man_path):
        try:
            old = json.load(open(man_path))
            if (old.get("catalog_sha256") == catalog_sha
                    and old.get("verification", {}).get("round_trip_pass")):
                return {"key": key, "status": "skipped-verified",
                        "blocks": len(old["blocks"]),
                        "packed_bytes": old["packed_bytes"]}
        except Exception:
            pass
    workdir = os.path.join(STORE, ".segwork", key)
    os.makedirs(workdir, exist_ok=True)
    ranges = _ranges(entry)
    args = [(f"{key}__seg{i}", _write_segment(workdir, i, entry, rng),
             os.path.join(workdir, "store"), catalog_sha)
            for i, rng in enumerate(ranges)]
    with Pool(len(args)) as pool:
        results = pool.map(_work, args)
    bad = [r for r in results
           if r["status"] not in ("packed", "skipped-verified")]
    if bad:
        return {"key": key, "status": "failed", "reason": f"segments: {bad}"}
    result = _merge(key, entry, ranges, workdir, catalog_sha)
    result["seconds"] = round(time.time() - started, 1)
    pack_store._progress(result)
    return result


def main():
    raw = open(os.path.join(ROOT, "dev-catalog.json"), "rb").read()
    catalog, catalog_sha = json.loads(raw), hashlib.sha256(raw).hexdigest()
    for key in sys.argv[1:]:
        print(pack_one(key, catalog, catalog_sha), flush=True)


if __name__ == "__main__":
    main()
