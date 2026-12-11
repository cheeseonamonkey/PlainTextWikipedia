#!/usr/bin/env python3
"""split_index.py — migrate the block store's article indexes from
layout v1 (one monolithic index.json per language) to layout v2
(per-block shards under index/, see pack_store.write_index_shard and
POOL-DESIGN.md). ONLY the index changes; blocks and every other file
are untouched in content.

Why: 22 monolithic indexes exceed GitHub's 100 MB per-file push limit
(spanish 382 MB is the worst). Sharding by block ties shard size to
the capped block size, so no shard can approach the limit for any
language, English included.

Per language, only when its pack manifest records a passing
verification and no pack is in flight (no .pack-journal.jsonl):

  1. stream the monolithic index, group its records by block, and
     write one shard per block via pack_store.write_index_shard (the
     producer's own code path, so migration and producer cannot drift)
  2. verify: reassemble the shards and compare against the original
     index record-for-record (full lockstep comparison of the parsed
     record sequences) plus a sha256 over a canonical re-serialization
     of both sequences; shard/article counts must match the manifest
  3. only then: add the 'index' field to pack-manifest.json
     (additively, atomically via temp file + os.replace) and delete
     the monolithic index.json

A language that fails any step keeps its monolithic index untouched
(its half-written shards are removed) and is reported as failed.
Languages in flight are skipped and reported, so a final sweep after
the fetch completes can catch them.

Usage: split_index.py [--store store] [key ...]   (default: all)
"""
import argparse, hashlib, json, os, sys
from itertools import groupby, zip_longest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pack_store
from dataset import _iter_index_entries

ROOT = pack_store.ROOT


def _canon_step(h, e):
    """One record's contribution to the canonical re-serialization
    hash (sorted keys, compact separators, one record per line)."""
    h.update(json.dumps(e, ensure_ascii=False, sort_keys=True,
                        separators=(",", ":")).encode("utf-8"))
    h.update(b"\n")


def _iter_shard_files(lang_dir):
    idir = os.path.join(lang_dir, pack_store.INDEX_DIRNAME)
    for name in sorted(f for f in os.listdir(idir) if f.endswith(".json")):
        yield from _iter_index_entries(os.path.join(idir, name))


def _in_flight(lang_dir):
    return (os.path.exists(os.path.join(lang_dir, ".pack-journal.jsonl"))
            or not os.path.exists(os.path.join(lang_dir,
                                               "pack-manifest.json")))


def split_language(lang_dir):
    """Migrate one language dir. Returns (status, detail)."""
    dirname = os.path.basename(lang_dir)
    mono = os.path.join(lang_dir, "index.json")
    man_path = os.path.join(lang_dir, "pack-manifest.json")
    manifest = json.load(open(man_path))
    if not manifest.get("verification", {}).get("round_trip_pass"):
        return "skipped", "manifest has no passing round-trip verification"
    if manifest.get("index", {}).get("layout") == pack_store.INDEX_LAYOUT \
            and not os.path.exists(mono):
        return "skipped", "already sharded"
    if not os.path.exists(mono):
        return "skipped", "no monolithic index.json"

    n_blocks = len(manifest["blocks"])
    shard_records = {}
    try:
        # ---- 1. split, hashing the original stream as it goes ----
        orig_h, orig_n, last_block = hashlib.sha256(), 0, -1

        def hashed_entries():
            nonlocal orig_n, last_block
            for e in _iter_index_entries(mono):
                if e["block"] < last_block:
                    raise ValueError(
                        f"index records out of block order at ordinal "
                        f"{e.get('ordinal')}")
                last_block = e["block"]
                _canon_step(orig_h, e)
                orig_n += 1
                yield e

        for bno, grp in groupby(hashed_entries(), key=lambda e: e["block"]):
            shard_records[bno] = pack_store.write_index_shard(
                lang_dir, dirname, bno, grp)
        for bno in range(n_blocks):  # a block with no articles
            if bno not in shard_records:
                shard_records[bno] = pack_store.write_index_shard(
                    lang_dir, dirname, bno, [])
        ordered = [r for b in sorted(shard_records)
                   for r in shard_records[b]]

        # ---- 2. verify: lockstep record comparison + canon hash ----
        if {r["block"] for r in ordered} != set(range(n_blocks)):
            raise ValueError(
                f"shards cover blocks {sorted({r['block'] for r in ordered})} "
                f"!= {n_blocks} blocks")
        if sum(r["articles"] for r in ordered) != manifest["articles"] \
                or orig_n != manifest["articles"]:
            raise ValueError(
                f"article counts disagree: shards/original/manifest = "
                f"{sum(r['articles'] for r in ordered)}/{orig_n}/"
                f"{manifest['articles']}")
        re_h, re_n = hashlib.sha256(), 0
        missing = object()
        for a, b in zip_longest(_iter_index_entries(mono),
                                _iter_shard_files(lang_dir),
                                fillvalue=missing):
            if a is missing or b is missing or a != b:
                raise ValueError(
                    f"record mismatch at position {re_n}: {a!r} != {b!r}")
            _canon_step(re_h, b)
            re_n += 1
        if re_n != orig_n or re_h.hexdigest() != orig_h.hexdigest():
            raise ValueError(
                f"canonical hash mismatch over {re_n} reassembled records")
    except Exception as exc:
        # leave the monolithic index untouched; drop half-written shards
        idir = os.path.join(lang_dir, pack_store.INDEX_DIRNAME)
        if os.path.isdir(idir):
            import shutil
            shutil.rmtree(idir)
        return "failed", f"{type(exc).__name__}: {exc}"

    # ---- 3. flip the manifest (additive, atomic), drop the monolith ----
    field = pack_store.index_manifest_field(ordered)
    new_man = {}
    for k, v in manifest.items():
        new_man[k] = v
        if k == "blocks":
            new_man["index"] = field
    if "index" not in new_man:
        new_man["index"] = field
    tmp = man_path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(new_man, fh, ensure_ascii=False, indent=1)
    os.replace(tmp, man_path)
    # the manifest switch now points at the shards: one record through
    # the producer's own layout reader must match the original's first
    first_orig = next(_iter_index_entries(mono))
    first_new = next(pack_store.iter_store_index(lang_dir))
    if first_orig != first_new:
        return "failed", "post-flip first-record check failed (monolith kept)"
    os.remove(mono)
    return "migrated", (f"{orig_n} articles, {len(ordered)} shards, "
                        f"canon sha256 {orig_h.hexdigest()[:16]}…")


def reshard_language(lang_dir):
    """Re-split an already-sharded language whose parts exceed
    pack_store.SHARD_PART_CAP (the first migration pass wrote one file
    per block; stub-farm blocks hold ~1.6M tiny records, so a block's
    shard can reach ~300 MB). New parts are staged beside the live
    index, verified against it record-for-record + canonical hash,
    and only then swapped in and the manifest's 'index' field updated.
    Returns (status, detail)."""
    import shutil
    dirname = os.path.basename(lang_dir)
    man_path = os.path.join(lang_dir, "pack-manifest.json")
    manifest = json.load(open(man_path))
    if not manifest.get("verification", {}).get("round_trip_pass"):
        return "skipped", "manifest has no passing round-trip verification"
    if manifest.get("index", {}).get("layout") != pack_store.INDEX_LAYOUT:
        return "skipped", "not a sharded pack"
    idir = os.path.join(lang_dir, pack_store.INDEX_DIRNAME)
    biggest = max((os.path.getsize(os.path.join(idir, f))
                   for f in os.listdir(idir) if f.endswith(".json")),
                  default=0)
    if biggest <= pack_store.SHARD_PART_CAP:
        return "skipped", f"largest part {biggest} B within cap"
    staging = os.path.join(lang_dir, ".index-staging")
    if os.path.isdir(staging):
        shutil.rmtree(staging)
    try:
        orig_h, orig_n, last_block = hashlib.sha256(), 0, -1

        def hashed_entries():
            nonlocal orig_n, last_block
            for e in pack_store.iter_store_index(lang_dir):
                if e["block"] < last_block:
                    raise ValueError("records out of block order")
                last_block = e["block"]
                _canon_step(orig_h, e)
                orig_n += 1
                yield e

        shard_records = {}
        for bno, grp in groupby(hashed_entries(), key=lambda e: e["block"]):
            shard_records[bno] = pack_store.write_index_shard(
                staging, dirname, bno, grp)
        for bno in range(len(manifest["blocks"])):
            if bno not in shard_records:
                shard_records[bno] = pack_store.write_index_shard(
                    staging, dirname, bno, [])
        ordered = [r for b in sorted(shard_records)
                   for r in shard_records[b]]
        if sum(r["articles"] for r in ordered) != manifest["articles"] \
                or orig_n != manifest["articles"]:
            raise ValueError("article counts disagree with manifest")
        re_h, re_n = hashlib.sha256(), 0
        missing = object()
        staged = os.path.join(staging, pack_store.INDEX_DIRNAME)
        for a, b in zip_longest(
                pack_store.iter_store_index(lang_dir),
                (e for name in sorted(os.listdir(staged))
                 for e in _iter_index_entries(os.path.join(staged, name))),
                fillvalue=missing):
            if a is missing or b is missing or a != b:
                raise ValueError(f"record mismatch at position {re_n}")
            _canon_step(re_h, b)
            re_n += 1
        if re_n != orig_n or re_h.hexdigest() != orig_h.hexdigest():
            raise ValueError("canonical hash mismatch after reshard")
        if max(r["size"] for r in ordered) > pack_store.SHARD_PART_CAP + 4096:
            raise ValueError("a staged part still exceeds the cap")
    except Exception as exc:
        shutil.rmtree(staging, ignore_errors=True)
        return "failed", f"{type(exc).__name__}: {exc}"
    # swap the staged index in, then flip the manifest field
    shutil.rmtree(idir)
    os.rename(os.path.join(staging, pack_store.INDEX_DIRNAME), idir)
    os.rmdir(staging)
    field = pack_store.index_manifest_field(ordered)
    new_man = {}
    for k, v in manifest.items():
        new_man[k] = field if k == "index" else v
    if "index" not in new_man:
        new_man["index"] = field
    tmp = man_path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(new_man, fh, ensure_ascii=False, indent=1)
    os.replace(tmp, man_path)
    return "resharded", (f"{orig_n} articles, {len(ordered)} parts, "
                         f"largest was {biggest} B")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--store", default=pack_store.STORE)
    ap.add_argument("--reshard", action="store_true",
                    help="re-split already-sharded languages whose parts "
                         "exceed the shard part cap")
    ap.add_argument("keys", nargs="*",
                    help="language dir names (default: all in the store)")
    a = ap.parse_args()
    store = a.store
    names = a.keys or sorted(
        d for d in os.listdir(store)
        if os.path.isdir(os.path.join(store, d)))
    results = {"migrated": [], "skipped": [], "failed": []}
    for name in names:
        lang_dir = os.path.join(store, name)
        if not os.path.isdir(lang_dir):
            continue
        if _in_flight(lang_dir):
            results["skipped"].append((name, "in flight (journal or no "
                                             "manifest)"))
            print(f"{name}: skipped — in flight", flush=True)
            continue
        if a.reshard:
            status, detail = reshard_language(lang_dir)
            status = {"resharded": "migrated"}.get(status, status)
        else:
            status, detail = split_language(lang_dir)
        results[status].append((name, detail))
        print(f"{name}: {status} — {detail}", flush=True)
    print(json.dumps({k: len(v) for k, v in results.items()}, indent=1))
    if results["failed"]:
        print("FAILED:", json.dumps(results["failed"], indent=1))
    if results["skipped"]:
        print("SKIPPED:", json.dumps(results["skipped"], indent=1))
    return 1 if results["failed"] else 0


if __name__ == "__main__":
    sys.exit(main())
