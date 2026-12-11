#!/usr/bin/env python3
"""store_reader.py — read the canonical block store back.

The store (store/<lang>/, written by pack_store.py / pack_parallel.py)
is the dev fleet's source of truth: per language, independent zstd
frames (blocks) + a per-article index + pack-manifest.json. The index
is layout v2 (POOL-DESIGN.md): one shard per block under index/
(block-NNNN.json, exactly block N's records in stream order); the
reader falls back to the legacy monolithic index.json when the
manifest does not declare the sharded layout, so mid-migration packs
stay readable. This module is the reader counterpart of the packers:

  StoreReader(lang_dir)
    .iter_articles()      yield {ordinal,title,url,block,offset,
                          length,sha256,body} in ordinal order,
                          streaming one block at a time
    .canonical_chunks()   yield the verified decompressed block bytes
                          in order (they concatenate to the canonical
                          text stream byte-for-byte)
    .canonical_sha256()   sha256 of that stream

Verification is not optional and mirrors read_canonical's contract:
every block's compressed bytes are sha256-checked against the
manifest before decompression, and every article body is
sha256-checked against the store index when the index carries a hash.
A mismatch raises dataset.DatasetUnavailable — a corrupt store fails
loudly, never silently.

  StoreDataset(key, store_dir, ...) is the dataset.py adapter over the
reader (same Dataset interface as DevDataset): dataset.py's
datasets_from_catalog resolves a dev-catalog entry to it when the
loose canonical.txt is absent but a verified pack exists, so the dev
fleet keeps working with the store as its backing bytes.
"""
import hashlib
import io
import json
import os

import zstandard

from dataset import DatasetUnavailable, _CanonicalBacked, _iter_index_entries


def store_dirname(key):
    # Mirror of pack_store._store_dirname: the Portuguese dev entry is
    # the 559-article sample (key 'portuguese-sample') and packs under
    # store/portuguese/.
    return "portuguese" if key == "portuguese-sample" else key


class StoreReader:
    def __init__(self, lang_dir):
        self.dir = lang_dir
        mpath = os.path.join(lang_dir, "pack-manifest.json")
        if not os.path.exists(mpath):
            raise DatasetUnavailable(f"no pack manifest in {lang_dir}")
        with open(mpath, encoding="utf-8") as fh:
            self.manifest = json.load(fh)
        if not self.manifest.get("verification", {}).get("round_trip_pass"):
            raise DatasetUnavailable(
                f"pack in {lang_dir} has no passing round-trip verification "
                "on record — refusing to serve unverified blocks")
        self.index_path = os.path.join(lang_dir, "index.json")
        self._dctx = zstandard.ZstdDecompressor()

    def _index_paths(self):
        """The index files to read, in stream order. Mirror of
        pack_store.iter_store_index's switch: the manifest declares
        the layout — shards-v2 packs are read from index/*.json
        (zero-padded names sort in block order), anything else from
        the legacy monolithic index.json."""
        idir = os.path.join(self.dir, "index")
        declared = self.manifest.get("index", {}).get("layout")
        if declared == "shards-v2" and os.path.isdir(idir):
            names = sorted(f for f in os.listdir(idir)
                           if f.endswith(".json"))
            if names:
                return [os.path.join(idir, n) for n in names]
        return [self.index_path]

    # -- verified block access -------------------------------------------
    def _block_bytes(self, bentry):
        path = os.path.join(self.dir, bentry["name"])
        with open(path, "rb") as fh:
            raw = fh.read()
        if hashlib.sha256(raw).hexdigest() != bentry["sha256"]:
            raise DatasetUnavailable(
                f"block sha256 mismatch: {path} does not match its manifest")
        with self._dctx.stream_reader(io.BytesIO(raw)) as rdr:
            data = rdr.read()
        if len(data) != bentry["raw_bytes"]:
            raise DatasetUnavailable(
                f"block {path} decompressed to {len(data)} B, "
                f"manifest says {bentry['raw_bytes']} B")
        return data

    def canonical_chunks(self):
        for b in self.manifest["blocks"]:
            yield self._block_bytes(b)

    def canonical_sha256(self):
        h = hashlib.sha256()
        total = 0
        for chunk in self.canonical_chunks():
            h.update(chunk)
            total += len(chunk)
        if total != self.manifest["canonical_bytes"]:
            raise DatasetUnavailable(
                f"{self.dir}: rebuilt stream is {total} B, manifest "
                f"canonical_bytes is {self.manifest['canonical_bytes']}")
        return h.hexdigest()

    # -- article stream ----------------------------------------------------
    def iter_articles(self):
        cur_block, cur_bytes = -1, b""
        for src in self._index_paths():
            for e in _iter_index_entries(src):
                try:
                    blk, off, ln = int(e["block"]), int(e["offset"]), \
                        int(e["length"])
                except (KeyError, TypeError, ValueError) as exc:
                    raise DatasetUnavailable(
                        f"store index entry missing/invalid "
                        f"block/offset/length in {src}: {exc}")
                if blk != cur_block:
                    cur_bytes = self._block_bytes(self.manifest["blocks"][blk])
                    cur_block = blk
                body = cur_bytes[off:off + ln]
                if len(body) != ln:
                    raise DatasetUnavailable(
                        f"store index out of range in {src}: "
                        f"ordinal {e.get('ordinal')} block {blk} "
                        f"offset {off} length {ln}")
                if e.get("sha256") and \
                        hashlib.sha256(body).hexdigest() != e["sha256"]:
                    raise DatasetUnavailable(
                        f"sha256 mismatch for ordinal {e.get('ordinal')} in "
                        f"{src} — index does not describe the blocks")
                yield {"ordinal": e.get("ordinal"), "title": e.get("title"),
                       "url": e.get("url"), "block": blk, "offset": off,
                       "length": ln, "sha256": e.get("sha256"),
                       "body": body}


class StoreDataset(_CanonicalBacked):
    """dataset.py adapter over the block store (see module docstring).
    availability stays 'dev': the store is where the dev fleet's bytes
    live now; the dev catalog still defines the fleet."""
    source_kind = "store"
    availability = "dev"

    def __init__(self, key, store_dir, wiki_code=None, facets=None):
        super().__init__(key, wiki_code, facets)
        self.store_dir = store_dir
        self.reader = StoreReader(store_dir)

    def articles(self, limit=None):
        arts = []
        for a in self.reader.iter_articles():
            arts.append({"ordinal": a["ordinal"], "title": a["title"],
                         "url": a["url"], "text": a["body"].decode("utf-8")})
            if limit is not None and len(arts) >= limit:
                break
        arts.sort(key=lambda x: x["ordinal"])
        self._has_urls = any(a["url"] is not None for a in arts)
        self._has_titles = any(a["title"] is not None for a in arts)
        return arts

    def iter_article_bytes(self):
        return self.reader.iter_articles()

    def canonical_chunks(self):
        return self.reader.canonical_chunks()
