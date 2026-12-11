# Block Pool Design — shared mixed blobs in git (OPEN, not decided)

Status: **groundwork / prototype only.** The per-language chunk system
(`package_languages.py`) is unchanged and remains the working design. This
document measures whether the alternative — one shared pool of mixed-up
~90 MB binary blobs that all languages draw from — would actually pay.

**The idea:** cut every language's data into blocks (content-defined
chunking), store each *unique* block once in `pool/blob-0000.bin`,
`blob-0001.bin`, … (each < 90 MiB, git-legal), and make each file just a
manifest: an ordered list of block hashes. If languages overlap heavily,
the fleet stores a fraction of its raw size. If they don't, the pool is
the current chunk system with extra indirection.

## What was measured (2026-12-08, this machine)

Local data only, stated exactly:

- **Amis, complete** (`plaintext-wikipedia-fasttext-v2/data/amis/`):
  16 txt shards (6,943,165 B), `articles.parquet` (8,802,293 B, same
  articles as the txt), plus json manifests — the one local set with the
  *same content in two formats*.
- **Portuguese**: first 256 MiB of `zenodo-stage/pt/articles.parquet`
  (the full 4.97 GB file exists locally; sampled, streamed, not loaded).
- Compressors: no `zstd` CLI in this environment; `libzstd` 1.5.5 is
  present and the Python `zstandard` 0.26 module was used at level 19
  throughout. Brotli/xz exist but were not needed.

### 1. Block dedup — the pool's core premise: **0.0% everywhere**

Duplicate-block share, by category (sha1-truncated block hashes):

| Scope | Fixed 4 KB | Fixed 16 KB | Fixed 64 KB | Fixed 1 MB | CDC ~64 KB |
|---|---|---|---|---|---|
| Within Amis txt shards | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |
| Within Amis parquet | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |
| Parquet blocks already seen in txt (cross-format, same articles) | 0 / 2,149 | 0 / 538 | 0 / 135 | 0 / 9 | 0 / 111 |
| Within Portuguese parquet sample (4,096 × 64 KB blocks) | — | — | 0.0% | 0.0% | — |
| Portuguese blocks already seen in Amis (cross-language) | — | — | 0 / 4,096 | 0 / 256 | — |

Zero is not a sampling fluke at these scales: article prose is unique,
and parquet never contains the raw txt bytes (it column-encodes and
compresses them), so cross-format block identity is structurally
impossible for pre-compressed parquet. Even the Amis `.zip` (the same
files, deflated) shares **zero** CDC blocks with its own contents —
the full prototype pack of all 21 Amis files stored 27,801,106 B in
for 27,801,106 B out.

Repeats in natural text live *below* block scale (phrases, boilerplate,
markup) — inside a compression window, not at 4 KB+ block identity.

### 2. Solid compression — a real win, but only on raw text

zstd-19, Amis:

| Set | Raw | Separate per-file | Solid one stream | Shared-dict, per-file |
|---|---|---|---|---|
| txt shards only | 6,943,165 | 2,106,531 | **1,744,853 (−17.2% vs separate)** | — |
| txt + parquet + json | 16,449,673 | 10,969,019 | 10,522,180 (−4.1%) | 10,889,201 (−0.7%) |

Portuguese parquet sample (256 MiB): zstd-19 output 268,296,770 B —
**0.05% saving; parquet is already compressed and is incompressible
again**. Cross-language solid stream (PT sample + Amis txt) was 204
bytes *worse* than compressing them separately; a dictionary trained on
Amis made Portuguese *worse* (268,323,779 B), and even a self-trained
dictionary didn't help parquet. Cross-language dictionary/solid transfer
on this data: **none**.

So the solid win is real but narrow: ~17% on raw txt shards pooled
together (cross-shard context), ~0% on parquet, ~0% across languages.

### 3. Git pack experiment — git does not do this job for you

Tiny test repos, same 49,299,890 B dataset (Amis txt + parquet +
32 MiB Portuguese sample), `git gc`:

| Variant | Working tree | `.git` after gc |
|---|---|---|
| Raw files | 49,299,890 | 44,777,301 (−9%, all from the txt fraction) |
| Pre-compressed .zst files | 44,070,129 | 44,111,149 (git adds ~nothing) |

Git's delta/zlib cannot find cross-file wins in parquet (pre-compressed)
and only zlib-compresses the text it is given. Storing pool blobs
*pre-compressed* forfeits the txt solid win unless the blob itself is
one solid stream — which then forfeits block random access (decompress
a whole 90 MB blob to read one block). Uncompressed blobs + git ≈
letting git zlib the text at worse ratios than zstd solid.

## Design (if it were built)

```
pool/
  blob-0000.bin            # concatenated unique blocks, < 90 MiB each
  blob-0001.bin
  pool-manifest.json       # block_index: sha256 -> {blob, offset, length}
                           # files: lang/file -> {sha256, size, blocks: [sha256,...]}
languages/<lang>/data/manifest.json   # gains a "pool" alternative: file -> block list
```

- **Block size trade-off:** smaller blocks (4–16 KB) → bigger manifest
  (~32 B/hash + index entry per block; at 64 KB avg the Amis manifest
  was 76 KB for 27 MB of data — ~0.3% overhead, scaling linearly) and
  *still* measured 0% dedup. Larger blocks (1 MB) shrink the manifest
  but make any future dedup even less likely. CDC (avg 64 KB, min 16 KB,
  max 256 KB) is the right cutter if this is ever built: insertions
  don't shift downstream boundaries.
- **Reassembly:** `pool_pack.py` (prototype, in this repo) packs and
  unpacks with per-block and whole-file sha256 verification. The
  portal's MultiSourceFetcher/cache map naturally onto it: a block is
  just a smaller range-fetch unit, cache-keyed by its hash — the
  content-addressed cache already designed is *the same idea at fetch
  level*. Compose (language × article × format) would select files,
  whose block lists become the fetch set; shared blocks across a
  composed set are fetched once — worth exactly the dedup rate: ~0.
- **Failure modes (worse than per-language chunks):** one corrupt or
  missing blob breaks *every* file whose block list touches it — with
  hundreds of mixed blobs, that's many languages at once, vs one
  language in the current system. Mitigations: per-block hashes make
  corruption *detectable* and re-fetchable from HF/Zenodo mirrors, and
  git itself hashes blobs. Block identity = sha256 means a hash
  collision (or a poisoned manifest) poisons every referencing file.
  Manifest loss = total loss (blocks are anonymous without it); the
  current system's chunks are self-describing by filename.
- **Vs current chunks:** per-language chunks keep a language
  self-contained, mirror-identical to HF/Zenodo files (so multi-source
  striping/racing and hash comparison work), and a file is verifiable
  from its own manifest alone. The pool trades all of that for a dedup
  win measured at 0% and a solid-compression win available only on the
  txt fraction.

## Honest verdict from the measurements

**The overlap win is not between languages and not between formats —
it is within raw text, at compression-window scale, worth ~17% on txt
shards pooled into one solid stream, and ~0% on everything parquet
(which is most of the fleet's bytes).** A block pool would store the
fleet at ≈ raw size (dedup 0.0%) while adding a manifest dependency
and a wider blast radius. If the txt solid win is ever wanted, it can
be had inside the current system — one solid zstd stream per language's
txt shards — without a pool. The pool stays here as a working
prototype (`pool_pack.py`, proven below) in case future data (e.g.
uncompressed txt-only editions, or many near-duplicate editions of the
*same* language) changes the dedup numbers; re-run the measurements
before revisiting the decision.

## Prototype proof

`pool_pack.py pack` on the complete Amis set (blob cap lowered to
8 MiB to force multiple blobs): 21 files, 27,801,106 B → 4 blobs,
357 unique blocks, stored 27,801,106 B (dedup 0%, as measured).
`unpack` of `articles.parquet` and of a txt shard both reproduce the
originals with matching sha256.

---

# Round 2 — mutate first, categorize by charset (2026-12-08)

Round 1 pooled raw container bytes. The user's conditions for round 2:
fine **if** efficient, **if** recomposable back into the languages, and
maybe *mutate* the data before packing, *categorized by charset*.
Plus three follow-ups folded in: a shared word-dictionary ("key
dictionary"), a ~64-character alphabet + custom Huffman idea, and —
because Wikipedia snapshots are essentially static — heavy asymmetric
encoding (encode once at great expense, decode many times), judged on
a Pareto frontier of size × decode speed × composability, not ratio
alone.

**What changed vs round 1: the input.** Parquet is *unwrapped* to its
content (the `text` column) before pooling, so the same articles that
exist as txt shards enter the pool as the same bytes — not as an
incompatible container encoding. Everything below is measured on:

- Amis txt shards: 6,943,165 B (16 files)
- Amis unwrapped parquet text (1,909 articles, `text` column joined
  with `\n`): 6,914,219 B — *the same articles as the txt*
- Portuguese unwrapped parquet text, sample only (first 2 row groups,
  559 articles): 14,908,431 B
- Corpus total, every arm: **28,765,815 B raw**. zstd-19 unless noted.
  Local data is Latin-script only (Amis 96.1% Latin letters, Portuguese
  sample 99.92%) — English itself is not local; Latin is its proxy.
  Charset conclusions are therefore one-category measurements, stated
  as such.

## Measured table

| Arm | Total (B) | vs per-set separate | Notes |
|---|---|---|---|
| Per-set separate zstd-19 (baseline) | 7,815,995 | — | shards individually + each unwrapped set separately |
| Global solid zstd-19 (mutated) | 5,724,072 | −26.8% | one stream over all unwrapped text |
| By-charset solid zstd-19 | 5,727,724 | −26.7% | +0.06% vs global: 99.97% of bytes fall in LATIN-dominant units (HAN 3 units / 7,779 B, ARABIC 1 / 54 B). Grouping costs ~nothing here; fleet-wide it is what keeps Cyrillic/Arabic/CJK pools apart — untested locally |
| Cross-format, separate solids | 3,482,298 | — | Amis txt solid (1,744,853) + Amis parquet-text solid |
| **Cross-format, together solid** | **1,754,358** | **−49.6% vs separate** | the duplicate content costs only **+9,505 B** over txt alone. Round 1's 0% was a container artifact; at content level the same articles compress together almost for free |
| Trained zstd dictionary on solid pool | 6,815,999 | — | incl. 114,688 B dictionary. **Worse** than no dictionary (5,724,072), and worse on held-out text too (below). A dictionary is redundant when the stream's own window already contains the corpus |
| Word-dictionary coding, per-set + zstd-19 | 7,570,866 | −3.1% | incl. 280,081 B stored vocabulary (60k tokens, lossless escape scheme, sha-verified per set) |
| Word-dictionary, then solid zstd-19 | 5,855,117 | −25.1% | incl. vocabulary. The coding stage alone earns −2.6% (5,575,036 vs 5,724,072) but the 280 KB vocabulary eats it at sample scale |
| Word-dictionary, then solid zstd-22 | 5,852,958 | −25.1% | incl. vocabulary — max effort doesn't rescue the stage either |
| zstd-22 ultra, window 2²⁷, LDM | 5,698,387 | −27.1% | −0.45% vs zstd-19 solid; encode 104.9 s (0.27 MB/s), decode 41 MB/s |
| **xz -9e solid** | **5,571,656** | **−28.7%** | smallest overall; encode 141.8 s (0.20 MB/s), **decode 9.6 MB/s** |
| Brotli -q 11 solid | 7,283,775 | −6.8% | its standard ~4 MB window cannot see duplication ~7 MB apart; encode 287 s, decode 70.6 MB/s |
| Article reordering, then zstd-19 solid | −0.28% / −0.44% | — | Amis articles sorted by title / by first-word-then-title vs original order. Real but small |
| 6-bit packing (64-symbol alphabet + escape) | 17,561,472 standalone | — | −19.6% vs Latin raw (21,851,596 B); **then zstd-19: 7,267,486 vs plain solid 5,709,492 — 27% worse** |
| Canonical Huffman (char frequencies) | 12,757,792 standalone | — | incl. 17,487 B codebook; −41.6% vs Latin raw; **then zstd-19: 7,897,475 — 38% worse than plain solid** |

### The shared word-dictionary, directly ("really?? with a shared key dictionary?")

It works and it is exactly lossless — tokenize into word / whitespace /
punctuation tokens, map the 60,000 most frequent tokens to varint IDs,
escape everything else literally; decode reproduced every set's sha256.
But measured honestly: as a *pre-transform for zstd* it earns −2.6% on
the coding stage and then charges 280 KB for the vocabulary. On a
28 MB sample that nets out negative; amortized over the whole fleet
the same vocabulary is a fixed ~280 KB against gigabytes, so the
−2.6% would survive — a small, real, fleet-scale-only gain, bought
with a custom decode step (prototype detokenizer: ~14 s per 15.8 MB
stream in Python; a C implementation would be needed for speed).
It does **not** unlock the order-of-magnitude win the user hoped for,
because zstd's own dictionary + window machinery already captures
most of what a word dictionary knows.

### The 64-character / Huffman idea, directly

- ~64 symbols is not enough for English-class text, losslessly: the
  pooled Latin corpus has **4,697 distinct characters**; the top 64
  cover **97.04%** of characters (Amis 96.14% — its articles quote
  CJK and other scripts; Portuguese 98.25%). 99.9% coverage needs
  1,114 symbols pooled (Portuguese 108, Amis 2,002); 99.99% needs
  3,130. The tail is accented letters, digits, punctuation, casing,
  and quoted foreign script — exactly what an escape mechanism must
  carry, at 30 bits per escaped char in the 6-bit scheme.
- Standalone, both codings beat raw (6-bit −19.6%, Huffman −41.6%).
  As pre-transforms before zstd, **both hurt** (+27%, +38%): zstd
  already runs Huffman/FSE entropy coding internally over richer
  context (it models *sequences*, not just symbol frequencies), and
  the transforms destroy the byte-level patterns its match finder
  exploits. Custom Huffman wins only where no real compressor follows
  it. Verdict: do not stack them under zstd.

### Held-out check (train on 90%, evaluate on unseen 10%)

Pooled txt (21.85 MB) split 90/10 by bytes at a newline:

| Method (held-out 2,381,954 B) | Compressed | Note |
|---|---|---|
| Plain zstd-19 | 690,104 | |
| + trained zstd dictionary | 732,825 | worse even before counting the 114,688 B dictionary |
| Word-dictionary + zstd-19 | 667,690 | −3.25% vs plain — generalizes to unseen articles; the 273,482 B vocabulary is a fixed fleet-level cost, not per-file |

(In-sample control, a same-size slice of the training text: plain
652,471; dictionary 690,613 — also worse; word-dictionary 650,107.
Caveat: the in-sample slice is Amis and the held-out slice is
Portuguese tail, so cross-row comparisons are indicative, not exact.
The dictionary's failure is consistent in both, which is the part to
trust.)

### Block-size sweep — the fast + composable axis (Wikimedia shape)

Amis txt (6,943,165 B raw), independent solid blocks, article index
at 14 B/article (8 B offset + 4 B length + 2 B block id; 1,909
articles ≈ 26.7 KB raw, ~10–15 KB compressed):

| Shape | Total (B) | Share of full-solid win kept | Decompress to read ONE article |
|---|---|---|---|
| Per-shard (today's baseline) | 2,106,531 | 0% | one shard (~430 KB) |
| 1 MB blocks | 2,000,227 | 29% | 1 MB |
| 2 MB blocks | 1,925,985 | 50% | 2 MB |
| 4 MB blocks | 1,847,981 | 71% | 4 MB |
| Full solid stream | 1,744,853 | 100% | everything (6.9 MB here; gigabytes at fleet scale) |

Pooled two-language txt set, same sweep: per-file baseline 6,078,550;
1 MB blocks 6,505,913 (*worse* than baseline — blocking a file that
was already one solid stream only destroys context); 8 MB blocks
5,866,833; full 5,709,492. Lesson: block *per language*, sized to the
language, never below the natural file scale.

Decode throughput on this VM (1.5 shared CPUs, noisy — treat as
orders of magnitude): zstd-19 decode 43–236 MB/s across runs;
zstd-22 decode ~41 MB/s; brotli ~71 MB/s; **xz ~9.6 MB/s**; the
Python-prototype Huffman decode 0.12 MB/s (implementation-bound, but
any single-stream Huffman is serial by design).

### Encode-time extrapolation (the static-data argument)

Measured encode rates on this VM: zstd-19 solid ≈ 0.4–0.8 MB/s,
zstd-22-long ≈ 0.27 MB/s, xz -9e ≈ 0.20 MB/s. Per GB of raw text
that is roughly **0.5–1.4 hours/GB single-threaded here** — a
200 GB-class txt fleet is days on one such VM, hours-to-a-day
parallelized per language/block on a real multicore box (blocks are
independent). Static data makes that acceptable *if* the gain is
real; for zstd-22 the gain over zstd-19 is −0.45%, which fails that
test. xz's −2.7% passes on size and fails on decode speed instead.

## Recomposition proof (the hard condition)

`mutate_pack.py` (in this repo): mutate (unwrap parquet → text) →
categorize by dominant script → per-category solid zstd-19 stream cut
into <90 MiB blobs → manifest per language {category, offset, length,
sha256 per file} → recompose by slicing the decompressed category
stream. Proof run on Amis (blob cap 512 KiB to force multiple blobs):
4 blobs, one LATIN category stream of 13,857,384 B raw → 1,754,358 B
compressed (cross-checks arm (d) exactly), **17/17 files recomposed
byte-for-byte with matching sha256** — all 16 txt shards plus the
unwrapped-text virtual file.

## The parquet fork — OPEN DECISION, not made here

Byte-identical parquet regeneration: **not impossible in principle,
fragile in practice.** It requires the exact writer library + version
and every setting (codec + level, encodings, dictionary on/off, data
page version, row-group sizes, statistics, schema/KV metadata).
Tested with the *same* pyarrow version that wrote the original
(26.0.1, per `created_by`), 11 attempts: **none byte-identical.**
Closest: matched settings (zstd level 3, data-page 1.0, no
dictionary, row groups of 1024, format 2.6) → 8,802,301 B vs original
8,802,293 B — **8 bytes larger, content equal**. A level-19 rewrite
is content-equal and *smaller* (7,327,839 B). So:

- **Option A — parquet stored as-is** (current chunk system), pool
  holds txt + unwrapped text. Cost: the parquet container bytes are
  stored in full, separately. The unwrapped text inside the pool is
  nearly free when the txt is also pooled (+9,505 B, arm d).
- **Option B — txt is canonical, parquet is a regenerable export.**
  Saves storing parquet containers; gives up byte-identity of the
  parquet files (hashes on HF/Zenodo/Kaggle would no longer match a
  regenerated file, even though content and even size class match).

The numbers support either; the choice is about what "the dataset"
means, so it stays open.

## Round-2 verdict — does mutate + charset change round 1?

**Partially, and the change is specific.** Round 1's "0% overlap" was
an artifact of pooling container bytes. At content level, the same
articles in txt and parquet form compress together for almost nothing
extra (−49.6% for the pair vs separate solids), and the global solid
over unwrapped text beats per-set storage by −26.8% on this corpus —
though much of that headline is the sample storing the same content
twice (txt + parquet); where only one form is kept, the durable win
is the txt solid win from round 1 (−17.2% class) plus cross-shard
context. Charset grouping is free and structurally right (one
category here, so it changed nothing measurable; it is the correct
shape for a fleet that actually spans scripts). The word-dictionary
and Huffman/6-bit ideas are real but small or negative *under* zstd.
The pool that survives measurement is not round 1's block pool: it
is **bounded solid blocks of unwrapped text, per language, grouped
by charset, inside the existing chunk/manifest system**.

**Pareto ranking (size × decode speed × composability):**

1. **Best BOTH: per-language solid blocks of 4–8 MB, zstd-19,
   charset-grouped, article index, existing <90 MiB blob/manifest
   system.** Amis: 1,847,981 B at 4 MB blocks (within 5.9% of the
   full-solid optimum), one-article extraction = decompress one
   4 MB block, zstd decode speeds, per-language recomposition
   touches no other language. No trained dictionary (measured
   negative), no word-dictionary in the core (fleet-amortized
   −2.6% available later as an optional stage).
2. Max compression: xz -9e full solid, 5,571,656 B on the corpus
   (−2.7% vs zstd-19 solid) — loses on decode (9.6 MB/s) and has
   no random access at all. Runner-up zstd-22-long: −0.45% for
   105 s/28 MB encode; not worth it.
3. Today's per-file baseline: worst size, trivially best access —
   the thing both candidates above beat on the axis the user
   weighted first: efficient *and* composable, with compression
   kept, not maximized.

---

# Round 2b — large blocks: 50–100 MB would just be cleaner (2026-12-08)

User steer after round 2: 4–8 MB blocks mean *way* too many files;
50–100 MB blocks would just be cleaner. Correct on the count — this
round prices the trade at the large end, same method as round 2
(zstd-19 streaming, independent frames per block, `zstandard` 0.26 /
libzstd 1.5.5, this VM).

**Corpora used, stated per row.** (i) *Round-2 pooled corpus* —
Amis txt (6,943,165 B) + Amis unwrapped parquet text (6,914,219 B,
reproduced byte-exact) + Portuguese unwrapped sample (14,908,432 B;
round 2 had 14,908,431 — a 1-byte trailing-newline difference in the
join, noted for honesty). Validation: this method reproduces round
2's full solid as 5,724,031 B vs the published 5,724,072 B (Δ41 B,
the trailing newline + framing), so the numbers are comparable.
(ii) *Scaled pooled corpus* — the same sets with the Portuguese
unwrapped text extended to a total of exactly 128 MiB
(134,217,728 B; Amis sets + 120,360,344 B of Portuguese text), so
that 16–90 MiB blocks are genuinely multi-block. (iii) Amis txt
alone (6.9 MB) is smaller than every block size here — its rows are
degenerate (1 block = full solid) and are stated as such.

## Sweep, continued

**Scaled pooled corpus (128 MiB raw).** Per-set baseline (each set
solid separately): 33,428,095 B. Full solid: 31,696,415 B (the
full-solid win here is only 5.2% of baseline — the corpus is
dominated by one large Portuguese set that is already solid in the
baseline, so retention % is against a small win; the *absolute*
distance from full solid is the cleaner headline at this end).

| Block size | Blocks | Total (B) | Share of full-solid win kept | Abs. over full solid |
|---|---|---|---|---|
| 16 MiB | 8 | 32,402,283 | 59.2% | +2.23% |
| 32 MiB | 4 | 32,007,858 | 82.0% | +0.98% |
| 64 MiB | 2 | 31,787,279 | 94.8% | +0.29% |
| **90 MiB** | **2** | **31,809,549** | **93.5%** | **+0.36%** |
| Full solid | 1 | 31,696,415 | 100% | — |

90 MiB lands 22,270 B (+0.07%) *above* 64 MiB — a boundary-placement
effect (90+38 MiB split vs 64+64), noise-level, not a trend.

**Round-2 pooled corpus (28.8 MB raw), for continuity** with the
round-2 table (baseline 7,815,995 B, full solid 5,724,072 B):

| Block size | Blocks | Total (B) | Share of full-solid win kept |
|---|---|---|---|
| 16 MiB | 2 | 5,810,491 | 95.9% |
| 32 / 64 / 90 MiB | 1 | = full solid | 100% (degenerate — corpus < block) |

Amis txt alone: every size ≥16 MiB is 1 block = full solid
(1,744,853 B, 100%). The round-2 curve (1 MB 29% → 2 MB 50% →
4 MB 71%) and this one are the same curve at different scales: what
matters is block size *relative to the redundancy span of the
corpus*, and by 50–100 MB blocks the curve has flattened — on both
pooled corpora, 90 MiB blocks sit within **0.4–1.5% of the
full-solid size** while keeping independent blocks.

## Block counts — why the user is right

Sample: scaled corpus = 8 / 4 / 2 / 2 blocks at 16 / 32 / 64 / 90 MiB.

Fleet scale, computed from the 218 per-language manifests in this
portal (sum of `total_size_bytes` = **281,328,675,337 B ≈ 262 GiB**
— all source files including parquet containers, so counts are for
the fleet as inventoried, not an unwrapped-text-only fleet; counts
are per-language ceiling sums, i.e. each language blocked
separately):

| Block size | Fleet blocks (files) |
|---|---|
| 4 MiB (round-2 recommendation) | 67,180 |
| 8 MiB | 33,643 |
| 16 MiB | 16,883 |
| 32 MiB | 8,506 |
| 64 MiB | 4,327 |
| **90 MiB** | **3,121** |

At 90 MiB the fleet is ~3.1k block files — the same order as the
existing chunk system already plans (3,006 chunks). At 4 MiB it
would be ~67k files: the user's "way too many" is measured, not a
vibe.

## Extraction cost at 90 MiB, priced in seconds

One random article from the middle of a block costs, worst case,
decompressing the whole block: **90 MiB raw ≈ 22 MB compressed**
(first 90 MiB of the scaled corpus → 21,968,875 B). Measured on
this VM (3 trials, noisy shared CPUs): streaming decompression
discarding to the mid-block offset (45 MiB in, then reading a
2 KB article slice — the slice landed mid-article in Portuguese
text, as expected) took **0.20–0.41 s**; decompressing the entire
block took **0.29–1.11 s** (median ≈0.33 s). So "decompress 90 MB
to get one article" costs **at most ~1 second** and one ~22 MB
fetch — not free like a 4 MB block, but nowhere near a dealbreaker,
and it parallelizes: blocks are independent, so a composed set
fetches its blocks concurrently (the multi-source fetcher already
designed does exactly this).

## Seekable framing — design note only, no format commitment

This stays honest with plain zstd framing: **one zstd frame per
block**, article index storing {block id, uncompressed offset,
length} per article (round 2: ~14 B/article). Extraction = fetch
the block's frame, stream-decompress discarding up to the offset —
exactly what was timed above; within a block, access is
sequential-from-block-start, and that sequential cost *is* the
~0.2–1 s measured. zstd's own seekable format (independent frames
plus a seek table in a trailing skippable frame, per the zstd
contrib seekable_format spec) would formalize the same structure
inside one file; per-block files keep each git blob independently
decodable with no cross-blob seek table to keep in sync, which is
why frame-per-block (= chunk-per-file) is the shape noted here.
No format is committed by this note.

## Updated BOTH recommendation — CHANGE FLAGGED

Round 2 recommended 4–8 MB blocks. **This round supersedes the
block-size part of that recommendation** (everything else —
per-language, charset-grouped, zstd-19, article index, no trained
dictionary — is unchanged):

> **Best BOTH, updated: per-language solid blocks of ~90 MiB,
> zstd-19, charset-grouped, article index, one block = one chunk
> file = one git blob in the existing chunk/manifest system.**
> Measured basis: 93.5% of the full-solid win retained on the
> scaled pooled corpus (total within +0.36% of full-solid size;
> 95.9% retained at just 16 MiB on the round-2 corpus), ~3,121
> block files fleet-wide instead of ~67k, and worst-case
> one-article extraction of ~1 s and ~22 MB fetched. The last
> ~0.3–0.4% of compression that full-solid would buy is not worth
> 20× the files or losing independent blocks.

The decision stays **open**, as before — this updates the
recommendation the decision will be made from, it does not make it.

---

# Backend storage vs delivery are different layers (2026-12-08, user correction)

The user caught a conflation in the rounds above, and it is a real
one: **the 90 MiB blocks in git are OUR backend storage medium, not
the delivery format.** What a user actually downloads can be
transcoded at delivery time — by the portal's generated Python
snippet, by CI, or by a future server — into perfectly standard
txt / parquet / zstd. So a technique being a bad *browser
distribution format* (slow decode in a browser, custom decoder, no
random access from a static page) does **not** disqualify it as a
*backend storage encoding*, where the only people who ever decode
it are our own transcoders. Several verdicts above were delivery
verdicts wearing storage clothes; this section separates the two
rankings.

**Delivery-format ranking: unchanged.** The round-2 Pareto ranking
(size × decode speed × composability, judged at the consumer's
browser) stands as written — it is the right ranking *for what a
user's machine must decode*. Per-language solid zstd-19 blocks
remain the delivery winner there.

**Backend-only ranking** (new). Judged on: total stored size, and
transcode-on-delivery cost — decode speed now matters only at
transcode time (once per delivery request, on our compute, not on
every consumer's device forever), while random access *still*
matters, because compose selects languages/articles out of the
backend, and a backend with no block structure forces a full-stream
decode to transcode even a one-article bundle. All sizes are the
round-2 corpus (28,765,815 B raw unwrapped text) from the measured
table above:

| Backend candidate | Stored (B) | vs zstd-19 solid | Transcode-on-delivery cost | Random access for compose |
|---|---|---|---|---|
| xz -9e solid | **5,571,656** | **−2.7%** | decode 9.6 MB/s — the slow transcode; a 90 MiB block is ~10 s of decode before any delivery encoding starts | none as measured (one full solid stream; a blocked xz backend is unmeasured and would keep less of the win) |
| Word-dict + solid zstd | 5,575,036 coding stage; **~5.85 MB all-in** (5,855,117 @ zstd-19) | coding stage −2.6%, all-in **+2.3%** at sample scale | zstd decode + a custom detokenizer (~14 s per 15.8 MB stream in the Python prototype; needs a real implementation) | inherits zstd's block structure if blocked the same way |
| zstd-19 solid (current) | 5,724,072 | — | **fastest transcode** (decode 43–236 MB/s on this VM) with a stock decoder everywhere | yes — one frame per ~90 MiB block, article index (round 2b) |
| Huffman / 6-bit standalone | 12,757,792 / 17,561,472 | +123% / +207% | trivial decode, but see below — size disqualifies | n/a |

**Why Huffman stays weak even backend-only** — precisely, because
the correction does *not* rescue it: standalone Huffman scored
12,757,792 B, which is −41.6% vs raw (21,851,596 B of Latin text).
That sounds strong until it is compared on the same text: solid
zstd-19 is 5,709,492 B, ≈ **−73% vs raw**. The gap is structural,
not a delivery artifact. Huffman captures exactly one thing —
*character frequency* (e is common, so e gets a short code). It
captures nothing about *substring repetition* — that "the", "
government of the", whole boilerplate phrases and repeated article
structure recur thousands of times — and substring repetition is
where most of text's redundancy lives. zstd and xz capture **both**:
an LZ match finder for the repetition, then Huffman/FSE/arithmetic
entropy coding (zstd literally contains a Huffman coder) for the
frequencies. Huffman alone leaves the entire LZ win unexploited,
and as a *pre-transform* under zstd it measured worse still
(+38%), because it destroys the byte patterns the match finder
needs. It was only ever "strong" against the raw-bytes strawman.

**Where this leaves the backend decision — still open, default
unchanged.** The current boring-regular **90 MiB zstd chunks remain
the backend default until a backend candidate wins by enough to
justify building and maintaining a custom transcoder**. On the
measured gaps, none does yet: the best backend-only candidate,
xz solid, is just **−2.7% smaller** than zstd-19 solid
(5,571,656 vs 5,724,072 B) — and that −2.7% was measured on a
*monolithic* stream; an xz backend blocked finely enough to keep
compose's random access would keep less of it, while adding a
~10 s-per-block decode tax to every transcode. The word-dict
stack's coding stage (−2.6%) is the same order and is *negative*
all-in at sample scale (+2.3% with its 280 KB vocabulary; the
vocabulary amortizes at fleet scale, the custom detokenizer cost
does not disappear). If a future measurement shows a backend
candidate winning by a wide margin — not 2–3% — the layered design
means adopting it touches only the backend and the transcoder;
nothing a user has downloaded changes format. That is the point
of keeping the layers separate, and it cuts both ways: delivery
arguments will no longer be used to kill backend candidates, and
backend size wins will no longer be used to justify bad delivery
formats.

## Round 3 — merging re-tested at fleet scale: script buckets, families, and the knobs table (2026-12-09)

Rounds 1–2 tested cross-language merging on exactly two languages —
Amis + a Portuguese sample, both small, both Latin-script, Amis
genuinely unusual. That verdict ("merging buys ~0%") was challenged,
fairly. Round 3 re-tests merging against the dev fleet: **192
languages of canonical text** in `dev-data/`, grouped every way that
was proposed — by coarse character-set bucket (the user's original
steer: "categorize and group by character set more than anything"),
by language family, and not at all — with an unrelated control and
the original Amis+Portuguese pair re-run as a sanity anchor.

**Method.** Python `zstandard` 0.26.0 / libzstd 1.6.0 (rounds 1–2
used libzstd 1.5.5, so absolute sizes are not byte-comparable across
rounds; every delta *within* this round is internally consistent —
and the pipeline proved deterministic: the Slavic family merged size
and the window-test default arm each reproduced byte-exactly across
separate processes). zstd level 19, default window (log 23) unless
stated. Each group ran two arms over **identical bytes**: (a) the sum
of per-language solid streams, (b) one merged solid stream over the
concatenation. Groups larger than the cap were cut to a
**proportional prefix of every member language** (buckets 300 MB,
families/control/Devanagari 200 MB — caps lowered from 1 GB after
measuring level-19 encode at ~1.3 MB/s on this shared VM); both arms
always saw the same bytes, so deltas are not sampling noise. Bucket
membership was **measured, not assumed**: each language's dominant
script was computed from a 200k-character sample of its own text —
which is why Tatar, Uzbek and Azerbaijani sit in the Latin bucket
and Mongolian in Cyrillic: the buckets follow the text, not the
language name. Portuguese is present only as a 559-article sample
and is excluded from the buckets (used in the anchor and one Romance
variant). Romanian is not in the dev fleet (its fetch was stopped),
so the Romance cluster runs without it, flagged.

**The ≤10 script buckets** (191 fleet languages; the Portuguese
sample makes 192 catalog entries):

| Bucket | Languages | Fleet raw |
|---|---|---|
| Latin | 134 | 17.07 GB |
| Cyrillic | 25 | 6.06 GB |
| Indic (all Brahmi-derived) | 13 | 7.19 GB |
| Arabic-script (Pashto, Sindhi, Urdu, Uyghur) | 4 | 1.30 GB |
| SE-Asian (Thai, Lao, Khmer, Myanmar) | 4 | 2.02 GB |
| Other (Syriac, Gothic, Inuktitut syllabics, Tifinagh) | 4 | 41 MB |
| Ethiopic (Amharic, Tigre, Tigrinya) | 3 | 32 MB |
| Armenian+Georgian | 2 | 2.70 GB |
| Greek | 1 (Greek) | 1.78 GB |
| CJK/Han | 1 (Classical Chinese) | 23 MB |

Arabic proper, Hebrew, Korean and Japanese are not in the dev
fleet, so those buckets are partial or absent by construction.

### Whole-bucket results (merged vs sum of per-language, identical bytes)

| Bucket | Raw used | Separate (B) | Merged (B) | Δ |
|---|---|---|---|---|
| Latin (134) | 300 MB | 79,584,910 | 78,773,103 | **−1.020%** |
| Cyrillic (25) | 300 MB | 41,154,189 | 40,987,111 | −0.406% |
| Indic (13) | 300 MB | 37,782,934 | 37,705,733 | −0.204% |
| SE-Asian (4) | 300 MB | 37,083,128 | 37,040,685 | −0.114% |
| Arabic-script (4) | 300 MB | 49,216,881 | 49,199,132 | −0.036% |
| Ethiopic (3) | 32 MB (full) | 6,089,264 | 6,065,795 | −0.385% |
| Other (4) | 41 MB (full) | 2,987,806 | 2,975,764 | −0.403% |
| Armenian+Georgian (2) | 300 MB | 40,734,937 | 40,742,435 | **+0.018%** |
| Greek (1) | 300 MB | 52,030,862 | 52,030,862 | 0.000% (degenerate) |
| CJK/Han (1) | 23 MB (full) | 8,025,810 | 8,025,810 | 0.000% (degenerate) |

The two single-language buckets are pipeline sanity checks: same
bytes in one stream must give the same bytes out, and they do,
exactly. Armenian+Georgian — a bucket of two *unrelated* scripts —
is the one grouping that got (negligibly) worse merged.

### Small-language sub-test (the user's intuition, tested directly)

Pooling should matter most where a lone language gives zstd almost
no context. Per bucket, only the members with **<20 MB of text**,
full files, pooled vs separate:

| Small pool | Languages | Raw | Separate (B) | Merged (B) | Δ |
|---|---|---|---|---|---|
| Cyrillic smalls | 14 | 118.4 MB | 20,300,449 | 19,890,915 | **−2.017%** |
| Latin smalls | 75 | 432.8 MB | 105,785,105 | 104,891,934 | −0.844% |
| Other smalls | 3 | 2.8 MB | 567,952 | 563,049 | −0.863% |
| Ethiopic smalls | 2 | 6.4 MB | 1,327,693 | 1,323,653 | −0.304% |

The intuition is **confirmed for Cyrillic** (−2.02% pooled, 5× its
whole-bucket gain) and directionally present elsewhere, but it is
not a Latin effect: Latin smalls gain *less* (−0.84%) than the whole
Latin bucket did (−1.02%). What pooling a small language buys is
mostly shared boilerplate/markup residue and stream warm-up — real,
and largest exactly where the user predicted (small languages,
non-Latin scripts), but the absolute bytes are small because the
smalls' total compressed size is small.

### Family clusters (secondary) and controls

| Group | Raw used | Separate (B) | Merged (B) | Δ |
|---|---|---|---|---|
| Slavic (8) | 200 MB | 45,561,419 | 45,264,252 | −0.652% |
| Romance (13, no Romanian) | 200 MB | 52,069,174 | 51,833,316 | −0.453% |
| Romance + PT sample (14) | 200 MB | 52,148,141 | 51,892,875 | −0.490% |
| Germanic (6) | 200 MB | 54,686,099 | 54,562,258 | −0.226% |
| Turkic (7) | 200 MB | 28,846,215 | 28,807,229 | −0.135% |
| Devanagari-only subset (3) | 200 MB | 26,408,953 | 26,379,982 | −0.110% |
| **Control: unrelated mix (6)** | 200 MB | 30,721,659 | 30,698,884 | **−0.074%** |
| Anchor: Amis + PT sample | 21.8 MB (full) | 5,709,347 | 5,702,467 | −0.121% |

The control is the tell: six unrelated languages from six families
and five scripts (Georgian, Burmese, Khmer, Sinhala, Hausa, Amharic)
gain −0.074% merged — the same order as the Arabic-script bucket
(−0.036%) and the Turkic family (−0.135%). Genuine kinship adds a
little on top (Slavic −0.65% is the best family result, Romance
−0.45%), but most of every gain is stream-count/warm-up, not shared
vocabulary. The anchor pair lands at −0.121% at this scale and byte
mix (round 1's pairing measured +204 B on different bytes; both are
"~0" wearing different clothes). Script purity doesn't rescue it
either: Devanagari-only (−0.110%) is *worse* than the whole Indic
bucket (−0.204%).

### The knobs table

Settled constant, **not a knob**: block cap **95 MB** (user decision,
2026-12-08). Everything below was measured at level 19 unless the
knob itself is level.

**PRIMARY KNOB — pool count / granularity.** All three settings over
the *identical* 2,195,519,141 raw bytes (the union of the bucket
samples above):

| Pools | Compressed total (B) | Δ vs per-language | Extraction: one mid-pool article | Extraction: one whole small language |
|---|---|---|---|---|
| Per-language (191 pools) | 354,690,721 | — | Danish mid article from its own block: 62.4 MB decompressed, **0.12 s** | Chamorro (215 KB raw) from its own stream: **0.001 s** |
| Script buckets (10 pools) | 353,546,430 | −0.323% | Same Danish article from the Latin bucket's single 78.8 MB block: 76.8 MB decompressed, **0.139 s** | Chamorro from the Latin pool: 53.9 MB decompressed, **0.096 s** |
| All-together (1 pool) | 353,606,888 | −0.306% | (bounded by the same 95 MB block cap; not separately timed) | (same block bound) |

Read it carefully: **going from 191 pools to 10 buys −0.32%; going
from 10 to 1 buys nothing at all (+0.017%, i.e. slightly worse).**
And extraction *time* is a non-issue at every granularity — zstd
decodes at ~550 MB/s on this VM, so even the worst case above is
0.14 s. What pool count actually trades is **fetch granularity**:
a pooled small language rides inside a block it shares with its
neighbours, so a client fetching just that language pulls up to a
full block (~95 MB cap) of other languages' text, versus a
kilobyte-scale block of its own. The cost of pooling is download
overshoot, not seconds; the benefit is ~0.3% of size. (Popular
languages keep independent pools under the user's standing decision
regardless of this table.)

**SECONDARY KNOB — zstd level** (Slavic merged stream, 200 MB raw;
decode = full-stream decompress, median of 3):

| Level | Compressed (B) | Δ size vs 19 | Encode | Decode |
|---|---|---|---|---|
| 19 | 45,264,252 | — | 195.9 s | 0.34 s |
| 13 | 51,665,849 | **+14.1%** | 52.9 s | 0.30 s |
| 9 | 54,588,547 | **+20.6%** | 8.8 s | 0.31 s |

Level is **not** second-order for size: 19→13 costs +14% — forty
times the entire pooling gain. Its price is encode time, paid once,
by us, in CI; decode speed is level-independent. Level 19 stands.

**SECONDARY KNOB — long window** (Slavic merged stream, 300 MB raw,
level 19; window log 23 default vs 27):

| Window | Compressed (B) | Δ |
|---|---|---|
| Default (log 23, 8 MB) | 66,781,374 | — |
| `--long` (log 27, 128 MB) | 64,672,411 | **−3.158%** |

This is the largest single size lever measured in round 3 — ten
times the pooling gain — and it has nothing to do with merging: a
128 MB window finds matches across any long stream, pooled or not.
Its costs: encode ran ~3× slower than the same bytes at default
window, and decoding a log-27 frame requires a 128 MB window
buffer. *Measurement note:* the first attempt at this test reported
+40.4% (93,778,443 B) and was **wrong** — a bare
`ZstdCompressionParameters(window_log=27)` in python-zstandard
zeroes every other match parameter (chain/hash/search/strategy all
0), so it measured a crippled parameter set, not a long window. The
corrected run holds all level-19 parameters and raises only
`window_log`; its default arm reproduced the earlier 66,781,374 B
exactly. The +40.4% figure is retracted and should not be quoted.

### Round-3 verdict

The hypothesis "pool count is the only knob that matters" is
**refuted in both directions**:

1. **Pool count matters less than hypothesized — for size.** Across
   every grouping principle tried (script bucket, language family,
   unrelated control), merging whole languages into shared streams
   gains between +0.02% and −1.02%, with the fleet-level aggregate
   at **−0.32%** for 10 script pools and **nothing further** for 1
   pool. Extrapolated to the ~44 GB canonical fleet estimate, script
   pooling would save on the order of **140 MB** — real, and not
   worth much. The one place pooling earns its keep is small
   non-Latin languages (Cyrillic smalls −2.02%), where the absolute
   bytes are minor. Kinship is worth a little (Slavic −0.65%,
   Romance −0.45%); script sameness alone is worth almost nothing
   beyond stream-count effects (Arabic bucket −0.04% vs unrelated
   control −0.07%).
2. **The "secondary" knobs are the first-order ones.** Level moves
   size by +14–21% (down) and long window by −3.16% (up) — an order
   of magnitude more than any pooling decision. If size is ever
   worth real money, it is in `--long`, not in merging.

What pool count genuinely controls is **extraction granularity and
fetch overshoot**, and there the user's standing criteria already
answer it: efficiency/speed get deference, popular languages keep
independent fast access. Per-language pools with 95 MB blocks keep
every extraction a sub-second, single-block affair and cost ~0.3%
against the best pooled alternative. **The per-language design
stands — now against family clusters, script buckets, small-language
pools, a control, and a 2.2 GB three-way pool-count comparison, not
against two weird languages.**

---

## DECISION — chosen pack configuration (2026-12-08, overnight watch, from the Round-3 knobs table)

Chosen under the user's standing criteria: efficiency and speed get
deference over raw compression; the most popular languages keep fast,
independent access whatever the pool verdict; block cap 95 MB is a
settled constant, not a knob.

- **Pools: per-language.** Each language packs as its own independent
  pool of solid blocks (`pack_store.py`, `store/<lang>/`). The script
  buckets were measured in full (10 buckets, fleet aggregate −0.32%
  vs per-language; 10 → 1 pool gains nothing further, +0.017%) and
  are **not** adopted: ~0.3% (≈140 MB on the fleet estimate) does not
  pay for fetch overshoot — a pooled small language forces a client
  to pull up to a full shared block to get kilobytes of its own text.
  Extraction time is a non-issue at every granularity (≤0.14 s
  measured); granularity, not seconds, is what pooling costs. The
  bucket membership table above is retained as the measured record.
  Popular languages are therefore independent by construction, not
  by exception.
- **Codec: zstd, level 19, default window (log 23).** Level is
  first-order (19→13 costs +14.1% size); its price is encode time,
  paid once by us. Decode speed is level-independent.
- **Long window (log 27): NOT adopted.** It is the largest single
  size lever measured (−3.158% on the Slavic stream), but it costs
  ~3× encode time and a 128 MB decode window buffer on every client
  — the wrong trade under speed/efficiency deference for dumb blocks
  decoded on arbitrary client hardware. Revisit only if stored size
  ever becomes worth real money; the layered design makes that a
  backend-only change.
- **Block cap: 95 MB settled.** The packer enforces a 90 MiB
  (94,371,840 B) hard cap per block file, under the cap with margin
  for the host's 100 MiB per-file limit. Blocks never mix languages
  and never split an article.
- **Not adopted (unchanged, measured):** trained dictionaries (hurt),
  transformer codec (loses to solid zstd), any lossy transform in
  stored data (delivery-time choice only).

This is the configuration the smoke pack and full pack run under.

## Addendum — block cap tiers (user decision, 2026-12-09 18:51)

- Fleet rule for everything packed from now on: **70 MB** block cap (the 13 remaining mid languages pack at 70; the 179 already packed stay at 90 MiB — repacking for a measured-noise difference is not worth it, and manifests self-describe their blocks).
- Exception: **top 3 languages by downloads pack at 50 MB** (Chinese and English lead the fleet download stats today; third to be named from stats.json when the giants are packed in CI/VPS). Rationale: block size = minimum fetch unit; the benefit of a smaller unit pays out per fetch, and the top 3 carry the majority of all fetches. Cost at 50 MB is ~+0.5% packed size, one-time.
- Block size was measured to be a noise knob for ratio (64 MiB +0.29%, 90 MiB +0.36%, 32 MiB +0.98% vs full-solid); its real effect is fetch granularity and file count only.
- Correction (same evening, 21:51): the last four languages (tatar, telugu, thai, urdu) pack at the ORIGINAL cap (pack_store default 94,371,840 B = 90 MiB, the user's "95") like the original fleet. The nine of the 13 finished earlier that evening (armenian, bengali, bulgarian, chechen, georgian, greek, macedonian, norwegian, tamil) stay at 70 MB.

## Addendum — index layout v2: per-block shards (2026-12-10)

- The per-language article index moved from one monolithic `index.json` (layout v1) to **per-block shards** (layout v2): `store/<lang>/index/block-NNNN.json`, one shard per block file, holding exactly that block's records `{ordinal,title,url,block,offset,length,sha256}` in stream (ordinal) order, plain JSON, same record format as v1. Concatenating a language's shards in block order reproduces the v1 record sequence record-for-record.
- Rationale: 22 v1 indexes exceed GitHub's 100 MB per-file push limit (spanish 382 MB the worst; the fleet's indexes total ~7 GB). Sharding by block plus a per-part size cap keeps every file far under the limit for any language, English included. The same granularity also serves clients: fetching one article needs only that block's index shard plus the block, not a several-hundred-MB index.
- Parts: a block's shard is split into parts of at most 48 MiB (`pack_store.SHARD_PART_CAP`), split between records in ordinal order, strictly within the block: part 0 is `block-NNNN.json`, later parts `block-NNNN.part-PPPP.json` (filename sort preserves stream order). This cap is load-bearing, not decorative: articles-per-block is unbounded — a 90 MiB block of tiny stub articles (waray, chechen) holds ~1.6M records ≈ 300 MB of index — so the block byte cap alone does NOT bound shard size. First migration pass wrote one file per block and left 7 shards over 100 MB (waray block-0000: 301 MB); the reshard pass split those into parts and verified each one the same way.
- Organization is by block + stream ordinal — the only ordering identical in all languages. Alphabetical order does not cross languages (per-script collation), and Wikidata QIDs do not exist for most articles; cross-language sameness belongs to the article map (dimensional compose), not the storage index.
- Mechanics: `pack-manifest.json` gained an additive `index` field (`layout: "shards-v2"`, per-shard name/block/article-count/ordinal-range/size/sha256); all pre-existing fields are unchanged. Producers (`pack_store.py`, `pack_parallel.py`) write shards directly via the shared `pack_store.write_index_shard`; `split_index.py` migrated the existing packs, verifying each language by reassembling its shards and comparing against the original index record-for-record plus a sha256 over a canonical re-serialization, before deleting the monolith. Readers (`store_reader.py`, `pack_store.iter_store_index`) switch on the manifest's declared layout and fall back to a monolithic `index.json` when v2 is not declared, so mid-migration packs stay readable. Blocks and all other files are untouched in content.
