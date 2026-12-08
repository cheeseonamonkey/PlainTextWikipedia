# Transformer compression + near-lossless (<2.5%) editions — measured (OPEN, not decided)

Status: **exploration only.** Nothing here changes the working design
(per-language chunks, lossless, sha256-verified recomposition). This
document prices two ideas the user raised: (A) a heavily-trained /
transformer predictive encoding, and (B) a one-time, declared,
near-lossless transform edition — capped at **≤2.5% differing bytes
hard maximum**, reported at the ≤0.5% and ≤2% budgets, applied **once**
at packaging time on static data (no repeated/generational loss), with
the lossless originals on HF/Kaggle/Zenodo remaining the dataset of
record. The lossy edition, if ever built, is an *additional derived
edition*, never a replacement.

Corpus (identical to round 2): Amis txt shards 6,943,165 B + Amis
unwrapped parquet text 6,914,219 B + Portuguese unwrapped sample
14,908,431 B. Lossy measurements use the pooled txt stream actually
compressed in round 2 (Amis txt + Portuguese unwrapped =
21,851,596 B raw → **5,709,492 B zstd-19 solid**, 2.089 bits/byte;
per-language solids: Amis 1,744,853 B = 2.010 bpb, Portuguese
3,972,019 B = 2.131 bpb). Loss % = differing bytes / total bytes,
measured on 400 KB samples per language with an O(n) per-character
accounting for char-local transforms (validated against a difflib
alignment on 30 KB samples: case folding 2.73% Amis / 2.41%
Portuguese by alignment vs 2.7%-class by accounting — same to the
precision reported here).

---

# Part A — Transformer / learned predictive compression (lossless)

The technique: a model predicts P(next token | context); an
arithmetic/range coder encodes the text against those probabilities.
Compressed size = the model's cross-entropy on the text. The decoder
must run the *identical* model, so the model is part of the format.

## What was actually runnable here

- **No GPU** (`nvidia-smi` absent, `torch.cuda.is_available()` False).
- Python env (`kaggle-name-that-llm/venv`): torch 2.15.0+cpu,
  transformers 5.23.0, zstandard, pyarrow — all present.
- No LM weights were cached initially (HF cache held Whisper,
  DeBERTa, SPLADE, MiniLM — no causal LM). **DistilGPT-2 (82M params,
  English-trained GPT-2 class) was downloaded and run on CPU** for
  this measurement. That is the transformer arm below — real, not
  theoretical, but small and English-centric, which turns out to be
  the finding.

## Measured: DistilGPT-2 cross-entropy vs zstd, 100 KB slices

Probabilities evaluated in independent 512-token blocks (no
cross-block context — a real codec would carry context, at even
higher compute cost). "Theoretical bytes" = cross-entropy ÷ 8: what a
perfect arithmetic coder fed these probabilities would produce,
before counting the model itself.

| Slice (100 KB) | DistilGPT-2 cross-entropy | Theoretical size | zstd-19, same slice alone | zstd-19, full-file solid (round 2) | Wall time, this VM |
|---|---|---|---|---|---|
| Portuguese unwrapped | **2.394 bits/byte** | 29,924 B | 2.632 bpb (32,895 B) | **2.131 bpb** | 391 s |
| Amis txt | **3.058 bits/byte** | 38,227 B | 2.858 bpb (35,729 B) | **2.010 bpb** | 475 s |

Read carefully:

- On Portuguese, the transformer beats *slice-alone* zstd by ~9% —
  and still loses to *full-file solid* zstd (2.394 vs 2.131 bpb),
  because solid zstd's window effectively memorizes the corpus it is
  compressing, while the 512-token-blocked transformer sees 100 KB
  cold. A transformer codec with full context would close some of
  that gap; nothing measured here suggests it reverses it at this
  model scale.
- On Amis it is worse than even slice-alone zstd (+7%). An
  English-trained BPE spends 44,877 tokens on 100 KB of Amis
  (2.23 B/token) vs 35,088 on Portuguese (2.85 B/token), and its
  predictions are poor. **A transformer codec is only as good as its
  model's coverage of the language** — for most of this fleet
  (low-resource languages), no such model exists.
- Speed: ~0.21–0.26 KB/s encode on this throttled VM (1.5 shared
  CPUs). Even granting 100× on real hardware, that is ~25 KB/s —
  a 15 MB language takes ~10 minutes to *decode*, and decode cost is
  paid by **every consumer, every time**, unlike the one-time encode.
  Static data amortizes encoding; it does nothing for decoding.

## Proxy: order-6 character PPM (locally trained, no download)

A PPM-style interpolated-backoff char model (order 6, trained on the
770 KB preceding each eval slice, evaluated on the following 30 KB):

| Slice (30 KB, held-out tail) | PPM-6 | zstd-19, same slice alone | zstd-19, full-file solid |
|---|---|---|---|
| Amis | 2.505 bpb | 3.018 bpb | 2.010 bpb |
| Portuguese | 2.587 bpb | 3.080 bpb | 2.131 bpb |

Same shape: a learned predictor beats cold-slice zstd by ~16–17%
and loses to full solid zstd, which is itself a (crude, exact)
learned model of the corpus. This is the lower-bound proxy for what
a *small, locally trained* transformer would do; it does not change
the ordering.

## What a real transformer codec would cost at fleet scale (published figures)

From the research report
(`~/workspace/research_notes/shared-dictionary-pool-research-20261208/REPORT.md`):

- **cmix** (context mixing, the realistic ceiling class): ~14.6 MB on
  enwik8 vs ~26 MB for xz — roughly −40% vs xz-class — at **~8 days
  CPU on enwik8 (100 MB)** and symmetric slow decode.
- **NNCP** (Bellard, Transformer + arithmetic coding): state-of-the-art
  class on enwik9, same cost profile.
- **Chinchilla 70B + arithmetic coding** (Delétang et al., ICLR 2024):
  enwik9 to **8.3% of raw** vs LZMA2 23.0% — *before* counting the
  model. The model is 70B parameters: it only "amortizes" over
  corpora vastly larger than this fleet, and every decoder must run
  a 70B model to read a dataset.
- Model-as-format risk: weights, tokenizer, and exact inference
  numerics become part of the archival format. A zstd file decodes
  identically forever with a tiny stable library; a transformer
  codec's decode depends on floating-point behaviour of a specific
  model stack — the opposite of what a dataset archive wants.

**Part A verdict:** transformer/predictive compression is real and,
at cmix/70B scale on English, beats classical codecs by up to ~40%.
At every scale runnable or shippable here it loses to the round-2
winner (bounded solid zstd) once model size, per-consumer decode
cost, language coverage, and format stability are counted. It is a
research ceiling, not a distribution format. **Not recommended for
the portal design** — decision stays open, numbers attached.

---

# Part B — Near-lossless transforms (one-time, declared, ≤2.5% cap)

## Ground rules (per user steers, applied throughout)

- Budgets reported at **≤0.5%** and **≤2%** differing bytes; **2.5%
  is a hard ceiling** for any cumulative stack — never exceeded.
- **Tidy/typographic before semantic**: stack ordering weighs
  semantic cost, not just gain-per-loss. A smaller gain that touches
  no meaning beats a bigger gain that destroys casing/diacritics.
- **Per-language integrity rule**: if a transform's loss on any
  single language materially exceeds the pooled figure, it is
  excluded from the recommended stack even if pooled fits.
- **Semantically-free vs semantic loss, kept separate**: whitespace /
  Unicode-form changes alter bytes but not meaning; case, diacritics
  and punctuation changes destroy information (proper-noun casing,
  sentence boundaries, orthography).
- **Only happens once**: any lossy transform is applied a single
  time at packaging, versioned and declared in the manifest
  (transform name + version, measured loss %, budget). Originals on
  HF/Kaggle/Zenodo are untouched; the lossless recomposition path
  stays available. No generational degradation is possible because
  nothing is ever re-transformed.
- **Semantic canonicalization** (model-chosen synonym replacement)
  is *not* a dumb thesaurus swap and is **not implemented here** —
  see its own section: it is a design with a measured ceiling,
  last in the stack, and only for languages with a real model.

## First finding: the "free" transforms buy exactly nothing here

NFC normalization, trailing-whitespace stripping, and whitespace
collapsing are each **the identity function on this corpus** —
measured loss 0.000%, measured gain 0.000%, verified independently:
the corpus contains **0** trailing-whitespace lines, **0**
multi-space runs, **0** runs of 3+ newlines, **0** tabs. Wikipedia
extracted text is already tidy. The semantically-free budget is
real but there is nothing to spend it on — in this fleet, every
byte of loss budget would have to be spent on *semantic* loss.
That fact should frame the whole idea: there is no free 0.5%.

## Measured transforms (pooled Amis txt + Portuguese unwrapped, zstd-19 solid)

Baseline: 5,709,492 B. Gain = % smaller than baseline after zstd-19
solid. Loss = differing bytes % (per-language: Amis / Portuguese).

| Transform | Class | zstd-19 solid (B) | Gain | Loss Amis | Loss Portuguese | Weighted pooled loss | Verdict vs budgets |
|---|---|---|---|---|---|---|---|
| NFC normalization | typographic | 5,709,492 | 0.000% | 0.000% | 0.000% | 0.000% | identity on this corpus |
| Trailing-whitespace strip | typographic | 5,709,492 | 0.000% | 0.000% | 0.000% | 0.000% | identity (0 such lines exist) |
| Whitespace collapse | typographic | 5,709,492 | 0.000% | 0.000% | 0.000% | 0.000% | identity (0 multi-space runs / tabs / 3+NL runs exist) |
| Rare-char → `?`, top-4096 kept | semantic (tail) | 5,708,499 | +0.017% | 0.000% | 0.002% | ~0.001% | **fits ≤0.5%** — and buys nothing |
| Rare-char → `?`, top-1024 kept | semantic (tail) | 5,674,098 | +0.620% | 1.468% | 0.034% | 0.489% | fits ≤2% per-language; exceeds 0.5% on Amis |
| Rare-char → `?`, top-512 | semantic (tail) | 5,639,118 | +1.233% | 3.189% | 0.057% | 1.052% | **excluded** — Amis over the 2.5% ceiling |
| Rare-char → `?`, top-256 | semantic (tail) | 5,593,342 | +2.034% | 5.729% | 0.110% | 1.895% | excluded — Amis |
| Rare-char → `?`, top-128 | semantic (tail) | 5,541,168 | +2.948% | 9.210% | 0.176% | 3.045% | excluded — Amis |
| Rare-char → `?`, top-64 | semantic (tail) | 5,460,046 | +4.369% | 15.393% | 2.049% | 6.283% | excluded — both |
| Diacritic folding | semantic | 5,648,316 | +1.071% | 0.127% | **5.600%** | 3.861% | **excluded** — Portuguese over ceiling ×2 |
| Punctuation simplification (curly→straight etc.) | typographic-ish | 5,690,530 | +0.332% | **3.144%** | 0.079% | 1.053% | **excluded** — Amis over ceiling (see below) |
| Case folding (lowercase all) | semantic | 5,558,261 | +2.649% | 2.775% | 2.388% | 2.511% | **excluded** — over the 2% budget on both, over the 2.5% ceiling pooled |
| Punctuation stripping (keep . ! ?) | semantic | 5,385,656 | +5.672% | 8.055% | 2.092% | 3.986% | excluded — Amis catastrophically, PT over 2% |
| Kitchen sink (simplify + diacritic + case) | semantic | 5,478,642 | +4.043% | 6.034% | 8.020% | 7.389% | excluded — everything, everywhere |

Two rows deserve emphasis because they are the per-language
integrity rule doing real work:

- **Punctuation "simplification" looks harmless pooled (1.05%) and
  is disqualifying on Amis (3.14%).** The driver is a single
  character: U+2019 (’) is **2.648% of all Amis bytes** in the
  sample (3,962 occurrences per 400K chars). In Amis orthography
  that apostrophe is not decoration — it writes the glottal stop,
  i.e. it is a *letter*. "Simplifying" it to ASCII `'` rewrites a
  phoneme across the whole corpus for a +0.33% pooled gain.
- **Diacritic folding is the mirror image**: trivial on Amis
  (0.127%) and catastrophic on Portuguese (5.600% — Portuguese
  carries 11,531 combining marks per 400K sample chars; ã/õ/ç/á
  are load-bearing). Any fleet-uniform diacritic rule is a
  Portuguese-destruction rule.

And the budget arithmetic, plainly: **at ≤0.5%, the only
non-identity transform that fits is rare-char top-4096, gain
+0.017% — nothing. At ≤2%, exactly one transform survives the
per-language rule (rare-char top-1024, +0.620%).** Every transform
with a gain worth wanting (+1% and up) is killed not by the pooled
average but by one language or the other blowing through the
ceiling. The pooled budget was never the binding constraint;
per-language integrity is.

## Semantic proxies (for transforms that change content)

Token-changed % (positional), sentences containing any change %,
and token-type Jaccard between original and transformed samples
(150 KB samples):

| Transform | Amis: tokens / sentences / Jaccard | Portuguese: tokens / sentences / Jaccard |
|---|---|---|
| Case folding | 21.1% / 84.3% / 0.487 | 18.0% / 96.9% / 0.629 |
| Diacritic folding | 0.7% / 8.5% / 0.961 | 16.3% / 92.4% / 0.640 |
| Punctuation simplification | 6.6% / 51.0% / 0.794 | 0.2% / 4.2% / 0.993 |
| Punctuation stripping | ~100%* / ~100%* / 0.362 | 82.3% / ~100%* / 0.624 |
| Rare-char top-1024 | 1.7% / 99.5% / 0.905 | 0.1% / 6.1% / 0.995 |
| Kitchen sink | 26.8% / 85.7% / 0.385 | 30.5% / 97.5% / 0.434 |

*Positional token/sentence metrics saturate above 100% when a
transform changes token/sentence counts (punctuation stripping
deletes tokens); read as "essentially every position affected".
Headline pattern, stated once:
byte loss *understates* semantic spread. A transform can alter
~2% of bytes while touching a majority of sentences (diacritic
folding, case folding), because the changed bytes are distributed
one-or-two per sentence. "2% of bytes" is not "2% of meaning" in
either direction — but for casing/diacritics the information
destroyed (which words were proper nouns; which vowel was nasalized)
is concentrated exactly where a language's orthography carries it.

## Rare-character replacement sweep

Replacing every character outside the top-N alphabet with `?`:

Round 2 already priced the alphabet: pooled Latin has 4,697
distinct characters; top-64 covers 97.04% of characters, 99.9%
needs 1,114 symbols. The sweep (in the table above) finds where
that crosses the budget lines — and the crossing point is
*per-language*, not pooled: Portuguese fits ≤0.5% already at
top-256 (0.110%), while Amis does not fit ≤2% until top-1024
(1.468%) and does not fit ≤0.5% until top-4096 (~0%). The pooled
alphabet is Portuguese-dominated; an alphabet sized for the pooled
corpus is systematically undersized for the low-resource language.
Semantic proxies for the sweep's knee (top-1024): Amis 1.65% of
token positions changed but **99.5% of sentences contain a changed
character** (rare characters — quoted foreign names, CJK, IPA —
are spread thinly across nearly every sentence), token-type
Jaccard 0.905; Portuguese 0.079% tokens, 6.08% of sentences,
Jaccard 0.995.

## The greedy stack (tidy-first, semantic-cost-aware, per-language rule applied)

Greedy construction, tidy-first, semantic cost weighted, per-language
rule enforced at every step (a candidate is added only if *both*
languages stay within budget):

1. Free stack (NFC + trailing-ws + whitespace collapse): loss
   0.000% / 0.000%, gain **+0.000%** — all identity here.
2. Punctuation simplification: **rejected** (Amis 3.144% > ceiling).
3. Diacritic folding: **rejected** (Portuguese 5.600% > ceiling).
4. Case folding: **rejected** (2.775% / 2.388% — over the 2% budget
   on both languages before anything else is added).
5. Punctuation stripping: **rejected** (8.055% / 2.092%).
6. Rare-char top-1024: **accepted at the ≤2% budget** (Amis 1.468%,
   Portuguese 0.034%), gain +0.620%. Semantic canonicalization would
   be next and last — not run (no model for Amis; ceiling ≤0.3–0.5%
   before its log cost, see its section).

**Resulting stacks:**
- **≤0.5% stack** = free stack + rare-char top-4096: total loss
  ≤0.002% per language, total gain **+0.017%**. Statistically: the
  lossless file, with a rounding error shaved off.
- **≤2% stack** = free stack + rare-char top-1024: total loss
  1.468% (Amis) / 0.034% (Portuguese), total gain **+0.620%**
  (5,674,098 B vs 5,709,492 B baseline) — and even this "win"
  spends its Amis budget replacing characters in 99.5% of Amis
  sentences (quoted names and foreign script, gone, replaced
  by `?`).

There is no stack at any allowed budget that reaches even +1%.
The transforms that would (case +2.65%, punct-strip +5.67%,
rare-64 +4.37%) are precisely the ones that spoil the dataset —
which is the user's own framing, now measured: at these budgets,
on this corpus, **gain and spoilage are the same list**.

## Semantic canonicalization — design + measured ceiling (NOT a measured result)

The user's actual idea: rarely, a model replaces a rare/long word
with a shorter, more common synonym *that preserves meaning in
context*. Compression logic: canonicalizing vocabulary toward common
tokens shrinks the effective vocabulary and makes the token stream
more predictable to whatever compressor follows.

**Ceiling, computed from the corpus frequency distribution**
(word tokens, letters only):

| Corpus | Vocab | Hapax share of vocab | Tokens with freq ≤10 | Bytes in freq-≤10 tokens |
|---|---|---|---|---|
| Amis | 86,733 | 60.4% | 14.4% of tokens | 18.8% of text bytes |
| Portuguese | 118,465 | 48.0% | 10.6% of tokens | 12.9% of text bytes |

Average length: rare (≤10) words 7.4 chars (Amis) / 8.2 (PT) vs
common (>50) words 6.0 / 7.1 — rare words are only ~1.1–1.2 chars
longer, so even a perfect synonym swap saves ~15% *of the swapped
words' bytes*, and the ≤2.5% differing-byte cap limits swaps to
words covering at most ~2.5% of bytes being *changed* (a swap
changes most of the word's bytes). Arithmetic ceiling: **≤ ~0.3–0.5%
raw-size saving, less after zstd** (zstd already encodes rare words
near their entropy; the predictability gain is the same effect the
round-2 word-dictionary arm measured at −2.6% *before* its vocab
cost, and canonicalization is strictly weaker than that arm because
it must preserve meaning, not just map to IDs). This is a ceiling,
not a result.

**Design (if ever built):** model-in-the-loop at packaging time
only; per-replacement threshold on contextual semantic similarity
(embedding cosine + LM perplexity check on the edited sentence);
**every replacement logged in the manifest** (original token,
replacement, article, offset) — because it happens once, the log
makes the edition auditable and *invertible* (the log + transformed
text reconstruct the original exactly, at the cost of storing the
log, which eats much of the gain — state that trade honestly).
**Per-language feasibility:** English and major European languages
have models that could do this defensibly. **Amis does not** — no
trustworthy semantic model of Amis exists (Part A's transformer
couldn't even *predict* Amis better than zstd), and Amis
orthography is precisely where meaning lives. This arm must not
run on low-resource languages. Last resort in any stack, only
filling budget left after typographic transforms — which, per the
first finding, is all of it, which is itself a reason for caution.

## Recomposition consequence — read before choosing any of this

Lossy means **sha256 recomposition fails by design**. The round-2
system's core guarantee (17/17 files rebuilt byte-for-byte) does
not survive *any* row in the Part B table, including the 0.0%-gain
identity transforms' non-identity successors. A lossy edition must
therefore carry a manifest declaration of the form:

```json
{"edition": "lossy-derived", "lossless_source": "<hf/kaggle/zenodo ref>",
 "transforms": [{"name": "...", "version": "...", "measured_loss_pct": 0.0,
                 "budget_pct": 2.0, "semantic_class": "typographic|semantic"}],
 "sha256_recomposition": "NOT AVAILABLE for this edition — see lossless_source"}
```

Who the loss matters for, honestly:
- **LM training corpora**: a ≤0.5% typographic/semantic-light
  edition is probably indistinguishable in effect. Probably.
- **Linguistic / citation use**: potentially fatal. Amis is a
  low-resource language; its diacritics and casing *are* data.
  A researcher citing the lossy edition is citing a text that
  exists nowhere else and differs from Wikipedia in ways they
  cannot see without the manifest. The per-language integrity
  rule exists for exactly this.
- **The dataset of record never changes**: originals stay on
  HF/Kaggle/Zenodo, lossless recomposition stays available, the
  lossy edition is additive. That safety property is what makes
  discussing a 2% edition defensible at all — and the measured
  gains below are what it would have to justify itself against.

## Verdict table

| Candidate | Size effect | Loss | Speed / access | Recommendation |
|---|---|---|---|---|
| Transformer codec (DistilGPT-2, measured) | PT 2.394 bpb theoretical, Amis 3.058 — loses to full solid zstd (2.131 / 2.010) | 0% (lossless) | ~0.2 KB/s encode on this VM; decode paid per consumer; 82M-param model ships with the format | **No** — research ceiling only |
| Transformer codec (cmix / 70B class, published) | up to ~−40% vs xz on English enwik | 0% | days of CPU per 100 MB, symmetric; model dwarfs fleet (70B) | **No** for distribution |
| PPM-6 proxy (measured) | −16–17% vs cold-slice zstd; loses to full solid zstd | 0% | fast, tiny | No — dominated by solid zstd |
| Lossy ≤0.5% stack | **+0.017%** | ≤0.002% per language | identical decode (still zstd) | **No** — gain is a rounding error; any loss at all is unjustified at this price |
| Lossy ≤2% stack (free + rare-1024) | **+0.620%** | Amis 1.468% / PT 0.034% | identical decode | **No** — 0.62% does not pay for `?`-replacing characters in 99.5% of Amis sentences and breaking sha256 recomposition |
| Any bigger lossy stack | +1.1% to +5.7% | 2.4%–15.4% on at least one language | identical decode | **No** — every one violates the 2.5% ceiling per-language; these are the dataset-spoiling rows |
| Semantic canonicalization | ceiling ≤0.3–0.5% before replacement-log cost | within cap by construction | one-time model cost at packaging | **Design only** — defensible shape (logged, invertible, model-gated, major languages only), but the ceiling is below the noise floor of the other options; do not build |
| Round-2 winner (for contrast) | −26.8% global solid / bounded blocks within 5.9% of optimal | 0% | zstd decode, one-block article access | Already the design — nothing in this document displaces it |

**One-line verdict:** neither half belongs in the portal design —
the transformer loses to solid zstd at every shippable scale and
the lossy budgets buy +0.02% (at 0.5%) and +0.62% (at 2%) once
per-language integrity is enforced, because on this corpus every
transform with a real gain is one that spoils a language. The
measurements, not the ideas, are the deliverable: both ideas were
testable, both were tested, and the lossless bounded-solid design
survives contact with both.

Decision stays **open**. The numbers above are the price list;
nothing in this document is adopted.
