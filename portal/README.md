# Plain Text Wikipedia — Portal (consolidated skeleton)

A single-page portal for all **218 Plain Text Wikipedia language editions**,
linking every edition across Hugging Face, Kaggle and Zenodo, with client-side
composing across language, article, format/source, operations and
normalization.

This is the **consolidated skeleton** of the portal: instead of 218
per-language folders, everything lives in a handful of merged files.

| File | What it is |
|---|---|
| `index.html` | The whole portal. Language pages are rendered in the browser at `#/lang/<key>` from the merged registry; the compose panel (language / article / format-source / operations / normalization) and multi-source download live here too. |
| `live.js` | Client-side live enrichment (Hugging Face + Zenodo APIs), polite fetching (concurrency cap, 429/503 backoff, conditional requests), the multi-source range fetcher and the content-addressed cache. No API keys in the page — keys are server-side only (CI secrets), by design. |
| `registry.json` | All 218 languages: every link (HF, Kaggle, every Zenodo DOI — arrays preserved; Simple English has two Zenodo records), download stats, license, plus a per-language manifest summary (status, formats, total size, file/chunk counts). |
| `manifests.json` | The full per-language data manifests, merged and keyed by language: per-file sizes, formats, chunking (files >90 MiB split into <90 MiB chunks), per-file `sources` maps and sha256 where verified or published. Planned entries honestly carry `sha256: null` — nothing is invented. |
| `POOL-DESIGN.md` | Storage/compression design record: measured block-pool, solid-block, charset-grouping and backend-vs-delivery experiments. |
| `TRANSFORMER-LOSSY.md` | Measured transformer-compression and lossy-normalization experiments, and why the stored dataset stays lossless. |

## What is NOT here

- **No dataset chunks.** The ~3,006 chunk files the manifests describe
  (2,953 planned + Portuguese's 53, packaged and hash-verified locally) are
  not stored in this skeleton. Manifests describe them and link their
  upstream sources (HF / Kaggle / Zenodo); the compose panel's generated
  Python fetches and reassembles from there.
- **The dataset of record stays lossless and pure.** Normalization levels
  in the compose panel are a user-chosen, download-time derived edition
  only — applied by the generated snippet against the pure downloaded
  text, never baked into stored data.

## Numbers

- 218 languages · 211 with all three links (HF + Kaggle + Zenodo), 6 with
  two, 1 with one · 215 Zenodo DOIs total
- Fleet described by the manifests: ~262 GiB across 2,714 files,
  3,006 chunks at the 90 MiB threshold
- Measured text compression for the recommended storage shape
  (per-language solid zstd-19 blocks, ~90 MiB): ~4–5 : 1 on raw text;
  Parquet editions are stored as-is (already compressed)

## Workflows

- `.github/workflows/pages.yml` — deploys this portal to GitHub Pages
  (stages only the files in this folder; dataset data never enters the
  Pages artifact).
- `.github/workflows/package.yml` — manual-only packaging runs in CI
  (bulk fetching belongs in CI, not on a local machine). Provider tokens
  are referenced by secret name only (`HF_TOKEN`, Kaggle, 
  `ZENODO_ACCESS_TOKEN`) and each provider block skips cleanly when its
  secret is unset.
