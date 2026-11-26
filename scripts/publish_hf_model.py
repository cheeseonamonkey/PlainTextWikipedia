#!/usr/bin/env python3
"""Publish the trained fastText model to a Hugging Face Model Hub repo.

Each language build trains one CBOW fastText model on the shared stemmed
vocabulary. This publishes ``model.bin`` + ``training.json`` to a Model Hub
repo (``ffatty/plaintext-wikipedia-fasttext-<slug>``) with a model card that
links back to the dataset. The upload is verified by re-downloading and
comparing SHA256 before success is claimed.

Expects a folder containing ``model.bin`` and ``training.json``. If
``corpus-profile.json`` and ``manifest.json`` are also present, they enrich the
card (vocabulary size, document count); they are optional.
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import yaml
from huggingface_hub import CommitOperationAdd, HfApi, hf_hub_download

from scripts.bundle_artifacts import file_metadata
from scripts.wiki_metadata import resolve_language

MODEL_FILES = ("model.bin", "training.json")


def retry(label, callback, attempts=5):
    for attempt in range(attempts):
        try:
            return callback()
        except Exception as exc:
            status = getattr(getattr(exc, "response", None), "status_code", None)
            retryable = not isinstance(exc, (ValueError, TypeError)) and (
                status is None or status == 429 or status >= 500)
            if not retryable or attempt == attempts - 1:
                raise
            delay = min(120, 10 * 2 ** attempt)
            print(f"Retrying {label} in {delay}s: {type(exc).__name__}", flush=True)
            time.sleep(delay)


def model_repo(dataset_repo: str) -> str:
    """Map ffatty/plaintext-wikipedia-full-<slug> -> ffatty/plaintext-wikipedia-fasttext-<slug>."""
    if not dataset_repo.startswith("ffatty/plaintext-wikipedia-full-"):
        raise ValueError(f"Unexpected dataset repo: {dataset_repo}")
    slug = dataset_repo[len("ffatty/plaintext-wikipedia-full-"):]
    return f"ffatty/plaintext-wikipedia-fasttext-{slug}"


def build_card(language_name: str, code: str, folder: Path, dataset_repo: str) -> str:
    training = json.loads((folder / "training.json").read_text(encoding="utf-8"))
    dim = training.get("dim", 180)
    vocab = training.get("vocabulary_size") or None
    documents = None
    if (folder / "manifest.json").is_file():
        manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
        documents = manifest.get("documents")
    if vocab is None and (folder / "corpus-profile.json").is_file():
        profile = json.loads((folder / "corpus-profile.json").read_text(encoding="utf-8"))
        vocab = profile.get("vocabulary_size") or len(profile.get("vocabulary", []))
    metadata = {
        "language": [code],
        "license": "cc-by-sa-4.0",
        "pretty_name": f"PlainTextWikipedia fastText ({language_name})",
        "tags": ["wikipedia", "fasttext", "embeddings", "cbow", "research-corpus"],
    }
    lines = [
        f"# PlainTextWikipedia fastText — {language_name}\n",
        f"CBOW fastText model trained on {language_name} Wikipedia. {dim} dimensions, "
        f"one epoch, {vocab or '12,000'} stemmed vocabulary terms, no subword buckets.\n",
        "Vectors use the same NFKC/casefold normalization, stopword filtering, and "
        "Snowball stemming as the dataset's lexical pipeline.\n",
    ]
    if documents:
        lines.append(f"Trained on **{documents:,} articles**.\n")
    lines.append(
        f"**Companion dataset:** https://huggingface.co/datasets/{dataset_repo}\n"
        "**Source/methodology:** https://github.com/cheeseonamonkey/PlainTextWikipedia\n"
    )
    lines.append(
        "## Usage\n\n```python\n"
        "import fasttext\n"
        "model = fasttext.load_model('model.bin')\n"
        "# Input must be normalized and stemmed with the build's lexical pipeline.\n"
        "vec = model.get_word_vector('stemmed_token')\n"
        "```\n"
    )
    front = "---\n" + yaml.safe_dump(metadata, sort_keys=False, allow_unicode=True) + "---\n"
    return front + "".join(lines)


def publish_model(api: HfApi, dataset_repo: str, code: str, language_name: str,
                  folder: Path) -> None:
    for name in MODEL_FILES:
        path = folder / name
        if not path.is_file():
            raise ValueError(f"Missing model file: {path}")
    repo = model_repo(dataset_repo)
    api.create_repo(repo_id=repo, repo_type="model", exist_ok=True)
    card = build_card(language_name, code, folder, dataset_repo)
    operations = [CommitOperationAdd(path_in_repo=name,
                                     path_or_fileobj=str(folder / name))
                  for name in MODEL_FILES]
    operations.append(CommitOperationAdd(path_in_repo="README.md",
                                         path_or_fileobj=card.encode("utf-8")))
    retry("HF model commit", lambda: api.create_commit(
        repo_id=repo, repo_type="model", operations=operations,
        commit_message=f"Publish fastText model for {code}"))
    revision = api.repo_info(repo, repo_type="model").sha
    if not revision:
        raise RuntimeError("Cannot verify HF model publication without a revision")
    for name in MODEL_FILES:
        remote = Path(retry(f"verify {name}", lambda n=name: hf_hub_download(
            repo, n, repo_type="model", revision=revision, token=api.token)))
        if file_metadata(remote)["sha256"] != file_metadata(folder / name)["sha256"]:
            raise ValueError(f"HF model upload verification failed: {name}")
    print(f"HF MODEL PUBLISHED https://huggingface.co/{repo} @ {revision[:12]}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--language", required=True)
    parser.add_argument("--folder", type=Path, default=Path("."))
    args = parser.parse_args()
    repo, project, code = resolve_language(args.language)
    catalog = json.loads((Path(__file__).resolve().parents[1]
                          / "config/additional-languages.json")
                         .read_text(encoding="utf-8"))["languages"]
    name = next((item["name"] for item in catalog
                 if item["project"].removesuffix("wiki") == code),
                project.removesuffix("wiki").title())
    api = HfApi(token=os.getenv("HF_TOKEN") or None)
    publish_model(api, repo, code, name, args.folder)


if __name__ == "__main__":
    main()
