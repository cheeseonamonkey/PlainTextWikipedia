"""Unit tests for the HF Model Hub publisher (no network)."""
import json
import tempfile
import unittest
from pathlib import Path

from scripts.publish_hf_model import build_card, model_repo


class ModelRepoTests(unittest.TestCase):
    def test_repo_mapping(self):
        self.assertEqual(model_repo("ffatty/plaintext-wikipedia-full-english"),
                         "ffatty/plaintext-wikipedia-fasttext-english")
        self.assertEqual(model_repo("ffatty/plaintext-wikipedia-full-classical-chinese"),
                         "ffatty/plaintext-wikipedia-fasttext-classical-chinese")
        with self.assertRaises(ValueError):
            model_repo("ffatty/plain-text-wikipedia-simpleenglish")

    def test_card_builds_with_training_and_manifest(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            (folder / "training.json").write_text(json.dumps(
                {"dim": 180, "algorithm": "cbow", "epoch": 1}))
            (folder / "manifest.json").write_text(json.dumps({"documents": 7245301}))
            card = build_card("English", "en", folder,
                              "ffatty/plaintext-wikipedia-full-english")
            self.assertIn("---\n", card)
            self.assertIn("language:", card)
            self.assertIn("- en", card)
            self.assertIn("cc-by-sa-4.0", card)
            self.assertIn("7,245,301", card)
            self.assertIn("180 dimensions", card)
            self.assertIn("huggingface.co/datasets/ffatty/plaintext-wikipedia-full-english", card)

    def test_card_without_optional_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            (folder / "training.json").write_text(json.dumps({"dim": 64}))
            card = build_card("Toki Pona", "tok", folder,
                              "ffatty/plaintext-wikipedia-full-toki-pona")
            self.assertIn("64 dimensions", card)


if __name__ == "__main__":
    unittest.main()
