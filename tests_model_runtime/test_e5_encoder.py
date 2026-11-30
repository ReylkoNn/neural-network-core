"""Public Transformers/torch smoke tests with a tiny random BERT, no downloads.

Run separately in the existing ML environment. These are not real E5 quality tests.
"""

import importlib.util
import tempfile
import unittest
from pathlib import Path

if (
    importlib.util.find_spec("torch") is None
    or importlib.util.find_spec("transformers") is None
):
    raise unittest.SkipTest("Requires an existing torch/Transformers environment")

import torch
from transformers import BertConfig, BertModel, BertTokenizerFast

from core.semantic_search import E5Encoder


class E5EncoderRuntimeTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.path = Path(self.directory.name)
        vocab = [
            "[PAD]",
            "[UNK]",
            "[CLS]",
            "[SEP]",
            "[MASK]",
            "query",
            ":",
            "roof",
            "leak",
            "cold",
            "water",
        ]
        (self.path / "vocab.txt").write_text("\n".join(vocab) + "\n", encoding="utf-8")
        tokenizer = BertTokenizerFast(vocab_file=str(self.path / "vocab.txt"))
        tokenizer.save_pretrained(self.path)
        torch.manual_seed(7)
        model = BertModel(
            BertConfig(
                vocab_size=len(vocab),
                hidden_size=8,
                num_hidden_layers=1,
                num_attention_heads=2,
                intermediate_size=16,
                max_position_embeddings=64,
                hidden_dropout_prob=0.0,
                attention_probs_dropout_prob=0.0,
            )
        )
        model.save_pretrained(self.path, safe_serialization=True)

    def test_pooling_prefix_padding_and_batch_invariance(self):
        engine = E5Encoder(self.path, batch_size=2, max_tokens=32)
        texts = ["roof", "cold water roof leak"]
        actual = torch.tensor(engine.encode(texts))
        expected = []
        for text in texts:
            tokens = engine.tokenizer("query: " + text, return_tensors="pt")
            with torch.inference_mode():
                # Single unpadded sequence provides an independent mean-pooling reference.
                hidden = engine.model(**tokens).last_hidden_state.mean(dim=1)
                expected.append(torch.nn.functional.normalize(hidden, p=2, dim=1)[0])
        torch.testing.assert_close(actual, torch.stack(expected), atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(actual.norm(dim=1), torch.ones(2))
        engine.batch_size = 1
        torch.testing.assert_close(
            torch.tensor(engine.encode(texts)), actual, atol=1e-5, rtol=1e-5
        )
        self.assertEqual(engine.info["device"], "cpu")
        self.assertFalse(engine.model.training)
        self.assertTrue(
            all(not param.requires_grad for param in engine.model.parameters())
        )

    def test_over_budget_and_empty_text_are_rejected(self):
        engine = E5Encoder(self.path, max_tokens=4)
        with self.assertRaisesRegex(ValueError, "no silent truncation"):
            engine.encode(["roof leak roof leak"])
        with self.assertRaises(ValueError):
            engine.encode([""])
