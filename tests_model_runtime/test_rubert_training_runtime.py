"""Actual tiny BERT training/save/reload tests; no remote or RuBERT weights."""

import hashlib
import importlib.util
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

if (
    importlib.util.find_spec("torch") is None
    or importlib.util.find_spec("transformers") is None
):
    raise unittest.SkipTest("Requires an existing torch/Transformers environment")

import torch
from transformers import (
    AutoModelForSequenceClassification,
    BertConfig,
    BertModel,
    BertTokenizerFast,
)

from core import rubert_rehearsal

FIXTURE = Path(__file__).resolve().parents[1] / "data/rubert_rehearsal.jsonl"


class RuBertRuntimeTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)
        self.model_path = self.root / "source-model"
        self.model_path.mkdir()
        vocab = [
            "[PAD]",
            "[UNK]",
            "[CLS]",
            "[SEP]",
            "[MASK]",
            ".",
            ",",
            "лифт",
            "крыша",
        ]
        (self.model_path / "vocab.txt").write_text(
            "\n".join(vocab) + "\n", encoding="utf-8"
        )
        BertTokenizerFast(
            vocab_file=str(self.model_path / "vocab.txt")
        ).save_pretrained(self.model_path)
        torch.manual_seed(7)
        base = BertModel(
            BertConfig(
                vocab_size=len(vocab),
                hidden_size=8,
                num_hidden_layers=1,
                num_attention_heads=2,
                intermediate_size=16,
                max_position_embeddings=128,
            )
        )
        self.backbone_before = (
            base.encoder.layer[0].attention.self.query.weight.detach().clone()
        )
        base.save_pretrained(self.model_path, safe_serialization=True)
        self.source_hash = hashlib.sha256(
            (self.model_path / "model.safetensors").read_bytes()
        ).hexdigest()
        self.output = self.root / "run"

    def run_training(self, **options):
        return rubert_rehearsal.run_rehearsal(
            FIXTURE,
            self.model_path,
            self.output,
            steps=2,
            threads=1,
            **options,
        )

    def test_real_training_updates_backbone_and_roundtrips_checkpoint(self):
        report = self.run_training()
        self.assertEqual(report["training"]["optimizer_steps"], 2)
        self.assertTrue(report["checks"]["finite_losses"])
        self.assertTrue(report["checks"]["nonzero_backbone_gradient"])
        self.assertTrue(report["checks"]["probe_changed_after_training"])
        self.assertTrue(report["checks"]["reload_matches"])
        self.assertLessEqual(report["checks"]["max_abs_reload_logit_difference"], 1e-6)
        self.assertEqual(report["data"]["reviewed_records"], 0)
        self.assertEqual(report["data"]["records"], 18)
        self.assertEqual(report["model"]["device"], "cpu")
        self.assertEqual(
            report["model"]["trainable_parameters"], report["model"]["parameters"]
        )
        self.assertEqual(report["label_order"], rubert_rehearsal.LABELS)
        self.assertEqual(json.loads((self.output / "report.json").read_text()), report)
        self.assertEqual(
            report["input_sha256"], hashlib.sha256(FIXTURE.read_bytes()).hexdigest()
        )
        checkpoint = self.output / "checkpoint"
        restored = AutoModelForSequenceClassification.from_pretrained(
            str(checkpoint), local_files_only=True
        )
        self.assertEqual(restored.config.problem_type, "multi_label_classification")
        self.assertEqual(restored.config.num_labels, 6)
        self.assertEqual(
            restored.config.label2id,
            {label: i for i, label in enumerate(rubert_rehearsal.LABELS)},
        )
        self.assertFalse(
            torch.equal(
                self.backbone_before,
                restored.bert.encoder.layer[0].attention.self.query.weight,
            )
        )
        self.assertEqual(
            hashlib.sha256(
                (self.model_path / "model.safetensors").read_bytes()
            ).hexdigest(),
            self.source_hash,
        )
        self.assertFalse(any(self.root.glob(".housing-rubert-*")))
        del restored

    def test_long_input_rejected_without_any_run_directory(self):
        with self.assertRaisesRegex(ValueError, "no silent truncation"):
            self.run_training(max_tokens=4)
        self.assertFalse(self.output.exists())

    def test_reload_mismatch_rejects_and_cleans_staging(self):
        real_probe = rubert_rehearsal._probe_logits
        calls = 0

        def changed_reload(*args):
            nonlocal calls
            calls += 1
            logits = real_probe(*args)
            return logits + 1.0 if calls == 3 else logits

        with (
            patch("core.rubert_rehearsal._probe_logits", new=changed_reload),
            self.assertRaisesRegex(ValueError, "do not match"),
        ):
            self.run_training()
        self.assertFalse(self.output.exists())
        self.assertFalse(any(self.root.glob(".housing-rubert-*")))

    def test_missing_backbone_is_not_silently_random_initialized(self):
        # Build corrupt test weights in memory; do not overwrite a mapped safetensors file.
        config = BertConfig.from_pretrained(str(self.model_path), local_files_only=True)
        base = BertModel(config)
        state = base.state_dict()
        del state["encoder.layer.0.attention.self.query.weight"]
        base.save_pretrained(self.model_path, state_dict=state, safe_serialization=True)
        with self.assertRaisesRegex(ValueError, "incomplete pretrained backbone"):
            self.run_training()
        self.assertFalse(self.output.exists())
