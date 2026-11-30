"""Mechanical training contract; no ML dependencies or model downloads."""

import hashlib
import json
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path
from unittest.mock import patch

from core.models import CATEGORIES
from core.rubert_rehearsal import (
    LABELS,
    category_targets,
    check_paths,
    load_rehearsal_data,
    main,
    validate_options,
)

ROOT = Path(__file__).resolve().parents[1]
FIXTURE = ROOT / "data/rubert_rehearsal.jsonl"


def row(key="A", **changes):
    return {
        "id": key,
        "text": "Холодные батареи.",
        "group_id": "heating-01",
        "categories": ["heating"],
        "reviewed": False,
        "reviewer": None,
        "source": "synthetic",
        **changes,
    }


class RehearsalDataTests(unittest.TestCase):
    def read_rows(self, rows):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "annotations.jsonl"
            raw = "".join(
                json.dumps(item, ensure_ascii=False) + "\n" for item in rows
            ).encode()
            path.write_bytes(raw)
            result = load_rehearsal_data(path)
            self.assertEqual(path.read_bytes(), raw)
            self.assertEqual(result[1], hashlib.sha256(raw).hexdigest())
            return result[0]

    def test_synthetic_drafts_are_not_marked_as_human_reviewed(self):
        rows = self.read_rows([row()])
        self.assertFalse(rows[0]["reviewed"])
        self.assertIsNone(rows[0]["reviewer"])

    def test_real_or_declared_deidentified_data_rejected(self):
        with self.assertRaisesRegex(ValueError, "synthetic"):
            self.read_rows([row(source="deidentified")])

    def test_unlabeled_is_not_a_negative_example(self):
        with self.assertRaisesRegex(ValueError, "categories"):
            self.read_rows([row(categories=None)])
        self.assertEqual(self.read_rows([row(categories=[])])[0]["categories"], [])

    def test_shared_contract_rejects_unknown_label(self):
        with self.assertRaises(ValueError):
            self.read_rows([row(categories=["made_up"])])

    def test_bounded_input_rejects_instead_of_truncating(self):
        with self.assertRaisesRegex(ValueError, "32"):
            self.read_rows([row(str(i)) for i in range(33)])

    def test_empty_input_rejected(self):
        with self.assertRaises(ValueError):
            self.read_rows([])

    def test_fixture_covers_six_categories_multi_label_and_negatives(self):
        rows, digest = load_rehearsal_data(FIXTURE)
        self.assertEqual(len(rows), 18)
        self.assertEqual(
            {label for item in rows for label in item["categories"]}, CATEGORIES
        )
        self.assertTrue(any(len(item["categories"]) > 1 for item in rows))
        self.assertEqual(sum(item["categories"] == [] for item in rows), 3)
        self.assertTrue(
            all(not item["reviewed"] and item["reviewer"] is None for item in rows)
        )
        self.assertEqual(digest, hashlib.sha256(FIXTURE.read_bytes()).hexdigest())

    def test_multi_hot_order_uses_shared_labels_not_one_class(self):
        self.assertEqual(LABELS, sorted(CATEGORIES))
        vectors = category_targets(
            [row(categories=["heating", "roof_leak"]), row(categories=[])]
        )
        self.assertEqual(
            vectors[0], [float(label in {"heating", "roof_leak"}) for label in LABELS]
        )
        self.assertEqual(vectors[1], [0.0] * 6)


class RehearsalSafetyTests(unittest.TestCase):
    def test_option_bounds(self):
        defaults = {
            "steps": 3,
            "batch_size": 2,
            "max_tokens": 64,
            "seed": 42,
            "threads": 4,
        }
        validate_options(**defaults)
        for change in (
            {"steps": 0},
            {"steps": 21},
            {"steps": True},
            {"batch_size": 0},
            {"batch_size": 9},
            {"max_tokens": 0},
            {"max_tokens": 129},
            {"threads": 0},
            {"threads": 9},
            {"seed": -1},
            {"seed": 1.5},
        ):
            with self.subTest(change=change), self.assertRaises(ValueError):
                validate_options(**{**defaults, **change})

    def test_local_model_files_required(self):
        with (
            tempfile.TemporaryDirectory() as directory,
            self.assertRaisesRegex(ValueError, "local model file"),
        ):
            check_paths(Path(directory) / "missing", Path(directory) / "run")

    def test_existing_output_rejected_and_preserved(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "run"
            output.mkdir()
            marker = output / "keep.txt"
            marker.write_text("keep")
            with self.assertRaisesRegex(ValueError, "exists"):
                check_paths(Path(directory) / "missing", output)
            self.assertEqual(marker.read_text(), "keep")

    def test_output_inside_source_model_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            model = Path(directory) / "model"
            model.mkdir()
            with self.assertRaisesRegex(ValueError, "inside"):
                check_paths(model, model / "new-run")


class RehearsalCliTests(unittest.TestCase):
    def args(self, directory):
        return [
            "--mechanics-only",
            "--input",
            str(FIXTURE),
            "--model-path",
            "unused",
            "--output-dir",
            str(Path(directory) / "run"),
        ]

    def test_explicit_mechanics_flag_required(self):
        with redirect_stderr(StringIO()), self.assertRaises(SystemExit) as caught:
            main(
                [
                    "--input",
                    str(FIXTURE),
                    "--model-path",
                    "unused",
                    "--output-dir",
                    "unused",
                ]
            )
        self.assertEqual(caught.exception.code, 2)

    def test_failure_has_no_fallback_or_success_file(self):
        with tempfile.TemporaryDirectory() as directory:
            with (
                patch(
                    "core.rubert_rehearsal.run_rehearsal",
                    side_effect=RuntimeError("failure"),
                ),
                redirect_stderr(StringIO()),
            ):
                self.assertEqual(main(self.args(directory)), 2)
            self.assertFalse((Path(directory) / "run").exists())

    def test_success_calls_only_separate_experiment(self):
        report = {
            "checks": {"reload_matches": True},
            "training": {"optimizer_steps": 3},
        }
        with tempfile.TemporaryDirectory() as directory:
            with (
                patch(
                    "core.rubert_rehearsal.run_rehearsal", return_value=report
                ) as run,
                redirect_stdout(StringIO()) as out,
            ):
                self.assertEqual(main(self.args(directory)), 0)
            self.assertTrue(json.loads(out.getvalue())["checks"]["reload_matches"])
            self.assertEqual(
                run.call_args.kwargs,
                {
                    "steps": 3,
                    "batch_size": 2,
                    "max_tokens": 64,
                    "seed": 42,
                    "threads": 4,
                },
            )
