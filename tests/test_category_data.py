"""Category annotation preparation has no torch or model dependency."""

import copy
import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from core.category_data import (
    annotation_templates,
    dataset_summary,
    main,
    read_annotations,
    split_records,
    validate_records,
)
from core.models import CATEGORIES, text_key

ROOT = Path(__file__).resolve().parents[1]


def record(index=0, **changes):
    value = {
        "id": f"R{index}",
        "text": f"Синтетическое обращение номер {index}",
        "group_id": f"G{index}",
        "categories": ["elevator"],
        "reviewed": True,
        "reviewer": "test-fixture",
        "source": "synthetic",
    }
    value.update(changes)
    return value


def write_lines(path, rows):
    path.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
        encoding="utf-8",
    )


class AnnotationTests(unittest.TestCase):
    def test_templates_preserve_text_but_do_not_copy_expectations_or_rule_labels(self):
        data = json.loads(
            (ROOT / "data/demo_complaints.json").read_text(encoding="utf-8")
        )
        original = copy.deepcopy(data)
        result = annotation_templates(data, "synthetic")
        self.assertEqual(data, original)
        self.assertEqual(len(result), 36)
        by_id = {row["id"]: row for row in result}
        for raw in data["complaints"]:
            row = by_id[raw["id"]]
            self.assertEqual(row["text"], raw["text"])
            self.assertIsNone(row["categories"])
            self.assertIsNone(row["group_id"])
            self.assertIsNone(row["reviewer"])
            self.assertFalse(row["reviewed"])
            self.assertNotIn("author_ref", row)
        validate_records(result)

    def test_synthetic_source_cannot_silently_relabel_real_input(self):
        data = {"buildings": [], "complaints": []}
        with self.assertRaisesRegex(ValueError, "synthetic"):
            annotation_templates(data, "synthetic")

    def test_non_object_prepare_input_rejected(self):
        for value in ([], None, "bad"):
            with self.subTest(value=value), self.assertRaises(ValueError):
                annotation_templates(value, "synthetic")

    def test_unlabeled_and_confirmed_negative_are_not_the_same(self):
        draft = record(categories=None, reviewed=False, reviewer=None, group_id=None)
        summary = dataset_summary(validate_records([draft, record(1, categories=[])]))
        self.assertEqual(summary["unlabeled_records"], 1)
        self.assertEqual(summary["reviewed_negative_records"], 1)
        self.assertFalse(summary["all_reviewed"])
        with self.assertRaisesRegex(ValueError, "reviewed"):
            validate_records([draft], require_reviewed=True)

    def test_multilabel_and_negative_records_are_valid(self):
        rows = [record(categories=["water", "elevator"]), record(1, categories=[])]
        self.assertEqual(validate_records(rows, require_reviewed=True), rows)

    def test_required_fields_and_unknown_fields(self):
        for field in record():
            row = record()
            del row[field]
            with self.subTest(field=field), self.assertRaises(ValueError):
                validate_records([row])
        with self.assertRaisesRegex(ValueError, "fields"):
            validate_records([record(categroies=[])])

    def test_invalid_values(self):
        cases = [
            {"id": " "},
            {"text": ""},
            {"text": "x" * 20001},
            {"group_id": " "},
            {"categories": "elevator"},
            {"categories": ["other"]},
            {"categories": [1]},
            {"categories": ["elevator", "elevator"]},
            {"reviewed": 1},
            {"reviewer": " "},
            {"source": "llm"},
            {"source": None},
        ]
        for change in cases:
            with self.subTest(change=change), self.assertRaises(ValueError):
                validate_records([record(**change)])

    def test_reviewed_requires_labels_reviewer_and_group(self):
        for field in ("categories", "reviewer", "group_id"):
            with self.subTest(field=field), self.assertRaises(ValueError):
                validate_records([record(**{field: None})])

    def test_duplicate_ids_rejected(self):
        with self.assertRaisesRegex(ValueError, "duplicate id"):
            validate_records([record(), record(text="Другой текст")])

    def test_normalized_repeats_cannot_have_different_groups(self):
        with self.assertRaisesRegex(ValueError, "same group"):
            validate_records(
                [record(text="Течёт крыша!"), record(1, text="  ТЕЧЕТ  крыша. ")]
            )

    def test_normalized_repeats_cannot_have_conflicting_labels(self):
        with self.assertRaisesRegex(ValueError, "conflicting categories"):
            validate_records(
                [
                    record(text="Течёт крыша", categories=["roof_leak"]),
                    record(1, text="ТЕЧЕТ КРЫША!", group_id="G0", categories=[]),
                ]
            )

    def test_repeat_label_order_does_not_matter(self):
        rows = [
            record(categories=["water", "elevator"]),
            record(
                1,
                text=record()["text"],
                group_id="G0",
                categories=["elevator", "water"],
            ),
        ]
        self.assertEqual(validate_records(rows), rows)

    def test_empty_dataset_rejected(self):
        with self.assertRaisesRegex(ValueError, "empty"):
            validate_records([])

    def test_jsonl_bom_supported_but_blank_lines_and_bad_json_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "annotations.jsonl"
            path.write_text(json.dumps(record()) + "\n", encoding="utf-8-sig")
            self.assertEqual(read_annotations(path), [record()])
            for raw in ("\n", "{}\n\n", "{broken}\n", "[]\n"):
                path.write_text(raw, encoding="utf-8")
                with self.subTest(raw=raw), self.assertRaises(ValueError):
                    read_annotations(path)

    def test_duplicate_json_field_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "bad.jsonl"
            raw = json.dumps(record())[:-1] + ', "categories": []}\n'
            path.write_text(raw, encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "duplicate field"):
                read_annotations(path)

    def test_summary_has_stable_label_order_and_counts(self):
        summary = dataset_summary(
            [record(categories=["water", "elevator"]), record(1, categories=[])]
        )
        self.assertEqual(summary["label_order"], sorted(CATEGORIES))
        self.assertEqual(summary["category_counts"]["water"], 1)
        self.assertEqual(summary["category_counts"]["waste"], 0)
        self.assertEqual(summary["reviewed_negative_records"], 1)


class SplitTests(unittest.TestCase):
    def test_repeatable_and_independent_of_input_order(self):
        rows = [record(i) for i in range(15)]
        self.assertEqual(
            split_records(rows, seed=42), split_records(list(reversed(rows)), seed=42)
        )
        self.assertNotEqual(split_records(rows, seed=42), split_records(rows, seed=43))

    def test_groups_and_repeats_do_not_cross_partitions_and_no_records_lost(self):
        rows = [record(i, group_id=f"G{i // 2}") for i in range(12)]
        rows[1]["text"] = rows[0]["text"]
        parts = split_records(rows)
        self.assertEqual(set(parts), {"train", "validation", "test"})
        ids = []
        groups = []
        texts = []
        for part in parts.values():
            self.assertTrue(part)
            ids.extend(row["id"] for row in part)
            groups.append({row["group_id"] for row in part})
            texts.append({text_key(row["text"]) for row in part})
        self.assertEqual(sorted(ids), sorted(row["id"] for row in rows))
        for i in range(3):
            for j in range(i):
                self.assertTrue(groups[i].isdisjoint(groups[j]))
                self.assertTrue(texts[i].isdisjoint(texts[j]))

    def test_unreviewed_or_too_few_groups_cannot_be_split(self):
        with self.assertRaisesRegex(ValueError, "reviewed"):
            split_records([record(i, reviewed=False) for i in range(4)])
        with self.assertRaisesRegex(ValueError, "three groups"):
            split_records([record(i, group_id="one") for i in range(4)])

    def test_invalid_fractions_and_seeds_rejected(self):
        rows = [record(i) for i in range(6)]
        for value in (-0.1, 0, 1, float("nan"), float("inf"), True):
            with self.subTest(value=value), self.assertRaises(ValueError):
                split_records(rows, validation_fraction=value)
        with self.assertRaises(ValueError):
            split_records(rows, validation_fraction=0.5, test_fraction=0.5)
        with self.assertRaises(ValueError):
            split_records(rows, seed=True)

    def test_split_does_not_mutate_input(self):
        rows = [record(i) for i in range(6)]
        original = copy.deepcopy(rows)
        split_records(rows)
        self.assertEqual(rows, original)


class AnnotationCommandTests(unittest.TestCase):
    def test_prepare_and_check_draft_without_overwrite(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "draft.jsonl"
            args = [
                "prepare",
                "--input",
                str(ROOT / "data/demo_complaints.json"),
                "--output",
                str(path),
                "--source",
                "synthetic",
            ]
            self.assertEqual(main(args), 0)
            original = path.read_bytes()
            self.assertEqual(main(args), 2)
            self.assertEqual(path.read_bytes(), original)
            self.assertEqual(main(["check", "--input", str(path)]), 0)
            self.assertEqual(main(["check", "--input", str(path), "--ready"]), 2)

    def test_split_writes_private_artifacts_and_manifest_not_input(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "reviewed.jsonl"
            write_lines(source, [record(i) for i in range(9)])
            original = source.read_bytes()
            target = Path(directory) / "split"
            args = ["split", "--input", str(source), "--output-dir", str(target)]
            self.assertEqual(main(args), 0)
            manifest = json.loads(
                (target / "manifest.json").read_text(encoding="utf-8")
            )
            self.assertEqual(manifest["label_order"], sorted(CATEGORIES))
            self.assertEqual(
                manifest["source_sha256"], hashlib.sha256(original).hexdigest()
            )
            self.assertTrue(manifest["warnings"])
            for part in ("train", "validation", "test"):
                expected = hashlib.sha256(
                    (target / f"{part}.jsonl").read_bytes()
                ).hexdigest()
                self.assertEqual(manifest["split_sha256"][part], expected)
            self.assertEqual(
                sum(
                    len(read_annotations(target / f"{part}.jsonl"))
                    for part in ("train", "validation", "test")
                ),
                9,
            )
            self.assertEqual(main(args), 2)
            self.assertEqual(source.read_bytes(), original)

    def test_failed_validation_does_not_create_output(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "bad.jsonl"
            write_lines(source, [record(reviewed=False)])
            target = Path(directory) / "split"
            self.assertEqual(
                main(["split", "--input", str(source), "--output-dir", str(target)]), 2
            )
            self.assertFalse(target.exists())

    def test_existing_empty_split_directory_is_not_replaced(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "reviewed.jsonl"
            write_lines(source, [record(i) for i in range(9)])
            target = Path(directory) / "existing"
            target.mkdir()
            self.assertEqual(
                main(["split", "--input", str(source), "--output-dir", str(target)]), 2
            )
            self.assertEqual(list(target.iterdir()), [])

    def test_partial_split_write_failure_cleans_staging(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "reviewed.jsonl"
            write_lines(source, [record(i) for i in range(9)])
            target = Path(directory) / "split"
            with patch(
                "core.category_data.save_json",
                side_effect=OSError("synthetic disk failure"),
            ):
                self.assertEqual(
                    main(
                        ["split", "--input", str(source), "--output-dir", str(target)]
                    ),
                    2,
                )
            self.assertFalse(target.exists())
            self.assertEqual(list(Path(directory).iterdir()), [source])

    def test_prepare_same_input_output_does_not_modify_source(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "source.json"
            source.write_bytes((ROOT / "data/demo_complaints.json").read_bytes())
            original = source.read_bytes()
            self.assertEqual(
                main(
                    [
                        "prepare",
                        "--input",
                        str(source),
                        "--output",
                        str(source),
                        "--source",
                        "synthetic",
                    ]
                ),
                2,
            )
            self.assertEqual(source.read_bytes(), original)
