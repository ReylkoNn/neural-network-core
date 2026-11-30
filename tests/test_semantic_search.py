"""Search contract and ranking tests, without torch, network or weights."""

import copy
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

from core.semantic_search import E5Encoder, build_report, main, rank_neighbors

ROOT = Path(__file__).resolve().parents[1]


def sample():
    return {
        "synthetic": True,
        "buildings": [
            {"id": "H1", "address": "Учебная 1"},
            {"id": "H2", "address": "Учебная 2"},
        ],
        "complaints": [
            {
                "id": "A",
                "text": "Течёт крыша.",
                "building_id": "H1",
                "received_at": "2026-11-01T10:00:00Z",
            },
            {
                "id": "B",
                "text": "Протекает кровля.",
                "building_id": "H2",
                "received_at": "2026-11-01T10:00:00Z",
            },
            {
                "id": "C",
                "text": "Не работает лифт.",
                "building_id": "H1",
                "received_at": "2026-11-01T10:00:00Z",
            },
        ],
    }


def encoder():
    fake = MagicMock()
    fake.info = {"device": "cpu", "offline": True, "prefix": "query: "}
    fake.encode.return_value = [[1.0, 0.0], [0.8, 0.6], [0.0, 1.0]]
    return fake


class RankingTests(unittest.TestCase):
    def test_cosine_rank_excludes_self(self):
        result = rank_neighbors(["A", "B", "C"], [[1, 0], [0.8, 0.6], [0, 1]], 2)
        self.assertEqual(result[0][0]["id"], "B")
        self.assertAlmostEqual(result[0][0]["score"], 0.8)
        self.assertEqual(result[0][1]["id"], "C")
        for source, neighbors in zip(("A", "B", "C"), result):
            self.assertNotIn(source, [row["id"] for row in neighbors])

    def test_duplicate_vectors_retained_with_stable_id_tie_breaking(self):
        result = rank_neighbors(["Q", "Z", "A"], [[1, 0]] * 3, 2)
        self.assertEqual([row["id"] for row in result[0]], ["A", "Z"])
        self.assertEqual(result[0][0]["score"], 1.0)

    def test_negative_cosine_is_not_removed(self):
        result = rank_neighbors(["A", "B"], [[1, 0], [-1, 0]], 5)
        self.assertEqual(result[0], [{"id": "B", "score": -1.0}])

    def test_single_record_has_no_neighbors(self):
        self.assertEqual(rank_neighbors(["A"], [[1, 0]], 3), [[]])

    def test_invalid_top_k(self):
        for k in (0, -1, True, 1.5):
            with self.subTest(k=k), self.assertRaises(ValueError):
                rank_neighbors(["A"], [[1, 0]], k)

    def test_invalid_vectors_rejected(self):
        for vectors in (
            [[0, 0]],
            [[2, 0]],
            [[float("nan"), 0]],
            [[float("inf"), 0]],
            [[True, 0]],
            [[]],
            [],
        ):
            with self.subTest(vectors=vectors), self.assertRaises(ValueError):
                rank_neighbors(["A"], vectors, 1)
        with self.assertRaises(ValueError):
            rank_neighbors(["A", "B"], [[1, 0], [1, 0, 0]], 1)

    def test_duplicate_ids_rejected(self):
        with self.assertRaises(ValueError):
            rank_neighbors(["A", "A"], [[1, 0], [1, 0]], 1)


class EncoderConfigurationTests(unittest.TestCase):
    def test_invalid_budgets_rejected_before_loading(self):
        for options in (
            {"max_tokens": 513},
            {"max_tokens": 0},
            {"batch_size": 0},
            {"batch_size": True},
        ):
            with self.subTest(options=options), self.assertRaises(ValueError):
                E5Encoder("unused", **options)

    def test_local_weights_are_required(self):
        with (
            tempfile.TemporaryDirectory() as directory,
            self.assertRaisesRegex(ValueError, "local model file missing"),
        ):
            E5Encoder(directory)


class SearchReportTests(unittest.TestCase):
    def test_report_preserves_input_and_does_not_create_incidents(self):
        data = sample()
        original = copy.deepcopy(data)
        fake = encoder()
        report = build_report(data, fake, top_k=2)
        self.assertEqual(data, original)
        fake.encode.assert_called_once_with([row["text"] for row in data["complaints"]])
        self.assertNotIn("incidents", report)
        self.assertTrue(report["warnings"])
        self.assertEqual(report["queries"][0]["id"], "A")
        self.assertEqual(report["queries"][0]["neighbors"][0]["id"], "B")
        self.assertEqual(report["queries"][0]["neighbors"][0]["building_id"], "H2")
        self.assertEqual(
            report["queries"][0]["neighbors"][0]["text"], "Протекает кровля."
        )
        self.assertEqual(report["stats"]["records"], 3)
        self.assertGreaterEqual(report["timing_seconds"]["encode"], 0)
        self.assertNotIn("probability", json.dumps(report))

    def test_only_explicit_synthetic_data_in_first_experiment(self):
        for value in (None, False, "true"):
            data = sample()
            data["synthetic"] = value
            fake = encoder()
            with (
                self.subTest(value=value),
                self.assertRaisesRegex(ValueError, "synthetic"),
            ):
                build_report(data, fake)
            fake.encode.assert_not_called()

    def test_invalid_input_rejected_before_encoding(self):
        fake = encoder()
        with self.assertRaises(ValueError):
            build_report({"synthetic": True, "buildings": [], "complaints": []}, fake)
        fake.encode.assert_not_called()

    def test_record_limit_rejects_instead_of_truncating(self):
        data = sample()
        for i in range(201):
            data["complaints"].append({**data["complaints"][0], "id": f"extra-{i}"})
        fake = encoder()
        with self.assertRaisesRegex(ValueError, "200"):
            build_report(data, fake)
        fake.encode.assert_not_called()

    def test_cli_rejects_same_input_output_without_loading_model(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "data.json"
            path.write_text(json.dumps(sample()), encoding="utf-8")
            original = path.read_bytes()
            with patch("core.semantic_search.E5Encoder") as engine:
                self.assertEqual(
                    main(
                        [
                            "--input",
                            str(path),
                            "--output",
                            str(path),
                            "--model-path",
                            directory,
                        ]
                    ),
                    2,
                )
            engine.assert_not_called()
            self.assertEqual(path.read_bytes(), original)

    def test_cli_success_saves_report_and_input_hash(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "data.json"
            output = Path(directory) / "report.json"
            source.write_text(json.dumps(sample()), encoding="utf-8")
            with patch("core.semantic_search.E5Encoder", return_value=encoder()):
                self.assertEqual(
                    main(
                        [
                            "--input",
                            str(source),
                            "--output",
                            str(output),
                            "--model-path",
                            directory,
                        ]
                    ),
                    0,
                )
            report = json.loads(output.read_text(encoding="utf-8"))
            self.assertEqual(len(report["input_sha256"]), 64)
            self.assertEqual(report["stats"]["records"], 3)

    def test_existing_output_not_overwritten(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "data.json"
            output = Path(directory) / "report.json"
            source.write_text(json.dumps(sample()), encoding="utf-8")
            output.write_text("keep", encoding="utf-8")
            with patch("core.semantic_search.E5Encoder") as engine:
                self.assertEqual(
                    main(
                        [
                            "--input",
                            str(source),
                            "--output",
                            str(output),
                            "--model-path",
                            directory,
                        ]
                    ),
                    2,
                )
            engine.assert_not_called()
            self.assertEqual(output.read_text(encoding="utf-8"), "keep")

    def test_model_failure_has_no_fallback_or_success_file(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "data.json"
            output = Path(directory) / "report.json"
            source.write_text(json.dumps(sample()), encoding="utf-8")
            with patch(
                "core.semantic_search.E5Encoder",
                side_effect=RuntimeError("synthetic failure"),
            ):
                self.assertEqual(
                    main(
                        [
                            "--input",
                            str(source),
                            "--output",
                            str(output),
                            "--model-path",
                            directory,
                        ]
                    ),
                    2,
                )
            self.assertFalse(output.exists())

    def test_probe_fixture_uses_existing_input_contract(self):
        data = json.loads((ROOT / "data/e5_probe.json").read_text(encoding="utf-8"))
        fake = encoder()
        count = len(data["complaints"])
        fake.encode.return_value = [[1.0, 0.0] for _ in range(count)]
        report = build_report(data, fake)
        self.assertEqual(report["stats"]["records"], 12)
        self.assertTrue(all(len(row["neighbors"]) == 3 for row in report["queries"]))
