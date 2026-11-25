import copy
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from core.address import resolve_building
from core.cli import main, save_json
from core.evaluate import evaluate
from core.extract import RulesExtractor, validate_extraction
from core.models import load_input
from core.pipeline import analyze

FIXTURE = Path(__file__).resolve().parents[1] / "data/demo_complaints.json"


def demo():
    return json.loads(FIXTURE.read_text(encoding="utf-8"))


def small(*texts):
    return {
        "buildings": [{"id": "B", "address": "Лесная 12", "aliases": []}],
        "complaints": [
            {
                "id": str(i),
                "text": text,
                "received_at": f"2026-11-{i + 1:02d}T10:00:00Z",
                "building_id": "B",
            }
            for i, text in enumerate(texts)
        ],
    }


class InputTests(unittest.TestCase):
    def test_reject_duplicate_id(self):
        data = small("Лифт сломан", "Лифт сломан")
        data["complaints"][1]["id"] = "0"
        with self.assertRaisesRegex(ValueError, "duplicate complaint"):
            analyze(data)

    def test_reject_naive_date(self):
        data = small("Лифт сломан")
        data["complaints"][0]["received_at"] = "2026-11-01T00:00:00"
        with self.assertRaisesRegex(ValueError, "timezone"):
            analyze(data)

    def test_reject_unknown_building(self):
        data = small("Лифт сломан")
        data["complaints"][0]["building_id"] = "unknown"
        with self.assertRaisesRegex(ValueError, "unknown explicit"):
            analyze(data)

    def test_duplicate_building_ids(self):
        data = small("Лифт сломан")
        data["buildings"] *= 2
        with self.assertRaisesRegex(ValueError, "duplicate building"):
            analyze(data)

    def test_empty_input(self):
        self.assertEqual(analyze({"buildings": [], "complaints": []})["incidents"], [])

    def test_window_validation(self):
        for value in (0, -1, True, 366, "7"):
            with self.subTest(value=value), self.assertRaises(ValueError):
                analyze(small("Лифт"), window_days=value)


class ScenarioTests(unittest.TestCase):
    def test_demo_expectations(self):
        data = demo()
        result = evaluate(data, analyze(data))
        self.assertEqual(result["failed"], [])
        self.assertGreater(result["checks"], 50)

    def test_deterministic_and_does_not_mutate(self):
        data = demo()
        original = copy.deepcopy(data)
        result = analyze(data)
        self.assertEqual(data, original)
        data["complaints"].reverse()
        self.assertEqual(result, analyze(data))

    def test_multiple_entrances_unknown_does_not_merge(self):
        report = analyze(
            small("Лифт сломан, подъезд 1", "Лифт сломан, подъезд 2", "Лифт сломан")
        )
        self.assertEqual(len(report["incidents"]), 3)
        self.assertIn(
            "multiple_candidate_incidents_no_auto_merge",
            report["complaints"][2]["review_reasons"],
        )

    def test_author_not_equal_report_count(self):
        data = small("Лифт сломан", "Лифт всё ещё сломан")
        for c in data["complaints"]:
            c["author_ref"] = "same-person-token"
        incident = analyze(data)["incidents"][0]
        self.assertEqual(incident["nonduplicate_report_count"], 2)
        self.assertEqual(incident["distinct_known_author_refs"], 1)

    def test_unknown_authors_not_claimed_independent(self):
        incident = analyze(small("Лифт сломан", "Лифт всё ещё сломан"))["incidents"][0]
        self.assertEqual(incident["distinct_known_author_refs"], 0)

    def test_exact_text_repeat_window(self):
        data = small("Лифт сломан", "Лифт сломан", "Лифт сломан")
        data["complaints"][2]["received_at"] = "2026-11-10T10:00:00Z"
        r = analyze(data)
        self.assertEqual(r["complaints"][1]["duplicate_of"], "0")
        self.assertIsNone(r["complaints"][2]["duplicate_of"])

    def test_same_text_after_resolution_is_not_suppressed(self):
        r = analyze(small("Лифт сломан", "Лифт починили", "Лифт сломан"))
        self.assertIsNone(r["complaints"][2]["duplicate_of"])
        self.assertEqual(len(r["incidents"]), 2)
        self.assertEqual(r["incidents"][1]["related_incident_ids"], ["INC-0001"])

    def test_reports_after_resolution_can_join_new_proposal(self):
        r = analyze(
            small(
                "Лифт сломан", "Лифт починили", "Лифт опять сломан", "Лифт не работает"
            )
        )
        self.assertEqual(len(r["incidents"]), 2)
        self.assertEqual(r["incidents"][1]["complaint_ids"], ["2", "3"])

    def test_recent_queue_excludes_old_unresolved_proposals(self):
        data = small("Лифт сломан", "Нет отопления")
        data["complaints"][1]["received_at"] = "2026-11-20T10:00:00Z"
        r = analyze(data)
        self.assertEqual(r["buildings"][0]["active_proposal_count"], 1)
        self.assertFalse(r["incidents"][0]["within_reference_window"])

    def test_resolution_not_new_active_problem(self):
        r = analyze(small("Отопление восстановили"))
        self.assertEqual(r["incidents"][0]["status"], "resolution_reported")
        self.assertEqual(r["buildings"][0]["active_nonduplicate_report_count"], 0)

    def test_unclear_historical_not_active(self):
        r = analyze(small("Прошлой зимой не было отопления"))
        self.assertEqual(r["incidents"], [])

    def test_partial_model_failure_no_fallback(self):
        class Broken:
            name = "broken-test"

            def extract(self, text):
                raise RuntimeError("do not expose secret")

        r = analyze(small("Лифт сломан"), Broken())
        self.assertEqual(r["stats"]["extraction_errors"], 1)
        self.assertEqual(r["incidents"], [])
        self.assertNotIn("do not expose secret", json.dumps(r))

    def test_invalid_adapter_result_is_error(self):
        class Invalid:
            name = "invalid-test"

            def extract(self, text):
                return {"facts": [{"category": "imaginary"}]}

        self.assertEqual(
            analyze(small("Лифт сломан"), Invalid())["stats"]["extraction_errors"], 1
        )

    def test_actual_empty_result_not_error(self):
        class Empty:
            name = "empty-test"

            def extract(self, text):
                return {"facts": []}

        r = analyze(small("Привет"), Empty())
        self.assertEqual(r["stats"]["extraction_errors"], 0)
        self.assertEqual(r["incidents"], [])


class ExtractionTests(unittest.TestCase):
    def test_category_local_state(self):
        facts = RulesExtractor().extract("Отопление восстановили, но лифт сломан")[
            "facts"
        ]
        self.assertEqual(
            {f["category"]: f["state"] for f in facts},
            {"heating": "reported_resolved", "elevator": "ongoing"},
        )

    def test_benign_mention_is_not_active(self):
        self.assertEqual(analyze(small("Лифт работает исправно"))["incidents"], [])

    def test_negated_repair(self):
        self.assertEqual(
            RulesExtractor().extract("Лифт не починили")["facts"][0]["state"], "ongoing"
        )

    def test_quote_validation(self):
        data = RulesExtractor().extract("Лифт сломан")
        data["facts"][0]["evidence"][0]["quote"] = "ВЫДУМАНО"
        with self.assertRaises(ValueError):
            validate_extraction(data, "Лифт сломан")

    def test_both_fields_need_evidence(self):
        data = RulesExtractor().extract("Лифт сломан")
        data["facts"][0]["evidence"] = data["facts"][0]["evidence"][:1]
        with self.assertRaises(ValueError):
            validate_extraction(data, "Лифт сломан")

    def test_empty_facts_valid(self):
        self.assertEqual(validate_extraction({"facts": []}, "Привет"), {"facts": []})

    def test_duplicate_category_rejected(self):
        data = RulesExtractor().extract("Лифт сломан")
        data["facts"] *= 2
        with self.assertRaises(ValueError):
            validate_extraction(data, "Лифт сломан")


class AddressTests(unittest.TestCase):
    def match(self, text):
        data = demo()
        data["complaints"] = [
            {"id": "x", "text": text, "received_at": "2026-11-01T00:00:00Z"}
        ]
        buildings, complaints = load_input(data)
        return resolve_building(complaints[0], buildings)

    def test_no_prefix_match(self):
        for suffix in ("120", "12Б", "12/1", "12 корпус 2"):
            with self.subTest(suffix=suffix):
                self.assertIsNone(
                    self.match("Калининград, Лесная " + suffix)["building_id"]
                )

    def test_city_disambiguation(self):
        self.assertEqual(self.match("Советск, Лесная 12")["building_id"], "S12")
        self.assertIsNone(self.match("Лесная 12")["building_id"])


class CLITests(unittest.TestCase):
    def test_cli_and_preserve_on_invalid_input(self):
        with tempfile.TemporaryDirectory() as tmp:
            out, inp = Path(tmp) / "out.json", Path(tmp) / "bad.json"
            self.assertEqual(
                main(["analyze", "--input", str(FIXTURE), "--output", str(out)]), 0
            )
            previous = out.read_bytes()
            inp.write_text("{bad json", encoding="utf-8")
            self.assertEqual(
                main(["analyze", "--input", str(inp), "--output", str(out)]), 2
            )
            self.assertEqual(previous, out.read_bytes())

    def test_do_not_overwrite_input(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "input.json"
            path.write_text("{}")
            self.assertEqual(
                main(["analyze", "--input", str(path), "--output", str(path)]), 2
            )
            self.assertEqual(path.read_text(), "{}")

    def test_atomic_replace_failure_keeps_previous(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "output.json"
            path.write_text("old")
            with patch("core.cli.os.replace", side_effect=OSError("disk failure")):
                with self.assertRaises(OSError):
                    save_json(path, {"new": True})
            self.assertEqual(path.read_text(), "old")
            self.assertEqual(list(Path(tmp).iterdir()), [path])

    def test_partial_model_error_exit(self):
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch("core.cli.OpenAIExtractor") as cls,
        ):
            cls.return_value.name = "test"
            cls.return_value.extract.side_effect = ValueError("bad")
            out = Path(tmp) / "out.json"
            code = main(
                [
                    "analyze",
                    "--input",
                    str(FIXTURE),
                    "--output",
                    str(out),
                    "--extractor",
                    "openai",
                    "--model",
                    "test",
                ]
            )
            self.assertEqual(code, 2)
            self.assertEqual(
                json.loads(out.read_text())["stats"]["extraction_errors"], 36
            )

    def test_evaluation_needs_expectations(self):
        with self.assertRaisesRegex(ValueError, "no evaluation"):
            evaluate(small("Лифт сломан"), analyze(small("Лифт сломан")))
