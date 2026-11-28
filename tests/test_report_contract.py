"""Cross-module report invariants for integration consumers, without real LLM calls."""

import json
import unittest
from pathlib import Path

from core.pipeline import analyze


class ReportContractTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        fixture = Path(__file__).resolve().parents[1] / "data/demo_complaints.json"
        cls.data = json.loads(fixture.read_text(encoding="utf-8"))
        cls.report = analyze(cls.data)

    def test_every_source_record_survives(self):
        source_ids = {c["id"] for c in self.data["complaints"]}
        output_ids = [c["id"] for c in self.report["complaints"]]
        self.assertEqual(len(output_ids), len(set(output_ids)))
        self.assertEqual(set(output_ids), source_ids)

    def test_all_report_references_exist(self):
        records = {c["id"]: c for c in self.report["complaints"]}
        incidents = {i["id"]: i for i in self.report["incidents"]}
        buildings = {b["id"] for b in self.data["buildings"]}
        for record in records.values():
            self.assertTrue(set(record["incident_ids"]) <= incidents.keys())
            if record["duplicate_of"]:
                self.assertIn(record["duplicate_of"], records)
                self.assertNotEqual(record["id"], record["duplicate_of"])
        for incident in incidents.values():
            self.assertIn(incident["building_id"], buildings)
            self.assertTrue(set(incident["related_incident_ids"]) <= incidents.keys())
            self.assertNotIn(incident["id"], incident["related_incident_ids"])
            for identifier in (
                incident["complaint_ids"] + incident["resolution_report_ids"]
            ):
                self.assertIn(identifier, records)
                self.assertIn(incident["id"], records[identifier]["incident_ids"])
                self.assertEqual(
                    records[identifier]["address"]["building_id"],
                    incident["building_id"],
                )

    def test_unresolved_address_never_gets_incident(self):
        for record in self.report["complaints"]:
            if record["address"]["building_id"] is None:
                self.assertEqual(record["incident_ids"], [])

    def test_text_repeat_is_not_added_to_incident_counter(self):
        repeated = {c["id"] for c in self.report["complaints"] if c["duplicate_of"]}
        for incident in self.report["incidents"]:
            self.assertTrue(repeated.isdisjoint(incident["complaint_ids"]))
            self.assertEqual(
                incident["nonduplicate_report_count"],
                len(set(incident["complaint_ids"])),
            )

    def test_proposals_are_not_official_inspection_decisions(self):
        for incident in self.report["incidents"]:
            self.assertTrue(incident["requires_review"])
            self.assertIn(
                incident["status"], ("proposed_active", "resolution_reported")
            )

    def test_evidence_remains_verbatim(self):
        for record in self.report["complaints"]:
            for fact in record["facts"]:
                for evidence in fact["evidence"]:
                    self.assertIn(evidence["quote"], record["text"])

    def test_building_counts_unique_records_across_categories(self):
        data = {
            "buildings": [{"id": "B1", "address": "Тестовый дом"}],
            "complaints": [
                {
                    "id": "C1",
                    "text": "Нет отопления; лифт сломан.",
                    "received_at": "2026-11-01T10:00:00Z",
                    "building_id": "B1",
                }
            ],
        }
        report = analyze(data)
        building = report["buildings"][0]
        self.assertEqual(building["active_proposal_count"], 2)
        self.assertEqual(building["active_nonduplicate_report_count"], 1)
        self.assertEqual(
            {i["category"] for i in report["incidents"]}, {"heating", "elevator"}
        )

    def test_demo_building_counter_matches_unique_signal_evidence(self):
        for building in self.report["buildings"]:
            unique = {
                identifier
                for signal in building["signals"]
                for identifier in signal["evidence_complaint_ids"]
            }
            self.assertEqual(building["active_nonduplicate_report_count"], len(unique))
