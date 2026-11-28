"""Deterministic, conservative *proposals* of incidents, never verified events."""

import re
from datetime import timedelta

from . import __version__
from .address import resolve_building
from .extract import ExtractionError, RulesExtractor, validate_extraction
from .models import load_input, text_key


def location(text):
    match = re.search(
        r"(?:подъезд\s*№?\s*(\d+)|(\d+)[- ]*(?:й|м|го)?\s*подъезд)", text, re.I
    )
    return (match.group(1) or match.group(2)) if match else None


def analyze(data, extractor=None, window_days=7):
    if (
        isinstance(window_days, bool)
        or not isinstance(window_days, int)
        or not 1 <= window_days <= 365
    ):
        raise ValueError("window_days must be an integer in 1..365")
    buildings, complaints = load_input(data)
    extractor = extractor or RulesExtractor()
    records, incidents = [], []
    exact_seen = {}
    window = timedelta(days=window_days)
    for complaint in complaints:
        address = resolve_building(complaint, buildings)
        record = {
            "id": complaint.id,
            "received_at": complaint.received_at,
            "text": complaint.text,
            "address": address,
            "extraction_status": "ok",
            "facts": [],
            "duplicate_of": None,
            "incident_ids": [],
            "review_reasons": [],
            "entrance": location(complaint.text),
        }
        records.append(record)
        try:
            record["facts"] = validate_extraction(
                extractor.extract(complaint.text), complaint.text
            )["facts"]
        except Exception as exc:
            record["extraction_error"] = (
                exc.detail
                if isinstance(exc, ExtractionError)
                else {
                    "stage": "extractor",
                    "code": "unexpected_extractor_error",
                    "message": "Extractor failed; no automatic fallback",
                }
            )
            record["extraction_status"] = "error"
            record["review_reasons"].append("extraction_failed_no_automatic_fallback")
            continue
        if address["building_id"] is None:
            record["review_reasons"].append("building_requires_confirmation")
            continue
        key = (address["building_id"], text_key(complaint.text))
        previous = exact_seen.get(key)
        original_was_resolved = previous and any(
            i["id"] in previous[1]["incident_ids"]
            and i["status"] == "resolution_reported"
            for i in incidents
        )
        # Identical wording after a resolution report may be a new event, not a copy.
        if (
            previous
            and not original_was_resolved
            and complaint.time - previous[0].time <= timedelta(hours=48)
        ):
            record["duplicate_of"] = previous[0].id
            record["incident_ids"] = list(previous[1]["incident_ids"])
            record["review_reasons"].append(
                "exact_text_repeat_not_proof_of_same_author"
            )
            continue
        exact_seen[key] = (complaint, record)
        if not record["facts"]:
            record["review_reasons"].append("no_supported_category")
        for fact in record["facts"]:
            if fact["state"] == "unclear":
                record["review_reasons"].append("unclear_event_state")
                continue
            candidates = [
                i
                for i in incidents
                if i["building_id"] == address["building_id"]
                and i["category"] == fact["category"]
                and complaint.time - i["_last_time"] <= window
                and not (
                    record["entrance"]
                    and i["entrance"]
                    and record["entrance"] != i["entrance"]
                )
            ]
            # Resolution is a resident's statement, not an inspector-verified closure.
            eligible = [i for i in candidates if i["status"] == "proposed_active"]
            last_resolution = max(
                (
                    i["_last_time"]
                    for i in candidates
                    if i["status"] == "resolution_reported"
                ),
                default=None,
            )
            if last_resolution is not None:
                eligible = [i for i in eligible if i["_last_time"] > last_resolution]
            recurrence = fact["state"] == "recurrence"
            new_after_resolution = (
                fact["state"] == "ongoing"
                and last_resolution is not None
                and not eligible
            )
            if recurrence or new_after_resolution:
                eligible = []
            chosen = eligible[0] if len(eligible) == 1 else None
            if chosen is None:
                chosen = {
                    "id": f"INC-{len(incidents) + 1:04d}",
                    "building_id": address["building_id"],
                    "category": fact["category"],
                    "entrance": record["entrance"],
                    "status": "proposed_active",
                    "complaint_ids": [],
                    "resolution_report_ids": [],
                    "related_incident_ids": [i["id"] for i in candidates],
                    "first_received_at": complaint.received_at,
                    "last_received_at": complaint.received_at,
                    "link_reasons": [],
                    "requires_review": True,
                    "_authors": set(),
                    "_last_time": complaint.time,
                }
                incidents.append(chosen)
                if len(eligible) > 1:
                    record["review_reasons"].append(
                        "multiple_candidate_incidents_no_auto_merge"
                    )
                reason = "new_proposal"
                if recurrence:
                    reason = "author_reports_recurrence_not_independently_verified"
                elif new_after_resolution:
                    reason = "new_report_after_reported_resolution_check_for_recurrence"
            else:
                reason = "same_building_category_time_window_and_compatible_entrance"
            chosen["link_reasons"].append(
                {"complaint_id": complaint.id, "reason": reason}
            )
            chosen["_last_time"] = complaint.time
            chosen["last_received_at"] = complaint.received_at
            if fact["state"] == "reported_resolved":
                chosen["resolution_report_ids"].append(complaint.id)
                chosen["status"] = "resolution_reported"
            else:
                chosen["complaint_ids"].append(complaint.id)
                if complaint.author_ref:
                    chosen["_authors"].add(complaint.author_ref)
            if chosen["entrance"] is None:
                chosen["entrance"] = record["entrance"]
            record["incident_ids"].append(chosen["id"])
    reference_time = complaints[-1].time if complaints else None
    for incident in incidents:
        incident["within_reference_window"] = (
            reference_time - incident["_last_time"] <= window
        )
        incident["distinct_known_author_refs"] = len(incident.pop("_authors"))
        incident["nonduplicate_report_count"] = len(incident["complaint_ids"])
        incident.pop("_last_time")
    summaries = []
    for building in buildings:
        active = [
            i
            for i in incidents
            if i["building_id"] == building.id
            and i["status"] == "proposed_active"
            and i["within_reference_window"]
        ]
        # An inspection queue heuristic, NOT an accident probability or confirmed danger.
        # A multi-category complaint can belong to multiple proposals, but it is
        # still a single source record in the building-level report counter.
        count = len({identifier for i in active for identifier in i["complaint_ids"]})
        summaries.append(
            {
                "building_id": building.id,
                "address": building.address,
                "active_proposal_count": len(active),
                "active_nonduplicate_report_count": count,
                "signals": [
                    {
                        "incident_id": i["id"],
                        "category": i["category"],
                        "report_count": i["nonduplicate_report_count"],
                        "evidence_complaint_ids": i["complaint_ids"],
                    }
                    for i in active
                ],
            }
        )
    summaries.sort(
        key=lambda b: (-b["active_nonduplicate_report_count"], b["building_id"])
    )
    return {
        "schema_version": "0.1",
        "core_version": __version__,
        "extractor": extractor.name,
        "parameters": {
            "window_days": window_days,
            "duplicate_window_hours": 48,
            "reference_received_at": complaints[-1].received_at if complaints else None,
        },
        "warnings": [
            "Experimental incident proposals; all require review.",
            "Queue uses proposals with a recent receipt relative to latest input timestamp, not current wall clock. Counts are not danger or accident probability.",
            "Dates are receipt times, not extracted event dates. No predictive claims.",
            "Exact text repeats are not necessarily duplicates; distinct author refs are not verified people.",
        ],
        "complaints": records,
        "incidents": incidents,
        "buildings": summaries,
        "stats": {
            "input_count": len(records),
            "extraction_errors": sum(
                r["extraction_status"] == "error" for r in records
            ),
            "exact_text_repeats": sum(r["duplicate_of"] is not None for r in records),
            "unresolved_buildings": sum(
                r["address"]["building_id"] is None for r in records
            ),
        },
    }
