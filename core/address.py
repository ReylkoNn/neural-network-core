"""Conservative demo directory matching; not a general Russian geocoder."""

import re

from .models import text_key


def resolve_building(complaint, buildings):
    text = text_key(complaint.text)
    matches = []
    for building in buildings:
        for alias in (building.address, *building.aliases):
            # 12 must not match 12А, 120, 12/1 or 12 корпус 1.
            pattern = (
                r"(?<!\w)"
                + re.escape(text_key(alias))
                + r"(?![\w/\-]|\s*(?:корпус|корп\.?|строение|стр\.)\s*\d)"
            )
            for match in re.finditer(pattern, text):
                matches.append((building.id, match.start(), match.end()))
    # A city-qualified alias dominates a shorter street alias at the same location.
    maximal = [
        m
        for m in matches
        if not any(
            n[1] <= m[1] and n[2] >= m[2] and n[2] - n[1] > m[2] - m[1] for n in matches
        )
    ]
    candidates = sorted({m[0] for m in maximal})
    if complaint.building_id:
        if candidates and candidates != [complaint.building_id]:
            return {
                "building_id": None,
                "status": "conflict",
                "candidates": candidates,
                "reason": "Explicit building_id conflicts with text; manual review required",
            }
        return {
            "building_id": complaint.building_id,
            "status": "explicit",
            "candidates": candidates,
            "reason": "Trusted input building_id; not inferred by model",
        }
    if len(candidates) == 1:
        return {
            "building_id": candidates[0],
            "status": "directory_match",
            "candidates": candidates,
            "reason": "Unique alias in supplied directory; directory completeness not guaranteed",
        }
    return {
        "building_id": None,
        "status": "ambiguous" if candidates else "missing",
        "candidates": candidates,
        "reason": "Multiple directory matches"
        if candidates
        else "No exact directory alias; ask for address",
    }
