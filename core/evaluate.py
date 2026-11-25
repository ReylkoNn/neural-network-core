"""Small demo regression measurements, not estimates of real-world accuracy."""


def evaluate(data, report):
    expected = data.get("expectations", {})
    records = {r["id"]: r for r in report["complaints"]}
    checks = []
    for identifier, exp in expected.get("complaints", {}).items():
        r = records[identifier]
        actual = {
            "building_id": r["address"]["building_id"],
            "duplicate_of": r["duplicate_of"],
            "categories": sorted(f["category"] for f in r["facts"]),
            "states": {f["category"]: f["state"] for f in r["facts"]},
        }
        for field, value in exp.items():
            checks.append(
                {
                    "id": identifier,
                    "field": field,
                    "expected": value,
                    "actual": actual[field],
                    "passed": actual[field] == value,
                }
            )
    tp = fp = fn = 0
    for pair in expected.get("pairs", []):
        left, right = records[pair["a"]], records[pair["b"]]
        by_id = {i["id"]: i for i in report["incidents"]}
        linked = any(
            by_id[i]["category"] == pair["category"]
            for i in set(left["incident_ids"]) & set(right["incident_ids"])
        )
        truth = pair["same_incident"]
        tp += linked and truth
        fp += linked and not truth
        fn += not linked and truth
        checks.append(
            {
                "pair": [pair["a"], pair["b"]],
                "expected": truth,
                "actual": linked,
                "passed": linked == truth,
            }
        )
    if not checks:
        raise ValueError("no evaluation expectations in input")
    return {
        "scope": "Synthetic development fixture only; not a held-out benchmark",
        "checks": len(checks),
        "passed": sum(c["passed"] for c in checks),
        "failed": [c for c in checks if not c["passed"]],
        "pair_counts": {"tp": tp, "fp": fp, "fn": fn},
        "pair_precision": tp / (tp + fp) if tp + fp else None,
        "pair_recall": tp / (tp + fn) if tp + fn else None,
    }
