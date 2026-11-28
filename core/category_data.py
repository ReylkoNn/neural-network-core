"""Annotation files for the category experiment, independent of inference.

Uses only the standard library. Never generates gold labels from rules or LLMs.
The training format is not a replacement for the core's complaint contract.
"""

import argparse
import hashlib
import json
import math
import sys
import tempfile
from collections import Counter
from pathlib import Path

from .cli import save_json
from .models import CATEGORIES, load_input, text_key

FIELDS = {"id", "text", "group_id", "categories", "reviewed", "reviewer", "source"}
SOURCES = ("synthetic", "deidentified")
PARTS = ("train", "validation", "test")


def _nonempty(value):
    return isinstance(value, str) and bool(value.strip())


def validate_records(records, require_reviewed=False):
    """Check declared annotations; this cannot verify their truth or anonymization."""
    if not isinstance(records, list) or not records:
        raise ValueError("annotation dataset is empty or not a list")
    ids = set()
    repeats = {}
    for index, row in enumerate(records, 1):
        prefix = f"record {index}"
        if not isinstance(row, dict) or set(row) != FIELDS:
            raise ValueError(
                f"{prefix}: expected exactly these fields: {sorted(FIELDS)}"
            )
        if not _nonempty(row["id"]) or not _nonempty(row["text"]):
            raise ValueError(f"{prefix}: id and text must be non-empty strings")
        if len(row["text"]) > 20000:
            raise ValueError(f"{prefix}: text exceeds 20000 characters")
        if row["id"] in ids:
            raise ValueError(f"{prefix}: duplicate id")
        ids.add(row["id"])
        for name in ("group_id", "reviewer"):
            if row[name] is not None and not _nonempty(row[name]):
                raise ValueError(f"{prefix}: {name} must be a non-empty string or null")
        if type(row["reviewed"]) is not bool:
            raise ValueError(f"{prefix}: reviewed must be a boolean")
        if row["source"] not in SOURCES:
            raise ValueError(f"{prefix}: unsupported source")
        categories = row["categories"]
        if categories is not None:
            if not isinstance(categories, list) or any(
                not isinstance(label, str) or label not in CATEGORIES
                for label in categories
            ):
                raise ValueError(f"{prefix}: categories must be known labels or null")
            if len(categories) != len(set(categories)):
                raise ValueError(f"{prefix}: duplicate category")
        if row["reviewed"] and (
            categories is None or row["group_id"] is None or row["reviewer"] is None
        ):
            raise ValueError(
                f"{prefix}: reviewed records require categories, group_id and reviewer"
            )
        if require_reviewed and not row["reviewed"]:
            raise ValueError(f"{prefix}: all records must be reviewed")

        key = text_key(row["text"])
        previous = repeats.setdefault(key, {"group_id": None, "categories": None})
        group = row["group_id"]
        labels = set(categories) if categories is not None else None
        if group is not None:
            if previous["group_id"] is not None and group != previous["group_id"]:
                raise ValueError(f"{prefix}: normalized repeats require the same group")
            previous["group_id"] = group
        if labels is not None:
            if previous["categories"] is not None and labels != previous["categories"]:
                raise ValueError(
                    f"{prefix}: normalized repeats have conflicting categories"
                )
            previous["categories"] = labels
    return records


def annotation_templates(data, source):
    if not isinstance(data, dict):
        raise ValueError("input must be an object")
    if source not in SOURCES:
        raise ValueError("unsupported source")
    if source == "synthetic" and data.get("synthetic") is not True:
        raise ValueError("synthetic export requires synthetic: true in the input")
    _, complaints = load_input(data)
    rows = [
        {
            "id": item.id,
            "text": item.text,
            "group_id": None,
            "categories": None,
            "reviewed": False,
            "reviewer": None,
            "source": source,
        }
        for item in complaints
    ]
    return validate_records(rows)


def _unique_keys(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate JSON field")
        result[key] = value
    return result


def _parse_annotations(raw, require_reviewed=False):
    lines = raw.decode("utf-8-sig").split("\n")
    if lines[-1] == "":
        lines.pop()
    rows = []
    for index, line in enumerate(lines, 1):
        if not line.strip():
            raise ValueError(f"line {index}: blank JSONL line")
        try:
            rows.append(json.loads(line, object_pairs_hook=_unique_keys))
        except ValueError as exc:
            raise ValueError(f"line {index}: invalid JSON or duplicate field") from exc
    return validate_records(rows, require_reviewed=require_reviewed)


def read_annotations(path, require_reviewed=False):
    return _parse_annotations(Path(path).read_bytes(), require_reviewed)


def dataset_summary(records):
    validate_records(records)
    counts = Counter(label for row in records for label in (row["categories"] or []))
    normalized = Counter(text_key(row["text"]) for row in records)
    return {
        "records": len(records),
        "groups": len(
            {row["group_id"] for row in records if row["group_id"] is not None}
        ),
        "reviewed_records": sum(row["reviewed"] for row in records),
        "unlabeled_records": sum(row["categories"] is None for row in records),
        "reviewed_negative_records": sum(
            row["reviewed"] and row["categories"] == [] for row in records
        ),
        "normalized_repeat_records": sum(count - 1 for count in normalized.values()),
        "all_reviewed": all(row["reviewed"] for row in records),
        "label_order": sorted(CATEGORIES),
        "category_counts": {label: counts[label] for label in sorted(CATEGORIES)},
        "sources": dict(sorted(Counter(row["source"] for row in records).items())),
    }


def split_records(records, seed=42, validation_fraction=0.15, test_fraction=0.15):
    validate_records(records, require_reviewed=True)
    if type(seed) is not int:
        raise ValueError("seed must be an integer")
    for value in (validation_fraction, test_fraction):
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(value)
            or not 0 < value < 1
        ):
            raise ValueError("split fractions must be finite numbers in (0, 1)")
    if validation_fraction + test_fraction >= 1:
        raise ValueError("validation and test fractions must sum to less than 1")
    groups = {row["group_id"] for row in records}
    if len(groups) < 3:
        raise ValueError("at least three groups are required")
    ordered = sorted(
        groups,
        key=lambda group: hashlib.sha256(f"{seed}\0{group}".encode()).hexdigest(),
    )
    n_validation = max(1, round(len(groups) * validation_fraction))
    n_test = max(1, round(len(groups) * test_fraction))
    if n_validation + n_test >= len(groups):
        raise ValueError("split fractions leave no training groups")
    validation = set(ordered[:n_validation])
    test = set(ordered[n_validation : n_validation + n_test])
    parts = {part: [] for part in PARTS}
    for row in sorted(records, key=lambda item: item["id"]):
        part = (
            "validation"
            if row["group_id"] in validation
            else "test"
            if row["group_id"] in test
            else "train"
        )
        parts[part].append(row)
    return parts


def _write_jsonl(path, records):
    """Exclusive creation: a draft or an existing annotation file is not overwritten."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        for row in records:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")


def _write_split(source_sha256, target, parts, args):
    target = Path(target)
    if target.exists():
        raise ValueError("output directory already exists; choose a new run directory")
    target.parent.mkdir(parents=True, exist_ok=True)
    summaries = {part: dataset_summary(rows) for part, rows in parts.items()}
    warnings = [
        "Declared review/source fields do not prove label quality or anonymization.",
        "Group assignments need human review; paraphrases are not detected automatically.",
        "Fractions apply to groups, not records; this is not a stratified or temporal split.",
    ]
    if any(row["source"] == "synthetic" for rows in parts.values() for row in rows):
        warnings.append(
            "Contains synthetic data; results cannot establish real-world accuracy."
        )
    for part, summary in summaries.items():
        missing = [
            label for label, count in summary["category_counts"].items() if not count
        ]
        if missing:
            warnings.append(
                f"{part}: categories without positive examples: {', '.join(missing)}"
            )
    manifest = {
        "annotation_schema_version": "1",
        "label_order": sorted(CATEGORIES),
        "source_sha256": source_sha256,
        "seed": args.seed,
        "validation_fraction": args.validation_fraction,
        "test_fraction": args.test_fraction,
        "splits": summaries,
        "warnings": warnings,
    }
    # Temporary files also stay beside the requested output, not in system TEMP.
    with tempfile.TemporaryDirectory(
        prefix=".housing-categories-", dir=target.parent
    ) as temporary:
        staged = Path(temporary) / "dataset"
        staged.mkdir()
        for part, rows in parts.items():
            _write_jsonl(staged / f"{part}.jsonl", rows)
        manifest["split_sha256"] = {
            part: hashlib.sha256((staged / f"{part}.jsonl").read_bytes()).hexdigest()
            for part in PARTS
        }
        save_json(staged / "manifest.json", manifest)
        staged.rename(target)
    return manifest


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Prepare and check category annotations; no model training"
    )
    commands = parser.add_subparsers(dest="command", required=True)
    prepare = commands.add_parser(
        "prepare", help="Create an unreviewed annotation template"
    )
    prepare.add_argument("--input", required=True)
    prepare.add_argument("--output", required=True)
    prepare.add_argument("--source", choices=SOURCES, required=True)
    check = commands.add_parser(
        "check", help="Validate JSONL without showing complaint text"
    )
    check.add_argument("--input", required=True)
    check.add_argument(
        "--ready",
        action="store_true",
        help="Require every record to be explicitly reviewed",
    )
    split = commands.add_parser(
        "split", help="Split reviewed records by declared history groups"
    )
    split.add_argument("--input", required=True)
    split.add_argument("--output-dir", required=True)
    split.add_argument("--seed", type=int, default=42)
    split.add_argument("--validation-fraction", type=float, default=0.15)
    split.add_argument("--test-fraction", type=float, default=0.15)
    args = parser.parse_args(argv)
    try:
        if args.command == "prepare":
            data = json.loads(
                Path(args.input).read_text(encoding="utf-8-sig"),
                object_pairs_hook=_unique_keys,
            )
            rows = annotation_templates(data, args.source)
            _write_jsonl(args.output, rows)
            result = dataset_summary(rows)
        elif args.command == "check":
            result = dataset_summary(
                read_annotations(args.input, require_reviewed=args.ready)
            )
        else:
            raw = Path(args.input).read_bytes()
            rows = _parse_annotations(raw, require_reviewed=True)
            parts = split_records(
                rows, args.seed, args.validation_fraction, args.test_fraction
            )
            result = _write_split(
                hashlib.sha256(raw).hexdigest(), args.output_dir, parts, args
            )
        print(json.dumps(result, ensure_ascii=False))
        return 0
    except (OSError, ValueError, TypeError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
