"""Input contract. Invalid input aborts before any output is replaced."""

import re
from dataclasses import dataclass
from datetime import datetime

CATEGORIES = {"heating", "water", "roof_leak", "elevator", "electricity", "waste"}
STATES = {"ongoing", "reported_resolved", "recurrence", "unclear"}


def timestamp(value):
    if not isinstance(value, str):
        raise ValueError("received_at must be an ISO 8601 string")
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError as exc:
        raise ValueError("invalid received_at") from exc
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        raise ValueError("received_at must include timezone")
    return parsed


def text_key(text):
    return re.sub(r"\s+", " ", text.casefold().replace("ё", "е")).strip().rstrip(".!?")


@dataclass(frozen=True)
class Complaint:
    id: str
    text: str
    received_at: str
    building_id: str | None = None
    author_ref: str | None = None

    @property
    def time(self):
        return timestamp(self.received_at)


@dataclass(frozen=True)
class Building:
    id: str
    address: str
    aliases: tuple[str, ...]


def load_input(data):
    if (
        not isinstance(data, dict)
        or not isinstance(data.get("complaints"), list)
        or not isinstance(data.get("buildings"), list)
    ):
        raise ValueError("expected object with buildings[] and complaints[]")
    buildings, complaints = [], []
    for raw in data["buildings"]:
        if not isinstance(raw, dict):
            raise ValueError("building must be an object")
        for name in ("id", "address"):
            if not isinstance(raw.get(name), str) or not raw[name].strip():
                raise ValueError(f"building.{name} must be non-empty string")
        aliases = raw.get("aliases", [])
        if not isinstance(aliases, list) or any(
            not isinstance(x, str) or not x.strip() for x in aliases
        ):
            raise ValueError("building.aliases must be non-empty strings")
        buildings.append(Building(raw["id"], raw["address"], tuple(aliases)))
    ids = [b.id for b in buildings]
    if len(ids) != len(set(ids)):
        raise ValueError("duplicate building id")
    for raw in data["complaints"]:
        if not isinstance(raw, dict):
            raise ValueError("complaint must be an object")
        for name in ("id", "text", "received_at"):
            if not isinstance(raw.get(name), str) or not raw[name].strip():
                raise ValueError(f"complaint.{name} must be non-empty string")
        if len(raw["text"]) > 20000:
            raise ValueError("complaint text exceeds 20000 characters")
        timestamp(raw["received_at"])
        for name in ("building_id", "author_ref"):
            if raw.get(name) is not None and (
                not isinstance(raw[name], str) or not raw[name].strip()
            ):
                raise ValueError(f"{name} must be a non-empty string or null")
        if raw.get("building_id") is not None and raw["building_id"] not in ids:
            raise ValueError("unknown explicit building_id")
        complaints.append(
            Complaint(
                **{
                    k: raw.get(k)
                    for k in ("id", "text", "received_at", "building_id", "author_ref")
                }
            )
        )
    if len({c.id for c in complaints}) != len(complaints):
        raise ValueError("duplicate complaint id: provide unique source record ids")
    return buildings, sorted(complaints, key=lambda c: (c.time, c.id))
