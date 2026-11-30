"""Small offline E5 retrieval experiment. Does not link or close incidents.

Only the encoder imports torch/Transformers. Ranking and report tests need neither.
The initial CLI accepts synthetic input only, because reports contain source text.
"""

import argparse
import hashlib
import json
import math
import os
import sys
import time
from pathlib import Path

from .cli import save_json
from .models import load_input

MAX_RECORDS = 200


def _positive_int(value, name):
    if type(value) is not int or value < 1:
        raise ValueError(f"{name} must be a positive integer")


def _checked_complaints(data):
    if not isinstance(data, dict) or data.get("synthetic") is not True:
        raise ValueError("this experiment requires explicitly synthetic: true input")
    _, complaints = load_input(data)
    if not 1 <= len(complaints) <= MAX_RECORDS:
        raise ValueError(
            f"experiment requires 1..{MAX_RECORDS} records; no silent truncation"
        )
    return complaints


def rank_neighbors(ids, vectors, top_k=3):
    """Exact cosine search for a bounded experiment, not a production index.

    Input vectors must already be finite, nonzero and L2-normalized.
    Scores are cosine similarities, not calibrated confidence estimates.
    """
    _positive_int(top_k, "top_k")
    if not ids or len(ids) != len(set(ids)) or len(ids) != len(vectors):
        raise ValueError("unique ids and one vector per id are required")
    dimension = len(vectors[0])
    if not dimension:
        raise ValueError("vectors cannot be empty")
    for row in vectors:
        if len(row) != dimension or any(
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(value)
            for value in row
        ):
            raise ValueError(
                "vectors must have consistent dimensions and finite values"
            )
        if not math.isclose(math.hypot(*row), 1.0, rel_tol=1e-4, abs_tol=1e-4):
            raise ValueError("vectors must be nonzero and L2-normalized")
    result = []
    for i, row in enumerate(vectors):
        candidates = []
        for j, other in enumerate(vectors):
            if i == j:
                continue
            score = math.fsum(left * right for left, right in zip(row, other))
            # FP32 roundoff may move a dot product slightly outside [-1, 1].
            candidates.append({"id": ids[j], "score": max(-1.0, min(1.0, score))})
        candidates.sort(key=lambda item: (-item["score"], item["id"]))
        result.append(candidates[:top_k])
    return result


class E5Encoder:
    """Public AutoModel API, CPU/FP32, attention-mask mean pooling then L2 norm."""

    def __init__(self, model_path, batch_size=4, max_tokens=512):
        _positive_int(batch_size, "batch_size")
        _positive_int(max_tokens, "max_tokens")
        if max_tokens > 512:
            raise ValueError("E5-small budget cannot exceed 512 tokens")
        path = Path(model_path).resolve()
        for name in ("config.json", "model.safetensors", "tokenizer.json"):
            if not (path / name).is_file():
                raise ValueError(f"local model file missing: {path / name}")
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"
        os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
        import torch
        import transformers
        from transformers import AutoModel, AutoTokenizer

        started = time.perf_counter()
        self.torch = torch
        self.batch_size = batch_size
        self.max_tokens = max_tokens
        self.tokenizer = AutoTokenizer.from_pretrained(
            str(path), local_files_only=True, trust_remote_code=False, use_fast=True
        )
        self.model = (
            AutoModel.from_pretrained(
                str(path),
                local_files_only=True,
                trust_remote_code=False,
                use_safetensors=True,
                dtype=torch.float32,
            )
            .to("cpu")
            .eval()
            .requires_grad_(False)
        )
        self.info = {
            "local_path": str(path),
            "device": "cpu",
            "dtype": "float32",
            "frozen": True,
            "offline": True,
            "prefix": "query: ",
            "pooling": "attention_mask_mean_then_l2",
            "batch_size": batch_size,
            "max_tokens": max_tokens,
            "torch": torch.__version__,
            "transformers": transformers.__version__,
            "hidden_size": self.model.config.hidden_size,
            "load_seconds": time.perf_counter() - started,
        }

    def encode(self, texts):
        if not texts or any(
            not isinstance(text, str) or not text.strip() for text in texts
        ):
            raise ValueError("non-empty texts are required")
        vectors = []
        with self.torch.inference_mode():
            for start in range(0, len(texts), self.batch_size):
                tokens = self.tokenizer(
                    [
                        "query: " + text
                        for text in texts[start : start + self.batch_size]
                    ],
                    padding=False,
                    truncation=False,
                    add_special_tokens=True,
                    return_attention_mask=True,
                )
                for offset, ids in enumerate(tokens["input_ids"]):
                    if len(ids) > self.max_tokens:
                        raise ValueError(
                            f"record position {start + offset + 1} exceeds {self.max_tokens} tokens "
                            "including prefix/special tokens; no silent truncation"
                        )
                batch = self.tokenizer.pad(tokens, padding=True, return_tensors="pt")
                hidden = self.model(**batch).last_hidden_state
                mask = batch["attention_mask"].bool()
                counts = mask.sum(dim=1, keepdim=True)
                if (counts == 0).any().item():
                    raise ValueError("cannot pool an all-padding sequence")
                pooled = (
                    hidden.masked_fill(~mask.unsqueeze(-1), 0.0).sum(dim=1) / counts
                )
                if (
                    not self.torch.isfinite(pooled).all().item()
                    or (pooled.norm(dim=1) == 0).any().item()
                ):
                    raise ValueError("encoder produced non-finite or zero embeddings")
                normalized = self.torch.nn.functional.normalize(pooled, p=2, dim=1)
                vectors.extend(normalized.cpu().tolist())
        return vectors


def build_report(data, encoder, top_k=3):
    _positive_int(top_k, "top_k")
    complaints = _checked_complaints(data)
    started = time.perf_counter()
    vectors = encoder.encode([item.text for item in complaints])
    encoded = time.perf_counter()
    neighbors = rank_neighbors([item.id for item in complaints], vectors, top_k)
    ranked = time.perf_counter()
    records = {item.id: item for item in complaints}
    queries = []
    for complaint, matches in zip(complaints, neighbors):
        queries.append(
            {
                "id": complaint.id,
                "text": complaint.text,
                "building_id": complaint.building_id,
                "neighbors": [
                    {
                        **item,
                        "text": records[item["id"]].text,
                        "building_id": records[item["id"]].building_id,
                    }
                    for item in matches
                ],
            }
        )
    return {
        "experiment": "e5_semantic_neighbors_v1",
        "synthetic": True,
        "model": dict(encoder.info),
        "parameters": {"top_k": top_k, "score": "cosine", "self_matches": False},
        "stats": {"records": len(complaints), "embedding_dimension": len(vectors[0])},
        "timing_seconds": {"encode": encoded - started, "rank": ranked - encoded},
        "warnings": [
            "Synthetic diagnostics, not an independent quality evaluation.",
            "Global neighbors may refer to different houses or incompatible states.",
            "Similarity scores do not establish a shared incident; no links were changed.",
            "Local model identity is not established by its directory name.",
        ],
        "queries": queries,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Offline CPU E5 neighbors on synthetic input; no incident merging"
    )
    parser.add_argument("--input", required=True)
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--top-k", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--max-tokens", type=int, default=512)
    args = parser.parse_args(argv)
    try:
        output = Path(args.output)
        if Path(args.input).resolve() == output.resolve() or output.exists():
            raise ValueError("output must be a new file, different from input")
        _positive_int(args.top_k, "top_k")
        raw = Path(args.input).read_bytes()
        data = json.loads(raw.decode("utf-8-sig"))
        # Reject private/invalid input before loading weights.
        _checked_complaints(data)
        encoder = E5Encoder(args.model_path, args.batch_size, args.max_tokens)
        report = build_report(data, encoder, args.top_k)
        report["input_sha256"] = hashlib.sha256(raw).hexdigest()
        save_json(output, report)
        print(
            json.dumps(
                {
                    "output": str(output.resolve()),
                    "stats": report["stats"],
                    "timing_seconds": report["timing_seconds"],
                }
            )
        )
        return 0
    except (OSError, ValueError, TypeError, ImportError, RuntimeError) as exc:
        print(f"Error: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
