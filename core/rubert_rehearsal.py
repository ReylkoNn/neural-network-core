"""Bounded, synthetic-only CPU training rehearsal; not a quality evaluation.

Reuses the annotation contract without marking draft labels as human-reviewed.
No inference-pipeline integration, automatic downloads, validation tuning or resume.
"""

import argparse
import gc
import hashlib
import json
import math
import os
import sys
import tempfile
import time
from pathlib import Path

from .category_data import dataset_summary, read_annotations
from .cli import save_json
from .models import CATEGORIES

LABELS = sorted(CATEGORIES)


def load_rehearsal_data(path):
    path = Path(path)
    raw = path.read_bytes()
    rows = read_annotations(path)
    if path.read_bytes() != raw:
        raise ValueError("input changed while reading")
    if len(rows) > 32:
        raise ValueError("rehearsal accepts at most 32 records; no silent truncation")
    if any(row["source"] != "synthetic" for row in rows):
        raise ValueError("mechanics rehearsal accepts synthetic records only")
    if any(row["categories"] is None for row in rows):
        raise ValueError(
            "categories must be supplied explicitly, including [] for negatives"
        )
    return rows, hashlib.sha256(raw).hexdigest()


def category_targets(rows):
    """Multi-hot targets for already validated annotation rows, not a softmax class."""
    return [[float(label in row["categories"]) for label in LABELS] for row in rows]


def validate_options(steps, batch_size, max_tokens, seed, threads):
    for name, value, upper in (
        ("steps", steps, 20),
        ("batch_size", batch_size, 8),
        ("max_tokens", max_tokens, 128),
        ("threads", threads, 8),
    ):
        if type(value) is not int or not 1 <= value <= upper:
            raise ValueError(f"{name} must be an integer in 1..{upper}")
    if type(seed) is not int or not 0 <= seed < 2**32:
        raise ValueError("seed must be an integer in 0..2**32-1")


def check_paths(model_path, output_dir):
    model_path, output_dir = Path(model_path).resolve(), Path(output_dir).resolve()
    if output_dir.exists():
        raise ValueError("output directory already exists; choose a new run")
    if model_path in output_dir.parents:
        raise ValueError("output cannot be inside the source model directory")
    for name in ("config.json", "model.safetensors", "tokenizer.json"):
        if not (model_path / name).is_file():
            raise ValueError(f"local model file missing: {model_path / name}")
    return model_path, output_dir


def _tokenize(tokenizer, rows, max_tokens):
    encoded = tokenizer(
        [row["text"] for row in rows],
        padding=False,
        truncation=False,
        add_special_tokens=True,
        return_attention_mask=True,
    )
    for row, ids in zip(rows, encoded["input_ids"]):
        if len(ids) > max_tokens:
            raise ValueError(
                f"record {row['id']} exceeds {max_tokens} tokens including special tokens; "
                "no silent truncation"
            )
    return tokenizer.pad(encoded, padding=True, return_tensors="pt")


def _probe_logits(model, tokens, torch):
    model.eval()
    with torch.inference_mode():
        logits = model(**tokens).logits.detach().cpu()
    if not torch.isfinite(logits).all().item():
        raise ValueError("non-finite probe logits")
    return logits


def run_rehearsal(
    input_path,
    model_path,
    output_dir,
    *,
    steps=3,
    batch_size=2,
    max_tokens=64,
    seed=42,
    threads=4,
):
    started = time.perf_counter()
    validate_options(steps, batch_size, max_tokens, seed, threads)
    model_path, output_dir = check_paths(model_path, output_dir)
    rows, source_hash = load_rehearsal_data(input_path)
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
    import torch
    import transformers
    from transformers import (
        AutoConfig,
        AutoModelForSequenceClassification,
        AutoTokenizer,
    )

    torch.set_num_threads(threads)
    torch.manual_seed(seed)
    loading_started = time.perf_counter()
    local = {"local_files_only": True, "trust_remote_code": False}
    config = AutoConfig.from_pretrained(str(model_path), **local)
    if config.model_type != "bert":
        raise ValueError("this RuBERT rehearsal requires a local BERT checkpoint")
    if max_tokens > config.max_position_embeddings:
        raise ValueError("token budget exceeds the model position limit")
    config.num_labels = len(LABELS)
    config.id2label = dict(enumerate(LABELS))
    config.label2id = {label: index for index, label in enumerate(LABELS)}
    config.problem_type = "multi_label_classification"
    tokenizer = AutoTokenizer.from_pretrained(str(model_path), use_fast=True, **local)
    train_tokens = _tokenize(tokenizer, rows, max_tokens)
    probe_rows = rows[: min(3, len(rows))]
    probe_tokens = _tokenize(tokenizer, probe_rows, max_tokens)
    model, loading_info = AutoModelForSequenceClassification.from_pretrained(
        str(model_path),
        config=config,
        dtype=torch.float32,
        use_safetensors=True,
        output_loading_info=True,
        **local,
    )
    # A new category head (and possibly a pooler) is expected. A random backbone is not.
    missing_backbone = [
        key
        for key in loading_info["missing_keys"]
        if not key.startswith(("classifier.", "bert.pooler.", "pooler."))
    ]
    if (
        missing_backbone
        or loading_info.get("mismatched_keys")
        or loading_info.get("error_msgs")
    ):
        raise ValueError(f"incomplete pretrained backbone: {missing_backbone}")
    model.to("cpu").train().requires_grad_(True)
    parameter_count = sum(parameter.numel() for parameter in model.parameters())
    load_seconds = time.perf_counter() - loading_started
    before = _probe_logits(model, probe_tokens, torch)
    targets = torch.tensor(category_targets(rows), dtype=torch.float32)
    optimizer = torch.optim.AdamW(model.parameters(), lr=5e-5, weight_decay=0.01)
    order = torch.randperm(
        len(rows), generator=torch.Generator().manual_seed(seed)
    ).tolist()
    backbone_parameters = sorted(
        model.base_model.parameters(), key=lambda item: item.numel()
    )
    training_steps = []
    backbone_gradient = False
    training_started = time.perf_counter()
    model.train()
    for step in range(steps):
        indices = [
            order[(step * batch_size + i) % len(order)]
            for i in range(min(batch_size, len(rows)))
        ]
        batch = {name: values[indices] for name, values in train_tokens.items()}
        optimizer.zero_grad(set_to_none=True)
        result = model(**batch, labels=targets[indices])
        loss = result.loss
        if loss is None or not torch.isfinite(loss).item():
            raise ValueError("non-finite or missing training loss")
        loss.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(
            model.parameters(), 1.0, error_if_nonfinite=True
        )
        if grad_norm.item() <= 0:
            raise ValueError("training produced no gradient")
        backbone_gradient |= any(
            item.grad is not None and torch.count_nonzero(item.grad).item() > 0
            for item in backbone_parameters
        )
        optimizer.step()
        training_steps.append(
            {
                "step": step + 1,
                "record_ids": [rows[index]["id"] for index in indices],
                "loss": loss.item(),
                "gradient_norm_before_clip": grad_norm.item(),
            }
        )
        print(
            f"step {step + 1}/{steps} loss={loss.item():.6f}",
            file=sys.stderr,
            flush=True,
        )
    train_seconds = time.perf_counter() - training_started
    trained = _probe_logits(model, probe_tokens, torch)
    change = (trained - before).abs().max().item()
    if not backbone_gradient or not math.isfinite(change) or change == 0:
        raise ValueError(
            "training requires nonzero backbone gradients and changed probe logits"
        )
    optimizer.zero_grad(set_to_none=True)
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(
        prefix=".housing-rubert-", dir=output_dir.parent
    ) as temporary:
        staged = Path(temporary) / "run"
        checkpoint = staged / "checkpoint"
        checkpoint.mkdir(parents=True)
        save_started = time.perf_counter()
        model.save_pretrained(checkpoint, safe_serialization=True)
        tokenizer.save_pretrained(checkpoint)
        # Drop the in-memory model and optimizer before loading the saved checkpoint.
        del model, optimizer, backbone_parameters, result, loss
        gc.collect()
        reloaded = saved_tokenizer = None
        try:
            reloaded = AutoModelForSequenceClassification.from_pretrained(
                str(checkpoint),
                dtype=torch.float32,
                use_safetensors=True,
                **local,
            ).to("cpu")
            saved_tokenizer = AutoTokenizer.from_pretrained(
                str(checkpoint), use_fast=True, **local
            )
            saved_tokens = _tokenize(saved_tokenizer, probe_rows, max_tokens)
            if set(probe_tokens) != set(saved_tokens) or any(
                not torch.equal(probe_tokens[key], saved_tokens[key])
                for key in probe_tokens
            ):
                raise ValueError("reloaded tokenizer changed probe tokens")
            if (
                reloaded.config.label2id != config.label2id
                or reloaded.config.id2label != config.id2label
                or reloaded.config.problem_type != "multi_label_classification"
            ):
                raise ValueError("reloaded category mapping or problem type changed")
            restored = _probe_logits(reloaded, saved_tokens, torch)
            reload_difference = (trained - restored).abs().max().item()
            if not math.isfinite(reload_difference) or reload_difference > 1e-6:
                raise ValueError("reloaded model logits do not match trained logits")
            scores = torch.sigmoid(restored).tolist()
        finally:
            # Release checkpoint storages before cleanup/rename on Windows, also on failure.
            del reloaded, saved_tokenizer
            gc.collect()
        report = {
            "experiment": "rubert_training_mechanics_v1",
            "synthetic": True,
            "input_sha256": source_hash,
            "label_order": LABELS,
            "data": dataset_summary(rows),
            "model": {
                "local_source": str(model_path),
                "model_type": config.model_type,
                "device": "cpu",
                "dtype": "float32",
                "offline": True,
                "torch": torch.__version__,
                "transformers": transformers.__version__,
                "parameters": parameter_count,
                "trainable_parameters": parameter_count,
                "pretrained_loading_info": loading_info,
            },
            "training": {
                "optimizer": "AdamW",
                "learning_rate": 5e-5,
                "weight_decay": 0.01,
                "loss": "BCEWithLogitsLoss",
                "optimizer_steps": steps,
                "batch_size": batch_size,
                "max_tokens": max_tokens,
                "seed": seed,
                "threads": threads,
                "sampling": "seeded_permutation_cycled",
                "steps": training_steps,
            },
            "checks": {
                "finite_losses": True,
                "nonzero_backbone_gradient": backbone_gradient,
                "probe_changed_after_training": True,
                "max_abs_training_logit_change": change,
                "reloaded_tokenizer_matches": True,
                "reload_matches": True,
                "max_abs_reload_logit_difference": reload_difference,
            },
            "probe_source": "first_training_pool_records_not_independent_evaluation",
            "probes": [
                {
                    "id": row["id"],
                    "before_training_logits": before[i].tolist(),
                    "trained_logits": trained[i].tolist(),
                    "reloaded_logits": restored[i].tolist(),
                    "uncalibrated_sigmoid_scores": dict(zip(LABELS, scores[i])),
                }
                for i, row in enumerate(probe_rows)
            ],
            "timing_seconds": {
                "load_and_tokenize": load_seconds,
                "train": train_seconds,
                "save_reload_verify": time.perf_counter() - save_started,
                "elapsed_before_report": time.perf_counter() - started,
            },
            "warnings": [
                "Training mechanics only; source/review flags do not establish independent gold labels.",
                "No validation/test split or quality metrics; probes belong to the training pool.",
                "A few optimizer steps do not produce a validated domain classifier.",
                "Sigmoid scores are not calibrated probabilities; no decision thresholds were chosen.",
                "States, evidence spans and incident links are not predicted.",
                "Checkpoint has no optimizer state; exact training resume is not implemented.",
                "Local model identity is not proven by its directory name.",
            ],
        }
        save_json(staged / "report.json", report)
        staged.rename(output_dir)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Synthetic-only CPU RuBERT training mechanics; not a quality evaluation"
    )
    parser.add_argument("--mechanics-only", action="store_true", required=True)
    parser.add_argument("--input", required=True)
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--steps", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--max-tokens", type=int, default=64)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args(argv)
    try:
        report = run_rehearsal(
            args.input,
            args.model_path,
            args.output_dir,
            steps=args.steps,
            batch_size=args.batch_size,
            max_tokens=args.max_tokens,
            seed=args.seed,
            threads=args.threads,
        )
        print(
            json.dumps(
                {
                    "output_dir": str(Path(args.output_dir).resolve()),
                    "checks": report["checks"],
                    "optimizer_steps": report["training"]["optimizer_steps"],
                }
            )
        )
        return 0
    except (OSError, ValueError, TypeError, ImportError, RuntimeError) as exc:
        print(f"Error: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
