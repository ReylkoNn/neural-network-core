"""Explicit one-record diagnostic. Saves raw model content: use synthetic data."""

import argparse
import json
import sys
from pathlib import Path

from .cli import save_json
from .extract import OpenAIExtractor
from .models import load_input


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Diagnose one model request, saving its raw response content"
    )
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--complaint-id")
    parser.add_argument("--base-url", default="http://127.0.0.1:8001/v1")
    parser.add_argument("--model", default="gemma-local")
    parser.add_argument("--llm-timeout", type=float, default=300)
    parser.add_argument("--llm-max-tokens", type=int, default=1024)
    args = parser.parse_args(argv)
    try:
        if Path(args.input).resolve() == Path(args.output).resolve():
            raise ValueError("input and output paths must differ")
        _, complaints = load_input(
            json.loads(Path(args.input).read_text(encoding="utf-8"))
        )
        if args.complaint_id:
            complaints = [c for c in complaints if c.id == args.complaint_id]
        if not complaints:
            raise ValueError("no matching complaint")
        complaint = complaints[0]
        client = OpenAIExtractor(
            args.base_url, args.model, args.llm_timeout, args.llm_max_tokens
        )
        print(
            "Diagnostic saves source text and raw model content. Use synthetic/de-identified data only.",
            file=sys.stderr,
        )
        result = client.diagnose(complaint.text, include_content=True)
        result.update(complaint_id=complaint.id, source_text=complaint.text)
        save_json(args.output, result)
        print(
            json.dumps(
                {
                    k: v
                    for k, v in result.items()
                    if k not in ("source_text", "raw_model_content", "extraction")
                },
                ensure_ascii=False,
            )
        )
        print("Saved: " + args.output)
        return 0 if result["status"] == "ok" else 2
    except (OSError, ValueError, TypeError) as exc:
        print("Diagnostic failed: " + str(exc), file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
