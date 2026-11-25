import argparse
import json
import os
import sys
import tempfile
from pathlib import Path

from .evaluate import evaluate
from .extract import OpenAIExtractor, RulesExtractor
from .pipeline import analyze


def save_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=path.parent,
            prefix=".housing-",
            suffix=".tmp",
            delete=False,
        ) as f:
            temp = f.name
            json.dump(value, f, ensure_ascii=False, indent=2)
            f.write("\n")
            f.flush()
            os.fsync(f.fileno())
        os.replace(temp, path)
    finally:
        if temp and os.path.exists(temp):
            os.unlink(temp)


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Experimental housing complaint analysis"
    )
    parser.add_argument("command", choices=("analyze", "evaluate"))
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--extractor", choices=("rules", "openai"), default="rules")
    parser.add_argument("--base-url", default="http://localhost:11434/v1")
    parser.add_argument("--model", default=None)
    parser.add_argument("--window-days", type=int, default=7)
    parser.add_argument("--llm-timeout", type=float, default=60)
    parser.add_argument("--llm-max-tokens", type=int, default=1800)
    args = parser.parse_args(argv)
    try:
        if Path(args.input).resolve() == Path(args.output).resolve():
            raise ValueError("input and output paths must differ")
        if args.extractor == "openai" and not args.model:
            raise ValueError("--model is required for openai mode")
        data = json.loads(Path(args.input).read_text(encoding="utf-8"))
        extractor = (
            RulesExtractor()
            if args.extractor == "rules"
            else OpenAIExtractor(
                args.base_url,
                args.model,
                timeout=args.llm_timeout,
                max_tokens=args.llm_max_tokens,
            )
        )
        report = analyze(data, extractor, args.window_days)
        result = evaluate(data, report) if args.command == "evaluate" else report
        save_json(args.output, result)
        print(
            json.dumps(
                {
                    "output": args.output,
                    "extractor": extractor.name,
                    "summary": result.get(
                        "stats",
                        {k: result[k] for k in ("checks", "passed") if k in result},
                    ),
                },
                ensure_ascii=False,
            )
        )
        if report["stats"]["extraction_errors"]:
            for record in report["complaints"]:
                if record["extraction_status"] == "error":
                    failure = record.get("extraction_error", {})
                    print(
                        f"Extraction error {record['id']}: {failure.get('stage', 'unknown')}/{failure.get('code', 'unknown')}",
                        file=sys.stderr,
                    )
            print(
                "Partial result: model/extraction errors require review",
                file=sys.stderr,
            )
            return 2
        return 1 if result.get("failed") else 0
    except (OSError, ValueError, TypeError, KeyError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2
