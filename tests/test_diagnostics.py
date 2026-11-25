"""Stage diagnostics with mocked transport; no inference or external network."""

import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch
from urllib import error

from core.diagnose import main
from core.extract import ExtractionError, OpenAIExtractor, RulesExtractor
from core.pipeline import analyze


class Response(io.BytesIO):
    status = 200


def completion(content, finish="stop"):
    return {
        "choices": [{"message": {"content": content}, "finish_reason": finish}],
        "usage": {"prompt_tokens": 10, "completion_tokens": 20, "unexpected": "secret"},
    }


class DiagnosticsTests(unittest.TestCase):
    def run_client(self, body, raw=False, side_effect=None):
        opener = MagicMock()
        if side_effect:
            opener.open.side_effect = side_effect
        else:
            opener.open.return_value = Response(json.dumps(body).encode())
        with patch("core.extract.request.build_opener", return_value=opener):
            return OpenAIExtractor("http://localhost/v1", "test").diagnose(
                "Лифт сломан", include_content=raw
            )

    def test_valid_completion(self):
        content = json.dumps(RulesExtractor().extract("Лифт сломан"))
        r = self.run_client(completion(content))
        self.assertEqual(r["status"], "ok")
        self.assertEqual(r["extraction"]["facts"][0]["category"], "elevator")
        self.assertNotIn("raw_model_content", r)
        self.assertNotIn("unexpected", r["usage"])
        self.assertGreaterEqual(r["elapsed_seconds"], 0)

    def test_empty_valid_not_failure(self):
        r = self.run_client(completion('{"facts":[]}'))
        self.assertEqual(r["extraction"], {"facts": []})

    def test_markdown_not_silently_accepted(self):
        content = '```json\n{"facts":[]}\n```'
        r = self.run_client(completion(content), raw=True)
        self.assertEqual(r["error"]["stage"], "model_json")
        self.assertEqual(r["error"]["code"], "invalid_json")
        self.assertEqual(r["raw_model_content"], content)

    def test_truncated_has_raw_content_and_usage(self):
        r = self.run_client(completion('{"facts":[', "length"), raw=True)
        self.assertEqual(r["error"]["code"], "truncated")
        self.assertEqual(r["finish_reason"], "length")
        self.assertEqual(r["usage"]["completion_tokens"], 20)

    def test_bad_quote_explained(self):
        r = self.run_client(
            completion(json.dumps(RulesExtractor().extract("Нет отопления")))
        )
        self.assertEqual(r["error"]["code"], "invalid_facts")
        self.assertIn("exact source substring", r["error"]["message"])

    def test_bad_envelope(self):
        r = self.run_client({"choices": []})
        self.assertEqual(r["error"]["code"], "invalid_envelope")

    def test_timeout(self):
        for exc in (TimeoutError(), error.URLError(TimeoutError())):
            with self.subTest(exc=exc):
                r = self.run_client(None, side_effect=exc)
                self.assertEqual(r["error"]["code"], "timeout")

    def test_connection_failure(self):
        r = self.run_client(None, side_effect=error.URLError("secret URL"))
        self.assertEqual(r["error"]["code"], "connection_error")
        self.assertNotIn("secret URL", json.dumps(r))

    def test_pipeline_error_safe_and_specific(self):
        opener = MagicMock()
        opener.open.return_value = Response(
            json.dumps(completion("private free text")).encode()
        )
        data = {
            "buildings": [],
            "complaints": [
                {
                    "id": "C",
                    "received_at": "2026-11-01T00:00:00Z",
                    "text": "Лифт сломан",
                }
            ],
        }
        with patch("core.extract.request.build_opener", return_value=opener):
            r = analyze(data, OpenAIExtractor("http://localhost/v1", "test"))
        self.assertEqual(r["complaints"][0]["extraction_error"]["code"], "invalid_json")
        self.assertNotIn("private free text", json.dumps(r))

    def test_exception_has_no_raw_content(self):
        opener = MagicMock()
        opener.open.return_value = Response(
            json.dumps(completion("private free text")).encode()
        )
        with patch("core.extract.request.build_opener", return_value=opener):
            with self.assertRaises(ExtractionError) as caught:
                OpenAIExtractor("http://localhost/v1", "test").extract("Лифт сломан")
        self.assertNotIn("private free text", str(caught.exception))
        self.assertEqual(caught.exception.detail["code"], "invalid_json")

    def test_cli_saves_one_diagnostic(self):
        fixture = Path(__file__).resolve().parents[1] / "data/smoke_complaint.json"
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch("core.diagnose.OpenAIExtractor") as cls,
        ):
            cls.return_value.diagnose.return_value = {
                "status": "error",
                "raw_model_content": "bad",
                "error": {"code": "invalid_json"},
            }
            out = Path(tmp) / "debug.json"
            code = main(["--input", str(fixture), "--output", str(out)])
            self.assertEqual(code, 2)
            saved = json.loads(out.read_text(encoding="utf-8"))
            self.assertEqual(saved["raw_model_content"], "bad")
            self.assertEqual(saved["complaint_id"], "C01")
            cls.return_value.diagnose.assert_called_once()

    def test_cli_missing_record_does_not_replace_output(self):
        fixture = Path(__file__).resolve().parents[1] / "data/smoke_complaint.json"
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "debug.json"
            out.write_text("old")
            self.assertEqual(
                main(
                    [
                        "--input",
                        str(fixture),
                        "--output",
                        str(out),
                        "--complaint-id",
                        "absent",
                    ]
                ),
                2,
            )
            self.assertEqual(out.read_text(), "old")
