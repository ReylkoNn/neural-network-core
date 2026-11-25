"""HTTP integration with a fake model, NOT a real inference quality test."""

import json
import threading
import unittest
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from core.extract import OpenAIExtractor, RulesExtractor


@contextmanager
def fake_model(body, code=200):
    seen = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            seen.append(
                json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            )
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            payload = json.dumps(body).encode()
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}/v1", seen
    finally:
        server.shutdown()
        server.server_close()
        thread.join()


class LLMTests(unittest.TestCase):
    def test_http_roundtrip(self):
        facts = RulesExtractor().extract("Лифт сломан")
        body = {
            "choices": [
                {"message": {"content": json.dumps(facts)}, "finish_reason": "stop"}
            ]
        }
        with fake_model(body) as (url, seen):
            result = OpenAIExtractor(url, "fake-test").extract("Лифт сломан")
        self.assertEqual(result, facts)
        self.assertEqual(seen[0]["model"], "fake-test")
        self.assertEqual(seen[0]["messages"][1]["content"], "Лифт сломан")

    def test_invented_quote_rejected(self):
        facts = RulesExtractor().extract("Лифт сломан")
        body = {
            "choices": [
                {"message": {"content": json.dumps(facts)}, "finish_reason": "stop"}
            ]
        }
        with fake_model(body) as (url, _):
            with self.assertRaises(ValueError):
                OpenAIExtractor(url, "fake-test").extract("Нет отопления")

    def test_truncated_response_rejected(self):
        body = {
            "choices": [
                {"message": {"content": '{"facts":[]}'}, "finish_reason": "length"}
            ]
        }
        with fake_model(body) as (url, _), self.assertRaises(ValueError):
            OpenAIExtractor(url, "fake-test").extract("Лифт сломан")

    def test_http_error_not_empty_success(self):
        with fake_model({"error": "private body"}, 500) as (url, _):
            with self.assertRaisesRegex(ValueError, "request or response"):
                OpenAIExtractor(url, "fake-test").extract("Лифт сломан")

    def test_endpoint_validation(self):
        for url in (
            "file:///tmp/a",
            "https://user:secret@example.com/v1",
            "http://example.com/v1?key=secret",
        ):
            with self.subTest(url=url), self.assertRaises(ValueError):
                OpenAIExtractor(url, "test")
