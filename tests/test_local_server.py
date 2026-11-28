"""Bridge tests with a fake engine. No torch, weights or CUDA required."""

import io
import json
import tempfile
import threading
import unittest
from contextlib import contextmanager
from http.server import ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch
from urllib import error, request

from core.extract import OpenAIExtractor, RulesExtractor
from core.local_server import (
    InputBudgetError,
    TransformersEngine,
    make_handler,
    parse_request,
)


def payload():
    return {
        "model": "gemma-local",
        "messages": [
            {"role": "system", "content": "Extract facts"},
            {"role": "user", "content": "Лифт сломан"},
        ],
        "temperature": 0,
        "max_tokens": 1800,
        "response_format": {"type": "json_object"},
    }


class FakeEngine:
    info = {"model": "gemma-local", "offline": True, "test_double": True}

    def __init__(self):
        self.seen = []
        self.failure = None
        self.finish = "stop"

    def generate(self, prompt, budget):
        self.seen.append((prompt, budget))
        if self.failure:
            raise self.failure
        return json.dumps(RulesExtractor().extract("Лифт сломан")), self.finish, 10, 20


@contextmanager
def bridge(engine):
    server = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(engine))
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}"
    finally:
        server.shutdown()
        server.server_close()
        thread.join()


class LocalServerTests(unittest.TestCase):
    def test_template_folds_system_and_caps_tokens(self):
        prompt, tokens = parse_request(payload(), "gemma-local", 1024)
        self.assertIn("Extract facts", prompt)
        self.assertIn("Лифт сломан", prompt)
        self.assertEqual(tokens, 1024)

    def test_request_validation(self):
        cases = [
            {"model": "wrong"},
            {"messages": []},
            {"max_tokens": True},
            {"max_tokens": -1},
            {"stream": True},
            {"temperature": 0.3},
            {"response_format": {"type": "json_schema"}},
        ]
        for changes in cases:
            body = payload()
            body.update(changes)
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                parse_request(body, "gemma-local", 1024)

    def test_health(self):
        with bridge(FakeEngine()) as url:
            with request.urlopen(url + "/health") as response:
                health = json.load(response)
        self.assertEqual(health["status"], "ready")
        self.assertTrue(health["offline"])

    def test_extractor_roundtrip(self):
        engine = FakeEngine()
        with bridge(engine) as url:
            result = OpenAIExtractor(
                url + "/v1", "gemma-local", max_tokens=512
            ).extract("Лифт сломан")
        self.assertEqual(result["facts"][0]["category"], "elevator")
        self.assertEqual(engine.seen[0][1], 512)

    def test_truncation_stays_an_error(self):
        engine = FakeEngine()
        engine.finish = "length"
        with bridge(engine) as url, self.assertRaises(ValueError):
            OpenAIExtractor(url + "/v1", "gemma-local").extract("Лифт сломан")

    def test_inference_failure_not_empty_success(self):
        engine = FakeEngine()
        engine.failure = RuntimeError("private complaint content")
        with (
            bridge(engine) as url,
            self.assertRaisesRegex(ValueError, "request or response"),
        ):
            OpenAIExtractor(url + "/v1", "gemma-local").extract("Лифт сломан")

    def test_value_error_from_inference_is_not_context_error(self):
        engine = FakeEngine()
        engine.failure = ValueError("private inference failure")
        with bridge(engine) as url:
            result = OpenAIExtractor(url + "/v1", "gemma-local").diagnose("Лифт сломан")
        self.assertEqual(result["http_status"], 500)

    def test_input_budget_error_has_correct_status(self):
        engine = FakeEngine()
        engine.failure = InputBudgetError("too long")
        with bridge(engine) as url:
            result = OpenAIExtractor(url + "/v1", "gemma-local").diagnose("Лифт сломан")
        self.assertEqual(result["http_status"], 400)

    def test_invalid_http_request(self):
        engine = FakeEngine()
        with bridge(engine) as url:
            req = request.Request(url + "/v1/chat/completions", b'{"model":"wrong"}')
            with self.assertRaises(error.HTTPError) as caught:
                request.urlopen(req)
            self.assertEqual(caught.exception.code, 400)
            caught.exception.close()
        self.assertEqual(engine.seen, [])

    def test_missing_snapshot_fails_before_imports(self):
        with (
            tempfile.TemporaryDirectory() as tmp,
            self.assertRaisesRegex(ValueError, "snapshot"),
        ):
            TransformersEngine(SimpleNamespace(model_path=tmp))

    def test_offline_loading_and_memory_options(self):
        torch, transformers = MagicMock(), MagicMock()
        torch.__version__ = "fake"
        transformers.__version__ = "fake"
        torch.cuda.is_available.return_value = True
        torch.cuda.get_device_name.return_value = "fake GPU"
        transformers.AutoModelForCausalLM.from_pretrained.return_value.hf_device_map = {
            "": "cuda:0"
        }
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.dict("sys.modules", {"torch": torch, "transformers": transformers}),
            patch.dict("os.environ", {}, clear=False),
        ):
            Path(tmp, "config.json").write_text("{}")
            args = SimpleNamespace(
                model_path=tmp,
                max_input_tokens=4096,
                device="auto",
                gpu_memory="4GiB",
                cpu_memory="24GiB",
                offload_dir=tmp,
                model_name="gemma-local",
                output_mode="prompt",
                generation_debug_dir=None,
            )
            engine = TransformersEngine(args)
            options = transformers.AutoModelForCausalLM.from_pretrained.call_args.kwargs
            self.assertTrue(options["local_files_only"])
            self.assertFalse(options["trust_remote_code"])
            self.assertEqual(options["max_memory"][0], "4GiB")
            self.assertEqual(options["torch_dtype"], torch.float16)
            self.assertTrue(engine.info["offline"])
            import os

            self.assertEqual(os.environ["HF_HUB_OFFLINE"], "1")

    def test_http_error_is_explicitly_closed(self):
        stream = io.BytesIO(b"private error")
        failure = error.HTTPError("http://localhost", 500, "failure", {}, stream)
        opener = MagicMock()
        opener.open.side_effect = failure
        with (
            patch("core.extract.request.build_opener", return_value=opener),
            self.assertRaises(ValueError),
        ):
            OpenAIExtractor("http://localhost/v1", "test").extract("Лифт сломан")
        self.assertTrue(stream.closed)

    def test_client_parameters_validated(self):
        for settings in (
            {"timeout": 0},
            {"timeout": float("nan")},
            {"max_tokens": True},
            {"max_tokens": 0},
        ):
            with self.subTest(settings=settings), self.assertRaises(ValueError):
                OpenAIExtractor("http://localhost/v1", "test", **settings)
