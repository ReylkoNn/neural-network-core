"""Schema bridge unit tests without torch, transformers or optional decoder installed."""

import builtins
import copy
import json
import sys
import unittest
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import MagicMock, patch, sentinel

from core.extract import OpenAIExtractor, validate_extraction
from core.local_server import TransformersEngine
from core.models import CATEGORIES, STATES
from core.structured_output import StructuredDecoder, extraction_schema


def fake_engine(decoder=None):
    engine = TransformersEngine.__new__(TransformersEngine)
    engine.decoder = decoder
    engine.torch = MagicMock()
    engine.max_input_tokens = 4096
    engine.input_device = "cpu"
    engine.tokenizer = MagicMock()
    engine.tokenizer.apply_chat_template.return_value = "formatted prompt"
    tokens = MagicMock()
    tokens.shape = (1, 4)
    tokens.to.return_value = tokens
    engine.tokenizer.return_value = {"input_ids": tokens}
    engine.tokenizer.decode.return_value = '{"facts":[]}'
    engine.model = MagicMock()
    engine.model.config = SimpleNamespace(max_position_embeddings=8192)
    engine.model.generation_config.eos_token_id = [1, 107]
    generated = MagicMock()
    generated.__len__.return_value = 3
    generated.__getitem__.return_value.item.return_value = 1
    engine.model.generate.return_value.__getitem__.return_value = generated
    return engine


class StructuredOutputTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        fixture = Path(__file__).resolve().parent / "fixtures/gemma_smoke_rejected.json"
        cls.fixture = json.loads(fixture.read_text(encoding="utf-8"))

    def test_schema_enums_follow_domain_constants(self):
        properties = extraction_schema()["properties"]["facts"]["items"]["properties"]
        self.assertEqual(set(properties["category"]["enum"]), CATEGORIES)
        self.assertEqual(set(properties["state"]["enum"]), STATES)

    def test_schema_instances_are_independent(self):
        changed = extraction_schema()
        changed["properties"]["facts"]["items"]["properties"]["category"][
            "enum"
        ].clear()
        self.assertTrue(
            extraction_schema()["properties"]["facts"]["items"]["properties"][
                "category"
            ]["enum"]
        )

    def test_adapter_reuses_tokenizer_data_not_parser_state(self):
        library = ModuleType("lmformatenforcer")
        integration = ModuleType("lmformatenforcer.integrations.transformers")
        library.JsonSchemaParser = MagicMock(
            side_effect=[sentinel.parser1, sentinel.parser2]
        )
        integration.build_token_enforcer_tokenizer_data = MagicMock(
            return_value=sentinel.tokenizer_data
        )
        integration.build_transformers_prefix_allowed_tokens_fn = MagicMock(
            side_effect=[sentinel.prefix1, sentinel.prefix2]
        )
        modules = {
            "lmformatenforcer": library,
            "lmformatenforcer.integrations": ModuleType(
                "lmformatenforcer.integrations"
            ),
            "lmformatenforcer.integrations.transformers": integration,
        }
        with (
            patch.dict(sys.modules, modules),
            patch("core.structured_output.version", return_value="0.11.3"),
        ):
            decoder = StructuredDecoder(sentinel.tokenizer)
            self.assertEqual(
                decoder.generation_kwargs()["prefix_allowed_tokens_fn"],
                sentinel.prefix1,
            )
            self.assertEqual(
                decoder.generation_kwargs()["prefix_allowed_tokens_fn"],
                sentinel.prefix2,
            )
        integration.build_token_enforcer_tokenizer_data.assert_called_once_with(
            sentinel.tokenizer
        )
        calls = integration.build_transformers_prefix_allowed_tokens_fn.call_args_list
        self.assertEqual(calls[0].args, (sentinel.tokenizer_data, sentinel.parser1))
        self.assertEqual(calls[1].args, (sentinel.tokenizer_data, sentinel.parser2))

    def test_missing_library_fails_not_silently_falls_back(self):
        original = builtins.__import__

        def blocked(name, *args, **kwargs):
            if name.startswith("lmformatenforcer"):
                raise ImportError("deliberately unavailable")
            return original(name, *args, **kwargs)

        with (
            patch("builtins.__import__", side_effect=blocked),
            self.assertRaisesRegex(ImportError, "GPU venv"),
        ):
            StructuredDecoder(sentinel.tokenizer)

    def test_engine_passes_public_generation_callback(self):
        decoder = MagicMock()
        decoder.generation_kwargs.return_value = {
            "prefix_allowed_tokens_fn": sentinel.prefix
        }
        engine = fake_engine(decoder)
        result = engine.generate("prompt", 100)
        self.assertEqual(result[1], "stop")
        self.assertIs(
            engine.model.generate.call_args.kwargs["prefix_allowed_tokens_fn"],
            sentinel.prefix,
        )
        decoder.generation_kwargs.assert_called_once()

    def test_prompt_mode_keeps_existing_generation_path(self):
        engine = fake_engine()
        engine.generate("prompt", 100)
        self.assertNotIn(
            "prefix_allowed_tokens_fn", engine.model.generate.call_args.kwargs
        )

    def test_actual_captured_markdown_is_still_rejected(self):
        body = {
            "choices": [
                {
                    "message": {"content": self.fixture["raw_model_content"]},
                    "finish_reason": "stop",
                }
            ]
        }
        response = MagicMock()
        response.__enter__.return_value = response
        response.status = 200
        response.read.return_value = json.dumps(body).encode()
        opener = MagicMock()
        opener.open.return_value = response
        with patch("core.extract.request.build_opener", return_value=opener):
            result = OpenAIExtractor("http://localhost/v1", "test").diagnose(
                self.fixture["source_text"]
            )
        self.assertEqual(result["error"]["code"], "invalid_json")

    def test_case_changed_quote_is_not_exact_evidence(self):
        with self.assertRaisesRegex(ValueError, "exact source substring"):
            validate_extraction(
                self.fixture["model_claim"], self.fixture["source_text"]
            )

    def test_valid_quotes_do_not_prove_semantic_correctness(self):
        claim = copy.deepcopy(self.fixture["model_claim"])
        claim["facts"][0]["evidence"][0]["quote"] = "Течёт крыша"
        validated = validate_extraction(claim, self.fixture["source_text"])
        # This validator proves source membership, not that entrance=1 means repaired.
        self.assertNotEqual(
            validated["facts"][0]["state"], self.fixture["manual_expectation"]["state"]
        )
