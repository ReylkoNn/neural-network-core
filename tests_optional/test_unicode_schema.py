"""Real LMFE Unicode/minLength regression through the decoder adapter.

Only the Transformers glue is substituted: a synthetic tokenizer data object and
list-based callback let the real parser/enforcer run without torch or weights.
"""

import json
import string
import unittest
from pathlib import Path
from types import ModuleType
from unittest.mock import patch

from lmformatenforcer.tokenenforcer import TokenEnforcer, TokenEnforcerTokenizerData

from core.extract import RulesExtractor
from core.structured_output import StructuredDecoder


class UnicodeSchemaTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        fixture = (
            Path(__file__).resolve().parents[1]
            / "tests/fixtures/gemma_schema_incomplete.json"
        )
        cls.captured = json.loads(fixture.read_text(encoding="utf-8"))
        cls.source = cls.captured["source_text"]
        cls.alphabet = string.printable + "".join(
            sorted(set(cls.source) - set(string.printable))
        )
        cls.token_ids = {char: i for i, char in enumerate(cls.alphabet)}
        cls.multi_id = len(cls.alphabet)
        cls.eos_id = cls.multi_id + 1
        tokens = [(i, char, False) for i, char in enumerate(cls.alphabet)]
        tokens.append((cls.multi_id, "те", False))
        cls.tokenizer_data = TokenEnforcerTokenizerData(
            tokens,
            lambda ids: "".join(tokens[i][1] for i in ids if i < cls.eos_id),
            cls.eos_id,
            False,
            cls.eos_id + 1,
        )

    def setUp(self):
        integration = ModuleType("lmformatenforcer.integrations.transformers")
        integration.build_token_enforcer_tokenizer_data = lambda tokenizer: (
            self.tokenizer_data
        )

        def build_prefix(data, parser):
            enforcer = TokenEnforcer(data, parser)
            return lambda batch, ids: enforcer.get_allowed_tokens(ids).allowed_tokens

        integration.build_transformers_prefix_allowed_tokens_fn = build_prefix
        with patch.dict("sys.modules", {integration.__name__: integration}):
            self.decoder = StructuredDecoder(object())
        self.callback = self.decoder.generation_kwargs()["prefix_allowed_tokens_fn"]
        self.prefix = [self.eos_id + 1]  # Opaque synthetic prompt, not generated text.

    def feed(self, text):
        for char in text:
            allowed = self.callback(0, self.prefix)
            self.assertNotIn(self.eos_id, allowed, f"premature EOS before {char!r}")
            self.assertIn(self.token_ids[char], allowed, f"character {char!r} rejected")
            self.prefix.append(self.token_ids[char])

    def test_captured_cyrillic_token_does_not_enable_premature_eos(self):
        text = self.captured["raw_model_content"]
        self.assertTrue(text.endswith("те"))
        self.feed(text[:-2])
        self.assertIn(self.multi_id, self.callback(0, self.prefix))
        self.prefix.append(self.multi_id)
        allowed = self.callback(0, self.prefix)
        self.assertNotIn(self.eos_id, allowed)
        self.assertIn(self.token_ids['"'], allowed)
        self.assertIn(self.token_ids["ч"], allowed)

    def test_literal_unicode_json_finishes_only_after_closing_document(self):
        value = RulesExtractor().extract(self.source)
        self.feed(json.dumps(value, ensure_ascii=False))
        self.assertIn(self.eos_id, self.callback(0, self.prefix))

    def test_escaped_unicode_json_remains_supported(self):
        value = RulesExtractor().extract(self.source)
        self.feed(json.dumps(value, ensure_ascii=True))
        self.assertIn(self.eos_id, self.callback(0, self.prefix))

    def test_empty_quote_still_forbidden(self):
        self.feed(self.captured["raw_model_content"][:-2])
        allowed = self.callback(0, self.prefix)
        self.assertNotIn(self.eos_id, allowed)
        self.assertNotIn(self.token_ids['"'], allowed)
