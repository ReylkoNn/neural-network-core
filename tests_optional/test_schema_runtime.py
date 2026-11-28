"""Run explicitly in an environment with requirements/structured-inference.txt.

Real LM Format Enforcer parser/mask; synthetic tokenizer, no weights or torch.
"""

import copy
import json
import string
import unittest

from lmformatenforcer import JsonSchemaParser
from lmformatenforcer.tokenenforcer import TokenEnforcer, TokenEnforcerTokenizerData

from core.extract import RulesExtractor
from core.structured_output import extraction_schema


def accepts(text):
    parser = JsonSchemaParser(extraction_schema())
    for char in text:
        if char not in parser.get_allowed_characters():
            return False
        parser = parser.add_character(char)
    return parser.can_end()


class RealSchemaRuntimeTests(unittest.TestCase):
    def setUp(self):
        self.valid = RulesExtractor().extract("Лифт сломан")

    def test_valid_json_and_empty_facts(self):
        self.assertTrue(accepts(json.dumps(self.valid)))
        self.assertTrue(accepts('{"facts":[]}'))

    def test_markdown_is_not_allowed(self):
        self.assertFalse(accepts("```json\n" + json.dumps(self.valid) + "\n```"))

    def test_unknown_category_and_state_rejected(self):
        for field in ("category", "state"):
            data = copy.deepcopy(self.valid)
            data["facts"][0][field] = "unknown"
            self.assertFalse(accepts(json.dumps(data)))

    def test_missing_required_fields_rejected(self):
        self.assertFalse(accepts("{}"))
        data = copy.deepcopy(self.valid)
        del data["facts"][0]["evidence"][0]["quote"]
        self.assertFalse(accepts(json.dumps(data)))

    def test_empty_quote_rejected(self):
        data = copy.deepcopy(self.valid)
        data["facts"][0]["evidence"][0]["quote"] = ""
        self.assertFalse(accepts(json.dumps(data)))

    def test_unknown_properties_rejected(self):
        data = copy.deepcopy(self.valid)
        data["extra"] = "not allowed"
        self.assertFalse(accepts(json.dumps(data)))

    def test_format_does_not_prove_evidence(self):
        data = copy.deepcopy(self.valid)
        data["facts"][0]["evidence"][0]["quote"] = "INVENTED"
        # Source-aware validation is intentionally a separate responsibility.
        self.assertTrue(accepts(json.dumps(data)))

    def test_real_token_mask_forbids_fence_and_premature_eos(self):
        alphabet = string.printable
        eos = len(alphabet)
        token_ids = {char: index for index, char in enumerate(alphabet)}
        data = TokenEnforcerTokenizerData(
            [(index, char, False) for index, char in enumerate(alphabet)],
            lambda ids: "".join(alphabet[i] for i in ids if i < eos),
            eos,
            False,
            eos + 1,
        )
        enforcer = TokenEnforcer(data, JsonSchemaParser(extraction_schema()))
        prefix = [eos + 1]  # The prompt prefix is opaque to this token-level test.
        allowed = enforcer.get_allowed_tokens(prefix).allowed_tokens
        self.assertNotIn(token_ids["`"], allowed)
        self.assertNotIn(eos, allowed)
        for char in '{"facts":[]}':
            allowed = enforcer.get_allowed_tokens(prefix).allowed_tokens
            self.assertIn(token_ids[char], allowed)
            prefix.append(token_ids[char])
        self.assertIn(eos, enforcer.get_allowed_tokens(prefix).allowed_tokens)
