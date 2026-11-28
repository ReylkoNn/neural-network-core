"""Optional schema-constrained decoding, not semantic or evidence validation.

The Transformers integration uses its public prefix_allowed_tokens_fn hook.
Tokenizer preprocessing is shared; parser/enforcer state is fresh per request.
"""

from importlib.metadata import version

from .models import CATEGORIES, STATES


def extraction_schema():
    """Fresh schema for generation; the source-aware validator remains authoritative."""
    return {
        "type": "object",
        "properties": {
            "facts": {
                "type": "array",
                "maxItems": len(CATEGORIES),
                "items": {
                    "type": "object",
                    "properties": {
                        "category": {"type": "string", "enum": sorted(CATEGORIES)},
                        "state": {"type": "string", "enum": sorted(STATES)},
                        "evidence": {
                            "type": "array",
                            "minItems": 2,
                            "maxItems": 2,
                            "items": {
                                "type": "object",
                                "properties": {
                                    "field": {
                                        "type": "string",
                                        "enum": ["category", "state"],
                                    },
                                    "quote": {"type": "string", "minLength": 1},
                                },
                                "required": ["field", "quote"],
                                "additionalProperties": False,
                            },
                        },
                    },
                    "required": ["category", "state", "evidence"],
                    "additionalProperties": False,
                },
            },
        },
        "required": ["facts"],
        "additionalProperties": False,
    }


class StructuredDecoder:
    def __init__(self, tokenizer):
        try:
            from lmformatenforcer import CharacterLevelParserConfig, JsonSchemaParser
            from lmformatenforcer.integrations.transformers import (
                build_token_enforcer_tokenizer_data,
                build_transformers_prefix_allowed_tokens_fn,
            )
        except ImportError as exc:
            raise ImportError(
                "Schema mode requires lm-format-enforcer and its Transformers integration. "
                "Install requirements/structured-inference.txt using the GPU venv Python; "
                "do not replace torch or transformers."
            ) from exc
        self._parser = JsonSchemaParser
        self._parser_config = CharacterLevelParserConfig
        self._build_prefix = build_transformers_prefix_allowed_tokens_fn
        # Gemma has a large vocabulary: this can take time, but only once per startup.
        self._tokenizer_data = build_token_enforcer_tokenizer_data(tokenizer)
        self.library_version = version("lm-format-enforcer")

    def generation_kwargs(self):
        # LMFE 0.11.3 caches the alphabet for minLength strings at construction.
        # Setting parser.config later (as TokenEnforcer does) is too late for it.
        config = self._parser_config(alphabet=self._tokenizer_data.tokenizer_alphabet)
        parser = self._parser(extraction_schema(), config=config)
        return {
            "prefix_allowed_tokens_fn": self._build_prefix(self._tokenizer_data, parser)
        }
