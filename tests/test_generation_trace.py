"""Trace diagnostics preserve masks and scores; no torch/GPU dependency."""

import json
import tempfile
import unittest
from types import ModuleType
from unittest.mock import MagicMock, patch

from core.generation_trace import GenerationTrace


class IDs:
    def __init__(self, values):
        self.values = values
        self.shape = (1, len(values))

    def tolist(self):
        return list(self.values)


class GenerationTraceTests(unittest.TestCase):
    def test_prefix_result_is_not_modified(self):
        trace = GenerationTrace(2, [1])
        allowed = [3, 4]
        callback = MagicMock(return_value=allowed)
        wrapped = trace.wrap_prefix(callback)
        ids = IDs([100, 101])
        self.assertIs(wrapped(0, ids), allowed)
        callback.assert_called_once_with(0, ids)
        self.assertEqual(allowed, [3, 4])

    def test_selection_outside_previous_mask_is_recorded(self):
        trace = GenerationTrace(2, [1])
        wrapped = trace.wrap_prefix(lambda batch, ids: [3])
        wrapped(0, IDs([100, 101]))
        wrapped(0, IDs([100, 101, 9]))
        self.assertEqual(trace.steps[0]["selected_id"], 9)
        self.assertFalse(trace.steps[0]["selected_was_allowed"])

    def test_incomplete_json_and_allowed_eos_are_distinct_facts(self):
        trace = GenerationTrace(2, [1])
        trace.wrap_prefix(lambda batch, ids: [1])(0, IDs([100, 101]))
        with tempfile.TemporaryDirectory() as directory:
            path = trace.save(directory, {"model": "fake"}, [1], '{"facts":[', "<eos>")
            body = json.loads(path.read_text(encoding="utf-8"))
        self.assertFalse(body["generated_json_complete"])
        self.assertEqual(body["steps"][0]["allowed_eos_ids"], [1])
        self.assertTrue(body["steps"][0]["selected_was_allowed"])

    def test_final_forbidden_eos_is_recorded(self):
        trace = GenerationTrace(2, [1])
        trace.wrap_prefix(lambda batch, ids: [3])(0, IDs([100, 101]))
        with tempfile.TemporaryDirectory() as directory:
            body = json.loads(
                trace.save(directory, {}, [1], "").read_text(encoding="utf-8")
            )
        self.assertEqual(body["summary"]["selected_outside_prefix_mask"], 1)

    def test_complete_json_is_only_syntax_not_semantics(self):
        trace = GenerationTrace(2, [1])
        with tempfile.TemporaryDirectory() as directory:
            body = json.loads(
                trace.save(directory, {}, [1], "null").read_text(encoding="utf-8")
            )
        self.assertTrue(body["generated_json_complete"])

    def test_prompt_ids_are_not_saved(self):
        trace = GenerationTrace(2, [1])
        trace.wrap_prefix(lambda batch, ids: [3])(0, IDs([7777777, 8888888]))
        with tempfile.TemporaryDirectory() as directory:
            raw = trace.save(directory, {}, [3], "{").read_text(encoding="utf-8")
        self.assertNotIn("7777777", raw)
        self.assertNotIn("8888888", raw)

    def test_observer_returns_same_scores_and_records_statistics(self):
        module = ModuleType("transformers")
        module.LogitsProcessor = type("LogitsProcessor", (), {})
        trace = GenerationTrace(2, [1])
        trace.wrap_prefix(lambda batch, ids: [3])(0, IDs([100, 101]))
        torch = MagicMock()
        torch.isnan.return_value.sum.return_value.item.return_value = 2
        torch.isposinf.return_value.sum.return_value.item.return_value = 0
        torch.isfinite.return_value.sum.return_value.item.return_value = 3
        scores = MagicMock()
        scores.shape = (1, 5)
        scores.__getitem__.return_value.argmax.return_value.item.return_value = 4
        with patch.dict("sys.modules", {"transformers": module}):
            observer = trace.logits_observer(torch)
            self.assertIs(observer(IDs([100, 101]), scores), scores)
        self.assertEqual(trace.steps[0]["nan_count"], 2)
        self.assertEqual(trace.steps[0]["positive_inf_count"], 0)
        self.assertEqual(trace.steps[0]["finite_count"], 3)
        self.assertFalse(trace.steps[0]["argmax_was_allowed"])

    def test_instrument_preserves_kwargs_and_wraps_prefix_without_changing_mask(self):
        module = ModuleType("transformers")
        module.LogitsProcessor = type("LogitsProcessor", (), {})
        allowed = [3, 4]
        callback = MagicMock(return_value=allowed)
        original = {"prefix_allowed_tokens_fn": callback, "use_cache": True}
        with patch.dict("sys.modules", {"transformers": module}):
            result = GenerationTrace(2, [1]).instrument(original, MagicMock())
        self.assertIs(original["prefix_allowed_tokens_fn"], callback)
        self.assertNotIn("logits_processor", original)
        self.assertIs(result["prefix_allowed_tokens_fn"](0, IDs([100, 101])), allowed)
        self.assertTrue(result["use_cache"])
        self.assertEqual(len(result["logits_processor"]), 1)

    def test_does_not_replace_other_processor_chain(self):
        with self.assertRaisesRegex(ValueError, "existing processor"):
            GenerationTrace(2, [1]).instrument({"logits_processor": []}, MagicMock())

    def test_batch_trace_rejected(self):
        with self.assertRaisesRegex(ValueError, "single greedy"):
            GenerationTrace(2, [1]).wrap_prefix(lambda batch, ids: [3])(
                1, IDs([100, 101])
            )

    def test_save_after_exception_records_type_without_exception_text(self):
        with tempfile.TemporaryDirectory() as directory:
            body = json.loads(
                GenerationTrace(2, [1])
                .save(directory, {}, exception_type="RuntimeError")
                .read_text(encoding="utf-8")
            )
        self.assertEqual(body["exception_type"], "RuntimeError")
        self.assertIsNone(body["generated_ids"])
