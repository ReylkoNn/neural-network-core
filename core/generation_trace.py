"""Opt-in generation diagnostics through public Transformers hooks.

Never changes allowed IDs or scores. Does not store prompt IDs or vocabulary logits.
Outputs may contain complaint text: use synthetic input and keep reports private.
"""

import json
from pathlib import Path
from uuid import uuid4

from .cli import save_json


class GenerationTrace:
    def __init__(self, input_length, eos_ids):
        self.input_length = input_length
        self.eos_ids = [token for token in eos_ids if isinstance(token, int)]
        self.steps = {}
        self._last_allowed = None
        self._last_step = None

    def wrap_prefix(self, callback):
        def observed(batch_id, input_ids):
            ids = input_ids.tolist()
            step = len(ids) - self.input_length
            # The bridge supports one input and greedy decoding, not batch/beam traces.
            if batch_id != 0 or step < 0:
                raise ValueError("generation trace requires a single greedy sequence")
            if self._last_step is not None and step == self._last_step + 1:
                self._record_selected(self._last_step, ids[-1])
            allowed = callback(batch_id, input_ids)
            self._last_allowed = set(allowed)
            self._last_step = step
            self.steps.setdefault(step, {}).update(
                prefix_allowed_count=len(allowed),
                allowed_eos_ids=[
                    token for token in self.eos_ids if token in self._last_allowed
                ],
            )
            # Identity is deliberate: diagnostics cannot change the mask.
            return allowed

        return observed

    def _record_selected(self, step, token):
        record = self.steps.setdefault(step, {})
        record["selected_id"] = int(token)
        record["selected_was_allowed"] = (
            token in self._last_allowed if self._last_allowed is not None else None
        )

    def logits_observer(self, torch):
        from transformers import LogitsProcessor

        trace = self

        class Observer(LogitsProcessor):
            def __call__(self, input_ids, scores):
                if scores.shape[0] != 1:
                    raise ValueError("generation trace requires one greedy sequence")
                step = input_ids.shape[1] - trace.input_length
                argmax = int(scores[0].argmax().item())
                trace.steps.setdefault(step, {}).update(
                    nan_count=int(torch.isnan(scores).sum().item()),
                    positive_inf_count=int(torch.isposinf(scores).sum().item()),
                    finite_count=int(torch.isfinite(scores).sum().item()),
                    argmax_id=argmax,
                    argmax_was_allowed=(
                        argmax in trace._last_allowed
                        if trace._last_allowed is not None and trace._last_step == step
                        else None
                    ),
                )
                return scores  # No sanitization, score replacement or renormalization.

        return Observer()

    def instrument(self, generation_kwargs, torch):
        result = dict(generation_kwargs)
        callback = result.get("prefix_allowed_tokens_fn")
        if callback is not None:
            result["prefix_allowed_tokens_fn"] = self.wrap_prefix(callback)
        # This bridge owns these kwargs; don't replace another caller's processor chain.
        if "logits_processor" in result:
            raise ValueError(
                "generation trace must not replace an existing processor chain"
            )
        result["logits_processor"] = [self.logits_observer(torch)]
        return result

    def save(
        self,
        directory,
        model_info,
        generated_ids=None,
        text=None,
        raw_text=None,
        exception_type=None,
    ):
        if generated_ids and self._last_step == len(generated_ids) - 1:
            self._record_selected(self._last_step, generated_ids[-1])
        steps = [
            {"step": step, **record} for step, record in sorted(self.steps.items())
        ]
        complete = None
        if text is not None:
            try:
                json.loads(text)
                complete = True
            except ValueError:
                complete = False
        body = {
            "warning": "Synthetic/de-identified data only. Generated text may contain personal data.",
            "model_info": model_info,
            "eos_ids": self.eos_ids,
            "generated_ids": generated_ids,
            "decoded_text": text,
            "decoded_with_special_tokens": raw_text,
            "generated_json_complete": complete,
            "exception_type": exception_type,
            "summary": {
                "score_steps_with_nan": sum(s.get("nan_count", 0) > 0 for s in steps),
                "score_steps_with_positive_inf": sum(
                    s.get("positive_inf_count", 0) > 0 for s in steps
                ),
                "selected_outside_prefix_mask": sum(
                    s.get("selected_was_allowed") is False for s in steps
                ),
            },
            "steps": steps,
        }
        target = Path(directory).resolve() / ("generation-" + uuid4().hex + ".json")
        save_json(target, body)
        return target
