"""Unit and HTTP integration tests for /v1/systemone debiasing and /v1/clairic + /v1/extract."""

from __future__ import annotations

import base64
import json
import unittest
from unittest import mock

from dev.tests.server_fixtures import CharTokenizer, FakeRuntime, HarnessTestCase, Plan
from server.dialects import clairic


class RenderingCharTokenizer(CharTokenizer):
    """CharTokenizer that renders chat message contents so FakeRuntime sees the JSON payload."""

    def apply_chat_template(self, messages, **kwargs):
        self.templates.append((messages, kwargs))
        rendered = "".join(
            f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n" for m in messages
        )
        if kwargs.get("add_generation_prompt"):
            rendered += "<|im_start|>assistant\n<think>\n"
            if not kwargs.get("enable_thinking", True):
                rendered += "\n</think>\n\n"
        return rendered if kwargs.get("tokenize") is False else self.encode(rendered)


class SystemOneDebiasAndClairicTests(HarnessTestCase):
    def test_systemone_debias_reverse_and_independent_invariance(self):
        # Craft a position-biased runtime where slot 0 always gets +0.4 over slot 1
        # in reverse mode, while independent mode scores purely by candidate label.
        tokenizer = RenderingCharTokenizer()

        class ScoringRuntime(FakeRuntime):
            def submit(self, request, *, on_event=None, on_complete=None):
                prompt = tokenizer.decode(request.frame.prompt_tokens)
                idx = prompt.rfind('{"evidence":')
                payload = json.loads(prompt[idx : prompt.find("<|im_end|>", idx)])
                if "candidate_option" in payload:
                    lbl = payload["candidate_option"]["label"]
                    table = {
                        "alpha": (3.2, 0.4),
                        "beta": (1.1, 1.5),
                        "gamma": (-0.4, 2.1),
                    }
                    logits = table[lbl]
                else:
                    logits = []
                    for pos_i, opt in enumerate(payload["options"]):
                        bias = 0.4 if pos_i == 0 else 0.0
                        base = (
                            2.0
                            if opt["label"] == "true" or opt["label"] == "alpha"
                            else 0.0
                        )
                        logits.append(base + bias)
                self.plans.append(Plan(logits=tuple(logits)))
                return super().submit(
                    request, on_event=on_event, on_complete=on_complete
                )

        harness = self.harness(ScoringRuntime(), tokenizer=tokenizer, max_context=8192)

        # 1. debias="reverse" reports nonzero order_delta and output_tokens=0
        st, _, raw = harness.request(
            "POST",
            "/v1/systemone",
            {
                "model": "test-model",
                "state": "Evidence text",
                "debias": "reverse",
                "questions": {
                    "ok": {"type": "noul", "instructions": "Supported?"},
                    "pick": {
                        "type": "choice",
                        "instructions": "Best option?",
                        "criteria": {"alpha": "First", "beta": "Second"},
                    },
                },
            },
        )
        self.assertEqual(st, 200, raw)
        rev = json.loads(raw)
        self.assertEqual(rev["usage"]["output_tokens"], 0)
        self.assertGreater(rev["answers"]["ok"]["order_delta"], 0.0)
        self.assertGreater(rev["answers"]["pick"]["order_delta"], 0.0)

        # 2. debias="independent" is strictly permutation-invariant (max|dp| == 0.0)
        def ask_ind(criteria):
            code, _, body = harness.request(
                "POST",
                "/v1/systemone",
                {
                    "model": "test-model",
                    "state": "Evidence text",
                    "debias": "independent",
                    "questions": {
                        "pick": {
                            "type": "choice",
                            "instructions": "Best option?",
                            "criteria": criteria,
                        }
                    },
                },
            )
            self.assertEqual(code, 200, body)
            return json.loads(body)["answers"]["pick"]

        r_abc = ask_ind({"alpha": "A", "beta": "B", "gamma": "C"})
        r_cba = ask_ind({"gamma": "C", "beta": "B", "alpha": "A"})
        self.assertEqual(r_abc["order_delta"], 0.0)
        self.assertEqual(r_cba["order_delta"], 0.0)
        for k in ("alpha", "beta", "gamma"):
            self.assertEqual(r_abc["probabilities"][k], r_cba["probabilities"][k])
        self.assertEqual(r_abc["confidence"], r_cba["confidence"])

    def test_clairic_spans_disambiguation_description_estimate_and_images(self):
        tokenizer = RenderingCharTokenizer()
        state = "💧 Alice paid $100 and Bob paid $100 (due 2026-11-02) for 兩千三百元."

        class ClairicScoreRuntime(FakeRuntime):
            def submit(self, request, *, on_event=None, on_complete=None):
                prompt = tokenizer.decode(request.frame.prompt_tokens)
                crit = prompt
                if "pnull_phone" in crit or "Telephone" in crit or "'phone'" in crit:
                    # Wait for reverse fwd vs rev pass by slot order: "true" vs "false"
                    idx = prompt.rfind('{"evidence":')
                    payload = json.loads(prompt[idx : prompt.find("<|im_end|>", idx)])
                    logits = [
                        -3.0 if opt["label"] == "true" else 3.0
                        for opt in payload["options"]
                    ]
                elif "Which highlighted occurrence" in crit:
                    idx = prompt.rfind('{"evidence":')
                    payload = json.loads(prompt[idx : prompt.find("<|im_end|>", idx)])
                    logits = [
                        4.0
                        if "Bob paid >>>$100<<<" in opt.get("description", "")
                        else -2.0
                        for opt in payload["options"]
                    ]
                elif "Estimate the numeric range" in crit:
                    idx = prompt.rfind('{"evidence":')
                    payload = json.loads(prompt[idx : prompt.find("<|im_end|>", idx)])
                    logits = [
                        3.5
                        if opt["label"] == "b6"
                        else (1.5 if opt["label"] in ("b5", "b7") else -2.0)
                        for opt in payload["options"]
                    ]
                else:
                    idx = prompt.rfind('{"evidence":')
                    payload = json.loads(prompt[idx : prompt.find("<|im_end|>", idx)])
                    logits = [
                        3.0 if opt["label"] == "true" else -3.0
                        for opt in payload["options"]
                    ]
                self.plans.append(Plan(logits=tuple(logits)))
                return super().submit(
                    request, on_event=on_event, on_complete=on_complete
                )

        harness = self.harness(
            ClairicScoreRuntime(), tokenizer=tokenizer, max_context=8192, vision=True
        )

        def fake_chat_json(
            exchange, messages, schema, max_tokens, deadline, *, priority, cache_salt
        ):
            if any(isinstance(m.get("content"), list) for m in messages):
                return (
                    {
                        "color": {
                            "present": True,
                            "value": "Red",
                            "present_probability": 0.99,
                            "guess": "Red",
                        },
                        "phone_number": {
                            "present": False,
                            "value": None,
                            "present_probability": 0.02,
                            "guess": None,
                        },
                    },
                    220,
                    24,
                )
            return (
                {
                    "bob_paid": "$100",
                    "due": "2026-11-02",
                    "phone": "Alice",
                    "guests": ["Alice", "Bob"],
                },
                320,
                36,
            )

        with mock.patch.object(clairic, "_run_chat_json", side_effect=fake_chat_json):
            status, _, raw = harness.request(
                "POST",
                "/v1/extract",
                {
                    "model": "clairic",
                    "state": state,
                    "options": {"return_state_text": True},
                    "fields": {
                        "bob_paid": {"type": "text", "description": "Bob's amount"},
                        "due": {"type": "date", "instructions": "Due date"},
                        "phone": {
                            "type": "text",
                            "instructions": "Telephone number",
                            "null_threshold": 0.5,
                        },
                        "guests": {
                            "type": "list",
                            "items": "text",
                            "instructions": "People listed",
                        },
                        "conf": {
                            "type": "estimate",
                            "min": 0,
                            "max": 100,
                            "instructions": "Confidence score",
                        },
                    },
                },
            )
            self.assertEqual(status, 200, raw)
            res = json.loads(raw)
            ans = res["answers"]
            sp = ans["bob_paid"]["span"]
            self.assertEqual(state[sp[0] : sp[1]], "$100")
            self.assertGreater(sp[0], state.index("Bob"))
            self.assertEqual(ans["due"]["value"], "2026-11-02")
            self.assertIsNone(ans["phone"]["value"])
            self.assertGreater(ans["phone"]["p_null"], 0.9)
            self.assertEqual(ans["phone"]["guess"], "Alice")
            self.assertEqual(ans["guests"]["value"], ["Alice", "Bob"])
            self.assertLess(ans["conf"]["p10"], ans["conf"]["median"])
            self.assertLess(ans["conf"]["median"], ans["conf"]["p90"])
            self.assertEqual(res["state_text"], state)

            # Multimodal image extraction (present field -> value, absent field -> null + high p_null)
            png_b64 = base64.b64encode(b"\x89PNG\r\n\x1a\n").decode("ascii")
            code_mm, _, raw_mm = harness.request(
                "POST",
                "/v1/clairic",
                {
                    "model": "clairic",
                    "images": [f"data:image/png;base64,{png_b64}"],
                    "state": "Swatch.",
                    "fields": {
                        "color": {"type": "text", "instructions": "Color"},
                        "phone_number": {
                            "type": "text",
                            "description": "Telephone number",
                        },
                    },
                },
            )
            self.assertEqual(code_mm, 200, raw_mm)
            mm = json.loads(raw_mm)["answers"]
            self.assertEqual(mm["color"]["value"], "Red")
            self.assertLess(mm["color"]["p_null"], 0.1)
            self.assertIsNone(mm["phone_number"]["value"])
            self.assertGreater(mm["phone_number"]["p_null"], 0.9)

        # Text-only harness rejects images cleanly with HTTP 400
        no_vis = self.harness(
            FakeRuntime(), tokenizer=CharTokenizer(), max_context=8192, vision=False
        )
        code_400, _, _ = no_vis.request(
            "POST",
            "/v1/clairic",
            {
                "model": "clairic",
                "images": [f"data:image/png;base64,{png_b64}"],
                "fields": {"color": {"type": "text"}},
            },
        )
        self.assertEqual(code_400, 400)


if __name__ == "__main__":
    unittest.main()
