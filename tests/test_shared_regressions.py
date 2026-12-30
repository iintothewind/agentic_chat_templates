#!/usr/bin/env python3
"""Regressions shared by the older templates (Qwen 3.6 / 3.8, Gemma 4).

The Qwen4 equivalents live in test_qwen4_fixed_template.py, because its
wire format differs.
"""

import unittest
from pathlib import Path

from test_qwen36_fixed_template import compile_template, render

ROOT = Path(__file__).resolve().parents[1]
USER = {"role": "user", "content": "q"}
INLINE = "<tool_call>\n<function=f>\n</function>\n</tool_call>"


def _call(*ids, content="", **kw):
    calls = [{"id": i, "type": "function", "function": {"name": "f", "arguments": {}}} for i in ids]
    return {"role": "assistant", "content": content, "tool_calls": calls, **kw}


def _error(call_id):
    return {"role": "tool", "tool_call_id": call_id, "content": "error: boom"}


class Qwen3SharedRegressionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.templates = {
            name: compile_template(path=ROOT / f"{name}_fixed_template.jinja")
            for name in ("qwen36", "qwen38")
        }

    def _assert_assistant(self, message, expected):
        for name, template in self.templates.items():
            with self.subTest(template=name, message=message):
                out = render(template, messages=[USER, message])
                self.assertIn("<|im_start|>assistant\n" + expected + "<|im_end|>", out)

    def test_empty_reasoning_field_does_not_disable_rescue(self):
        for value in (None, "", "  "):
            self._assert_assistant(
                {"role": "assistant", "content": "<think>plan</think>ans", "reasoning_content": value},
                "<think>\nplan\n</think>\n\nans",
            )

    def test_rescue_thinking_open_tag(self):
        self._assert_assistant(
            {"role": "assistant", "content": "<thinking>plan</thinking>ans"},
            "<think>\nplan\n</think>\n\nans",
        )

    def test_duplicated_think_block_removed(self):
        for content in ("<think>dup</think>\n\nans", "r</think>ans"):
            self._assert_assistant(
                {"role": "assistant", "content": content, "reasoning_content": "r"},
                "<think>\nr\n</think>\n\nans",
            )

    def test_think_tags_in_prose_kept(self):
        for content in ("Use `<think>` to open. More", "Intro. `</think>` closes. Tail"):
            self._assert_assistant(
                {"role": "assistant", "content": content, "reasoning_content": "r"},
                "<think>\nr\n</think>\n\n" + content,
            )

    def test_tool_call_tag_in_prose_kept_but_inline_markup_cut(self):
        for content, kept in (
            ("The <tool_call> tag is x", "The <tool_call> tag is x"),
            ("go " + INLINE, "go"),
        ):
            self._assert_assistant(
                _call("a", content=content, reasoning_content="r"),
                "<think>\nr\n</think>\n\n" + kept + "\n\n" + INLINE,
            )

    def test_null_media_fields_ignored(self):
        for name, template in self.templates.items():
            for part in (
                {"type": "text", "text": "hello", "image_url": None, "video": None},
                {"text": "hello", "image": None},
            ):
                with self.subTest(template=name, part=part):
                    out = render(template, messages=[{"role": "user", "content": [part]}])
                    self.assertIn("<|im_start|>user\nhello<|im_end|>", out)

    def test_untyped_media_parts_detected(self):
        for name, template in self.templates.items():
            for part, pad in (
                ({"image_url": {"url": "u"}}, "<|image_pad|>"),
                ({"type": "input_image", "image_url": "u"}, "<|image_pad|>"),
                ({"video": "v"}, "<|video_pad|>"),
            ):
                with self.subTest(template=name, part=part):
                    out = render(template, messages=[{"role": "user", "content": [part]}])
                    self.assertIn(pad, out)


class FailureRoundTests(unittest.TestCase):
    """Consecutive failures are counted per assistant round."""

    CLOSED = {
        "qwen36": "<think>\n</think>\n",
        "qwen38": "<think>\n</think>\n",
        "gemma4": "<|channel>thought\n<channel|>",
    }

    def _render(self, name, messages):
        return render(
            compile_template(path=ROOT / f"{name}_fixed_template.jinja"),
            messages=[USER, *messages],
            add_generation_prompt=True,
        )

    def test_parallel_failures_count_once(self):
        for name, closed in self.CLOSED.items():
            with self.subTest(template=name):
                out = self._render(name, [_call("a", "b"), _error("a"), _error("b")])
                self.assertEqual(out.count("The previous tool call returned an error"), 2)
                self.assertNotIn("consecutive tool errors", out)
                self.assertFalse(out.endswith(closed))

    def test_failures_in_two_rounds_trigger_guard(self):
        for name, closed in self.CLOSED.items():
            with self.subTest(template=name):
                out = self._render(name, [_call("a"), _error("a"), _call("b"), _error("b")])
                self.assertIn("2 consecutive tool errors detected", out)
                self.assertTrue(out.endswith(closed))


if __name__ == "__main__":
    unittest.main()
