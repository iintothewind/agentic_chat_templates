#!/usr/bin/env python3
"""Render tests for qwen4_fixed_template.jinja (HF-compatible Jinja env).

Qwen4 changed the wire format versus Qwen 3.x: compact think blocks,
dedicated tool turns, an always-present reasoning-effort system line,
and zero-newline parallel tool calls. These tests pin that format plus
the fork's leniency (kwargs aliases, token steering, argument parsing,
error warnings).
"""

from __future__ import annotations

import json
import unittest
from pathlib import Path

from jinja2.exceptions import TemplateError
from jinja2.ext import loopcontrols
from jinja2.sandbox import ImmutableSandboxedEnvironment

ROOT = Path(__file__).resolve().parents[1]

NL = '\n'  # newline inside assertion strings
TEMPLATE_PATH = ROOT / "qwen4_fixed_template.jinja"

SEARCH_TOOL = {
    "type": "function",
    "function": {
        "name": "search",
        "parameters": {"type": "object", "properties": {"q": {"type": "string"}}},
    },
}
CALC_TOOL = {
    "type": "function",
    "function": {
        "name": "calc",
        "parameters": {"type": "object", "properties": {"expr": {"type": "string"}}},
    },
}

WARN_ONE = (
    "\n\n⚠️ SYSTEM WARNING: The previous tool call returned an error. "
    "Diagnose the failure and retry with completely corrected arguments."
)
WARN_MULTI = (
    "\n\n⚠️ SYSTEM WARNING: 2 consecutive tool errors detected. Your previous "
    "approach is incorrect. You MUST use a fundamentally different approach or "
    "corrected arguments."
)


def compile_template(*, path: Path | None = None):
    """Mirror HuggingFace chat-template Jinja setup.

    No from_json filter is needed: the qwen4 fork's JSON-object parser for
    string tool arguments is pure Jinja, so restricted runtimes (LM Studio)
    work without custom filters.
    """
    source = (path or TEMPLATE_PATH).read_text(encoding="utf-8")

    def raise_exception(message: str):
        raise TemplateError(message)

    def tojson(x, ensure_ascii=False, **kwargs):
        return json.dumps(x, ensure_ascii=ensure_ascii, **kwargs)

    env = ImmutableSandboxedEnvironment(
        trim_blocks=True,
        lstrip_blocks=True,
        extensions=[loopcontrols],
    )
    env.filters["tojson"] = tojson
    env.globals["raise_exception"] = raise_exception
    return env.from_string(source)


def render(template, *, add_generation_prompt=False, **kwargs) -> str:
    return template.render(add_generation_prompt=add_generation_prompt, **kwargs)


def assistant_tool_call(name, arguments, *, content="", reasoning="", tool_call_id=None):
    call = {"type": "function", "function": {"name": name, "arguments": arguments}}
    if tool_call_id is not None:
        call["id"] = tool_call_id
    msg = {"role": "assistant", "content": content, "tool_calls": [call]}
    if reasoning:
        msg["reasoning_content"] = reasoning
    return msg


class Qwen4FixedChatTemplateTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.template = compile_template()

    # --- wire-format basics ---

    def test_effort_line_always_present(self):
        # Even with no system message and no tools, the leading system turn
        # carries the effort line (official Qwen4 behaviour).
        out = render(self.template, messages=[{"role": "user", "content": "hi"}])
        self.assertTrue(
            out.startswith("<|im_start|>system\nReasoning effort is set to high.<|im_end|>\n")
        )

    def test_effort_line_off_without_tools(self):
        out = render(
            self.template,
            messages=[{"role": "user", "content": "hi"}],
            reasoning_effort="off",
        )
        self.assertIn("Reasoning effort is set to off.<|im_end|>", out)

    def test_plain_user_assistant(self):
        out = render(
            self.template,
            messages=[
                {"role": "user", "content": "Hello"},
                {"role": "assistant", "content": "Hi there"},
            ],
        )
        self.assertIn("<|im_start|>user\nHello<|im_end|>", out)
        # Compact: no padding newlines around the think block.
        self.assertIn("<|im_start|>assistant\n<think></think>Hi there<|im_end|>", out)

    def test_empty_messages_raises(self):
        with self.assertRaises(TemplateError):
            render(self.template, messages=[])

    def test_unexpected_role_raises(self):
        with self.assertRaises(TemplateError) as ctx:
            render(
                self.template,
                messages=[
                    {"role": "user", "content": "hi"},
                    {"role": "function", "content": "legacy"},
                ],
            )
        self.assertIn("Unexpected message role function", str(ctx.exception))

    def test_developer_role_as_system(self):
        out = render(
            self.template,
            messages=[
                {"role": "developer", "content": "You are a coder."},
                {"role": "user", "content": "Go"},
            ],
        )
        self.assertIn("<|im_start|>system\nYou are a coder.<|im_end|>", out)

    def test_developer_mid_conversation(self):
        # Official Qwen4 allows system/developer turns anywhere; no raise.
        out = render(
            self.template,
            messages=[
                {"role": "user", "content": "q"},
                {"role": "developer", "content": "dev"},
                {"role": "assistant", "content": "a"},
            ],
        )
        self.assertEqual(out.count("<|im_start|>system"), 2)  # effort line + dev
        self.assertIn("<|im_start|>system\ndev<|im_end|>", out)

    def test_user_system_message_is_separate_turn(self):
        out = render(
            self.template,
            tools=[SEARCH_TOOL],
            messages=[
                {"role": "system", "content": "Be concise."},
                {"role": "user", "content": "find docs"},
            ],
        )
        self.assertEqual(out.count("<|im_start|>system"), 2)  # effort line + user's
        self.assertIn("Be concise.", out)

    # --- effort kwargs ---

    def test_default_effort_equals_explicit_high(self):
        msgs = [{"role": "user", "content": "q"}]
        self.assertEqual(
            render(self.template, messages=msgs),
            render(self.template, messages=msgs, reasoning_effort="high"),
        )

    def test_alias_medium_maps_to_high(self):
        out = render(
            self.template,
            messages=[{"role": "user", "content": "q"}],
            reasoning_effort="medium",
        )
        self.assertIn("Reasoning effort is set to high.", out)

    def test_alias_minimal_maps_to_low(self):
        out = render(
            self.template,
            messages=[{"role": "user", "content": "q"}],
            reasoning_effort="minimal",
        )
        self.assertIn("Reasoning effort is set to low.", out)

    def test_alias_max_maps_to_xhigh(self):
        out = render(
            self.template,
            messages=[{"role": "user", "content": "q"}],
            reasoning_effort="max",
        )
        self.assertIn("Reasoning effort is set to xhigh.", out)

    def test_alias_none_maps_to_off(self):
        out = render(
            self.template,
            messages=[{"role": "user", "content": "q"}],
            reasoning_effort="none",
        )
        self.assertIn("Reasoning effort is set to off.", out)

    def test_aliases_case_insensitive_and_trimmed(self):
        out = render(
            self.template,
            messages=[{"role": "user", "content": "q"}],
            reasoning_effort=" MEDIUM ",
        )
        self.assertIn("Reasoning effort is set to high.", out)

    def test_unknown_effort_raises(self):
        with self.assertRaises(TemplateError) as ctx:
            render(
                self.template,
                messages=[{"role": "user", "content": "q"}],
                reasoning_effort="insane",
            )
        self.assertIn("Unexpected reasoning effort insane", str(ctx.exception))

    def test_enable_thinking_false_forces_off(self):
        out = render(
            self.template,
            messages=[{"role": "user", "content": "q"}],
            enable_thinking=False,
            reasoning_effort="xhigh",
        )
        self.assertIn("Reasoning effort is set to off.", out)

    def test_enable_thinking_true_defers_to_explicit_effort(self):
        # Lenient: no conflict raise. true + explicit low keeps low.
        out = render(
            self.template,
            messages=[{"role": "user", "content": "q"}],
            enable_thinking=True,
            reasoning_effort="low",
        )
        self.assertIn("Reasoning effort is set to low.", out)

    def test_enable_thinking_true_alone_is_high(self):
        out = render(
            self.template,
            messages=[{"role": "user", "content": "q"}],
            enable_thinking=True,
        )
        self.assertIn("Reasoning effort is set to high.", out)

    def test_enable_thinking_garbage_is_lenient(self):
        # Official raises on non-boolean; the fork defers (not false -> on).
        out = render(
            self.template,
            messages=[{"role": "user", "content": "q"}],
            enable_thinking="yes",
        )
        self.assertIn("Reasoning effort is set to high.", out)

    # --- preserve_thinking ---

    def test_preserve_thinking_default_keeps_reasoning_compact(self):
        out = render(
            self.template,
            messages=[
                {"role": "user", "content": "q"},
                {"role": "assistant", "content": "a", "reasoning_content": "plan"},
            ],
        )
        self.assertIn("<|im_start|>assistant\n<think>plan</think>a<|im_end|>", out)

    def test_preserve_thinking_false_drops_before_last_user(self):
        out = render(
            self.template,
            messages=[
                {"role": "user", "content": "old"},
                {"role": "assistant", "content": "oa", "reasoning_content": "or"},
                {"role": "user", "content": "new"},
                {"role": "assistant", "content": "na", "reasoning_content": "nr"},
            ],
            preserve_thinking=False,
        )
        self.assertIn("<|im_start|>assistant\n<think></think>oa<|im_end|>", out)
        self.assertIn("<|im_start|>assistant\n<think>nr</think>na<|im_end|>", out)
        self.assertNotIn("or<", out)

    def test_preserve_thinking_false_without_user_keeps_all(self):
        # No user turn -> last_user_index=-1 -> nothing precedes it.
        out = render(
            self.template,
            messages=[
                {"role": "assistant", "content": "oa", "reasoning_content": "or"},
                {"role": "assistant", "content": "na", "reasoning_content": "nr"},
            ],
            preserve_thinking=False,
        )
        self.assertIn("<think>or</think>oa", out)
        self.assertIn("<think>nr</think>na", out)

    def test_preserve_thinking_none_is_default(self):
        msgs = [
            {"role": "user", "content": "o"},
            {"role": "assistant", "content": "a", "reasoning_content": "r"},
            {"role": "user", "content": "n"},
        ]
        self.assertEqual(
            render(self.template, messages=msgs, preserve_thinking=None),
            render(self.template, messages=msgs),
        )

    def test_preserve_thinking_garbage_drops(self):
        # Lenient: anything not exactly true behaves like false.
        out = render(
            self.template,
            messages=[
                {"role": "user", "content": "o"},
                {"role": "assistant", "content": "a", "reasoning_content": "r"},
                {"role": "user", "content": "n"},
            ],
            preserve_thinking="yes",
        )
        self.assertIn("<|im_start|>assistant\n<think></think>a<|im_end|>", out)
        self.assertNotIn("<think>r</think>", out)

    # --- reasoning rescue and authoritative keys ---

    def test_rescue_closed_think_in_content(self):
        out = render(
            self.template,
            messages=[
                {"role": "assistant", "content": "pre <think>plan</think>post"},
            ],
        )
        self.assertIn("<think>plan</think>pre\npost<|im_end|>", out)

    def test_rescue_thinking_variants(self):
        for variant in ("</thinking>", "</ think>", "</think >"):
            with self.subTest(variant=variant):
                out = render(
                    self.template,
                    messages=[
                        {
                            "role": "assistant",
                            "content": "<think>r</think>x" + variant + "y",
                        },
                    ],
                )
                # </think> wins; the variant stays as literal content.
                self.assertIn("<think>r</think>x" + variant + "y<|im_end|>", out)
                # On its own the variant closes the block.
                out = render(
                    self.template,
                    messages=[{"role": "assistant", "content": "<think>r" + variant + "y"}],
                )
                self.assertIn("<|im_start|>assistant\n<think>r</think>y<|im_end|>", out)

    def test_rescue_thinking_open_tag(self):
        out = render(
            self.template,
            messages=[{"role": "assistant", "content": "<thinking>plan</thinking>ans"}],
        )
        self.assertIn("<|im_start|>assistant\n<think>plan</think>ans<|im_end|>", out)

    def test_rescue_when_reasoning_field_is_empty(self):
        # Serializers keep null fields; that must not disable the rescue.
        for key in ("reasoning_content", "reasoning"):
            for value in (None, "", []):
                for content, expected in (
                    ("<think>plan</think>ans", "<think>plan</think>ans"),
                    ("<think>plan", "<think>plan</think>"),
                ):
                    with self.subTest(key=key, value=value, content=content):
                        out = render(
                            self.template,
                            messages=[{"role": "assistant", "content": content, key: value}],
                        )
                        self.assertIn("<|im_start|>assistant\n" + expected + "<|im_end|>", out)

    def test_rescue_output_is_compact(self):
        for content, expected in (
            ("plan\n</think>\n\nans", "<think>plan</think>ans"),
            ("<think>\nplan\n</think>\n\nans", "<think>plan</think>ans"),
            ("<think>plan\n<tool_call>x", "<think>plan</think><tool_call>x"),
            ("pre <think>plan", "<think>plan</think>pre"),
        ):
            with self.subTest(content=content):
                out = render(self.template, messages=[{"role": "assistant", "content": content}])
                self.assertIn("<|im_start|>assistant\n" + expected + "<|im_end|>", out)

    def test_rescue_unclosed_think(self):
        out = render(
            self.template,
            messages=[{"role": "assistant", "content": "<think>plan"}],
        )
        self.assertIn("<think>plan</think><|im_end|>", out)

    def test_rescue_unclosed_with_tool_call(self):
        tc = [{"type": "function", "function": {"name": "f", "arguments": {"a": "1"}}}]
        out = render(
            self.template,
            messages=[
                {
                    "role": "assistant",
                    "content": "prefix<think>reason <tool_call>",
                    "tool_calls": tc,
                },
            ],
        )
        # Reasoning rescued; the inline call stub is cut and re-rendered
        # from the structured tool_calls.
        self.assertIn("<think>reason</think>prefix<tool_call>", out)
        self.assertIn("<function=f>\n<parameter=a>\n1\n</parameter>\n</function>", out)
        self.assertEqual(out.count("<tool_call>"), 1)

    def test_reasoning_key_is_authoritative(self):
        # Non-empty reasoning suppresses rescue; a duplicated think block at
        # the head of the content is removed.
        for content in ("<think>rescued</think>tail", "real</think>\n\ntail"):
            with self.subTest(content=content):
                out = render(
                    self.template,
                    messages=[
                        {"role": "assistant", "content": content, "reasoning_content": "real"},
                    ],
                )
                self.assertIn("<|im_start|>assistant\n<think>real</think>tail<|im_end|>", out)

    def test_think_tags_in_prose_kept_with_reasoning(self):
        for content in (
            "Use `<think>` to open. More text",
            "Intro. `</think>` closes. Tail",
            "Wrap it in <think>...</think> tags",
        ):
            with self.subTest(content=content):
                out = render(
                    self.template,
                    messages=[
                        {"role": "assistant", "content": content, "reasoning_content": "r"},
                    ],
                )
                self.assertIn("<think>r</think>" + content + "<|im_end|>", out)

    def test_inline_tool_call_markup_cut_but_prose_kept(self):
        inline = "<tool_call>\n<function=f>\n</function>\n</tool_call>"
        for content, expected in (
            ("The <tool_call> tag is x", "The <tool_call> tag is x"),
            ("go " + inline, "go"),
            ("The <tool_call> tag " + inline, "The <tool_call> tag"),
        ):
            with self.subTest(content=content):
                out = render(self.template, messages=[assistant_tool_call("f", {}, content=content)])
                self.assertIn("<think></think>" + expected + inline + "<|im_end|>", out)

    def test_reasoning_key_precedence(self):
        out = render(
            self.template,
            messages=[
                {
                    "role": "assistant",
                    "content": "a",
                    "reasoning_content": "RC",
                    "reasoning": "R",
                },
            ],
        )
        self.assertIn("<think>RC</think>", out)
        self.assertNotIn("<think>R</think>", out)

    def test_rescue_suppressed_when_preserve_drops(self):
        # Dropping reasoning must not resurrect it via content rescue.
        out = render(
            self.template,
            messages=[
                {"role": "user", "content": "o"},
                {"role": "assistant", "content": "<think>secret</think>a"},
                {"role": "user", "content": "n"},
            ],
            preserve_thinking=False,
        )
        # Reasoning was NOT resurrected: the think tags stay literal
        # content (official-compatible) and the think block is empty.
        self.assertIn(
            "<|im_start|>assistant\n<think></think><think>secret</think>a<|im_end|>",
            out,
        )

    def test_reasoning_list_parts(self):
        out = render(
            self.template,
            messages=[
                {
                    "role": "assistant",
                    "content": "a",
                    "reasoning": [
                        {"type": "text", "text": "p1"},
                        {"type": "text", "text": "p2"},
                    ],
                },
            ],
        )
        self.assertIn("<think>p1p2</think>a<|im_end|>", out)

    def test_control_tokens_stripped_from_assistant_content(self):
        out = render(
            self.template,
            messages=[{"role": "assistant", "content": "a<|think_high|>b"}],
        )
        self.assertIn("<think></think>ab<|im_end|>", out)
        # Stripped, not re-parsed into a rescue.
        self.assertIn("Reasoning effort is set to high.", out)

    # --- tools and tool arguments ---

    def test_tools_envelope_rendering(self):
        out = render(
            self.template,
            tools=[SEARCH_TOOL],
            messages=[{"role": "user", "content": "q"}],
        )
        self.assertIn("<tools>", out)
        self.assertIn(json.dumps(SEARCH_TOOL, ensure_ascii=False), out)

    def test_bare_function_schema_wrapped_in_envelope(self):
        bare = {"name": "search", "parameters": {"type": "object"}}
        out = render(
            self.template,
            tools=[bare],
            messages=[{"role": "user", "content": "q"}],
        )
        self.assertIn(
            json.dumps({"type": "function", "function": bare}, ensure_ascii=False),
            out,
        )

    def test_non_mapping_tool_raises(self):
        with self.assertRaises(TemplateError) as ctx:
            render(
                self.template,
                tools=["notadict"],
                messages=[{"role": "user", "content": "q"}],
            )
        self.assertIn("Unexpected tool spec notadict", str(ctx.exception))

    def test_dict_args_rendering(self):
        out = render(
            self.template,
            messages=[
                assistant_tool_call(
                    "f", {"a": None, "b": 2, "c": "s", "d": [1, {"e": True}]}
                )
            ],
        )
        self.assertIn("<parameter=a>\nnull\n</parameter>", out)
        self.assertIn("<parameter=b>\n2\n</parameter>", out)
        self.assertIn("<parameter=c>\ns\n</parameter>", out)
        self.assertIn('<parameter=d>\n[1, {"e": true}]\n</parameter>', out)

    def test_parallel_calls_back_to_back(self):
        out = render(
            self.template,
            messages=[
                assistant_tool_call(
                    "search", {"q": "x"}, content="let me look", tool_call_id="c1"
                ),
            ],
        )
        # single call: content directly followed by the tag, no newline
        self.assertIn("let me look<tool_call>\n<function=search>", out)
        msg = assistant_tool_call("search", {"q": "x"}, tool_call_id="c1")
        msg["tool_calls"].append(
            {"type": "function", "function": {"name": "calc", "arguments": {"expr": "1+1"}}}
        )
        out = render(self.template, messages=[msg])
        # zero newlines between parallel calls
        self.assertIn("</tool_call><tool_call>", out)
        self.assertEqual(out.count("<tool_call>\n"), out.count("</tool_call>"))
        self.assertNotIn("</tool_call>\n<tool_call>", out)

    def test_flat_tool_call_shape(self):
        out = render(
            self.template,
            messages=[
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [{"name": "f", "arguments": {"a": "1"}}],
                },
            ],
        )
        self.assertIn("<function=f>\n<parameter=a>\n1\n</parameter>\n</function>", out)

    def test_non_string_arg_name_tojson(self):
        out = render(
            self.template,
            messages=[
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {"type": "function", "function": {"name": "f", "arguments": {1: "x"}}}
                    ],
                },
            ],
        )
        self.assertIn("<parameter=1>\nx\n</parameter>", out)

    def test_string_args_default_raw(self):
        out = render(
            self.template,
            messages=[
                assistant_tool_call("f", '{"cmd": "ls", "n": 2}'),
            ],
        )
        self.assertIn('<function=f>\n{"cmd": "ls", "n": 2}\n</function>', out)

    def test_string_args_parse_expands(self):
        out = render(
            self.template,
            messages=[assistant_tool_call("f", '{"cmd": "ls", "n": 2}')],
            parse_string_arguments=True,
        )
        self.assertIn("<parameter=cmd>\nls\n</parameter>", out)
        self.assertIn("<parameter=n>\n2\n</parameter>", out)

    def test_string_args_parse_fallback_raw(self):
        # Non-object JSON cannot be expanded; falls back to raw text.
        out = render(
            self.template,
            messages=[assistant_tool_call("f", "[1,2]")],
            parse_string_arguments=True,
        )
        self.assertIn("<function=f>\n[1,2]\n</function>", out)

    def test_string_args_strict_raises(self):
        with self.assertRaises(TemplateError) as ctx:
            render(
                self.template,
                messages=[assistant_tool_call("f", '{"cmd": "ls"}')],
                strict_tool_arguments=True,
            )
        self.assertIn("must be a JSON object", str(ctx.exception))

    def test_string_args_empty_renders_no_body(self):
        out = render(
            self.template,
            messages=[assistant_tool_call("noop", "")],
        )
        self.assertIn("<function=noop>\n</function>", out)

    def test_non_dict_args_raise(self):
        with self.assertRaises(TemplateError) as ctx:
            render(
                self.template,
                messages=[assistant_tool_call("f", 5)],
            )
        self.assertIn("Unexpected argument types. Expected dict.", str(ctx.exception))

    def test_tool_turns_are_dedicated(self):
        out = render(
            self.template,
            messages=[
                assistant_tool_call("f", {}, tool_call_id="c1"),
                {"role": "tool", "tool_call_id": "c1", "content": "res"},
            ],
        )
        self.assertIn("<|im_start|>tool\nres\n<|im_end|>", out)
        self.assertNotIn("tool_response", out)

    # --- tool-result reordering ---

    def test_reorder_by_tool_call_id(self):
        out = render(
            self.template,
            messages=[
                {"role": "user", "content": "q"},
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {"id": "c1", "type": "function", "function": {"name": "f", "arguments": {}}},
                        {"id": "c2", "type": "function", "function": {"name": "g", "arguments": {}}},
                    ],
                },
                {"role": "tool", "tool_call_id": "c2", "content": "r2"},
                {"role": "tool", "tool_call_id": "c1", "content": "r1"},
            ],
        )
        self.assertLess(out.index("r1"), out.index("r2"))

    def test_unresolved_ids_keep_input_order(self):
        out = render(
            self.template,
            messages=[
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {"id": "c1", "type": "function", "function": {"name": "f", "arguments": {}}}
                    ],
                },
                {"role": "tool", "content": "no id here"},
                {"role": "tool", "tool_call_id": "c9", "content": "bad id"},
            ],
        )
        self.assertLess(out.index("no id here"), out.index("bad id"))

    def test_media_content_blocks_reorder(self):
        out = render(
            self.template,
            messages=[
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {"id": "c1", "type": "function", "function": {"name": "f", "arguments": {}}},
                        {"id": "c2", "type": "function", "function": {"name": "g", "arguments": {}}},
                    ],
                },
                {"role": "tool", "tool_call_id": "c2", "content": "r2"},
                {"role": "tool", "tool_call_id": "c1", "content": [{"type": "image_url", "image_url": {"url": "u"}}]},
                {"role": "tool", "tool_call_id": "c1", "content": "r1b"},
            ],
        )
        # Media in the run makes it unresolved: input order is kept.
        self.assertLess(out.index("r2"), out.index("<|vision_start|>"))

    def test_duplicate_tool_call_id_emits_both(self):
        out = render(
            self.template,
            messages=[
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {"id": "c1", "type": "function", "function": {"name": "f", "arguments": {}}}
                    ],
                },
                {"role": "tool", "tool_call_id": "c1", "content": "A"},
                {"role": "tool", "tool_call_id": "c1", "content": "B"},
            ],
        )
        self.assertIn("tool\nA", out)
        self.assertIn("tool\nB", out)

    # --- multimodal ---

    def test_image_and_video_parts(self):
        out = render(
            self.template,
            messages=[
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "look"},
                        {"type": "image_url", "image_url": {"url": "u"}},
                        {"type": "video", "video": "v"},
                    ],
                },
            ],
        )
        self.assertIn("<|vision_start|><|image_pad|><|vision_end|>", out)
        self.assertIn("<|vision_start|><|video_pad|><|vision_end|>", out)

    def test_audio_part(self):
        out = render(
            self.template,
            messages=[
                {"role": "user", "content": [{"type": "audio", "audio": {"url": "u"}}]},
            ],
        )
        self.assertIn("<|audio_start|><|audio_pad|><|audio_end|>", out)

    def test_string_parts_verbatim(self):
        out = render(
            self.template,
            messages=[{"role": "user", "content": ["hello", " world"]}],
        )
        self.assertIn("hello world", out)
        self.assertNotIn("<|vision_start|>", out)

    def test_non_mapping_part_stringified(self):
        out = render(self.template, messages=[{"role": "user", "content": [42, "x"]}])
        self.assertIn("user\n42x<|im_end|>", out)

    def test_system_image_raises(self):
        with self.assertRaises(TemplateError) as ctx:
            render(
                self.template,
                messages=[
                    {"role": "system", "content": [{"type": "image_url", "image_url": {"url": "u"}}]},
                    {"role": "user", "content": "q"},
                ],
            )
        self.assertIn("System message cannot contain images.", str(ctx.exception))

    def test_system_video_raises(self):
        with self.assertRaises(TemplateError):
            render(
                self.template,
                messages=[
                    {"role": "system", "content": [{"type": "video", "video": "v"}]},
                    {"role": "user", "content": "q"},
                ],
            )

    def test_add_vision_id(self):
        out = render(
            self.template,
            messages=[
                {
                    "role": "user",
                    "content": [
                        {"type": "image_url", "image_url": {"url": "u"}},
                        {"type": "text", "text": "x"},
                    ],
                },
            ],
            add_vision_id=True,
        )
        self.assertIn("Picture 1: <|vision_start|>", out)

    def test_add_vision_id_counts_tool_images(self):
        out = render(
            self.template,
            messages=[
                {"role": "user", "content": [{"type": "image"}]},
                assistant_tool_call("f", {}, tool_call_id="c1"),
                {"role": "tool", "tool_call_id": "c1", "content": [{"type": "image"}]},
            ],
            add_vision_id=True,
        )
        self.assertIn("<|im_start|>tool\nPicture 2: ", out)

    def test_null_media_fields_ignored(self):
        for part in (
            {"type": "text", "text": "hello", "image_url": None},
            {"text": "hello", "image": None},
        ):
            with self.subTest(part=part):
                out = render(self.template, messages=[{"role": "user", "content": [part]}])
                self.assertIn("<|im_start|>user\nhello<|im_end|>", out)

    def test_untyped_media_parts_detected(self):
        out = render(self.template, messages=[{"role": "user", "content": [{"image_url": {"url": "u"}}]}])
        self.assertIn("<|image_pad|>", out)

    def test_mapping_content_tojson(self):
        out = render(self.template, messages=[{"role": "user", "content": {"k": "v"}}])
        self.assertIn('{"k": "v"}', out)

    def test_unknown_part_type_raises(self):
        with self.assertRaises(TemplateError) as ctx:
            render(
                self.template,
                messages=[{"role": "user", "content": [{"type": "file", "file": {"x": 1}}]}],
            )
        self.assertIn("Unexpected content part type file", str(ctx.exception))

    # --- prompt-level thinking control ---

    def test_system_token_steers_and_strips(self):
        out = render(
            self.template,
            messages=[
                {"role": "system", "content": "base <|think_low|> tail"},
                {"role": "user", "content": "q"},
            ],
        )
        self.assertIn("Reasoning effort is set to low.", out)
        self.assertIn("<|im_start|>system\nbase  tail<|im_end|>", out)
        self.assertNotIn("<|think_low|>", out)

    def test_first_system_later_token_wins(self):
        out = render(
            self.template,
            messages=[
                {"role": "system", "content": "a <|think_off|> b <|think_xhigh|> c"},
                {"role": "user", "content": "q"},
            ],
        )
        self.assertIn("Reasoning effort is set to xhigh.", out)

    def test_last_user_steers_and_strips(self):
        out = render(
            self.template,
            messages=[
                {"role": "user", "content": "u1 <|think_low|>"},
                {"role": "assistant", "content": "a"},
                {"role": "user", "content": "u2 <|think_off|>"},
            ],
        )
        self.assertIn("Reasoning effort is set to off.", out)
        # Only the last user turn is steered; earlier ones stay verbatim.
        self.assertIn("u1 <|think_low|>", out)
        self.assertNotIn("u2 <|think_off|>", out)

    def test_effort_tokens_match_kwarg_ladder(self):
        # Each token must resolve like the same-named reasoning_effort value.
        for effort in ("off", "low", "medium", "high", "xhigh", "minimal", "max"):
            line = render(
                self.template,
                messages=[{"role": "user", "content": "q"}],
                reasoning_effort=effort,
            ).split("<|im_end|>")[0]
            for role in ("system", "user"):
                with self.subTest(effort=effort, role=role):
                    msgs = [{"role": role, "content": "x <|think_" + effort + "|>"}]
                    if role == "system":
                        msgs.append({"role": "user", "content": "q"})
                    out = render(self.template, messages=msgs)
                    self.assertEqual(out.split("<|im_end|>")[0], line)

    def test_user_off_wins_within_message(self):
        out = render(
            self.template,
            messages=[{"role": "user", "content": "<|think_high|> go <|think_off|>"}],
        )
        self.assertIn("Reasoning effort is set to off.", out)
        self.assertNotIn("<|think", out)

    def test_tokens_verbatim_in_tool_payload(self):
        out = render(
            self.template,
            messages=[
                assistant_tool_call("f", {}, tool_call_id="c1"),
                {"role": "tool", "tool_call_id": "c1", "content": "out <|think_off|> here"},
            ],
        )
        self.assertIn("out <|think_off|> here", out)
        self.assertIn("Reasoning effort is set to high.", out)

    def test_tokens_verbatim_in_second_system(self):
        out = render(
            self.template,
            messages=[
                {"role": "system", "content": "first"},
                {"role": "user", "content": "q"},
                {"role": "system", "content": "second <|think_low|>"},
                {"role": "assistant", "content": "a"},
            ],
        )
        self.assertIn("second <|think_low|>", out)
        self.assertIn("Reasoning effort is set to high.", out)

    def test_think_on_uses_kwarg_effort(self):
        out = render(
            self.template,
            messages=[{"role": "user", "content": "<|think_on|>"}],
            reasoning_effort="low",
        )
        self.assertIn("Reasoning effort is set to low.", out)

    def test_think_on_overrides_kwarg_off(self):
        out = render(
            self.template,
            messages=[{"role": "user", "content": "<|think_on|>"}],
            reasoning_effort="off",
        )
        self.assertIn("Reasoning effort is set to high.", out)

    # --- tool error warnings ---

    def test_error_warning_in_tool_turn(self):
        out = render(
            self.template,
            messages=[{"role": "tool", "content": "sh: foo: command not found"}],
        )
        self.assertIn("<|im_start|>tool\nsh: foo: command not found" + WARN_ONE + "\n<|im_end|>", out)

    def test_head_anchor_no_false_positive(self):
        # Error prose beyond the first 200 chars must not trigger.
        out = render(
            self.template,
            messages=[{"role": "tool", "content": "Build log:\n" + "x" * 250 + " command not found"}],
        )
        self.assertNotIn("SYSTEM WARNING", out)

    def test_json_error_field_detection(self):
        out = render(self.template, messages=[{"role": "tool", "content": '{"error": "boom", "status": "failed"}'}])
        self.assertIn("SYSTEM WARNING", out)
        out = render(self.template, messages=[{"role": "tool", "content": '{"error": null, "status": "ok"}'}])
        self.assertNotIn("SYSTEM WARNING", out)

    def test_code_head_no_warning(self):
        out = render(
            self.template,
            messages=[{"role": "tool", "content": "console.error('x') command not found"}],
        )
        self.assertNotIn("SYSTEM WARNING", out)

    def test_exit_code_zero_no_warning(self):
        out = render(self.template, messages=[{"role": "tool", "content": "done, exit code: 0"}])
        self.assertNotIn("SYSTEM WARNING", out)

    def test_consecutive_failures_warning_and_guard(self):
        out = render(
            self.template,
            messages=[
                assistant_tool_call("f", {}, tool_call_id="c1"),
                {"role": "tool", "tool_call_id": "c1", "content": "error: first fail"},
                assistant_tool_call("f", {}, tool_call_id="c2"),
                {"role": "tool", "tool_call_id": "c2", "content": "error: second fail"},
            ],
            add_generation_prompt=True,
        )
        self.assertIn(WARN_ONE, out)
        self.assertIn(WARN_MULTI, out)
        # Generation prompt closes the think block after repeated failures.
        self.assertTrue(out.endswith("<|im_start|>assistant\n<think></think>"))

    def test_parallel_failures_count_as_one_round(self):
        out = render(
            self.template,
            messages=[
                assistant_tool_call("f", {}, tool_call_id="c1"),
                {"role": "tool", "tool_call_id": "c1", "content": "error: a"},
                {"role": "tool", "tool_call_id": "c1", "content": "error: b"},
            ],
            add_generation_prompt=True,
        )
        self.assertEqual(out.count(WARN_ONE), 2)
        self.assertNotIn(WARN_MULTI, out)
        self.assertTrue(out.endswith("<|im_start|>assistant\n<think>"))

    def test_user_turn_resets_failures(self):
        out = render(
            self.template,
            messages=[
                assistant_tool_call("f", {}, tool_call_id="c1"),
                {"role": "tool", "tool_call_id": "c1", "content": "error: first fail"},
                assistant_tool_call("f", {}, tool_call_id="c2"),
                {"role": "tool", "tool_call_id": "c2", "content": "error: second fail"},
                {"role": "user", "content": "again"},
            ],
            add_generation_prompt=True,
        )
        self.assertTrue(out.endswith("<|im_start|>assistant\n<think>"))

    def test_assistant_turn_resets_failure_state(self):
        out = render(
            self.template,
            messages=[
                {"role": "tool", "content": "command not found"},
                {"role": "assistant", "content": "retrying"},
            ],
            add_generation_prompt=True,
        )
        self.assertTrue(out.endswith("<|im_start|>assistant\n<think>"))

    def test_inject_tool_error_warnings_false(self):
        out = render(
            self.template,
            messages=[{"role": "tool", "content": "command not found"}],
            inject_tool_error_warnings=False,
        )
        self.assertNotIn("SYSTEM WARNING", out)

    # --- tool instructions ---

    def test_verbose_instructions_default_has_think_bullets(self):
        out = render(
            self.template,
            tools=[SEARCH_TOOL],
            messages=[{"role": "user", "content": "q"}],
        )
        self.assertIn("<IMPORTANT>", out)
        self.assertIn("ALL explanation and reasoning MUST be placed strictly inside", out)
        self.assertIn("back to back with NO newline between them", out)

    def test_verbose_instructions_false_official_only(self):
        out = render(
            self.template,
            tools=[SEARCH_TOOL],
            messages=[{"role": "user", "content": "q"}],
            verbose_tool_instructions=False,
        )
        self.assertIn("# Tools", out)
        self.assertNotIn("<IMPORTANT>", out)

    def test_plain_instructions_when_effort_off(self):
        out = render(
            self.template,
            tools=[SEARCH_TOOL],
            messages=[{"role": "user", "content": "q"}],
            reasoning_effort="off",
        )
        self.assertIn("<IMPORTANT>", out)
        self.assertNotIn("ALL explanation and reasoning", out)

    def test_no_instructions_without_tools(self):
        out = render(self.template, messages=[{"role": "user", "content": "q"}])
        self.assertNotIn("# Tools", out)
        self.assertNotIn("<IMPORTANT>", out)

    # --- generation prompt ---

    def test_generation_prompt_compact_no_trailing_newline(self):
        out = render(
            self.template,
            messages=[{"role": "user", "content": "q"}],
            add_generation_prompt=True,
        )
        self.assertTrue(out.endswith("<|im_start|>assistant\n<think>"))

    def test_generation_prompt_off_prefill(self):
        out = render(
            self.template,
            messages=[{"role": "user", "content": "q"}],
            reasoning_effort="off",
            add_generation_prompt=True,
        )
        self.assertTrue(out.endswith("<|im_start|>assistant\n<think></think>"))


if __name__ == "__main__":
    unittest.main()