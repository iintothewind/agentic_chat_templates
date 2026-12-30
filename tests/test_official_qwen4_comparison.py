#!/usr/bin/env python3
"""Permanent comparison against the OFFICIAL Qwen4 chat template.

The official template (Qwen/Qwen4-35B-A3B, shipped at
tokenizer-compat/chat_template.jinja) only accepts a mapping for
tool_call.arguments: it raises on non-empty strings. So a JSON string
cannot be fed to it directly; the comparison renders the same value
twice:

  official  arguments as a real dict
  fork      arguments as a JSON string with parse_string_arguments=true

The tool-call fragment must be identical.

Full renders are compared too, on inputs the official template accepts
and with the fork's official-parity kwargs (verbose_tool_instructions
= false, inject_tool_error_warnings = false). On those inputs the fork
must be byte-identical to the official template: Qwen4's hybrid
DeltaNet + sparse attention makes stray bytes around think/tool_call
boundaries cost cache rollbacks, so exactness is the top priority.

The official template wraps assistant bodies in {% generation %} tags
(inference token-budget markers) that plain Jinja2 cannot parse, so
they are stripped before compiling. Stripping is output-neutral: the
fork has no generation tags and the full-render comparisons below must
still match byte-for-byte.

The fetch is cached under tests/_official_qwen4/ (git-ignored) and the
comparison is skipped when the network is unavailable.
"""

import json
import random
import re
import string
import unittest
import urllib.request
from pathlib import Path

from jinja2.exceptions import TemplateError
from jinja2.ext import loopcontrols
from jinja2.sandbox import ImmutableSandboxedEnvironment

ROOT = Path(__file__).resolve().parents[1]
TESTS = ROOT / "tests"

OFFICIAL_URL = (
    "https://huggingface.co/Qwen/Qwen4-35B-A3B"
    "/raw/main/tokenizer-compat/chat_template.jinja"
)
CACHE = TESTS / "_official_qwen4"

GEN_TAG = re.compile(r"\{%-?\s*(?:end)?generation\s*-?%\}")

# Fork kwargs that keep the render official-identical: the fork's extra
# IMPORTANT block and tool-error warnings are fork-only additions.
PARITY_KW = {
    "verbose_tool_instructions": False,
    "inject_tool_error_warnings": False,
}


def _env():
    def re_(m):
        raise TemplateError(m)

    def tj(x, ensure_ascii=False, **k):
        return json.dumps(x, ensure_ascii=ensure_ascii, **k)

    e = ImmutableSandboxedEnvironment(
        trim_blocks=True, lstrip_blocks=True, extensions=[loopcontrols]
    )
    e.filters["tojson"] = tj
    e.globals["raise_exception"] = re_
    return e


def _official_template():
    """Fetch (and cache) the official template; None when unavailable.

    Only a failed download returns None. A template that no longer
    compiles must fail the tests instead of silently skipping them.
    """
    CACHE.mkdir(exist_ok=True)
    path = CACHE / "qwen4-35b-a3b.jinja"
    try:
        if not path.exists():
            path.write_bytes(urllib.request.urlopen(OFFICIAL_URL, timeout=30).read())
    except OSError:
        return None
    return _env().from_string(GEN_TAG.sub("", path.read_text(encoding="utf-8")))


def _frag(template, args, **kw):
    out = template.render(
        messages=[
            {"role": "user", "content": "run"},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [{"type": "function", "function": {"name": "f", "arguments": args}}],
            },
        ],
        **kw,
    )
    i = out.index("<tool_call>")
    j = out.index("</tool_call>")
    return out[i : j + len("</tool_call>")]


def _cases(seed, count):
    rnd = random.Random(seed)
    pool = string.printable + "你好世界éüñ🙂\U0001f600"
    stress = ',{}[]"\\: \n\t'

    def rstr():
        k = rnd.randint(0, 3)
        if k == 0:
            return "".join(rnd.choice(pool) for _ in range(rnd.randint(0, 12)))
        if k == 1:
            return "".join(rnd.choice(stress) for _ in range(rnd.randint(0, 10)))
        if k == 2:
            return ""
        return " ".join(
            "".join(rnd.choice(pool) for _ in range(rnd.randint(0, 6)))
            for _ in range(rnd.randint(1, 4))
        )

    def rval(d=0):
        k = rnd.randint(0, 6 if d < 2 else 4)
        if k == 0:
            return rstr()
        if k == 1:
            return rnd.randint(-1000, 1000)
        if k == 2:
            return round(rnd.uniform(-100, 100), 3)
        if k == 3:
            return rnd.choice([True, False])
        if k == 4:
            return None
        if k == 5:
            return [rval(d + 1) for _ in range(rnd.randint(0, 3))]
        return {f"n{i}": rval(d + 1) for i in range(rnd.randint(0, 3))}

    return [
        ({f"k{j}": rval() for j in range(rnd.randint(0, 4))}) for _ in range(count)
    ]


TOOL = {
    "type": "function",
    "function": {
        "name": "search",
        "description": "web search",
        "parameters": {"type": "object", "properties": {"q": {"type": "string"}}},
    },
}

# Full-render parity cases: inputs the official template accepts, exercising
# the wire format (think blocks, tool turns, reordering, media, efforts).
FULL_CASES = [
    (
        "simple",
        [
            {"role": "system", "content": "You are helpful."},
            {"role": "user", "content": "hi"},
            {"role": "assistant", "content": "hello"},
        ],
        {"add_generation_prompt": True},
    ),
    (
        "reasoning",
        [
            {"role": "user", "content": "q"},
            {"role": "assistant", "content": "a", "reasoning_content": "plan\nstep"},
        ],
        {"add_generation_prompt": True},
    ),
    (
        "tool_calls_and_results",
        [
            {"role": "user", "content": "q"},
            {
                "role": "assistant",
                "content": "looking",
                "tool_calls": [
                    {"id": "c1", "type": "function", "function": {"name": "search", "arguments": {"q": "x"}}},
                    {"id": "c2", "type": "function", "function": {"name": "search", "arguments": {"q": "y"}}},
                ],
            },
            {"role": "tool", "tool_call_id": "c1", "content": "r1"},
            {"role": "tool", "tool_call_id": "c2", "content": "r2"},
        ],
        {"add_generation_prompt": True},
    ),
    (
        "reorder_by_id",
        [
            {"role": "user", "content": "q"},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {"id": "c1", "type": "function", "function": {"name": "search", "arguments": {"q": "x"}}},
                    {"id": "c2", "type": "function", "function": {"name": "search", "arguments": {"q": "y"}}},
                ],
            },
            {"role": "tool", "tool_call_id": "c2", "content": "r2"},
            {"role": "tool", "tool_call_id": "c1", "content": "r1"},
        ],
        {"add_generation_prompt": True},
    ),
    (
        "preserve_false",
        [
            {"role": "user", "content": "old"},
            {"role": "assistant", "content": "oa", "reasoning_content": "or"},
            {"role": "user", "content": "new"},
            {"role": "assistant", "content": "na", "reasoning_content": "nr"},
        ],
        {"preserve_thinking": False, "add_generation_prompt": True},
    ),
    ("effort_off", [{"role": "user", "content": "q"}], {"reasoning_effort": "off", "add_generation_prompt": True}),
    ("effort_low", [{"role": "user", "content": "q"}], {"reasoning_effort": "low"}),
    ("effort_xhigh", [{"role": "user", "content": "q"}], {"reasoning_effort": "xhigh"}),
    ("user_only", [{"role": "user", "content": "q"}], {"add_generation_prompt": True}),
    (
        "developer_and_system_mid",
        [
            {"role": "developer", "content": "dev instr"},
            {"role": "user", "content": "q"},
            {"role": "system", "content": "mid sys"},
            {"role": "assistant", "content": "a"},
        ],
        {},
    ),
    (
        "media",
        [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "look"},
                    {"type": "image_url", "image_url": {"url": "u"}},
                    {"type": "video", "video": "v"},
                ],
            },
        ],
        {},
    ),
    (
        "text_part_with_null_media_fields",
        [
            {
                "role": "user",
                "content": [{"type": "text", "text": "hello", "image_url": None, "video": None}],
            },
        ],
        {},
    ),
    (
        "tool_call_tag_in_prose",
        [
            {"role": "user", "content": "q"},
            {
                "role": "assistant",
                "content": "The <tool_call> tag is special",
                "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "f", "arguments": {}}}],
            },
        ],
        {},
    ),
    (
        "audio",
        [{"role": "user", "content": [{"type": "audio", "audio": {"url": "u"}}]}],
        {},
    ),
    (
        "unresolved_reorder",
        [
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "f", "arguments": {}}}],
            },
            {"role": "tool", "content": "no id here"},
            {"role": "tool", "tool_call_id": "c9", "content": "bad id"},
        ],
        {},
    ),
    (
        "list_reasoning",
        [
            {
                "role": "assistant",
                "content": "a",
                "reasoning": [{"type": "text", "text": "p1"}, {"type": "text", "text": "p2"}],
            },
        ],
        {},
    ),
    ("empty_assistant", [{"role": "user", "content": "q"}, {"role": "assistant", "content": ""}], {}),
    (
        "multiline_system",
        [{"role": "system", "content": "line1\nline2\n"}, {"role": "user", "content": "q"}],
        {},
    ),
    (
        "none_args",
        [
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [{"type": "function", "function": {"name": "f"}}],
            },
        ],
        {},
    ),
]


class OfficialQwen4ComparisonTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.official = _official_template()
        cls.fork = _env().from_string(
            (ROOT / "qwen4_fixed_template.jinja").read_text(encoding="utf-8")
        )
        cls.cases = _cases(20261230, 200)

    def test_tool_call_fragments_match(self):
        if self.official is None:
            self.skipTest("official Qwen4 template unavailable")
        for obj in self.cases:
            raw = json.dumps(obj)
            with self.subTest(raw=raw[:60]):
                self.assertEqual(
                    _frag(self.fork, raw, parse_string_arguments=True),
                    _frag(self.official, obj),
                )

    def test_full_render_matches(self):
        if self.official is None:
            self.skipTest("official Qwen4 template unavailable")
        for name, msgs, kw in FULL_CASES:
            for tools in (None, [TOOL]):
                with self.subTest(case=name, tools=bool(tools)):
                    merged = {**PARITY_KW, **kw, "tools": tools}
                    self.assertEqual(
                        self.fork.render(messages=msgs, **merged),
                        self.official.render(messages=msgs, **merged),
                    )


if __name__ == "__main__":
    unittest.main()