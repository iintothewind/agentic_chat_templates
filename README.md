# Agentic Chat Templates

Fixed Jinja chat templates for open-source agentic coding harnesses
([opencode](https://github.com/anomalyco/opencode), [pi](https://github.com/earendil-works/pi),
OpenHarness, LM Studio, vLLM, SGLang, and similar Claude-Code-style stacks).

Upstream model templates are accurate for single-turn demos, but often break
under multi-turn tool loops: string-encoded arguments, dropped reasoning,
asymmetric turn tags, and missing tool-error recovery. These forks keep native
protocol fidelity, then add harness-oriented defaults and fault tolerance.

## Templates

| File | Models | Protocol |
|------|--------|----------|
| [`gemma4_fixed_template.jinja`](gemma4_fixed_template.jinja) | Gemma 4 (`12B` / `26B-A4B` / `31B`, etc.) | `<\|turn\|>`, `<\|think\|\>`, `<\|channel>thought`, `<\|tool_call>call:name{...}` |
| [`qwen36_fixed_template.jinja`](qwen36_fixed_template.jinja) | Qwen3.5 / Qwen3.6 (Instruct, Coder, VL, thinking) | `<\|im_start\|\>`, `<think>`, `<tool_call>` / `<parameter>` |
| [`qwen38_fixed_template.jinja`](qwen38_fixed_template.jinja) | Qwen3.8 | same as 3.6, plus native `reasoning_effort` |
| [`qwen4_fixed_template.jinja`](qwen4_fixed_template.jinja) | Qwen4 (e.g. `Qwen4-35B-A3B`) | `<\|im_start\|>`, `<think>`, `<tool_call>` / `<parameter>`, dedicated tool turns, native `reasoning_effort` |

Not for Gemma 2/3 or Qwen2.5 — those use different chat protocols.
Also not for Qwen 4: Qwen4 changed the wire format (compact think
blocks, dedicated tool turns, an always-present reasoning-effort system
line), so it gets its own template. Do not mix Qwen 3.6 / 3.8 / 4
templates; each family has its own protocol and effort semantics.

The Gemma 4 template is based on Google’s official **Gemma 4 260709**
canonical chat template (published 2026-07-09; tool-calling loops, turn
closures, and thinking content-ordering), then further optimized for
agentic multi-turn tool use.

The Qwen 4 template is based on the official **Qwen4-35B-A3B**
`tokenizer-compat/chat_template.jinja` and must stay byte-identical to
it on official-valid inputs (Qwen4’s hybrid attention makes stray bytes
around `think` / `tool_call` boundaries cost cache rollbacks). The
fork-only additions are leniency kwargs and prompt-level steering; see
the template header and the *Qwen 4 fixed vs. official* table for the
full inventory.

## Design principles

1. **Accuracy first** — rendered prompts match what each family was trained on.
2. **Fault tolerance second** — accept messy harness inputs (JSON-string tool
   arguments, OpenAI tool envelopes, `developer` role, multimodal parts) and
   still emit valid prompts.
3. **Agent smoothness** — defaults favor multi-turn tool loops: preserve
   historical thinking, guide on tool errors, optional prompt-level think
   control. kwargs can restore upstream parity.
4. **Layered errors** — raise only when the prompt cannot be made valid.

## Quick start

### LM Studio

My Models → model settings → Prompt Template → paste the `.jinja` path.

### vLLM / SGLang

```bash
# Gemma 4
--chat-template /path/to/gemma4_fixed_template.jinja \
--tool-call-parser gemma4 --reasoning-parser gemma4

# Qwen3.5 / 3.6
--chat-template /path/to/qwen36_fixed_template.jinja \
--tool-call-parser qwen3_coder --reasoning-parser qwen3

# Qwen3.8
--chat-template /path/to/qwen38_fixed_template.jinja \
--tool-call-parser qwen3_coder --reasoning-parser qwen3

# Qwen4
--tokenizer-mode hf \
--tokenizer /path/to/Qwen4-35B-A3B/tokenizer-compat \
--chat-template /path/to/qwen4_fixed_template.jinja \
--tool-call-parser qwen4 --reasoning-parser qwen4
```

For Qwen4, vLLM selects its native chat encoder by default, and that encoder
rejects any Jinja template (`Qwen4 native chat encoding does not accept a
Jinja chat template`). The two tokenizer flags switch to the Hugging Face
renderer and to the conventional tokenizer that ships in the checkpoint's
`tokenizer-compat/` directory (point the flag at a local download). They are
derived from the vLLM source and the model's tokenizer notes and have not been
tested against a running server. Trade-off: the native encoder never turns
message text into control tokens, a rendered Jinja string can.

### Prompt-level thinking control

Insert either token in the first system/developer message or in the **last**
user message. Tokens in earlier user turns are rendered verbatim, so the
prompt keeps the distribution the model was trained on; only the last turn
steers the current generation. This applies to Gemma 4 as well as Qwen.

```json
{"role": "user", "content": "<|think_off|>\nAnswer briefly."}
{"role": "user", "content": "<|think_on|>\nExplain step by step."}
```

Same-message precedence:

- system/developer: `<|think_on|>` wins if both appear
- user: `<|think_off|>` wins if both appear

### Qwen 3.8 reasoning effort

Qwen 3.8 can steer thinking depth via `chat_template_kwargs.reasoning_effort`
(`medium` default here; official is `xhigh`). `medium` injects no extra system
text; `xhigh` / `low` inject the official instruction strings.

```json
{"extra_body": {"chat_template_kwargs": {"reasoning_effort": "medium"}}}
```

Harness aliases: `high` / `max` → `xhigh`, `minimal` → `low`, `none` / `off`
→ disable thinking. Prompt-level tokens (3.8 only):

```json
{"role": "user", "content": "<|think_low|>\nKeep it short."}
{"role": "user", "content": "<|think_medium|>\nNormal."}
{"role": "user", "content": "<|think_xhigh|>\nGo deep."}
```

### Qwen 4 reasoning effort

Qwen 4 uses the official ladder `xhigh` / `high` / `low` / `off`
(default `high`), announced in an always-present first system line:
`Reasoning effort is set to {effort}.` Unlike 3.8, `high` is a
canonical value, not an alias. Harness aliases (case-insensitive):
`medium` → `high`, `minimal` → `low`, `max` / `maximum` → `xhigh`,
`none` → `off`. `enable_thinking=false` forces `off` (lenient: no
conflict raise — an explicit effort wins otherwise).

```json
{"extra_body": {"chat_template_kwargs": {"reasoning_effort": "low"}}}
```

Prompt-level tokens work the same as 3.8 (`<|think_off|>`,
`<|think_on|>`, `<|think_low|>`, `<|think_medium|>`, `<|think_xhigh|>`,
plus `<|think_minimal|>`, `<|think_high|>`, `<|think_max|>`), steered by
the first system/developer message or the last user turn. Each token
resolves like the same-named kwarg value, so `<|think_high|>` means
`high` here, not `xhigh` as in 3.8.

### Qwen 4 fixed vs. official

How `qwen4_fixed_template.jinja` differs from the official
`tokenizer-compat/chat_template.jinja`. The wire format is identical; the
fork adds harness features and leniency. With
`verbose_tool_instructions=false`, `inject_tool_error_warnings=false`, and
official kwarg values, every render the official accepts is
**byte-identical** — locked by `tests/test_official_qwen4_comparison.py`
(fragment fuzz + full-render cases).

| Area | Official | Fixed |
|------|----------|-------|
| Prompt-level think control | kwargs only | `<\|think_on/off/low/medium/high/xhigh/minimal/max\|>` tokens steered by the first system/developer message or the last user turn; tokens elsewhere (tool payloads included) render verbatim |
| Tool-error handling | none | head-anchored detection injects a diagnostic warning into the tool turn; consecutive failures (counted per assistant round, parallel failures count once) prefill `<tool_call>` at the generation prompt; `inject_tool_error_warnings=false` disables |
| String tool arguments | raises on non-empty strings | raw by default; `parse_string_arguments=true` expands with a built-in pure-Jinja parser (nested `"` / `\` escapes preserved, no `from_json`); `strict_tool_arguments=true` restores the official raise |
| Tool instructions | official text only | default adds an IMPORTANT block (plan inside `think`, emit calls immediately after `<tool_call>`, parallel calls back-to-back with no newline); `verbose_tool_instructions=false` reverts to official verbatim |
| Thinking kwargs | raises on conflicts (`enable_thinking` vs effort) and non-boolean values | lenient: `enable_thinking=false` forces `off`, `true` defers to an explicit effort; invalid `preserve_thinking` drops reasoning instead of raising (default `true`, same as official) |
| Effort values | `xhigh` / `high` / `low` / `off` only, raises otherwise | same ladder plus case-insensitive aliases `medium`→`high`, `minimal`→`low`, `max`/`maximum`→`xhigh`, `none`→`off` |
| Malformed assistant content | reasoning comes from `reasoning_content` / `reasoning` only; think tags inside content render as plain text | rescues think blocks from content when the reasoning field is missing, null, or empty (`</think>`, `</thinking>`, `</ think>`, `</think >`, unclosed variants); prose mentions kept — only a duplicated think block or inline call markup is cut; rescued reasoning also gets control tokens stripped; compact layout preserved |
| Vision part IDs | none | `add_vision_id=true` prefixes `Picture N:` / `Video N:` |
| Tool-result reordering | `sort(attribute='position')` — rejected by restricted Jinja engines (e.g. llama.cpp) | same semantics via a position-bucket selection sort |
| `{% generation %}` blocks | present (HF training token masks) | dropped; inference output identical, every restricted runtime can parse |
| Media in system/developer turns | allowed | raises (harness-bug guard) |

### Fixed behaviour

Differences from the upstream templates that these forks correct. Each one is
covered by a regression test in `tests/`.

| Area | Upstream | Here |
|------|----------|------|
| Multimodal content parts | a string part is sniffed for `image` / `video`, so `["an image of a cat"]` renders as a vision token; a part without those words raises | string parts render as text, other parts render as text, only real image/video parts become vision tokens |
| JSON-string tool arguments (Gemma 4) | `arguments` must already be a dict; a JSON string is emitted raw inside `call:f{...}` | `parse_string_arguments=true` expands a JSON object into the exact fragment the official template emits for a mapping (`key:<\|"\|>value<\|"\|>,num:42`), with a built-in parser (no `from_json` filter, so it works on transformers / vLLM / SGLang as well as LM Studio); `\uXXXX` escapes are decoded, so CJK arguments survive `json.dumps(ensure_ascii=True)` |
| JSON-string tool arguments | `arguments` must already be a dict; a JSON string is emitted raw inside `<function=...>` | `parse_string_arguments=true` expands a JSON object into `<parameter=...>` blocks with a built-in parser (no `from_json` filter, so it works on transformers / vLLM / SGLang as well as LM Studio); `\uXXXX` escapes are decoded, so CJK arguments survive `json.dumps(ensure_ascii=True)` |
| Tool-error detection | the whole payload body is scanned, so prose like `failed to build` or a `command not found` string inside a source file triggers a false "the tool call returned an error" warning | detection is anchored to the head of the payload and to real error fields, so log prose and code snippets no longer raise false warnings |
| Consecutive tool failures | parallel failures in one round count as consecutive, so a single bad round disables thinking | failures are counted per assistant round |
| Tags mentioned in assistant prose (Qwen) | with reasoning or tool calls present, content is cut at any `<think>`, `</think>` or `<tool_call>` | only a duplicated leading think block or inline call markup is cut; prose is kept |
| Null media fields (Qwen) | a text part with `"image_url": null` renders as a vision token | an explicit `type` wins and null fields are ignored |
| Think-control tokens | every user turn is parsed, so a token in an earlier turn changes the whole history | only the first system/developer message and the last user turn are parsed; earlier turns pass through verbatim |
| Assistant turn layout | a past assistant turn with no `reasoning_content` renders as `assistant\n{content}` | the think block is always emitted, matching upstream byte for byte: `assistant\n<think>\n{reasoning}\n</think>\n\n{content}` |
| Tool instructions | always demand a `<think>` skeleton, even when thinking is disabled | the instruction block follows the effective thinking state, so it never asks for a block the model will not emit |

### Upstream parity kwargs

Restore closer-to-upstream behavior when needed:

**Gemma 4**

```json
{
  "agent_defaults": false,
  "enable_thinking": false,
  "preserve_thinking": false,
  "strict_tool_arguments": true,
  "inject_tool_error_warnings": false
}
```

**Qwen 3.5 / 3.6**

```json
{
  "enable_thinking": true,
  "preserve_thinking": false,
  "verbose_tool_instructions": false,
  "unwrap_tool_envelope": false,
  "strict_tool_arguments": true,
  "inject_tool_error_warnings": false
}
```

**Qwen 3.8**

```json
{
  "enable_thinking": true,
  "reasoning_effort": "xhigh",
  "preserve_thinking": true,
  "verbose_tool_instructions": false,
  "unwrap_tool_envelope": false,
  "strict_tool_arguments": true,
  "inject_tool_error_warnings": false
}
```

**Qwen 4**

```json
{
  "enable_thinking": true,
  "reasoning_effort": "high",
  "preserve_thinking": true,
  "verbose_tool_instructions": false,
  "strict_tool_arguments": true,
  "inject_tool_error_warnings": false
}
```

The Qwen 4 fork has no `unwrap_tool_envelope` kwarg: tool schemas are
always rendered in the official envelope shape (`{"type": "function",
...}`), bare function schemas are wrapped automatically.

Pass via your server's `chat_template_kwargs` / `extra_body` path
(e.g. OpenAI-compatible `extra_body.chat_template_kwargs`).

## Tests

```bash
python -m unittest discover -s tests -v
```

Requires Python 3 + Jinja2 (`pip install jinja2`).

The suite includes a seeded fuzz test for the built-in JSON argument
parsers, plus a comparison against the **official** upstream templates:

- **Gemma 4** - compared against `google/gemma-4-31B-it`'s
  `chat_template.jinja`, so the JSON-string path must produce exactly
  the fragment the official `format_argument` produces for a mapping.
- **Qwen 3.8** - compared against `Qwen/Qwen3.8-27B` and
  `Qwen/Qwen3.8-2.4T-A95B-FP8`. The official template only accepts a
  mapping for `tool_call.arguments`, so the same value is rendered
  twice: as a dict on the official template, as a JSON string on the
  fork. The tool-call fragments must be identical.
- **Qwen 4** - compared against `Qwen/Qwen4-35B-A3B`'s
  `tokenizer-compat/chat_template.jinja`. Same fragment fuzz as above,
  plus a full-render comparison: on official-valid inputs with
  `verbose_tool_instructions=false` and `inject_tool_error_warnings=false`
  the fork must be byte-identical to the official template.

The official templates are cached under `tests/_official_qwen38/` and
`tests/_official_qwen4/` and skipped when the network is unavailable.
Both comparisons strip the official `{% generation %}` inference markers
before compiling (plain Jinja2 cannot parse them; stripping is
output-neutral).

## License

Apache-2.0, same family as the upstream Gemma / Qwen chat templates these forks
are based on. See each template header for patch inventory and pins.
