"""Exact token accounting of a training row as the run renders it: never characters divided by four.

Each row is rendered once, with the template, tools and template variables the run's config gives, and its label
tokens are the ones Halo's completion-only mask trains (`assay.spans`). `HubTokenCounter` needs `transformers`, which
the analyzer treats as optional: without it every token check reports `incomplete` rather than estimate."""

import contextlib
import json
from dataclasses import dataclass
from typing import Protocol

from assay.spans import (
    SpanBounds,
    find_injected_block,
    find_segment_closer,
    find_turn_opener,
    label_count,
    resolve_spans,
)

try:
    from transformers import AutoConfig, AutoTokenizer, GenerationConfig
except ImportError:  # the analyzer runs without it and reports token checks as incomplete
    AutoConfig = AutoTokenizer = GenerationConfig = None


@dataclass(frozen=True)
class Rendering:
    """`label` counts the tokens the loss trains; `final_start` is the position where the last trained span begins,
    so a cut at `max_length` below it removes the whole answer."""

    total: int
    label: int
    final_start: int | None


@dataclass(frozen=True)
class RenderOptions:
    """What the run's config says about rendering and masking a row; a framework adapter reads it off the config.
    `chat_template` is the template's text, `marker` the assistant-turn prefix the mask starts at."""

    chat_template: str | None = None
    force_chat_template: bool = False
    marker: str | None = None
    completions_only: bool = True
    last_only: bool = False
    tools_field: str | None = None
    reasoning_effort_field: str | None = None
    interleaved_thinking: bool = False
    system_prompt: str | None = None
    system_role: bool = True
    eos_token: str | None = None
    packed: bool = False


class TokenCounter(Protocol):
    name: str

    def render(self, messages: list[dict], row: dict) -> Rendering: ...


_PROBE_TOOL = {
    "type": "function",
    "function": {
        "name": "probe",
        "description": "Probe.",
        "parameters": {"type": "object", "properties": {"value": {"type": "string"}}, "required": ["value"]},
    },
}
_USER = {"role": "user", "content": "q"}


def _tool_round(arguments, answer: str) -> list[dict]:
    call = {"type": "function", "id": "call_0", "function": {"name": "probe", "arguments": arguments}}
    return [
        _USER,
        {"role": "assistant", "content": "", "tool_calls": [call]},
        {"role": "tool", "tool_call_id": "call_0", "content": "r"},
        {"role": "assistant", "content": answer},
    ]


def _ids(value) -> set[int]:
    if isinstance(value, int):
        return {value}
    if isinstance(value, list | tuple):
        return {v for v in value if isinstance(v, int)}
    return set()


def _parse_arguments(conversation: list[dict]) -> list[dict]:
    """Tool calls' wire-form `arguments` (JSON text) parsed into mappings, as a serving engine does."""
    out = []
    for message in conversation:
        calls = message.get("tool_calls") or []
        parsed = []
        for call in calls:
            function = call.get("function") if isinstance(call, dict) else None
            if isinstance(function, dict) and isinstance(function.get("arguments"), str):
                text = function["arguments"]
                call = {**call, "function": {**function, "arguments": json.loads(text) if text.strip() else {}}}
            parsed.append(call)
        out.append({**message, "tool_calls": parsed} if calls else message)
    return out


class HubTokenCounter:
    """Renders with a Hub tokenizer under the run's `RenderOptions` and counts labels with Halo's mask: the turn
    terminators of the tokenizer, model config and generation config, and span bounds probed off the template."""

    def __init__(self, name: str, options: RenderOptions = RenderOptions()):
        if AutoTokenizer is None:
            raise RuntimeError("transformers is not installed: run with `--with transformers`")
        self.name, self.options = name, options
        tokenizer = self._tokenizer = AutoTokenizer.from_pretrained(name)
        if options.chat_template is not None:
            shipped = tokenizer.chat_template
            if shipped and shipped != options.chat_template and not options.force_chat_template:
                raise RuntimeError(
                    f"the config's chat_template differs from {name}'s own and force_chat_template is off"
                )
            tokenizer.chat_template = options.chat_template
        if not tokenizer.chat_template:
            raise RuntimeError(f"{name} ships no chat template and the config sets none")
        if options.completions_only and not options.marker:
            raise RuntimeError("train_on_completions_only is on and the config sets no assistant_message_template")
        self.eos = self._terminators()
        self._special = set(tokenizer.all_special_ids) | {
            i for i, token in tokenizer.added_tokens_decoder.items() if token.special
        }
        empty = tokenizer("", add_special_tokens=True)["input_ids"]
        self._adds_bos = bool(empty) and tokenizer.bos_token_id is not None and empty[0] == tokenizer.bos_token_id
        self._trailing = list(empty[1:] if self._adds_bos else empty)
        self._wire_form = self._probe_wire_form()
        self.marker = tokenizer.encode(options.marker, add_special_tokens=False) if options.marker else []
        self.bounds = self._probe_bounds() if self.marker else SpanBounds()

    def _terminators(self) -> frozenset[int]:
        """Halo's `resolve_eos_token_ids`, after an `eos_token` setting syncs onto both configs."""
        tokenizer = self._tokenizer
        model = AutoConfig.from_pretrained(self.name)
        try:
            generation = GenerationConfig.from_pretrained(self.name)
        except OSError:  # the checkpoint ships no generation_config.json
            generation = None
        declared = getattr(model, "eos_token_id", None)
        if declared is None:
            declared = getattr(getattr(model, "text_config", None), "eos_token_id", None)
        declared, served = _ids(declared), _ids(getattr(generation, "eos_token_id", None))
        eos = _ids(tokenizer.eos_token_id)
        if self.options.eos_token:
            token = tokenizer.convert_tokens_to_ids(self.options.eos_token)
            eos = {token}
            declared = declared if token in declared else {token}
            served = served if token in served else {token}
        ids = eos | declared
        served -= ids
        served.discard(tokenizer.pad_token_id)
        return frozenset(ids | served)

    def _apply(self, conversation: list[dict], **kwargs) -> str:
        return self._tokenizer.apply_chat_template(conversation, tokenize=False, **kwargs)

    def _probe(self, conversation: list[dict], **kwargs) -> str | None:
        try:
            return self._apply(conversation, **kwargs)
        except Exception:  # a template's own raise on a turn it does not render
            return None

    def _probe_wire_form(self) -> dict[bool, bool]:
        """Halo's `supports_wire_form_arguments`: whether the template writes JSON-text arguments as stored."""
        verdicts = {}
        for with_tools in (False, True):
            tools = {"tools": [_PROBE_TOOL]} if with_tools else {}
            wire = json.dumps({"value": "1"}, separators=(",", ":"))
            as_text = self._probe(_tool_round(wire, "a"), **tools)
            as_mapping = self._probe(_tool_round({"value": "1"}, "a"), **tools)
            verdicts[with_tools] = as_text is not None and (
                as_mapping is None or as_text == as_mapping or wire in as_text
            )
        return verdicts

    def _encode(self, text: str) -> list[int]:
        return self._tokenizer(text, add_special_tokens=False)["input_ids"]

    def _probe_bounds(self) -> SpanBounds:
        """Halo's `resolve_span_bounds`, probed on this template."""
        renders = [
            self._probe(_tool_round({"value": "1"}, answer), tools=[_PROBE_TOOL])
            for answer in ("Sunny today.", "Rain later.")
        ]
        block = None
        if all(isinstance(text, str) for text in renders):
            block = find_injected_block(*(self._encode(t) for t in renders), self.marker, self.eos, self._special)
        reasoning = self._probe([_USER, {"role": "assistant", "content": "a", "reasoning_content": "t"}])
        closer = (
            find_segment_closer(self._encode(reasoning), self.marker, self.eos, self._special) if reasoning else None
        )
        return SpanBounds(find_turn_opener(self.marker, self.eos, self._special), block, closer)

    def _tokenize(self, text: str) -> list[int]:
        """Halo's `tokenize_rendered`: each special once, the post-processor's BOS or the rendered one."""
        tokenizer = self._tokenizer
        if self._adds_bos:
            if tokenizer.bos_token and text.startswith(tokenizer.bos_token):
                text = text[len(tokenizer.bos_token) :]
            return tokenizer(text, add_special_tokens=True)["input_ids"]
        ids = tokenizer(text, add_special_tokens=bool(self._trailing))["input_ids"]
        n = len(self._trailing)
        if n and ids[-n:] == self._trailing and text.rstrip().endswith(tokenizer.decode(self._trailing)):
            ids = ids[:-n]  # the render's own terminator survived, so the appended copy is a duplicate
        return ids

    def _ends_with_terminator(self, ids: list[int]) -> bool:
        for token in reversed(ids):
            if token in self.eos:
                return True
            if self._tokenizer.decode([token]).strip():
                return False
        return False

    def _final_closer(self, message: dict, tools: dict) -> int:
        """Halo's `resolve_final_turn_closer`: the terminator the template writes after such a turn once the
        conversation goes on, else the tokenizer's eos."""
        answer = {"role": "assistant", "content": "a"}
        if message.get("tool_calls"):
            round_ = _tool_round({"value": "1"}, "a")
            turn, follow = round_[1], round_[2]
        else:
            turn, follow = answer, _USER
        closed, continued = self._probe([_USER, turn], **tools), self._probe([_USER, turn, follow], **tools)
        if closed is not None and continued is not None:
            closed_ids, continued_ids = self._encode(closed), self._encode(continued)
            end = len(closed_ids)
            if len(continued_ids) > end and continued_ids[:end] == closed_ids and continued_ids[end] in self.eos:
                return continued_ids[end]
        return self._tokenizer.eos_token_id

    def render(self, messages: list[dict], row: dict) -> Rendering:
        options = self.options
        conversation = [dict(m) for m in messages]
        if options.system_prompt and (not conversation or conversation[0]["role"] != "system"):
            conversation = [{"role": "system", "content": options.system_prompt}, *conversation]
        if not options.system_role and conversation and conversation[0]["role"] == "system":
            if len(conversation) > 1 and conversation[1]["role"] == "user":
                merged = f"{conversation[0]['content']}\n\n{conversation[1]['content']}"
                conversation = [{**conversation[1], "content": merged}, *conversation[2:]]
            else:
                conversation[0]["role"] = "user"
        kwargs: dict = {"clear_thinking": False} if options.interleaved_thinking else {}
        if options.tools_field and options.tools_field in row:
            tools = row[options.tools_field]
            if isinstance(tools, str):
                with contextlib.suppress(json.JSONDecodeError):  # left for the template to refuse, as Halo does
                    tools = json.loads(tools)
            kwargs["tools"] = tools
        if options.reasoning_effort_field and row.get(options.reasoning_effort_field) is not None:
            kwargs["reasoning_effort"] = row[options.reasoning_effort_field]
        with_tools = "tools" in kwargs
        if not self._wire_form[with_tools]:
            conversation = _parse_arguments(conversation)
        ids = self._tokenize(self._apply(conversation, **kwargs))
        if conversation and conversation[-1].get("role") == "assistant" and not self._ends_with_terminator(ids):
            tools = {"tools": [_PROBE_TOOL]} if with_tools else {}
            ids.append(self._final_closer(conversation[-1], tools))
        if not self.marker:
            return Rendering(len(ids), len(ids), None)
        spans = resolve_spans(
            ids, self.marker, self.eos, self.bounds, last_only=options.last_only, eos_fallback_to_end=options.packed
        )
        final_start = spans[-1][0] if spans else None
        label = label_count(spans) if options.completions_only else len(ids)
        return Rendering(len(ids), label, final_start)


def load_token_counter(name: str, options: RenderOptions = RenderOptions()) -> TokenCounter:
    return HubTokenCounter(name, options)
