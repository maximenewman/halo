"""Text row processors: the chat render and tokenization a coordinated map runs over a text corpus, a row or a batch
at a time."""

import functools
import unicodedata
from collections.abc import Callable, Mapping
from typing import Any

import pyarrow as pa
from tokenizers import normalizers
from transformers import PreTrainedTokenizer, TokenizersBackend

from halo.data.chat_render import (
    render_chat_template,
    render_conversation,
    tokenize_rendered,
    tokenize_training_conversation,
)
from halo.data.conversation import (
    TEMPLATE_COLUMN_KNOBS,
    chat_template_kwargs,
    reject_image_content,
    resolve_json_value,
)
from halo.data.pipeline.rejected_rows import build_rejection_row
from halo.models.introspection.context_window import is_bounded_length

# The methods a tokenizer's call runs through. A class that overrides one may not encode as the backend alone does.
_ENCODE_PATH = ("__call__", "_encode_plus")
_TEXT_RENDER_KNOBS = (
    "conversation_field",
    "system_prompt",
    "model_supports_system_role",
    "interleaved_thinking",
    *TEMPLATE_COLUMN_KNOBS,
)


def text_render_kwargs(args) -> dict[str, Any]:
    """One dict for a text renderer and its map-cache key, so the key cannot miss a knob the render reads."""
    return {name: getattr(args, name) for name in _TEXT_RENDER_KNOBS}


def render_row_conversation(
    row: dict[str, Any],
    tokenizer: PreTrainedTokenizer,
    conversation_field: str,
    system_prompt: str | None = None,
    model_supports_system_role: bool = True,
    add_generation_prompt: bool = False,
    interleaved_thinking: bool = False,
    tools_field: str | None = None,
    reasoning_effort_field: str | None = None,
) -> str:
    """``add_generation_prompt`` drops the final message: on the generation-eval path the trailing assistant turn is
    the reference answer to regenerate."""
    conversation = resolve_json_value(row[conversation_field])
    if add_generation_prompt:
        conversation = conversation[:-1]

    return render_conversation(
        tokenizer,
        conversation,
        row,
        conversation_field=conversation_field,
        system_prompt=system_prompt,
        model_supports_system_role=model_supports_system_role,
        add_generation_prompt=add_generation_prompt,
        interleaved_thinking=interleaved_thinking,
        tools_field=tools_field,
        reasoning_effort_field=reasoning_effort_field,
    )


def tokenize_training_row(
    row: dict[str, Any],
    tokenizer: PreTrainedTokenizer,
    eos_token_ids: frozenset[int],
    *,
    conversation_field: str,
    **render_kwargs,
):
    """One row's whole conversation as an untruncated training row (:func:`tokenize_training_conversation`)."""
    return tokenize_training_conversation(
        tokenizer,
        resolve_json_value(row[conversation_field]),
        row,
        eos_token_ids,
        conversation_field=conversation_field,
        **render_kwargs,
    )


def prepare_generative_row(row, tokenizer, max_length, tools_field=None, reasoning_effort_field=None):
    """``row["prompt"]`` messages to a tokenized, padded generation prompt, capped at a bounded ``max_length``."""
    reject_image_content(row["prompt"], "prompt field 'prompt'")
    constructed_prompt = render_chat_template(
        tokenizer,
        row["prompt"],
        add_generation_prompt=True,
        **chat_template_kwargs(
            row, interleaved_thinking=False, tools_field=tools_field, reasoning_effort_field=reasoning_effort_field
        ),
    )
    # An unset cap means no cap: HF resolves `truncation=True, max_length=None` to the model_max_length.
    return tokenize_rendered(
        tokenizer,
        constructed_prompt,
        for_generation=True,
        truncation=is_bounded_length(max_length),
        padding=True,
        max_length=max_length,
    )


def build_chat_row_processor(
    tokenizer: PreTrainedTokenizer,
    max_length: int,
    conversation_field: str,
    system_prompt: str | None = None,
    model_supports_system_role: bool = True,
    add_generation_prompt: bool = False,
    interleaved_thinking: bool = False,
    tools_field: str | None = None,
    reasoning_effort_field: str | None = None,
    *,
    eos_token_ids: frozenset[int],
) -> Callable[[dict[str, Any]], dict[str, Any]]:
    """A row map that chat-templates and tokenizes; a row over ``max_length`` becomes the typed rejection row.
    ``eos_token_ids`` are the model's terminators, which decide whether a training row's last turn is closed."""
    none_example = build_rejection_row(tokenizer, truncation=True, padding=False, max_length=max_length)
    knobs = {
        "conversation_field": conversation_field,
        "system_prompt": system_prompt,
        "model_supports_system_role": model_supports_system_role,
        "interleaved_thinking": interleaved_thinking,
        "tools_field": tools_field,
        "reasoning_effort_field": reasoning_effort_field,
    }
    # Partials: the map's cache key reads a partial's bound arguments and skips a dict a closure captures.
    render_prompt = functools.partial(
        render_row_conversation, tokenizer=tokenizer, add_generation_prompt=True, **knobs
    )
    tokenize_row = functools.partial(tokenize_training_row, tokenizer=tokenizer, eos_token_ids=eos_token_ids, **knobs)

    def process_row(row: dict[str, Any]) -> dict[str, Any]:
        if add_generation_prompt:
            # Generation prompts must not end with a tokenizer-appended turn terminator (Zaya-style).
            tokenized = tokenize_rendered(
                tokenizer, render_prompt(row), for_generation=True, truncation=False, padding=False
            )
        else:
            tokenized = tokenize_row(row)
        if len(tokenized["input_ids"]) > max_length:
            return none_example.copy()
        return tokenized

    return process_row


def _batch_encoder(tokenizer: PreTrainedTokenizer) -> Callable[[list[str]], list[list[int]]]:
    """Each text's ids, with no special tokens and no truncation. A tokenizer on the stock ``tokenizers`` path encodes
    through its backend's offset-free call: its own call also tracks every token's character span, which a text row
    never reads. A class with its own call, the gigatoken proxy among them, keeps it. A batch already in NFC skips a
    backend NFC normalizer, which would return every text unchanged."""
    stock = all(getattr(type(tokenizer), name, None) is getattr(TokenizersBackend, name) for name in _ENCODE_PATH)
    if not stock or not hasattr(tokenizer.backend_tokenizer, "encode_batch_fast"):
        return lambda texts: tokenizer(texts, add_special_tokens=False, truncation=False)["input_ids"]
    # A normalized added token whose text is not NFC matches only the NFC form the normalizer gives it.
    skips_nfc = isinstance(tokenizer.backend_tokenizer.normalizer, normalizers.NFC) and all(
        unicodedata.is_normalized("NFC", token.content)
        for token in tokenizer.backend_tokenizer.get_added_tokens_decoder().values()
        if token.normalized
    )

    def encode(texts: list[str]) -> list[list[int]]:
        # The tokenizer's own call sets its backend up before it encodes: no truncation, no padding, its splitting of
        # special tokens. One such call on an empty text leaves the backend as a call on ``texts`` would.
        tokenizer("", add_special_tokens=False, truncation=False)
        backend = tokenizer.backend_tokenizer
        if not (skips_nfc and all(unicodedata.is_normalized("NFC", text) for text in texts)):
            return [encoding.ids for encoding in backend.encode_batch_fast(texts, add_special_tokens=False)]
        normalizer = backend.normalizer
        backend.normalizer = None
        try:
            encodings = backend.encode_batch_fast(texts, add_special_tokens=False)
        finally:
            backend.normalizer = normalizer
        return [encoding.ids for encoding in encodings]

    return encode


def build_text_batch_processor(
    tokenizer: PreTrainedTokenizer,
    max_length: int,
    text_field: str = "text",
    append_eos: bool = True,
    truncate: bool = True,
) -> Callable[[Mapping[str, list]], pa.Table]:
    """Batch map for raw-text (pretraining) documents: a trailing EOS per document so packing keeps boundaries, and no
    row for a document without text or without tokens, so no filter follows the map. ``truncate=False`` when packing
    leaves the overflow to the strategy (``bfd_split`` keeps it, ``bfd`` drops it)."""
    eos_id = tokenizer.eos_token_id
    add_eos = append_eos and eos_id is not None
    # Reserve the last slot for EOS before appending, so an at/over-max_length doc keeps its EOS.
    cap = max_length - 1 if add_eos else max_length
    encode = _batch_encoder(tokenizer)

    def process_batch(batch: Mapping[str, list]) -> pa.Table:
        texts = [text for text in batch.get(text_field, ()) if isinstance(text, str) and text]
        # One call for the batch: a call per document runs the tokenizer's Python layer once per document. None for an
        # empty batch, which a tokenizer refuses.
        encoded = encode(texts) if texts else ()
        documents = []
        for ids in encoded:
            if truncate and len(ids) > cap:
                ids = ids[:cap]
            if add_eos:
                ids = ids + [eos_id]
            if ids:
                documents.append(ids)
        # The widths ``datasets`` infers for these two columns from Python lists.
        input_ids = pa.array(documents, type=pa.list_(pa.int32()))
        ones = pa.repeat(pa.scalar(1, pa.int8()), len(input_ids.values))
        return pa.table({"input_ids": input_ids, "attention_mask": pa.ListArray.from_arrays(input_ids.offsets, ones)})

    return process_batch
