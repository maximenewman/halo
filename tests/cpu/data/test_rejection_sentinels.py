#!/usr/bin/env python
"""Rejection sentinels keep Arrow types stable across map workers: an all-None or all-``[]`` row infers ``null`` or
``list<null>``, which raises ``TypeError`` against real ``list<int64>`` shards. :func:`build_rejection_row` and
:func:`blank_conversation` carry real types; the VLM map pins its schema via ``features=``, and the text map emits
typed batches that hold no rejected row."""

import logging
import unicodedata

import pyarrow as pa
import pytest
from datasets import Dataset
from tokenizers import AddedToken, normalizers

from halo.configs.grpo_online import OnlineGRPOScriptArguments
from halo.data.pipeline.coordinated_map import coordinated_map_and_filter
from halo.data.pipeline.rejected_rows import blank_conversation, build_rejection_row, is_valid_example
from halo.data.pipeline.text_rows import build_chat_row_processor, build_text_batch_processor
from halo.data.preprocessed import tokenization
from halo.data.preprocessed.metadata import PreprocessingConfig
from halo.data.preprocessed.tokenization import tokenize_dataset, tokenize_vlm_dataset
from halo.data.turn_markers import resolve_eos_token_ids
from scripts.training.grpo.online import build_rlvr_row_fn
from tests.common.models import QWEN3_0_6B
from tests.common.tokenizers import load_cached_tokenizer
from tests.common.vlm_fakes import FakeVLMProcessorBase


@pytest.fixture(autouse=True)
def _isolated_datasets_cache(tmp_path, monkeypatch):
    """A fresh coordinated-op cache: a stale hit would skip the map under test."""
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "hf_datasets"))


class _WordTokenizer:
    """Deterministic whitespace tokenizer with the surface the LLM/text processors need."""

    name_or_path = "org/word-tokenizer"
    vocab_size = 32000
    bos_token = None
    bos_token_id = None
    eos_token_id = 7
    chat_template = "{{ messages }}"

    def __len__(self):
        return self.vocab_size

    def __call__(self, text, add_special_tokens=True, truncation=False, padding=False, max_length=None, **kwargs):
        if not isinstance(text, str):
            rows = [self._encode(one, truncation, max_length) for one in text]
            return {"input_ids": rows, "attention_mask": [[1] * len(ids) for ids in rows]}
        ids = self._encode(text, truncation, max_length)
        return {"input_ids": ids, "attention_mask": [1] * len(ids)}

    @staticmethod
    def _encode(text, truncation, max_length):
        ids = [2 + (i % 97) for i, _ in enumerate(text.split())]
        return ids[:max_length] if truncation and max_length is not None else ids

    def apply_chat_template(self, conversation, tokenize=False, add_generation_prompt=False, **kwargs):
        def text(content):
            return content if isinstance(content, str) else " ".join(part["text"] for part in content)

        return " ".join(text(m["content"]) for m in conversation)

    def decode(self, ids, **kwargs):
        return " ".join("w" for _ in ids)


# The crash shape: worker 0's first writer batch is entirely rejected while real rows land in a later batch of the same
# worker (an all-rejected shard alone is null-promoted at concatenation).
_WRITER_BATCH = 1000  # datasets' default writer_batch_size
_HALF = _WRITER_BATCH + 100
_NUM_REJECTED = _WRITER_BATCH + 50  # worker 0: batch 1 all-rejected, batch 2 mixes rejected + real
_NUM_VALID = 2 * _HALF - _NUM_REJECTED


def _chat_dataset(num_over_length: int, num_valid: int, over_words: int, valid_words: int) -> Dataset:
    """First ``num_over_length`` rows render to ``over_words`` tokens, the rest to ``valid_words``."""
    rows = [{"messages": [{"role": "user", "content": " ".join(["w"] * over_words)}]} for _ in range(num_over_length)]
    rows += [{"messages": [{"role": "user", "content": " ".join(["w"] * valid_words)}]} for _ in range(num_valid)]
    return Dataset.from_list(rows)


def test_sentinel_is_one_element_typed_row():
    """Never None and never []; attention_mask is exactly [0], the drop marker."""
    sentinel = build_rejection_row(_WordTokenizer(), truncation=True, padding=False, max_length=8)
    assert set(sentinel) == {"input_ids", "attention_mask"}
    assert sentinel["attention_mask"] == [0]
    assert sentinel["input_ids"] == [2]  # first token of the tokenized sample text
    for values in sentinel.values():
        assert isinstance(values, list) and len(values) == 1
        assert all(isinstance(v, int) for v in values)


def test_sentinel_batch_infers_real_arrow_types():
    sentinel = build_rejection_row(_WordTokenizer())
    ds = Dataset.from_list([dict(sentinel) for _ in range(4)])
    for column in ("input_ids", "attention_mask"):
        arrow_type = ds.data.schema.field(column).type
        assert pa.types.is_list(arrow_type) or pa.types.is_large_list(arrow_type), (
            f"{column} inferred as {arrow_type}, not a list type"
        )
        assert not pa.types.is_null(arrow_type.value_type), (
            f"{column} element type inferred as null — the sentinel is not type-stable"
        )


def test_is_valid_example_predicate():
    """Keeps real rows, padded included, and drops the typed all-zero-mask row and the None row."""
    assert is_valid_example({"input_ids": [1, 2], "attention_mask": [1, 1]})
    assert is_valid_example({"input_ids": [1, 2, 0], "attention_mask": [1, 1, 0]})  # padded real row
    assert not is_valid_example(build_rejection_row(_WordTokenizer()))
    assert not is_valid_example({"input_ids": None, "attention_mask": None})
    # Non-sequence filter fields (prompt-style maps) are judged by content alone.
    assert is_valid_example({"prompt": "hello", "answer": "42"}, filter_field="prompt")
    assert not is_valid_example({"prompt": None, "answer": None}, filter_field="prompt")


def test_is_valid_example_blank_string_and_conversation_sentinels():
    """String and conversation columns reject via type-stable blank sentinels, which the predicate must drop."""
    assert not is_valid_example({"prompt": ""}, filter_field="prompt")
    assert not is_valid_example({"prompt": "  \n\t"}, filter_field="prompt")
    assert not is_valid_example({"prompt": []}, filter_field="prompt")
    # Blank conversation (the environmental_grpo sentinel): every message content blank.
    assert not is_valid_example({"prompt": [{"role": "user", "content": ""}]}, filter_field="prompt")
    assert not is_valid_example(
        {"prompt": [{"role": "system", "content": " "}, {"role": "user", "content": ""}]}, filter_field="prompt"
    )
    # Image-only content is content-bearing: content-part dicts are not messages.
    assert is_valid_example({"prompt": [{"role": "user", "content": "hi"}]}, filter_field="prompt")
    assert is_valid_example(
        {"prompt": [{"role": "user", "content": [{"type": "image", "image": "img0"}]}]}, filter_field="prompt"
    )
    assert is_valid_example(
        {"prompt": [{"role": "system", "content": ""}, {"role": "user", "content": "hi"}]}, filter_field="prompt"
    )


def test_blank_conversation_keeps_the_content_shape_and_is_dropped():
    """A string beside the real rows' part lists cannot share one Arrow column, so blanked text parts stay parts. A
    non-text part cannot be blanked into something the filter drops, so it is refused."""
    parts = [{"role": "user", "content": [{"type": "text", "text": "q"}, {"type": "text", "text": "r"}]}]
    blank = blank_conversation(parts)
    assert blank == [{"role": "user", "content": [{"type": "text", "text": ""}, {"type": "text", "text": ""}]}]
    assert not is_valid_example({"prompt": blank}, filter_field="prompt")
    assert is_valid_example({"prompt": parts}, filter_field="prompt")
    assert blank_conversation([{"role": "user", "content": "q", "name": "asker"}]) == [
        {"role": "user", "content": "", "name": "asker"}
    ]
    assert blank_conversation() == [{"role": "user", "content": ""}]
    with pytest.raises(ValueError, match="Only text content can be blanked"):
        blank_conversation([{"role": "user", "content": [{"type": "image", "image": "img0"}]}])


def test_map_and_filter_survives_all_rejected_writer_batch():
    """The first worker's first writer batch is entirely over-length; an all-None sentinel raises when the worker
    later writes real rows."""
    tokenizer = _WordTokenizer()
    processor = build_chat_row_processor(
        tokenizer, max_length=8, conversation_field="messages", eos_token_ids=resolve_eos_token_ids(tokenizer)
    )
    dataset = _chat_dataset(num_over_length=_NUM_REJECTED, num_valid=_NUM_VALID, over_words=32, valid_words=4)

    result = coordinated_map_and_filter(
        dataset,
        processor,
        remove_columns=["messages"],
        desc="regression tokenize",
        num_proc=2,
    )

    assert len(result) == _NUM_VALID
    for row in result.select(range(0, len(result), 100)):
        assert len(row["input_ids"]) == 4
        assert any(row["attention_mask"])


def test_tokenize_dataset_text_mode_survives_all_rejected_writer_batch():
    """The same writer-batch shape through the preprocessing text path, whose batches leave empty documents out: a
    worker's first batches are then empty tables."""
    dataset = Dataset.from_dict({"text": [""] * _NUM_REJECTED + ["a few real words here"] * _NUM_VALID})
    config = PreprocessingConfig(model_name_or_path="fake/model", mode="text", max_length=16, num_proc=2)

    tokenized = tokenize_dataset(dataset, _WordTokenizer(), config)

    assert len(tokenized) == _NUM_VALID
    for row in tokenized.select(range(0, len(tokenized), 100)):
        assert row["input_ids"] and all(row["attention_mask"])


def test_tokenize_dataset_all_rejected_still_fails_loud():
    """A split whose every row is rejected raises and does not train on nothing."""
    dataset = Dataset.from_dict({"text": ["", "", ""]})
    config = PreprocessingConfig(model_name_or_path="fake/model", mode="text", max_length=16, num_proc=1)
    with pytest.raises(ValueError, match="Every example in the 'train' split was dropped"):
        tokenize_dataset(dataset, _WordTokenizer(), config)


def test_text_batch_holds_the_kept_documents_at_the_stored_widths():
    """A text batch is the kept documents in order, each with its EOS and an all-ones mask, at the widths ``datasets``
    infers for the same rows as Python lists. A batch with nothing to keep is an empty table of that schema."""
    tokenizer = _WordTokenizer()
    process_batch = build_text_batch_processor(tokenizer, max_length=16, truncate=False)
    kept = ["one two three", "four", " ".join(["w"] * 40)]

    table = process_batch({"text": [kept[0], "", None, kept[1], 7, kept[2]]})

    expected = {"input_ids": [tokenizer(text)["input_ids"] + [tokenizer.eos_token_id] for text in kept]}
    expected["attention_mask"] = [[1] * len(ids) for ids in expected["input_ids"]]
    assert table.to_pydict() == expected
    assert table.schema.types == Dataset.from_dict(expected).data.schema.types
    emptied = process_batch({"text": ["", None]})
    assert emptied.num_rows == 0 and emptied.schema.equals(table.schema)
    assert process_batch({"body": ["a document under another column"]}).num_rows == 0


def test_a_text_batch_is_one_tokenizer_call():
    """Every kept document of a batch goes to the tokenizer together, and a batch with nothing to keep makes no call:
    a tokenizer refuses an empty batch."""
    calls = []

    class _RecordingTokenizer(_WordTokenizer):
        def __call__(self, text, **kwargs):
            calls.append(text)
            return super().__call__(text, **kwargs)

    process_batch = build_text_batch_processor(_RecordingTokenizer(), max_length=16)

    assert process_batch({"text": ["one two", "", "three"]}).column("input_ids").to_pylist() == [[2, 3, 7], [2, 7]]
    assert process_batch({"text": ["", None]}).num_rows == 0
    assert calls == [["one two", "three"]]


class _RecordingBackend:
    """A ``tokenizers`` backend that records the batches its offset-free call encodes and the normalizer each ran
    under."""

    def __init__(self, backend):
        object.__setattr__(self, "_backend", backend)
        object.__setattr__(self, "fast_batches", [])
        object.__setattr__(self, "fast_normalizers", [])

    def __getattr__(self, name):
        return getattr(self._backend, name)

    def __setattr__(self, name, value):
        setattr(self._backend, name, value)

    def encode_batch_fast(self, texts, **kwargs):
        self.fast_batches.append(list(texts))
        self.fast_normalizers.append(self._backend.normalizer)
        return self._backend.encode_batch_fast(texts, **kwargs)


def test_a_stock_tokenizer_encodes_a_text_batch_through_the_offset_free_call():
    """A stock tokenizer's batch goes through its backend's offset-free call and comes back with the ids of the
    tokenizer's own call, also when the backend was left truncating and padding, which that call undoes."""
    tokenizer = load_cached_tokenizer(QWEN3_0_6B)
    texts = ["A raw document.\n\nWith newlines. 🚀", "<|im_start|>user\nhi<|im_end|>", "word " * 600]
    expected = [ids + [tokenizer.eos_token_id] for ids in tokenizer(texts, add_special_tokens=False)["input_ids"]]
    backend = _RecordingBackend(tokenizer.backend_tokenizer)
    tokenizer._tokenizer = backend
    backend.enable_truncation(max_length=4)
    backend.enable_padding(length=8)

    process_batch = build_text_batch_processor(tokenizer, max_length=4096, truncate=False)

    assert process_batch({"text": texts}).column("input_ids").to_pylist() == expected
    assert backend.fast_batches == [texts]


def test_a_text_batch_already_in_nfc_skips_the_backend_nfc_pass():
    """A batch whose every text is NFC encodes with the backend's NFC normalizer lifted; one text NFC would change keeps
    it for the whole batch. The ids are the tokenizer's own either way, and the normalizer is put back."""
    tokenizer = load_cached_tokenizer(QWEN3_0_6B)
    composed = ["Café crème, 한국어 ẛ̣.", "plain ascii"]
    decomposed = [unicodedata.normalize("NFD", composed[0]), composed[1]]
    expected = tokenizer(composed, add_special_tokens=False)["input_ids"]
    assert tokenizer(decomposed, add_special_tokens=False)["input_ids"] == expected
    backend = _RecordingBackend(tokenizer.backend_tokenizer)
    tokenizer._tokenizer = backend
    assert isinstance(backend.normalizer, normalizers.NFC)

    process_batch = build_text_batch_processor(tokenizer, max_length=4096, append_eos=False)

    assert process_batch({"text": composed}).column("input_ids").to_pylist() == expected
    assert process_batch({"text": decomposed}).column("input_ids").to_pylist() == expected
    lifted, kept = backend.fast_normalizers
    assert lifted is None and isinstance(kept, normalizers.NFC)
    assert isinstance(backend.normalizer, normalizers.NFC)


def test_a_normalized_added_token_outside_nfc_keeps_the_backend_nfc_pass():
    """A normalized added token is matched in its NFC form, which only the normalizer gives it, so a backend holding
    one whose text is not NFC keeps the normalizer for a batch already in NFC."""
    tokenizer = load_cached_tokenizer(QWEN3_0_6B)
    tokenizer.add_tokens([AddedToken("éx", normalized=True)])
    texts = ["caféx au lait"]
    expected = tokenizer(texts, add_special_tokens=False)["input_ids"]
    assert tokenizer.get_added_vocab()["éx"] in expected[0]
    backend = _RecordingBackend(tokenizer.backend_tokenizer)
    tokenizer._tokenizer = backend

    process_batch = build_text_batch_processor(tokenizer, max_length=4096, append_eos=False)

    assert process_batch({"text": texts}).column("input_ids").to_pylist() == expected
    assert [type(normalizer) for normalizer in backend.fast_normalizers] == [normalizers.NFC]


def test_text_python_reads_as_nfc_is_left_unchanged_by_the_tokenizers_nfc():
    """The NFC skip holds only while Python's Unicode tables and the ``tokenizers`` ones agree: every code point alone,
    after a base and before a low combining mark, and before a composing acute, wherever Python reads it as NFC."""
    segments = []
    for code_point in range(0x110000):
        if 0xD800 <= code_point <= 0xDFFF:
            continue
        char = chr(code_point)
        segments += [s for s in (char, f"a{char}̖", f"{char}́") if unicodedata.is_normalized("NFC", s)]
    text = " ".join(segments)

    assert normalizers.NFC().normalize_str(text) == text


def test_a_tokenizer_with_its_own_call_encodes_its_text_batches_itself():
    """A class that overrides the tokenizer call may not encode as its backend alone does, so its batches go through
    that call."""
    tokenizer = load_cached_tokenizer(QWEN3_0_6B)
    calls = []

    class _OwnCall(type(tokenizer)):
        def __call__(self, text=None, **kwargs):
            calls.append(text)
            return super().__call__(text, **kwargs)

    tokenizer.__class__ = _OwnCall
    process_batch = build_text_batch_processor(tokenizer, max_length=4096)

    assert process_batch({"text": ["one", "two"]}).num_rows == 2
    assert calls == [["one", "two"]]


def test_a_document_without_tokens_makes_a_row_only_through_its_eos():
    """Text the tokenizer reads as nothing leaves no row, unless an appended EOS gives it one token."""
    batch = {"body": ["one two", "   ", "three"]}
    bare = build_text_batch_processor(_WordTokenizer(), max_length=16, text_field="body", append_eos=False)
    assert bare(batch).column("input_ids").to_pylist() == [[2, 3], [2]]
    closed = build_text_batch_processor(_WordTokenizer(), max_length=16, text_field="body")
    assert closed(batch).column("input_ids").to_pylist() == [[2, 3, 7], [7], [2, 7]]


@pytest.mark.parametrize(
    ("truncate", "append_eos", "expected_ids"),
    [
        (True, True, [2, 3, 4, 7]),
        (True, False, [2, 3, 4, 5]),
        (False, True, [2, 3, 4, 5, 6, 7]),
        (False, False, [2, 3, 4, 5, 6]),
    ],
)
def test_text_batch_truncation_keeps_the_eos_slot(truncate, append_eos, expected_ids):
    """A truncated document keeps its last slot for EOS; with ``truncate=False`` the overflow is left to packing."""
    process_batch = build_text_batch_processor(
        _WordTokenizer(), max_length=4, append_eos=append_eos, truncate=truncate
    )
    assert process_batch({"text": ["a b c d e"]}).column("input_ids").to_pylist() == [expected_ids]


def test_text_mode_counts_its_dropped_rows_without_a_filter_pass(monkeypatch, caplog):
    """Text batches hold no rejected row, so the stage reads the corpus once: no filter runs, and the dropped rows are
    still counted, from the source's length."""

    def refuse_filter(*args, **kwargs):
        raise AssertionError("text-mode tokenization ran a filter over its rows")

    monkeypatch.setattr(tokenization, "coordinated_filter", refuse_filter)
    dataset = Dataset.from_dict({"text": ["one two", "", "three", "", ""]})
    config = PreprocessingConfig(model_name_or_path="fake/model", mode="text", max_length=16, num_proc=1)

    with caplog.at_level(logging.INFO, logger="halo.data.pipeline.rejected_rows"):
        tokenized = tokenize_dataset(dataset, _WordTokenizer(), config)

    assert tokenized[:] == {"input_ids": [[2, 3, 7], [2, 7]], "attention_mask": [[1, 1, 1], [1, 1]]}
    assert "Filtered out 3/5 examples" in caplog.text


def test_map_and_filter_survives_all_rejected_string_writer_batch():
    """A string prompt column: None rows infer a null column and crash the cast, and the filter must drop the blank
    rows."""

    def process_prompt_row(row):
        if len(row["text"].split()) > 8:
            return {"prompt": "", "answer": ""}  # the scripts' rejection sentinel
        return {"prompt": row["text"], "answer": "42"}

    dataset = Dataset.from_dict({"text": [" ".join(["w"] * 32)] * _NUM_REJECTED + ["short prompt"] * _NUM_VALID})

    result = coordinated_map_and_filter(
        dataset,
        process_prompt_row,
        filter_field="prompt",
        remove_columns=["text"],
        desc="regression string sentinel",
        num_proc=2,
    )

    assert len(result) == _NUM_VALID
    assert pa.types.is_string(result.data.schema.field("prompt").type)
    for row in result.select(range(0, len(result), 100)):
        assert row["prompt"] == "short prompt"


def test_map_and_filter_survives_all_rejected_conversation_writer_batch():
    """A message-list column: the sentinel keeps every key of the rejected messages, so later real batches cast
    cleanly."""

    def process_conversation_row(row):
        messages = [{"role": "user", "content": row["text"], "name": "asker"}]
        if len(row["text"].split()) > 8:
            return {"prompt": blank_conversation(messages), "answer": row["answer"]}
        return {"prompt": messages, "answer": row["answer"]}

    dataset = Dataset.from_dict(
        {
            "text": [" ".join(["w"] * 32)] * _NUM_REJECTED + ["short prompt"] * _NUM_VALID,
            "answer": ["a"] * (2 * _HALF),
        }
    )

    result = coordinated_map_and_filter(
        dataset,
        process_conversation_row,
        filter_field="prompt",
        remove_columns=["text"],
        desc="regression conversation sentinel",
        num_proc=2,
    )

    assert len(result) == _NUM_VALID
    prompt_type = result.data.schema.field("prompt").type
    assert pa.types.is_list(prompt_type) or pa.types.is_large_list(prompt_type)
    assert pa.types.is_struct(prompt_type.value_type), (
        f"prompt element type inferred as {prompt_type.value_type} — the sentinel is not type-stable"
    )
    for row in result.select(range(0, len(result), 100)):
        assert row["prompt"] == [{"role": "user", "content": "short prompt", "name": "asker"}]
        assert row["answer"] == "a"


def _text_content(text: str) -> str:
    return text


def _parts_content(text: str) -> list[dict[str, str]]:
    return [{"type": "text", "text": text}]


@pytest.mark.parametrize("content", [_text_content, _parts_content], ids=["string-content", "text-parts-content"])
def test_rlvr_rows_survive_an_all_rejected_writer_batch(content):
    """An over-budget row's empty conversation infers ``list<null>`` and the real structs after it fail the cast.
    The blanked conversation keeps the struct, text parts staying parts, and the blank prompt drops the row."""
    args = OnlineGRPOScriptArguments(dataset="org/rlvr", prompt_field="messages", max_prompt_length=8)
    long_turn = [{"role": "user", "content": content(" ".join(["w"] * 32))}]
    short_turn = [{"role": "user", "content": content("short prompt")}]
    dataset = Dataset.from_dict(
        {
            "messages": [long_turn] * _NUM_REJECTED + [short_turn] * _NUM_VALID,
            "answer": [str(i) for i in range(2 * _HALF)],
        }
    )

    result = coordinated_map_and_filter(
        dataset,
        build_rlvr_row_fn(args, _WordTokenizer()),
        filter_field="prompt",
        remove_columns=["messages"],
        desc="regression rlvr sentinel",
        num_proc=2,
    )

    assert len(result) == _NUM_VALID
    conversation_type = result.data.schema.field("conversation").type
    assert pa.types.is_struct(conversation_type.value_type), (
        f"conversation element type inferred as {conversation_type.value_type} — the sentinel is not type-stable"
    )
    for offset in range(0, len(result), 100):
        row = result[offset]
        assert row["prompt"] == "short prompt"
        assert row["conversation"] == short_turn
        assert row["answer"] == str(_NUM_REJECTED + offset)


def test_tokenize_vlm_dataset_survives_all_rejected_writer_batch():
    """Without the pinned output features the writer infers null columns and crashes casting the later real batch,
    like the text path."""
    empty_row = {"conversation": []}
    good_row = {
        "conversation": [
            {"role": "user", "content": "hi there"},
            {"role": "assistant", "content": "ok"},
        ]
    }
    dataset = Dataset.from_list([empty_row] * _NUM_REJECTED + [good_row] * _NUM_VALID)
    config = PreprocessingConfig(
        model_name_or_path="fake/vlm",
        max_length=64,
        conversation_field="conversation",
        is_vlm=True,
        num_proc=2,
    )

    tokenized = tokenize_vlm_dataset(
        dataset, FakeVLMProcessorBase(), config, split_name="train", eos_token_ids=frozenset()
    )

    assert len(tokenized) == _NUM_VALID
    for row in tokenized.select(range(0, len(tokenized), 100)):
        assert len(row["input_ids"]) > 0
        assert row["pixel_values"] is None  # text-only rows keep nullable vision columns
    # The pinned schema decides the Arrow types; batch inference would call pixel_values null here.
    assert not pa.types.is_null(tokenized.data.schema.field("pixel_values").type)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
