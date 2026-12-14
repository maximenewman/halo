"""Where the time of Halo's tokenize stage goes: one process, the first N rows of the pinned FineWeb-Edu sample.

usage (inside the image, from the checkout): python profile_tokenize.py <sample.parquet> <tokenizer-dir> [rows]
Prints one line per step: seconds, and nanoseconds per token. A scratch probe, not a benchmark of record.
"""

import json
import os
import sys
import time

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import datasets
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import tokenizers
import transformers
from datasets import Dataset
from transformers import AutoTokenizer
from trl.data_utils import _pack_bfd

sys.path.insert(0, os.getcwd())
from halo.data.pipeline.rejected_rows import is_valid_example  # noqa: E402
from halo.data.pipeline.text_rows import build_text_row_processor  # noqa: E402


def timed(label, work, tokens, repeat=2):
    best, result = float("inf"), None
    for _ in range(repeat):
        began = time.perf_counter()
        result = work()
        best = min(best, time.perf_counter() - began)
    sys.stdout.write(f"{label:58s} {best:8.3f} s  {best / tokens * 1e9:8.1f} ns/token\n")
    sys.stdout.flush()
    return result


def main():
    sample, model_dir = sys.argv[1], sys.argv[2]
    rows = int(sys.argv[3]) if len(sys.argv) > 3 else 4000
    texts = pq.read_table(sample, columns=["text"]).slice(0, rows).column("text").to_pylist()
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    backend = tokenizer.backend_tokenizer
    sys.stdout.write(
        f"tokenizers {tokenizers.__version__} | transformers {transformers.__version__} | datasets "
        f"{datasets.__version__} | pyarrow {pa.__version__} | numpy {np.__version__}\n"
        f"tokenizer class {type(tokenizer).__name__} | model {type(backend.model).__name__} | "
        f"normalizer {type(backend.normalizer).__name__ if backend.normalizer else None} | "
        f"pre_tokenizer {type(backend.pre_tokenizer).__name__ if backend.pre_tokenizer else None}\n"
    )
    for name in ("gigatoken", "tiktoken", "mistral_common", "sentencepiece", "openai_harmony", "polars"):
        try:
            module = __import__(name)
            sys.stdout.write(f"import {name}: ok {getattr(module, '__version__', '')}\n")
        except ImportError as error:
            sys.stdout.write(f"import {name}: no ({error})\n")

    reference = [backend.encode(text, add_special_tokens=False).ids for text in texts]
    tokens = sum(map(len, reference))
    chars = sum(map(len, texts))
    sys.stdout.write(f"{rows} rows, {chars} chars, {tokens} tokens, {chars / tokens:.2f} chars/token\n\n")

    # 1. The encoder itself.
    timed(
        "tokenizer(text) per row  [what Halo calls today]",
        lambda: [tokenizer(text, add_special_tokens=False, truncation=False)["input_ids"] for text in texts],
        tokens,
    )
    timed(
        "backend.encode(text).ids per row",
        lambda: [backend.encode(text, add_special_tokens=False).ids for text in texts],
        tokens,
    )
    encodings = timed(
        "backend.encode_batch(texts)  [1 thread]",
        lambda: backend.encode_batch(texts, add_special_tokens=False),
        tokens,
    )
    if hasattr(backend, "encode_batch_fast"):
        fast = timed(
            "backend.encode_batch_fast(texts)  [1 thread]",
            lambda: backend.encode_batch_fast(texts, add_special_tokens=False),
            tokens,
        )
        same = all(a.ids == b for a, b in zip(fast, reference, strict=True))
        sys.stdout.write(f"    encode_batch_fast ids identical to encode: {same}\n")
    ids = timed("[e.ids for e in encodings]  [Rust to Python lists]", lambda: [e.ids for e in encodings], tokens)
    timed(
        "tokenizer(texts) batched call",
        lambda: tokenizer(texts, add_special_tokens=False, truncation=False)["input_ids"],
        tokens,
    )
    timed(
        "tokenizer(texts, return_tensors=None, return_attention_mask=False)",
        lambda: tokenizer(texts, add_special_tokens=False, truncation=False, return_attention_mask=False)["input_ids"],
        tokens,
    )

    # 1b. What the encoder spends its time on: variants of the same tokenizer, each checked against the reference ids.
    spec = json.loads(backend.to_str())
    described = {
        key: (value or {}).get("type") if isinstance(value, dict) else value
        for key, value in spec.items()
        if key in ("normalizer", "pre_tokenizer", "post_processor", "decoder")
    }
    model_settings = {key: value for key, value in spec["model"].items() if key not in ("vocab", "merges")}
    sys.stdout.write(f"    pipeline: {described}\n    model settings: {model_settings}\n")
    sys.stdout.write(f"    normalizer spec: {json.dumps(spec.get('normalizer'))[:300]}\n")
    sys.stdout.write(f"    pre_tokenizer spec: {json.dumps(spec.get('pre_tokenizer'))[:600]}\n")
    sys.stdout.write(
        f"    cache methods on the model: {[name for name in dir(backend.model) if 'cache' in name.lower()]}\n"
    )
    ascii_rows = [index for index, text in enumerate(texts) if text.isascii()]
    ascii_tokens = sum(len(reference[index]) for index in ascii_rows)
    sys.stdout.write(
        f"    ascii-only rows: {len(ascii_rows)} of {rows}, holding {ascii_tokens / tokens:.1%} of the tokens\n"
    )
    encode_many = getattr(backend, "encode_batch_fast", backend.encode_batch)

    def variant(label, edit):
        changed = json.loads(backend.to_str())
        try:
            edit(changed)
            candidate = tokenizers.Tokenizer.from_str(json.dumps(changed))
        except Exception as error:  # noqa: BLE001
            sys.stdout.write(f"{label}: could not build ({type(error).__name__}: {error})\n")
            return
        candidate_many = getattr(candidate, "encode_batch_fast", candidate.encode_batch)
        produced = timed(label, lambda: candidate_many(texts, add_special_tokens=False), tokens)
        differing = sum(1 for a, b in zip(produced, reference, strict=True) if a.ids != b)
        differing_ascii = sum(1 for index in ascii_rows if produced[index].ids != reference[index])
        sys.stdout.write(f"    rows whose ids differ: {differing} of {rows} (ascii-only rows: {differing_ascii})\n")

    def drop_normalizer(changed):
        changed["normalizer"] = None

    def large_cache(changed):
        changed["model"]["cache_capacity"] = 4_000_000

    timed(
        "same tokenizer, second pass  [word cache warm]", lambda: encode_many(texts, add_special_tokens=False), tokens
    )
    variant("variant: no normalizer", drop_normalizer)
    variant("variant: model cache_capacity 4M (if the field is read)", large_cache)
    for capacity in (0, 100_000, 2_000_000):
        if hasattr(backend.model, "_resize_cache"):
            fresh = tokenizers.Tokenizer.from_str(backend.to_str())
            fresh.model._resize_cache(capacity)
            fresh_many = getattr(fresh, "encode_batch_fast", fresh.encode_batch)
            produced = timed(
                f"_resize_cache({capacity}), cold pass",
                lambda encode=fresh_many: encode(texts, add_special_tokens=False),
                tokens,
                repeat=1,
            )
            timed(
                f"_resize_cache({capacity}), warm pass",
                lambda encode=fresh_many: encode(texts, add_special_tokens=False),
                tokens,
                repeat=1,
            )
            sys.stdout.write(
                f"    ids identical: {all(a.ids == b for a, b in zip(produced, reference, strict=True))}\n"
            )
    words = (
        timed(
            "pre_tokenize_str per row  [normalizer skipped]",
            lambda: [backend.pre_tokenizer.pre_tokenize_str(text) for text in texts],
            tokens,
            repeat=1,
        )
        if backend.pre_tokenizer is not None
        else []
    )
    if backend.normalizer is not None:
        timed(
            "normalizer.normalize_str per row",
            lambda: [backend.normalizer.normalize_str(text) for text in texts],
            tokens,
            repeat=1,
        )
    if words:
        occurrences = sum(len(row) for row in words)
        distinct = len({word for row in words for word, _ in row})
        sys.stdout.write(
            f"    pre-tokens: {occurrences} occurrences, {distinct} distinct ({occurrences / distinct:.1f}x reuse)\n"
        )

    # 2. Python lists to Arrow.
    timed("pa.array(ids)  [inferred int64, as datasets does]", lambda: pa.array(ids), tokens)
    timed("pa.array(ids, list<int32>)", lambda: pa.array(ids, type=pa.list_(pa.int32())), tokens)

    def through_numpy():
        lengths = np.fromiter((len(row) for row in ids), dtype=np.int64, count=len(ids))
        offsets = np.concatenate(([0], np.cumsum(lengths))).astype(np.int32)
        values = np.fromiter((token for row in ids for token in row), dtype=np.int32, count=int(lengths.sum()))
        return pa.ListArray.from_arrays(offsets, values)

    timed("numpy fromiter then ListArray.from_arrays", through_numpy, tokens)
    timed("[1] * len(ids) masks then pa.array", lambda: pa.array([[1] * len(row) for row in ids]), tokens)

    # 3. The stage as Halo runs it, in one process.
    source = Dataset.from_dict({"text": texts})
    process_row = build_text_row_processor(tokenizer=tokenizer, max_length=4096, truncate=False)
    datasets.disable_caching()
    mapped = timed(
        "Dataset.map(process_row)  [per row, 1 process]",
        lambda: source.map(process_row, remove_columns=["text"]),
        tokens,
        repeat=1,
    )
    timed(
        "Dataset.filter(is_valid_example)  [per row, 1 process]",
        lambda: mapped.filter(is_valid_example),
        tokens,
        repeat=1,
    )

    def batched(batch):
        encoded = backend.encode_batch(batch["text"], add_special_tokens=False)
        return {"input_ids": [e.ids for e in encoded]}

    timed(
        "Dataset.map(batched encode_batch, ids only)  [1 process]",
        lambda: source.map(batched, batched=True, remove_columns=["text"]),
        tokens,
        repeat=1,
    )

    # 4. Packing, as coordinated_pack does it per 1000-row batch.
    documents = mapped.remove_columns("attention_mask").with_format("arrow")

    def pack():
        return [
            _pack_bfd(documents[start : start + 1000], 4096, on_seq_length_overflow="truncate")
            for start in range(0, len(documents), 1000)
        ]

    packed = timed("TRL _pack_bfd per 1000-row batch", pack, tokens)
    sys.stdout.write(f"    packed rows: {sum(table.num_rows for table in packed)}\n")
    sys.stdout.write(f"    mapped features: {mapped.features}\n")


if __name__ == "__main__":
    main()
