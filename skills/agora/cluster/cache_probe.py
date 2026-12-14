"""Does a larger BPE word cache speed up the offset-free batch call, and where do a launch's loads go?

usage (inside the image, from the checkout): python cache_probe.py <sample.parquet> <tokenizer-dir> [rows] [loads]
One process, the first N rows of the pinned FineWeb-Edu sample in 250-row batches, as one map worker sees them.
Each cache size starts from a tokenizer loaded fresh, so its first pass fills an empty cache. A scratch probe, not a
benchmark of record.
"""

import hashlib
import os
import sys
import tempfile
import time

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import pyarrow as pa
import pyarrow.parquet as pq
import tokenizers
from datasets import load_dataset
from transformers import AutoTokenizer

BATCH_ROWS = 250

# None leaves the cache as the tokenizer file sets it.
CACHE_SIZES = (None, 0, 100_000, 1_000_000)


def say(line):
    sys.stdout.write(line + "\n")
    sys.stdout.flush()


def fresh_backend(model_dir, cache_size):
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    tokenizer("", add_special_tokens=False, truncation=False)
    backend = tokenizer.backend_tokenizer
    if cache_size is not None:
        resize = getattr(backend.model, "_resize_cache", None)
        if resize is None:
            return None
        resize(cache_size)
    return backend


def one_pass(backend, texts):
    """Seconds in the batch call, seconds reading the ids out and building the table, the tokens, a digest."""
    in_call, in_python, tokens, digest = 0.0, 0.0, 0, hashlib.sha256()
    for start in range(0, len(texts), BATCH_ROWS):
        batch = texts[start : start + BATCH_ROWS]
        began = time.perf_counter()
        encodings = backend.encode_batch_fast(batch, add_special_tokens=False)
        called = time.perf_counter()
        documents = [encoding.ids for encoding in encodings]
        input_ids = pa.array(documents, type=pa.list_(pa.int32()))
        ended = time.perf_counter()
        in_call += called - began
        in_python += ended - called
        tokens += len(input_ids.values)
        digest.update(input_ids.values.buffers()[1])
    return in_call, in_python, tokens, digest.hexdigest()[:16]


def probe_cache(model_dir, texts):
    reference = None
    for repeat in (1, 2):
        for cache_size in CACHE_SIZES:
            backend = fresh_backend(model_dir, cache_size)
            label = "as loaded" if cache_size is None else f"{cache_size:,}"
            if backend is None:
                say(f"  cache {label:>10s}: the model has no _resize_cache")
                continue
            passes = [one_pass(backend, texts) for _ in range(2)]
            (cold_call, cold_python, tokens, digest), (warm_call, _, _, warm_digest) = passes
            reference = reference or digest
            same = "same ids" if digest == reference == warm_digest else "IDS DIFFER"
            say(
                f"  cache {label:>10s} repeat {repeat}: first pass {cold_call:6.2f} s {cold_call / tokens * 1e9:7.1f} "
                f"ns/token, second pass {warm_call:6.2f} s {warm_call / tokens * 1e9:7.1f} ns/token, ids and table "
                f"{cold_python:5.2f} s, tokens {tokens}, {same} {digest}"
            )


def probe_loads(sample, model_dir):
    for repeat in (1, 2):
        began = time.perf_counter()
        AutoTokenizer.from_pretrained(model_dir)
        tokenizer_s = time.perf_counter() - began
        with tempfile.TemporaryDirectory(dir=os.environ.get("TMPDIR")) as cache:
            began = time.perf_counter()
            dataset = load_dataset("parquet", data_files=sample, cache_dir=cache, keep_in_memory=False)
            builder_s = time.perf_counter() - began
            columns = dataset["train"].column_names
        began = time.perf_counter()
        table = pq.read_table(sample)
        whole_s = time.perf_counter() - began
        began = time.perf_counter()
        pq.read_table(sample, columns=["text"])
        text_s = time.perf_counter() - began
        say(
            f"  loads repeat {repeat}: tokenizer {tokenizer_s:.2f} s, parquet builder into a fresh cache "
            f"{builder_s:.2f} s, pyarrow read of {len(columns)} columns {whole_s:.2f} s "
            f"({table.nbytes / 1e6:.0f} MB), of the text column {text_s:.2f} s"
        )


def main():
    sample, model_dir = sys.argv[1], sys.argv[2]
    rows = int(sys.argv[3]) if len(sys.argv) > 3 else 6250
    backend = AutoTokenizer.from_pretrained(model_dir).backend_tokenizer
    say(
        f"tokenizers {tokenizers.__version__} | model {type(backend.model).__name__} | rows {rows} | "
        f"batches of {BATCH_ROWS} | cpus usable {len(os.sched_getaffinity(0))} | load {os.getloadavg()[0]:.0f}"
    )
    texts = pq.read_table(sample, columns=["text"]).slice(0, rows).column("text").to_pylist()
    probe_cache(model_dir, texts)
    if len(sys.argv) > 4:
        probe_loads(sample, model_dir)


if __name__ == "__main__":
    main()
