"""Halo's tokenize stage and candidate variants at the kit's scale: the whole pinned sample on N map workers.

usage (inside the image, from the checkout): python stage_probe.py <sample.parquet> <tokenizer-dir> <workers> [only]
Every variant runs cold in its own datasets cache, twice, and its input_ids are digested against the first variant
run, which is the checkout's own stage unless ``only`` leaves it out. A scratch probe that says where the seconds go, not a benchmark of record: the kit's rows are that.
"""

import functools
import hashlib
import logging
import multiprocessing
import os
import re
import shutil
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import datasets
import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
from datasets import Dataset, load_dataset
from datasets.arrow_writer import ArrowWriter
from datasets.fingerprint import Hasher
from datasets.table import concat_tables
from multiprocess.reduction import ForkingPickler
from transformers import AutoTokenizer

sys.path.insert(0, os.getcwd())
from halo.data.pipeline import text_rows  # noqa: E402
from halo.data.pipeline.coordinated_map import (  # noqa: E402
    coordinated_filter,
    coordinated_map,
    coordinated_pack,
    scratch_dataset_maps,
)
from halo.data.pipeline.map_cache_key import map_cache_file_name  # noqa: E402
from halo.data.pipeline.rejected_rows import is_valid_example  # noqa: E402
from halo.data.preprocessed import tokenization  # noqa: E402
from halo.data.preprocessed.metadata import PreprocessingConfig  # noqa: E402
from halo.data.preprocessed.tokenization import tokenize_dataset  # noqa: E402

# A checkout whose text mode maps batches has no row processor: the variants that need one are skipped there.
build_text_row_processor = getattr(text_rows, "build_text_row_processor", None)
SAMPLE, MODEL_DIR, WORKERS = sys.argv[1], sys.argv[2], int(sys.argv[3])
ONLY = set(sys.argv[4].split(":")) if len(sys.argv) > 4 else None
SCRATCH = os.environ.get("TMPDIR") or tempfile.gettempdir()
ID_TYPE, MASK_TYPE = pa.list_(pa.int32()), pa.list_(pa.int8())
OPERATION_LOG = re.compile(r"^\[(?P<operation>.+)\] Main \(rank \d+\)(?P<end>\.\.\.| completed)$")


class OperationClock(logging.Handler):
    def __init__(self):
        super().__init__(level=logging.INFO)
        self.starts, self.spans = {}, []

    def emit(self, record):
        match = OPERATION_LOG.match(record.getMessage())
        if match is None:
            return
        if match["end"] == "...":
            self.starts[match["operation"]] = record.created
        elif match["operation"] in self.starts:
            self.spans.append((match["operation"], round(record.created - self.starts.pop(match["operation"]), 2)))


def say(text):
    sys.stdout.write(text + "\n")
    sys.stdout.flush()


# With HALO_PROBE_TIMING_DIR set, every worker logs the wall-clock start and end of each batch it processes to its own file,
# and each run prints when the workers started, when each finished, and how long the work took to return after that.
TIMING_DIR = os.environ.get("HALO_PROBE_TIMING_DIR")


def timed(process_batch):
    if not TIMING_DIR:
        return process_batch

    def process_timed(batch):
        began = time.time()
        out = process_batch(batch)
        with open(os.path.join(TIMING_DIR, f"{os.getpid()}.txt"), "a") as log:
            log.write(f"{began} {time.time()}\n")
        return out

    return process_timed


def report_workers(started, returned):
    if not TIMING_DIR:
        return ""
    firsts, lasts, busy = [], [], []
    for name in os.listdir(TIMING_DIR):
        path = os.path.join(TIMING_DIR, name)
        with open(path) as log:
            calls = [tuple(map(float, line.split())) for line in log]
        os.remove(path)
        firsts.append(calls[0][0] - started)
        lasts.append(calls[-1][1] - started)
        busy.append(sum(end - begin for begin, end in calls))
    if not lasts:
        return "\n    workers: no batch was timed"
    ends = " ".join(f"{value:.2f}" for value in sorted(lasts))
    return (
        f"\n    workers {len(lasts)}: first batch at {min(firsts):.2f} to {max(firsts):.2f} s, in batches "
        f"{min(busy):.2f} to {max(busy):.2f} s (sum {sum(busy):.1f}), last batch done at {ends} s, "
        f"work returned at {returned - started:.2f} s"
    )


def digest(dataset, column="input_ids"):
    total, rows, tokens = hashlib.sha256(), 0, 0
    for table in dataset.with_format("arrow").iter(batch_size=4096):
        array = table.column(column).combine_chunks()
        offsets = array.offsets.to_numpy()
        values = array.flatten().to_numpy().astype("<i8", copy=False)
        total.update((offsets - offsets[0]).astype("<i8").tobytes())
        total.update(values.tobytes())
        rows += len(array)
        tokens += len(values)
    return total.hexdigest()[:16], rows, tokens


tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)
EOS_ID = tokenizer.eos_token_id
reference = {}


def run(label, work, repeats=2, after=None, needs_row_processor=False):
    if ONLY is not None and label.split(":")[0] not in ONLY:
        return
    if needs_row_processor and build_text_row_processor is None:
        say(f"{label}: skipped, this checkout has no text row processor")
        return
    for repeat in range(repeats):
        cache = tempfile.mkdtemp(prefix="probe-", dir=SCRATCH)
        os.environ["HF_DATASETS_CACHE"] = cache
        clock = OperationClock()
        halo_logger = logging.getLogger("halo")
        halo_logger.setLevel(logging.INFO)
        halo_logger.addHandler(clock)
        try:
            began = time.perf_counter()
            dataset = load_dataset("parquet", data_files=SAMPLE, split="train", cache_dir=cache)
            load_seconds = time.perf_counter() - began
            with scratch_dataset_maps(os.path.join(cache, "maps")):
                began, started = time.perf_counter(), time.time()
                out = work(dataset)
                seconds, returned = time.perf_counter() - began, time.time()
                signature, rows, tokens = digest(out)
                extra = (after(out) if after is not None else "") + report_workers(started, returned)
        finally:
            halo_logger.removeHandler(clock)
        reference.setdefault("digest", signature)
        same = f"same ids {signature}" if signature == reference["digest"] else f"IDS DIFFER ({signature})"
        say(
            f"{label:44s} run {repeat + 1}: {seconds:7.2f} s  {tokens / seconds / 1e6:6.2f} M tok/s  rows {rows} "
            f"tokens {tokens}  {same}  load {load_seconds:.2f} s  spans {clock.spans} {extra}"
        )
        shutil.rmtree(cache, ignore_errors=True)


def config(backend="hf"):
    return PreprocessingConfig(
        model_name_or_path=MODEL_DIR,
        mode="text",
        text_field="text",
        append_eos=True,
        pack_sequences=True,
        packing_strategy="bfd",
        max_length=4096,
        tokenizer_backend=backend,
        num_proc=WORKERS,
    )


def build_batch_processor(output, drop_rejected, capacity=None, carried=None, per_document=False, masks=None):
    """A batched stand-in for the text row processor of a packed bake (no truncation): ``output`` is lists or arrow.

    ``carried`` is a tokenizer held in the closure, which is pickled for the workers as Halo's own processor is.
    Without it the function reads this module's tokenizer, which a forked worker already holds: no pickle is paid,
    so that form reads faster than any change to Halo could. ``per_document`` calls the tokenizer once per document,
    as Halo's processor does. ``masks`` says whether the tokenizer builds attention masks nobody reads: by default a
    per-document call does, as Halo's does, and a batch call does not."""
    state = {"resized": capacity is None}
    options = {} if (per_document if masks is None else masks) else {"return_attention_mask": False}

    def process_batch(batch):
        encode = carried if carried is not None else tokenizer
        if not state["resized"]:
            encode.backend_tokenizer.model._resize_cache(capacity)
            state["resized"] = True
        texts = batch["text"]
        kept = [text for text in texts if isinstance(text, str) and text]
        if per_document:
            ids = [encode(text, add_special_tokens=False, truncation=False, **options)["input_ids"] for text in kept]
        else:
            ids = encode(kept, add_special_tokens=False, truncation=False, **options)["input_ids"]
        for row in ids:
            row.append(EOS_ID)
        if not drop_rejected and len(kept) != len(texts):
            encoded = iter(ids)
            ids = [next(encoded) if isinstance(text, str) and text else None for text in texts]
        if output == "lists":
            masks = [[1] * len(row) if row is not None else [0] for row in ids]
            return {"input_ids": [row if row is not None else [0] for row in ids], "attention_mask": masks}
        if any(row is None for row in ids):
            raise ValueError("the arrow stand-in keeps no rejection row")
        input_ids = pa.array(ids, type=ID_TYPE)
        ones = pa.array(np.ones(len(input_ids.values), dtype=np.int8))
        return pa.table({"input_ids": input_ids, "attention_mask": pa.ListArray.from_arrays(input_ids.offsets, ones)})

    return timed(process_batch)


def batched(
    output,
    drop_rejected,
    capacity=None,
    filtered=False,
    batch_size=1000,
    carried=False,
    per_document=False,
    masks=None,
):
    def work(dataset):
        tokenized = coordinated_map(
            dataset,
            build_batch_processor(
                output, drop_rejected, capacity, tokenizer if carried else None, per_document, masks
            ),
            desc="tokenizing train",
            num_proc=WORKERS,
            batched=True,
            batch_size=batch_size,
            remove_columns=list(dataset.column_names),
        )
        if filtered:
            tokenized = coordinated_filter(tokenized, is_valid_example, desc="filtering train", num_proc=WORKERS)
        return tokenized

    return work


def are_rows_valid(table):
    """The rejected-row predicate over a whole Arrow batch: non-empty ids and a mask that is not all zero."""
    ids = table.column("input_ids").combine_chunks()
    mask = table.column("attention_mask").combine_chunks()
    offsets = mask.offsets.to_numpy()
    seen = np.concatenate(([0], np.cumsum(mask.flatten().to_numpy(zero_copy_only=False) != 0)))
    offsets = offsets - offsets[0]
    has_mask = (seen[offsets[1:]] - seen[offsets[:-1]]) > 0
    return (pc.list_value_length(ids).to_numpy(zero_copy_only=False) > 0) & has_mask


def baseline_then_filters(dataset):
    process_row = build_text_row_processor(tokenizer=tokenizer, max_length=4096, truncate=False)
    began = time.perf_counter()
    mapped = coordinated_map(
        dataset, process_row, desc="tokenizing train", num_proc=WORKERS, remove_columns=list(dataset.column_names)
    )
    map_seconds = time.perf_counter() - began
    began = time.perf_counter()
    today = coordinated_filter(mapped, is_valid_example, desc="filtering train", num_proc=WORKERS)
    today_seconds = time.perf_counter() - began
    timings = [f"map {map_seconds:.2f}", f"filter today {today_seconds:.2f}"]
    for label, procs in (("1 process", None), (f"{WORKERS} workers", WORKERS)):
        began = time.perf_counter()
        fast = mapped.with_format("arrow").filter(
            lambda table: are_rows_valid(table).tolist(), batched=True, batch_size=10_000, num_proc=procs
        )
        timings.append(f"arrow filter {label} {time.perf_counter() - began:.2f} ({len(fast)} rows)")
    for label, rows in (("after today's filter", today), ("on unfiltered rows", mapped)):
        began = time.perf_counter()
        packed = coordinated_pack(rows, 4096, "bfd", f"train-{label[:5]}", num_proc=WORKERS)
        timings.append(f"pack {label} {time.perf_counter() - began:.2f} ({len(packed)} rows, {digest(packed)[0]})")
    lengths = pc.list_value_length(mapped.with_format("arrow")[:]["input_ids"]).to_numpy(zero_copy_only=False)
    shard = len(lengths) // WORKERS
    per_shard = np.add.reduceat(lengths, np.arange(0, shard * WORKERS, shard))
    timings.append(
        f"tokens per shard: largest {per_shard.max() / per_shard.mean():.3f} x mean, smallest {per_shard.min() / per_shard.mean():.3f}"
    )
    say("    " + " | ".join(timings))
    return today


def table_of(ids):
    for row in ids:
        row.append(EOS_ID)
    input_ids = pa.array(ids, type=ID_TYPE)
    ones = pa.array(np.ones(len(input_ids.values), dtype=np.int8))
    return pa.table({"input_ids": input_ids, "attention_mask": pa.ListArray.from_arrays(input_ids.offsets, ones)})


def build_backend_processor(backend):
    """Closes over the Rust tokenizer alone, so the pickle the workers receive holds no Python vocabulary."""
    encode = getattr(backend, "encode_batch_fast", backend.encode_batch)
    eos_id = EOS_ID

    def process_batch(batch):
        kept = [text for text in batch["text"] if isinstance(text, str) and text]
        ids = [encoding.ids for encoding in encode(kept, add_special_tokens=False)]
        for row in ids:
            row.append(eos_id)
        input_ids = pa.array(ids, type=pa.list_(pa.int32()))
        ones = pa.array(np.ones(len(input_ids.values), dtype=np.int8))
        return pa.table({"input_ids": input_ids, "attention_mask": pa.ListArray.from_arrays(input_ids.offsets, ones)})

    return timed(process_batch)


def clean_backend():
    backend = tokenizer.backend_tokenizer
    backend.no_truncation()
    backend.no_padding()
    return backend


def backend_only(dataset):
    process = build_backend_processor(clean_backend())
    began = time.perf_counter()
    payload = bytes(ForkingPickler.dumps(process))
    say(f"    pickle of the backend-only processor: {time.perf_counter() - began:.2f} s, {len(payload) / 1e6:.1f} MB")
    return coordinated_map(
        dataset,
        process,
        desc="tokenizing train",
        num_proc=WORKERS,
        batched=True,
        remove_columns=list(dataset.column_names),
    )


def tokenize_spans(spans, rows, process):
    """One table per span of ``rows``, tokenized in 1000-row batches."""
    tables = []
    for start, stop in zip(spans.column("start").to_pylist(), spans.column("stop").to_pylist(), strict=True):
        for begin in range(start, stop, 1000):
            tables.append(process({"text": rows[begin : min(begin + 1000, stop)].column("text").to_pylist()}))
    return pa.concat_tables(tables)


def balanced(process_builder, spans_per_worker=1):
    def work(dataset):
        began = time.perf_counter()
        sizes = pc.binary_length(dataset.with_format("arrow")[:]["text"]).to_numpy(zero_copy_only=False)
        ends = np.cumsum(sizes)
        count = WORKERS * spans_per_worker
        cuts = np.searchsorted(ends, ends[-1] * np.arange(1, count) / count) + 1
        bounds = np.unique(np.concatenate(([0], cuts, [len(dataset)])))
        spans = Dataset.from_dict({"start": bounds[:-1].tolist(), "stop": bounds[1:].tolist()})
        split_seconds = time.perf_counter() - began
        work_fn = functools.partial(tokenize_spans, rows=dataset.with_format("arrow"), process=process_builder())
        out = spans.with_format("arrow").map(
            work_fn,
            batched=True,
            batch_size=1,
            num_proc=WORKERS,
            remove_columns=["start", "stop"],
            cache_file_name=os.path.join(os.environ["HF_DATASETS_CACHE"], "maps", "balanced.arrow"),
        )
        per_span = np.add.reduceat(sizes, bounds[:-1])
        say(
            f"    spans by text bytes: {len(spans)} spans, split {split_seconds:.2f} s, largest {per_span.max() / per_span.mean():.3f} x mean"
        )
        return out.with_format(None)

    return work


def tokenize_striped_spans(spans, rows, process):
    """One table for the spans of a call, each output row tagged with the span it came from."""
    tables = []
    columns = (spans.column(name).to_pylist() for name in ("span", "start", "stop"))
    for span, start, stop in zip(*columns, strict=True):
        table = process({"text": rows[start:stop].column("text").to_pylist()})
        tables.append(table.append_column("_span", pa.array(np.full(table.num_rows, span, dtype=np.int32))))
    return pa.concat_tables(tables)


def striped(process_builder, span_rows=100):
    """Short spans dealt to the workers in turn, so each worker's share is a sample of the whole file and no worker
    holds a slow stretch alone. The map's output comes back worker by worker, and its spans are put back in file order
    as slices of the map's own cache files: no row is copied."""

    def work(dataset):
        starts = np.arange(0, len(dataset), span_rows)
        # The map cuts its input into contiguous shards, the first ones a row longer: listing the spans stripe by
        # stripe makes shard k the spans k, k + WORKERS, k + 2 * WORKERS and so on.
        order = np.argsort(np.arange(len(starts)) % WORKERS, kind="stable")
        stops = np.minimum(starts[order] + span_rows, len(dataset))
        spans = Dataset.from_dict({"span": order.tolist(), "start": starts[order].tolist(), "stop": stops.tolist()})
        rows, process = dataset.with_format("arrow"), process_builder()

        def map_spans(batch):
            return tokenize_striped_spans(batch, rows, process)

        out = coordinated_map(
            spans.with_format("arrow"),
            map_spans,
            desc="tokenizing train",
            num_proc=WORKERS,
            batched=True,
            batch_size=1,
            remove_columns=["span", "start", "stop"],
        )
        began = time.perf_counter()
        tags = out.data.column("_span").to_numpy()
        firsts = np.concatenate(([0], np.flatnonzero(np.diff(tags)) + 1))
        lengths = np.diff(np.concatenate((firsts, [len(tags)])))
        kept = out.remove_columns("_span")
        pieces = [kept.data.slice(int(firsts[i]), int(lengths[i])) for i in np.argsort(tags[firsts], kind="stable")]
        ordered = Dataset(concat_tables(pieces), info=kept.info, split=kept.split)
        say(
            f"    striped: {len(starts)} spans of {span_rows} rows, back in file order in {time.perf_counter() - began:.2f} s"
        )
        return ordered.with_format(None)

    return work


# What the workers of the queued map read: a forked worker inherits it, so no task carries the rows or the tokenizer.
queued_work = {}


def run_queued(span):
    rows, process = queued_work["rows"], queued_work["process"]
    return process({"text": rows[span[0] : span[1]].column("text").to_pylist()})


def queued(process_builder, batch_rows=250):
    """Batches handed out from one queue: a worker takes the next batch when it is free, so the workers end within one
    batch of each other whatever a stretch of the file costs. The results come back in file order and this process
    writes them to one Arrow file."""

    def work(dataset):
        queued_work["rows"], queued_work["process"] = dataset.with_format("arrow"), process_builder()
        spans = [(start, min(start + batch_rows, len(dataset))) for start in range(0, len(dataset), batch_rows)]
        path = os.path.join(os.environ["HF_DATASETS_CACHE"], "maps", "queued.arrow")
        os.makedirs(os.path.dirname(path), exist_ok=True)
        writer, written = ArrowWriter(path=path), 0.0
        with multiprocessing.get_context("fork").Pool(WORKERS) as pool:
            for table in pool.imap(run_queued, spans, chunksize=1):
                began = time.perf_counter()
                writer.write_table(table)
                written += time.perf_counter() - began
        began = time.perf_counter()
        writer.finalize()
        out = Dataset.from_file(path)
        say(
            f"    queued: {len(spans)} batches of {batch_rows} rows, {written:.2f} s in writes, "
            f"{time.perf_counter() - began:.2f} s to close and reopen the file"
        )
        return out

    return work


def threads(pipelined):
    """Rust threads encode in place of worker processes. Nothing is written to disk: a lower bound."""

    def work(dataset):
        os.environ["TOKENIZERS_PARALLELISM"] = "true"
        backend = clean_backend()
        encode = getattr(backend, "encode_batch_fast", backend.encode_batch)
        rows = dataset.with_format("arrow")
        tables, encode_seconds, read_seconds, convert_seconds = [], 0.0, 0.0, 0.0

        def encode_chunk(start):
            texts = rows[start : start + 4000].column("text").to_pylist()
            return encode(texts, add_special_tokens=False)

        try:
            if pipelined:
                with ThreadPoolExecutor(1) as pool:
                    pending = None
                    for start in [*range(0, len(dataset), 4000), None]:
                        following = pool.submit(encode_chunk, start) if start is not None else None
                        if pending is not None:
                            encoded = pending.result()
                            began = time.perf_counter()
                            tables.append(table_of([encoding.ids for encoding in encoded]))
                            convert_seconds += time.perf_counter() - began
                        pending = following
            else:
                for start in range(0, len(dataset), 4000):
                    began = time.perf_counter()
                    texts = rows[start : start + 4000].column("text").to_pylist()
                    read_seconds += time.perf_counter() - began
                    began = time.perf_counter()
                    encoded = encode(texts, add_special_tokens=False)
                    encode_seconds += time.perf_counter() - began
                    began = time.perf_counter()
                    tables.append(table_of([encoding.ids for encoding in encoded]))
                    convert_seconds += time.perf_counter() - began
        finally:
            os.environ["TOKENIZERS_PARALLELISM"] = "false"
        say(
            f"    read text {read_seconds:.2f} s | encode on Rust threads {encode_seconds:.2f} s | to Arrow {convert_seconds:.2f} s"
        )
        return Dataset(pa.concat_tables(tables))

    return work


def fixed_costs():
    dataset = load_dataset("parquet", data_files=SAMPLE, split="train", cache_dir=tempfile.mkdtemp(dir=SCRATCH))
    process_row = build_text_row_processor(tokenizer=tokenizer, max_length=4096, truncate=False)
    began = time.perf_counter()
    payload = bytes(ForkingPickler.dumps(process_row))
    pickled = time.perf_counter() - began
    began = time.perf_counter()
    ForkingPickler.loads(payload)
    unpickled = time.perf_counter() - began
    began = time.perf_counter()
    Hasher.hash(process_row)
    hashed = time.perf_counter() - began
    began = time.perf_counter()
    map_cache_file_name("map", process_row, dataset, "tokenizing train", {"remove_columns": ["id", "text"]})
    named = time.perf_counter() - began
    began = time.perf_counter()
    texts = dataset[:]["text"]
    read = time.perf_counter() - began
    say(
        f"fixed costs: pickle the row processor {pickled:.2f} s ({len(payload) / 1e6:.1f} MB), unpickle {unpickled:.2f} s, "
        f"datasets' hash of it {hashed:.2f} s, Halo's cache name {named:.2f} s, text column to Python {read:.2f} s "
        f"({sum(map(len, texts)) / 1e6:.0f} M chars)"
    )


say(
    f"host {os.uname().nodename} | workers {WORKERS} | cpus usable {len(os.sched_getaffinity(0))} | load "
    f"{os.getloadavg()[0]:.0f} | datasets {datasets.__version__} | tokenizer {type(tokenizer).__name__}"
)
if (ONLY is None or "fixed" in ONLY) and build_text_row_processor is not None:
    fixed_costs()
if TIMING_DIR and hasattr(tokenization, "build_text_batch_processor"):
    build_halo_processor = tokenization.build_text_batch_processor
    tokenization.build_text_batch_processor = lambda **kwargs: timed(build_halo_processor(**kwargs))
run("today: tokenize_dataset", lambda dataset: tokenize_dataset(dataset, tokenizer, config(), "train"))
run("split: today's map, then filters and packs", baseline_then_filters, repeats=1, needs_row_processor=True)
run("lists+filter: batched map, today's filter", batched("lists", drop_rejected=False, filtered=True))
run("lists: batched map, rows dropped in the batch", batched("lists", drop_rejected=True))
run("arrow: batched map to Arrow, no filter", batched("arrow", drop_rejected=True))
run("carried: arrow, tokenizer pickled for the workers", batched("arrow", drop_rejected=True, carried=True))
run(
    "percall: carried, one tokenizer call per document",
    batched("arrow", drop_rejected=True, carried=True, per_document=True),
)
run(
    "percallnomask: percall, no masks built",
    batched("arrow", drop_rejected=True, carried=True, per_document=True, masks=False),
)
run("carriedmask: carried, masks built", batched("arrow", drop_rejected=True, carried=True, masks=True))
# The module's tokenizer, which a forked worker already holds, called once per document as Halo's batch map calls it.
run("inherit: per document, masks built", batched("arrow", drop_rejected=True, per_document=True))
run("inheritnomask: per document, no masks", batched("arrow", drop_rejected=True, per_document=True, masks=False))
run("arrow100: batch_size 100", batched("arrow", drop_rejected=True, batch_size=100), repeats=1)
for capacity in (30_000, 100_000, 300_000, 1_000_000):
    run(f"cache{capacity}: arrow + BPE word cache {capacity}", batched("arrow", drop_rejected=True, capacity=capacity))
run(
    "gigatoken: tokenize_dataset, gigatoken backend",
    lambda d: tokenize_dataset(d, tokenizer, config("gigatoken"), "train"),
)
run("backend: Rust tokenizer alone in the pickle", backend_only)
run("balanced: arrow, spans of equal text bytes", balanced(lambda: build_batch_processor("arrow", drop_rejected=True)))
run(
    "balanced4: arrow, 4 spans per worker",
    balanced(lambda: build_batch_processor("arrow", drop_rejected=True), 4),
    repeats=1,
)
run("balancedbackend: balanced spans + backend", balanced(lambda: build_backend_processor(clean_backend())))
run("striped: 100-row spans dealt in turn + backend", striped(lambda: build_backend_processor(clean_backend())))
run("queued: 250-row batches from one queue + backend", queued(lambda: build_backend_processor(clean_backend())))
run(
    "queued100: 100-row batches from one queue + backend",
    queued(lambda: build_backend_processor(clean_backend()), 100),
)
run(
    "queued1000: 1000-row batches from one queue + backend",
    queued(lambda: build_backend_processor(clean_backend()), 1000),
)
run(
    "striped250: 250-row spans dealt in turn + backend",
    striped(lambda: build_backend_processor(clean_backend()), 250),
)
run(
    "striped1000: 1000-row spans dealt in turn + backend",
    striped(lambda: build_backend_processor(clean_backend()), 1000),
)
run("threads: Rust threads in one process", threads(pipelined=False))
run("threadspipe: Rust threads, conversion overlapped", threads(pipelined=True))
say("PROBE_DONE")
