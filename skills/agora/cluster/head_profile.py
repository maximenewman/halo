"""Where the clock of the kit's tokenization row goes on the checkout: the loads, the queued map and its return path.

usage (inside the image, from the checkout): python head_profile.py <sample.parquet> <tokenizer-dir> <workers> [rounds]
Pins to the first <workers> CPUs as the kit does, runs each step cold in a fresh datasets cache. A scratch probe.
"""

import cProfile
import io
import os
import pstats
import resource
import sys
import tempfile
import time
from pathlib import Path

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
SAMPLE, MODEL_DIR, WORKERS = sys.argv[1], sys.argv[2], int(sys.argv[3])
ROUNDS = int(sys.argv[4]) if len(sys.argv) > 4 else 3
os.environ["HALO_DATASET_NUM_PROC"] = str(WORKERS)
SCRATCH = Path(tempfile.mkdtemp(dir=os.environ.get("TMPDIR")))
os.environ["HF_DATASETS_CACHE"] = str(SCRATCH / "init-cache")

import datasets  # noqa: E402
import pyarrow as pa  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402
from multiprocess.reduction import ForkingPickler  # noqa: E402

sys.path.insert(0, os.getcwd())
from halo.data.pipeline import coordinated_map as cm  # noqa: E402
from halo.data.pipeline.coordinated_map import scratch_dataset_maps  # noqa: E402
from halo.data.pipeline.text_rows import build_text_batch_processor  # noqa: E402
from halo.data.preprocessed.metadata import PreprocessingConfig  # noqa: E402
from halo.data.preprocessed.prepare_dataset_tool import (  # noqa: E402
    PrepareDatasetArguments,
    load_input_dataset,
    load_tokenizer,
)
from halo.data.preprocessed.tokenization import tokenize_dataset  # noqa: E402

allowed = sorted(os.sched_getaffinity(0))[:WORKERS]
for thread in os.listdir("/proc/self/task"):
    os.sched_setaffinity(int(thread), allowed)


def say(text):
    sys.stdout.write(text + "\n")
    sys.stdout.flush()


def fresh_cache(tag):
    path = SCRATCH / f"{tag}-{time.time_ns()}"
    os.environ["HF_DATASETS_CACHE"] = str(path)
    datasets.config.HF_DATASETS_CACHE = path
    return path


def cpu_self():
    usage = resource.getrusage(resource.RUSAGE_SELF)
    return usage.ru_utime + usage.ru_stime


config = PreprocessingConfig(
    model_name_or_path=MODEL_DIR, mode="text", text_field="text", append_eos=True, pack_sequences=True,
    packing_strategy="bfd", max_length=4096, tokenizer_backend="hf", num_proc=WORKERS,
)
args = PrepareDatasetArguments(input=SAMPLE, output=str(SCRATCH / "out"))
say(f"cpus pinned {allowed} | datasets {datasets.__version__} | pyarrow {pa.__version__}")

# ---- 1. The loads inside the kit's clock ----
for round_ in range(ROUNDS if os.environ.get("PROBE_LOADS") else 0):
    fresh_cache("load")
    began = time.perf_counter()
    tokenizer = load_tokenizer(config)
    tok_s = time.perf_counter() - began
    began = time.perf_counter()
    profile = cProfile.Profile() if round_ == 0 else None
    if profile:
        profile.enable()
    dataset = load_input_dataset(args)
    if profile:
        profile.disable()
    ds_s = time.perf_counter() - began
    say(f"[load] round {round_}: tokenizer {tok_s:.3f} s | dataset (cold) {ds_s:.3f} s {'(under cProfile)' if profile else ''}")
    if profile:
        out = io.StringIO()
        pstats.Stats(profile, stream=out).sort_stats("cumulative").print_stats(25)
        say("\n".join(line for line in out.getvalue().splitlines()[:60] if line.strip()))
tokenizer = load_tokenizer(config)
began = time.perf_counter()
dataset = load_input_dataset(args)
say(f"[load] warm dataset (cache hit) {time.perf_counter() - began:.3f} s")
for threads in (False, True):
    began = time.perf_counter()
    table = pq.read_table(SAMPLE, use_threads=threads)
    say(f"[load] pq.read_table use_threads={threads}: {time.perf_counter() - began:.3f} s, {table.nbytes / 1e6:.0f} MB")
path = SCRATCH / "rewrite.arrow"
began = time.perf_counter()
with pa.OSFile(str(path), "wb") as sink, pa.ipc.new_stream(sink, table.schema) as writer:
    writer.write_table(table, max_chunksize=1000)
say(f"[load] write of the table as one Arrow stream: {time.perf_counter() - began:.3f} s")
path.unlink()

# ---- 2. Single-process costs per step of the batch map, first 20,000 rows ----
process = build_text_batch_processor(tokenizer, max_length=4096, truncate=False)
starts = range(0, 20_000, 250)
plain = dataset["train"].select(range(20_000))
t = {}
began = time.perf_counter()
batches = [plain[s : s + 250] for s in starts]
t["slice rows to python"] = time.perf_counter() - began
began = time.perf_counter()
tables = [process(b) for b in batches]
t["batch processor (encode + ids + arrow)"] = time.perf_counter() - began
tokens = sum(len(tb.column("input_ids").combine_chunks().values) for tb in tables)
backend = tokenizer.backend_tokenizer
texts = [b["text"] for b in batches]
began = time.perf_counter()
encs = [backend.encode_batch_fast(x, add_special_tokens=False) for x in texts]
t["  encode_batch_fast only"] = time.perf_counter() - began
began = time.perf_counter()
ids = [[e.ids for e in es] for es in encs]
t["  .ids to python lists"] = time.perf_counter() - began
began = time.perf_counter()
_ = [pa.array([i + [0] for i in x], type=pa.list_(pa.int32())) for x in ids]
t["  eos append + pa.array"] = time.perf_counter() - began
began = time.perf_counter()
payloads = [bytes(ForkingPickler.dumps(tb)) for tb in tables]
t["pickle table (worker)"] = time.perf_counter() - began
began = time.perf_counter()
back = [ForkingPickler.loads(p) for p in payloads]
t["unpickle table (main)"] = time.perf_counter() - began
w = SCRATCH / "w.arrow"
began = time.perf_counter()
cm._write_arrow_file(back, str(w))
t["write_arrow_file (main)"] = time.perf_counter() - began
w.unlink()
mb = sum(map(len, payloads)) / 1e6
for key, value in t.items():
    say(f"[step] {key:44s} {value:7.3f} s  {value / tokens * 1e9:7.1f} ns/token")
say(f"[step] {tokens} tokens, pickled {mb:.0f} MB ({mb * 1e6 / tokens:.2f} B/token)")

# ---- 3. The queued map at full scale, instrumented ----
stats = {}


def add(key, value):
    stats[key] = stats.get(key, 0.0) + value


real_queued_tables, real_write, real_stop, real_from_file = cm._queued_tables, cm._write_arrow_file, cm._stop_pool, cm.Dataset.from_file


def queued_tables(pool, starts):
    stats["pool_ready"] = time.perf_counter()
    gen = real_queued_tables(pool, starts)
    while True:
        began = time.perf_counter()
        try:
            table = next(gen)
        except StopIteration:
            stats["last_batch"] = time.perf_counter()
            return
        add("main waiting+unpickle in next()", time.perf_counter() - began)
        yield table


def write_arrow_file(tables, path):
    stats["write_open"] = time.perf_counter()
    real_write(tables, path)
    stats["write_done"] = time.perf_counter()


def stop_pool(pool):
    began = time.perf_counter()
    real_stop(pool)
    add("stop_pool", time.perf_counter() - began)


real_write_table = cm.ArrowWriter.write_table


def write_table(self, table, *a, **k):
    began = time.perf_counter()
    real_write_table(self, table, *a, **k)
    add("main write_table", time.perf_counter() - began)


cm._queued_tables, cm._write_arrow_file, cm._stop_pool = queued_tables, write_arrow_file, stop_pool
cm.ArrowWriter.write_table = write_table
for round_ in range(ROUNDS):
    stats.clear()
    cache = fresh_cache("map")
    tokenizer = load_tokenizer(config)
    dataset = load_input_dataset(args)
    with scratch_dataset_maps(str(cache / "tokenization-maps")):
        cpu0 = cpu_self()
        children0 = resource.getrusage(resource.RUSAGE_CHILDREN)
        began = time.perf_counter()
        tokenized = tokenize_dataset(dataset["train"], tokenizer, config, "train")
        ended = time.perf_counter()
        children = resource.getrusage(resource.RUSAGE_CHILDREN)
        main_cpu = cpu_self() - cpu0
        child_cpu = children.ru_utime + children.ru_stime - children0.ru_utime - children0.ru_stime
    rel = {k: v - began for k, v in stats.items() if k in ("pool_ready", "write_open", "last_batch", "write_done")}
    say(
        f"[map] round {round_}: tokenize_dataset {ended - began:.3f} s | main cpu {main_cpu:.2f} s | workers cpu "
        f"{child_cpu:.1f} s | rows {len(tokenized)} | marks {', '.join(f'{k} {v:.3f}' for k, v in sorted(rel.items(), key=lambda kv: kv[1]))} | "
        + ", ".join(f"{k} {v:.3f} s" for k, v in stats.items() if k not in rel)
    )
say("PROFILE_DONE")
