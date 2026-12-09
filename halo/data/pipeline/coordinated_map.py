"""Rank-coordinated dataset map, filter, whole-dataset transform and pack: the load rank runs each operation to a
deterministic cache file and the others load it back. Set ``HF_DATASETS_CACHE`` to a directory all ranks share."""

import collections
import contextlib
import functools
import inspect
import itertools
import logging
import os
import shutil
import tempfile
import threading
import types
import uuid
import weakref
from collections.abc import Callable, Iterable, Iterator
from typing import Any

import datasets
import multiprocess
import multiprocess.pool
import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
from datasets import Dataset, DatasetDict, load_from_disk
from datasets import fingerprint as hf_fingerprint
from datasets.arrow_writer import ArrowWriter
from datasets.utils import tqdm as hf_tqdm
from multiprocess.reduction import ForkingPickler
from trl.data_utils import _pack_bfd, _pack_wrapped

from halo.data.pipeline.map_cache_key import (
    map_cache_file_name,
    packed_cache_file_name,
    stamp_cache_key,
    transform_cache_name,
)
from halo.data.pipeline.rejected_rows import dataset_total_size, is_valid_example, report_rejected_rows
from halo.data.sources.dataset_cache import publish_cached_download
from halo.env import env_int
from halo.hardware import available_cpu_count
from halo.runtime.collectives import broadcast_from_rank0
from halo.runtime.consensus import store_join_recorded_failure
from halo.runtime.filesystem import fs_aware_makedirs, is_fs_load_rank
from halo.runtime.ranks import get_global_rank, get_local_world_size, is_local_main_process

logger = logging.getLogger(__name__)

# The most rows of one task of :func:`coordinated_queued_map`. A task pays one trip through the pool's pipes.
_QUEUED_BATCH_ROWS = 250

# The fewest rows of one task of :func:`coordinated_queued_map`, whose tasks shrink over the last stretch of rows.
_QUEUED_TAIL_ROWS = 16

# The batches per worker that :func:`coordinated_queued_map` lets its pool hold unwritten: the tables the mapping
# process may have to keep while one batch is slow.
_QUEUED_BATCHES_AHEAD = 4

# How long :func:`coordinated_queued_map` waits for its pool to stop before it kills the workers itself.
_POOL_STOP_SECONDS = 10

# Where :func:`scratch_dataset_maps` redirects coordinated operations, for its block.
_scratch_cache_dir: str | None = None

# The wrapped callables of the maps this process runs, by cache key. A forked map worker inherits them.
_live_map_callables: weakref.WeakValueDictionary = weakref.WeakValueDictionary()

# In a worker of :func:`coordinated_queued_map`: the callable its pool maps batches with.
_queued_batch_fn: Callable | None = None

# The rows TRL's ``pack_dataset`` packs as one unit: its batched map leaves ``batch_size`` at the datasets default.
_PACK_BATCH_ROWS = inspect.signature(Dataset.map).parameters["batch_size"].default


def _pack_wrapped_with_document_lengths(examples: pa.Table, seq_length: int) -> pa.Table:
    """TRL's wrapped pack plus the ``seq_lengths`` its chunks lack: each row's pieces of the source documents, cut at
    document ends and at the chunk edge, summing to the row length."""
    packed = _pack_wrapped(examples, seq_length)
    document_ends = np.cumsum(pc.list_value_length(examples["input_ids"]).to_numpy(zero_copy_only=False))
    total = int(document_ends[-1]) if len(document_ends) else 0
    chunk_starts = np.arange(0, total, seq_length)
    # Unique drops the empty documents' repeated ends.
    cuts = np.unique(np.concatenate(([0], document_ends, chunk_starts, [total])))
    pieces = np.diff(cuts).astype(np.int32)
    row_of_piece = cuts[:-1] // seq_length
    offsets = np.concatenate(([0], np.cumsum(np.bincount(row_of_piece, minlength=len(chunk_starts))))).astype(np.int32)
    lengths = pa.ListArray.from_arrays(offsets, pa.array(pieces, type=pa.int32()))
    return packed.append_column("seq_lengths", lengths)


_TRL_PACKERS = {
    "bfd": functools.partial(_pack_bfd, on_seq_length_overflow="truncate"),
    "bfd_split": functools.partial(_pack_bfd, on_seq_length_overflow="split"),
    "wrapped": _pack_wrapped_with_document_lengths,
}


def dataset_num_proc_override() -> int | None:
    """``None`` while unset; below 1 raises."""
    name = "HALO_DATASET_NUM_PROC"
    override = env_int(name, None)
    if override is not None and override < 1:
        raise ValueError(
            f"{name}={override} is invalid: the num_proc override must be >= 1 "
            f"(use 1 to disable dataset-map multiprocessing)."
        )
    return override


def _resolve_dataset_num_proc() -> int:
    """Three quarters of the CPUs this process may use, at most 64. The load rank runs a coordinated operation while
    its node's other ranks wait and read its cache files back; those ranks compute only on a per-rank key (a
    pre-sharded load), sharing the count then."""
    override = dataset_num_proc_override()
    if override is not None:
        return override
    # max(1, ...): datasets reads 0 as "no multiprocessing" on some paths and rejects it on others.
    return max(1, min(available_cpu_count() * 3 // 4, 64))


DATASET_NUM_PROC = _resolve_dataset_num_proc()


def resolve_map_num_proc(configured: int | None) -> int:
    """Unset means the toolkit default, not 1 worker."""
    return configured or DATASET_NUM_PROC


def _maps_in_workers(num_proc: int | None) -> bool:
    """At 1 or below ``datasets`` gets ``None`` and maps in process."""
    return num_proc is not None and num_proc > 1


def datasets_cache_dir() -> str:
    return os.environ.get("HF_DATASETS_CACHE") or str(datasets.config.HF_DATASETS_CACHE)


def ensure_cache_dir() -> str:
    """COLLECTIVE: :func:`datasets_cache_dir` (inside :func:`scratch_dataset_maps`, its staging dir), so a read-only or
    full volume raises on every rank."""
    cache_dir = _scratch_cache_dir or datasets_cache_dir()
    fs_aware_makedirs(cache_dir, writer_rank=is_local_main_process)
    return cache_dir


def reject_self_capturing_fn(func: Callable, num_proc: int | None, operation: str) -> None:
    """Refuse a bound method as a multi-worker map callable: at ``num_proc > 1`` dill pickles its whole ``self``
    graph to every worker, the model and under EP the unpicklable process groups included."""
    if not _maps_in_workers(num_proc):
        return
    target = func.func if isinstance(func, functools.partial) else func
    if inspect.ismethod(target):
        owner = type(getattr(target, "__self__", None)).__name__
        raise TypeError(
            f"{operation} got the bound method {owner}.{target.__name__} with num_proc={num_proc}. "
            f"Every worker would pickle its `self` — including the model and, under EP, the DeepEP/"
            f"NCCL process groups. Use a module-level function and pass its state via fn_kwargs."
        )


def _load_map_callable(payload: bytes | None, cache_key: str) -> Callable:
    """The bare callable of a :class:`_PickledOnceCallable`: unpickled from ``payload``, or with none the one this
    worker inherited at its fork. Raises when it inherited none."""
    if payload is not None:
        return ForkingPickler.loads(payload)
    inherited = _live_map_callables.get(cache_key)
    if inherited is None:
        raise RuntimeError(
            f"A dataset-map worker inherited no callable for {cache_key!r}. Under the fork start method the callable "
            f"is not pickled, so a worker must be forked from the mapping process once the map has started. Map on "
            f"the pool Dataset.map creates, or pick another start method with multiprocess.set_start_method."
        )
    return inherited._fn


class _PickledOnceCallable:
    """A multi-worker map callable that ``datasets`` would pickle into each task serially, about a second each for a
    captured tokenizer. A forked worker inherits this object and finds its callable by ``cache_key``, so nothing is
    pickled; under another start method the callable is pickled once. ``cache_key`` is all the fingerprint
    ``datasets`` takes of a forked map sees, so it changes with the cache name."""

    def __init__(self, fn: Callable, fn_kwargs: dict | None, cache_key: str):
        self._fn = functools.partial(fn, **fn_kwargs) if fn_kwargs else fn
        self._cache_key = cache_key
        self._payload: bytes | None = None
        _live_map_callables[cache_key] = self

    def __call__(self, *args, **kwargs):
        return self._fn(*args, **kwargs)

    def __reduce__(self):
        if self._payload is None and multiprocess.get_start_method() != "fork":
            # The pickler the pool's task queue uses, so a worker rebuilds what a per-task pickle would carry.
            self._payload = bytes(ForkingPickler.dumps(self._fn))
        return _load_map_callable, (self._payload, self._cache_key)


def _remove_columns_by_split(
    dataset: DatasetDict, remove_columns: str | list[str] | None
) -> dict[str, list[str]] | None:
    """Each split's own list where a split lacks a column another split holds, a source's schemas not matching; None
    where the one list fits every split. A column no split holds stays listed, for ``datasets`` to refuse the typo."""
    if not remove_columns:
        return None
    listed = [remove_columns] if isinstance(remove_columns, str) else remove_columns
    held = set().union(*(split.column_names for split in dataset.values()))
    by_split = {
        name: [column for column in listed if column in split.column_names or column not in held]
        for name, split in dataset.items()
    }
    return None if all(len(columns) == len(listed) for columns in by_split.values()) else by_split


def _map_with_columns_by_split(
    dataset: DatasetDict,
    fn: Callable,
    *,
    remove_columns: dict[str, list[str]],
    cache_file_names: dict[str, str],
    **map_kwargs,
) -> DatasetDict:
    """``DatasetDict.map`` per split, not ``Dataset.map``, whose ``on_mixed_types`` default turns a mixed-type column
    into JSON where ``DatasetDict.map`` raises."""
    return DatasetDict(
        {
            name: DatasetDict({name: split}).map(
                fn, remove_columns=remove_columns[name], cache_file_names={name: cache_file_names[name]}, **map_kwargs
            )[name]
            for name, split in dataset.items()
        }
    )


def _cached_map_or_filter(
    operation: str,
    dataset: Dataset | DatasetDict,
    fn: Callable,
    desc: str | None,
    num_proc: int,
    op_kwargs: dict,
    cache_key_extras: dict | None = None,
    run_operation: Callable | None = None,
) -> Dataset | DatasetDict:
    """Shared body of the map and filter seams, so they cannot drift on which kwargs they refuse, which callables they
    reject or what enters the cache name. ``run_operation`` runs in place of the dataset's own method: it takes the
    callable and the execution kwargs, and ``op_kwargs`` then only name the cache file."""
    operation_name = f"{operation} operation ({desc})" if desc else f"{operation} operation"
    # Execution knobs coordinated_dataset_operation sets itself: the on-disk cache is the cross-rank transport.
    owned = sorted(set(op_kwargs) & {"keep_in_memory", "load_from_cache_file"})
    if owned:
        raise TypeError(
            f"{operation_name} does not accept {owned}: coordinated dataset operations own these "
            f"execution knobs, so the value would be ignored. Drop them; the worker count is the "
            f"op's own num_proc parameter."
        )
    reject_self_capturing_fn(fn, num_proc, operation_name)
    cache_file_name = map_cache_file_name(operation, fn, dataset, desc, op_kwargs, cache_key_extras=cache_key_extras)
    # Wrapped after the naming, which reads the bare callable's source and closure. A coroutine function stays bare:
    # datasets' map and filter pick their async path off the callable they are handed.
    if _maps_in_workers(num_proc) and not inspect.iscoroutinefunction(fn):
        fn = _PickledOnceCallable(fn, op_kwargs.pop("fn_kwargs", None), cache_file_name)

    if run_operation is None:
        run_operation = getattr(dataset, operation)
        if operation == "map" and isinstance(dataset, DatasetDict):
            by_split = _remove_columns_by_split(dataset, op_kwargs.get("remove_columns"))
            if by_split is not None:
                run_operation = functools.partial(_map_with_columns_by_split, dataset)
                op_kwargs = {**op_kwargs, "remove_columns": by_split}
        run_operation = functools.partial(run_operation, desc=desc, **op_kwargs)

    return coordinated_dataset_operation(
        lambda **kwargs: run_operation(fn, **kwargs),
        dataset=dataset,
        operation_name=operation_name,
        num_proc=num_proc,
        cache_file_name=cache_file_name,
    )


def coordinated_map(
    dataset: Dataset | DatasetDict,
    map_fn: Callable,
    desc: str | None = None,
    num_proc: int = DATASET_NUM_PROC,
    cache_key_extras: dict | None = None,
    **map_kwargs,
) -> Dataset | DatasetDict:
    """COLLECTIVE: a deterministically-cached ``dataset.map``; ``cache_key_extras`` keys the output-affecting tunables
    the function's source and closure do not show."""
    return _cached_map_or_filter("map", dataset, map_fn, desc, num_proc, map_kwargs, cache_key_extras)


def coordinated_filter(
    dataset: Dataset | DatasetDict,
    filter_fn: Callable,
    desc: str | None = None,
    num_proc: int = DATASET_NUM_PROC,
    **filter_kwargs,
) -> Dataset | DatasetDict:
    """COLLECTIVE: a deterministically-cached ``dataset.filter``."""
    return _cached_map_or_filter("filter", dataset, filter_fn, desc, num_proc, filter_kwargs)


def _run_or_record(work: Callable[[], Any], label: str) -> tuple[Any, BaseException | None]:
    """``(result, failure)``, any ``BaseException`` recorded: a rank-local raise would strand the peers in the join
    that follows, which raises it on every rank."""
    logger.info(f"{label}...")
    try:
        result = work()
    except BaseException as e:
        return None, e
    logger.info(f"{label} completed")
    return result, None


def _reject_operation_failure(failure: BaseException | None, operation_name: str) -> None:
    """COLLECTIVE (store join): the failing rank re-raises its own exception, whose type callers rely on, the peers a
    ``RuntimeError`` with the cause. The store carries the join, since peers wait out the writer's whole map."""
    store_join_recorded_failure("dataset_op", failure, f"Dataset operation {operation_name!r}")


def run_load_rank_first(work: Callable[[], Any], operation_name: str) -> Any:
    """COLLECTIVE (two store joins): run ``work`` on the load rank first, then every other rank, for work whose first
    run fills a cache. A failure in either phase raises on every rank. Never call it inside a main-first block, which
    would hold the peers outside both joins."""
    global_rank = get_global_rank()
    is_main = is_fs_load_rank()
    result, failure = None, None
    if is_main:
        result, failure = _run_or_record(work, f"[{operation_name}] Main (rank {global_rank})")
    _reject_operation_failure(failure, operation_name)
    if not is_main:
        result, failure = _run_or_record(work, f"[{operation_name}] Rank {global_rank} from the main rank's output")
    _reject_operation_failure(failure, operation_name)
    return result


def coordinated_dataset_operation(
    operation_fn: Callable,
    dataset: Dataset | DatasetDict,
    operation_name: str,
    num_proc: int | None,
    cache_file_name: str,
) -> Dataset | DatasetDict:
    """COLLECTIVE: run a dataset op under :func:`run_load_rank_first` into ``cache_file_name``, which other ranks load.
    In a main-first block ``ensure_cache_dir``'s barrier would run on the main rank alone, skewing the store joins."""
    cache_dir = ensure_cache_dir()

    # A follower computes only on a per-rank key, when all the node's followers map at once, so each takes its share.
    if _maps_in_workers(num_proc) and not is_fs_load_rank():
        num_proc = max(1, num_proc // get_local_world_size())
    # None, not 1: HF still spawns a subprocess at num_proc=1.
    effective_num_proc = num_proc if _maps_in_workers(num_proc) else None
    operation_kwargs = {"num_proc": effective_num_proc, "load_from_cache_file": True}

    if isinstance(dataset, DatasetDict):
        split_cache_names = {split: cache_file_name.replace(".arrow", f"_{split}.arrow") for split in dataset}
        operation_kwargs["cache_file_names"] = {
            split: os.path.join(cache_dir, name) for split, name in split_cache_names.items()
        }
    else:
        operation_kwargs["cache_file_name"] = os.path.join(cache_dir, cache_file_name)

    result = run_load_rank_first(functools.partial(operation_fn, **operation_kwargs), operation_name)

    # HF's _fingerprint/cache_files diverge between writer and loader ranks, so stamp a rank-stable key.
    if isinstance(dataset, DatasetDict):
        for split, split_ds in result.items():
            stamp_cache_key(split_ds, split_cache_names[split])
    else:
        stamp_cache_key(result, cache_file_name)

    return result


@contextlib.contextmanager
def scratch_dataset_maps(staging_dir: str):
    """Every map inside the block writes under ``staging_dir``, removed on exit, including maps that would otherwise
    sit in the process-lifetime ``$TMPDIR/hf_datasets-*`` (``datasets`` has no setting, so its module-level holder is
    swapped). For work no later run re-reads, done by one process: other ranks would key elsewhere."""
    global _scratch_cache_dir
    caching = datasets.is_caching_enabled()
    held_temp_dir, held_cache_dir = hf_fingerprint._TEMP_DIR_FOR_TEMP_CACHE_FILES, _scratch_cache_dir
    os.makedirs(staging_dir)
    hf_fingerprint._TEMP_DIR_FOR_TEMP_CACHE_FILES = types.SimpleNamespace(name=staging_dir)
    _scratch_cache_dir = staging_dir
    datasets.disable_caching()
    try:
        yield
    finally:
        if caching:
            datasets.enable_caching()
        hf_fingerprint._TEMP_DIR_FOR_TEMP_CACHE_FILES = held_temp_dir
        _scratch_cache_dir = held_cache_dir
        try:
            shutil.rmtree(staging_dir)
        except OSError as exc:  # never in place of the block's own error
            logger.warning(f"Could not remove the dataset-preparation staging directory {staging_dir}: {exc}")


def coordinated_dataset_transform(
    dataset: Dataset,
    transform: Callable[[], Dataset],
    operation_name: str,
    cache_key_extras: dict,
) -> Dataset:
    """COLLECTIVE: run a transform that cannot take a cache file (TRL's ``_prepare_dataset``, whose maps key random
    fingerprints) once per filesystem scope, publishing it for other ranks and later runs. ``transform`` runs on the
    load rank alone, so it issues no collective."""
    run_token = broadcast_from_rank0(uuid.uuid4().hex)
    target = os.path.join(
        ensure_cache_dir(), transform_cache_name(operation_name, dataset, cache_key_extras, run_token)
    )

    def prepare_into(tmp_path: str) -> None:
        # Named like the publish's own temp dirs, so its stale-publish reaper collects one a crash left.
        with scratch_dataset_maps(f"{target}.tmp-{uuid.uuid4().hex}"):
            transform().save_to_disk(tmp_path)

    def publish_and_load() -> Dataset:
        publish_cached_download(
            target,
            f"{target}.lock",
            operation_name,
            prepare_into,
            live_fingerprint=None,
            fresh_fingerprint=lambda: None,
        )
        return load_from_disk(target)

    result = run_load_rank_first(publish_and_load, operation_name)
    stamp_cache_key(result, os.path.basename(target))
    return result


def coordinated_map_and_filter(
    dataset: Dataset | DatasetDict,
    process_fn: Callable,
    filter_field: str = "input_ids",
    num_proc: int = DATASET_NUM_PROC,
    remove_columns: list[str] | None = None,
    desc: str | None = None,
    cache_key_extras: dict | None = None,
) -> Dataset | DatasetDict:
    """COLLECTIVE: :func:`coordinated_map`, then a filter dropping the rejection rows."""
    original_size = dataset_total_size(dataset)

    processed = coordinated_map(
        dataset,
        process_fn,
        desc=desc,
        num_proc=num_proc,
        remove_columns=remove_columns,
        cache_key_extras=cache_key_extras,
    )

    filtered = coordinated_filter(
        processed,
        functools.partial(is_valid_example, filter_field=filter_field),
        desc=f"filtering rejected {filter_field}",
        num_proc=num_proc,
    )

    report_rejected_rows(original_size, dataset_total_size(filtered), f"processing (checked via {filter_field})")
    return filtered


def _serve_queued_batches(batch_fn: Callable) -> None:
    global _queued_batch_fn
    _queued_batch_fn = batch_fn
    # As ``Dataset.map`` sets for its workers: each is one of ``num_proc``, and starts no thread pool of its own.
    os.environ["TOKENIZERS_PARALLELISM"] = "false"


def _map_queued_batch(bounds: tuple[int, int]) -> Any:
    return _queued_batch_fn(bounds)


def _queued_batch_bounds(rows: int, workers: int) -> list[tuple[int, int]]:
    """The ``(start, stop)`` rows of each task, in row order: ``_QUEUED_BATCH_ROWS`` rows, and once fewer than two
    full tasks a worker are left, a ``2 * workers``-th of the rows left, no fewer than ``_QUEUED_TAIL_ROWS``. The
    workers then end within one small task of each other, not within one full task."""
    bounds, start = [], 0
    while start < rows:
        share = -(-(rows - start) // (2 * workers))
        stop = min(rows, start + min(_QUEUED_BATCH_ROWS, max(_QUEUED_TAIL_ROWS, share)))
        bounds.append((start, stop))
        start = stop
    return bounds


class _QueuedMapPool(multiprocess.pool.Pool):
    """A pool whose worker thread wakes only when a worker exits, its tasks drain or it stops, as ``ThreadPool``'s
    does. The stock thread also waits on the result pipe, so it spins while a result sits there unread, on the CPUs
    the workers map on."""

    def _get_sentinels(self):
        return [self._change_notifier._reader]


def _queued_results(pool: Any, tasks: Iterable[Any]) -> Iterator[Any]:
    """Each task's result in order, mapped by ``pool``. Raises once the pool can return no further batch: it replaces
    a dead worker and would wait without end for the batch that worker held."""
    workers = {worker.pid for worker in pool._pool}
    waiting, ahead = iter(tasks), collections.deque()
    while True:
        room = len(workers) * _QUEUED_BATCHES_AHEAD - len(ahead)
        ahead.extend(pool.apply_async(_map_queued_batch, (task,)) for task in itertools.islice(waiting, room))
        if not ahead:
            return
        batch = ahead.popleft()
        while not batch.ready():
            batch.wait(0.05)
            if {worker.pid for worker in pool._pool} != workers:
                raise RuntimeError(
                    "A worker of a dataset map died before it returned its batch, most often killed for memory. "
                    "Map with fewer workers, or with num_proc=1 to see the failure in this process."
                )
            if not pool._result_handler.is_alive():
                raise RuntimeError(
                    "The pool of a dataset map stopped returning batches: its result thread died, most often on a "
                    "worker's error that this process could not rebuild. Map with num_proc=1 to see that error."
                )
        yield batch.get()


def _stop_pool(pool: Any) -> None:
    """Ends ``pool`` and its workers within ``_POOL_STOP_SECONDS``. ``Pool.terminate`` alone waits without end for a
    pipe lock that a killed worker held, and leaves the workers running once the pool's result thread has died."""

    def terminate() -> None:
        with contextlib.suppress(AssertionError):
            pool.terminate()

    stopper = threading.Thread(target=terminate, daemon=True)
    stopper.start()
    stopper.join(_POOL_STOP_SECONDS)
    for worker in pool._pool:
        if worker.is_alive():
            worker.kill()


def _write_batch_file(table: pa.Table, path: str) -> str:
    """``table`` as an Arrow stream at ``path``, the path a pool worker hands back in its place: a table returned
    through the pool's pipe is pickled by the worker and rebuilt by the mapping process, a copy on each side."""
    with pa.OSFile(path, "wb") as sink, pa.ipc.new_stream(sink, table.schema) as writer:
        writer.write_table(table)
    return path


def _read_batch_file(path: str) -> pa.Table:
    """The table :func:`_write_batch_file` left at ``path``, mapped rather than read, and the file removed: its pages
    stay mapped until the table is freed."""
    with pa.memory_map(path) as source:
        table = pa.ipc.open_stream(source).read_all()
    os.remove(path)
    return table


def _write_arrow_file(tables: Iterable[pa.Table], path: str) -> None:
    """``tables`` as one Arrow file at ``path``, which exists only once it is whole."""
    staging = f"{path}.{uuid.uuid4().hex}.incomplete"
    writer = ArrowWriter(path=staging)
    try:
        for table in tables:
            writer.write_table(table)
        writer.finalize()
        os.replace(staging, path)
    except BaseException:
        # The error that broke the write is the one to raise: on a full disk the close fails as well.
        with contextlib.suppress(OSError):
            writer.close()
        with contextlib.suppress(FileNotFoundError):
            os.remove(staging)
        raise


def _map_from_one_queue(
    dataset: Dataset,
    desc: str | None,
    batch_fn: Callable[[Any], pa.Table],
    *,
    num_proc: int | None,
    cache_file_name: str,
    load_from_cache_file: bool,
) -> Dataset:
    """One rank's share of :func:`coordinated_queued_map`: maps the batches into ``cache_file_name`` unless it may read
    the file, then loads it in the input's format."""
    source_format = dataset.format
    if not (load_from_cache_file and os.path.exists(cache_file_name)):
        # The batch ``Dataset.map`` hands a function: every column in the input's format, and a column of an
        # unformatted input leaves Arrow only when ``batch_fn`` asks for it.
        lazy = {} if source_format["type"] else {"lazy": True}
        rows = dataset.with_format(source_format["type"], **source_format["format_kwargs"], **lazy)

        def map_batch(bounds: tuple[int, int]) -> pa.Table:
            start, stop = bounds
            return batch_fn(rows[start:stop])

        # No more workers than full batches: a split of a few rows forks no pool.
        workers = min(num_proc or 1, -(-len(dataset) // _QUEUED_BATCH_ROWS))
        batches = _queued_batch_bounds(len(dataset), workers)
        label = (desc or "Map") + (f" (num_proc={workers})" if workers > 1 else "")
        with hf_tqdm(total=len(dataset), unit=" examples", desc=label) as progress:

            def counted(tables: Iterable[pa.Table]) -> Iterator[pa.Table]:
                for (start, stop), table in zip(batches, tables, strict=True):
                    progress.update(stop - start)
                    yield table

            if workers == 1:
                _write_arrow_file(counted(map(map_batch, batches)), cache_file_name)
            else:
                # Under the temp directory, which stays on the node: a cache directory on a shared filesystem would
                # send every batch over the network twice.
                staging = tempfile.mkdtemp(prefix="halo-queued-map-")

                def map_batch_to_file(bounds: tuple[int, int]) -> str:
                    return _write_batch_file(map_batch(bounds), os.path.join(staging, f"{bounds[0]}.arrow"))

                pool = _QueuedMapPool(workers, _serve_queued_batches, (map_batch_to_file,))
                try:
                    tables = map(_read_batch_file, _queued_results(pool, batches))
                    _write_arrow_file(counted(tables), cache_file_name)
                finally:
                    _stop_pool(pool)
                    shutil.rmtree(staging, ignore_errors=True)  # never in place of the map's own error
    # The file names its own features.
    info = dataset.info.copy()
    info.features = None
    mapped = Dataset.from_file(cache_file_name, info=info, split=dataset.split)
    if source_format["type"]:
        mapped = mapped.with_format(source_format["type"], **source_format["format_kwargs"])
    return mapped


def coordinated_queued_map(
    dataset: Dataset,
    batch_fn: Callable[[Any], pa.Table],
    desc: str | None = None,
    num_proc: int = DATASET_NUM_PROC,
    cache_key_extras: dict | None = None,
) -> Dataset:
    """COLLECTIVE: a batched map from rows to Arrow tables that keeps no input column, its workers taking batches
    from one queue. ``Dataset.map`` hands each worker one contiguous shard and returns with the slowest of them; here
    a free worker takes the next batch, so the workers end together whatever a stretch of the rows costs. The tables
    return in row order and the mapping process writes them to one cache file. ``batch_fn`` must give the same rows
    however they are batched. Raises ``batch_fn``'s own error, and ``RuntimeError`` when a worker dies or the pool
    stops returning batches."""
    # The ``Dataset.map`` this stands in for: it names the cache file, and it maps a dataset with no rows.
    map_kwargs = {"batched": True, "batch_size": _QUEUED_BATCH_ROWS, "remove_columns": list(dataset.column_names)}
    queued = functools.partial(_map_from_one_queue, dataset, desc) if len(dataset) else None
    return _cached_map_or_filter("map", dataset, batch_fn, desc, num_proc, map_kwargs, cache_key_extras, queued)


def _pack_batches(batch_starts: pa.Table, rows: Dataset, seq_length: int, strategy: str) -> pa.Table:
    """Packed rows of each ``_PACK_BATCH_ROWS``-row batch from a ``batch_start``, packed alone as in TRL's map."""
    packer = _TRL_PACKERS[strategy]
    starts = batch_starts.column("batch_start").to_pylist()
    return pa.concat_tables([packer(rows[start : start + _PACK_BATCH_ROWS], seq_length) for start in starts])


def coordinated_pack(
    dataset: Dataset,
    seq_length: int,
    strategy: str = "bfd",
    split: str = "train",
    num_proc: int = DATASET_NUM_PROC,
) -> Dataset:
    """COLLECTIVE: TRL's ``pack_dataset`` into a deterministic cache file the other ranks reuse. Workers pack whole
    batches, so rows match TRL's single-process pack at any worker count. The packed rows carry no ``attention_mask``:
    the packing collator builds its own and drops it."""
    if strategy not in _TRL_PACKERS:
        raise ValueError(f"Invalid packing strategy {strategy!r}: TRL packs with one of {sorted(_TRL_PACKERS)}.")
    operation_name = f"packing the {split} split"
    documents = dataset.remove_columns("attention_mask") if "attention_mask" in dataset.column_names else dataset
    # Wrapped rows once packed without ``seq_lengths``: a distinct name never serves those.
    cache_strategy = "wrapped_documents" if strategy == "wrapped" else strategy
    cache_file_name = packed_cache_file_name(documents, cache_strategy, seq_length, split)
    # Workers split the map's input contiguously at any boundary, so its rows are the batches, never the documents.
    batch_starts = Dataset.from_dict({"batch_start": list(range(0, len(dataset), _PACK_BATCH_ROWS))})
    num_proc = max(1, min(num_proc, len(batch_starts)))  # no idle worker, and no datasets warning about one
    pack = functools.partial(
        _pack_batches, rows=documents.with_format("arrow"), seq_length=seq_length, strategy=strategy
    )
    if _maps_in_workers(num_proc):
        pack = _PickledOnceCallable(pack, None, cache_file_name)

    def pack_rows(**operation_kwargs) -> Dataset:
        if not len(dataset):  # inside the work, so a rank's empty shard raises on every rank
            raise ValueError(f"Cannot pack the {split} split: it has no rows.")
        return batch_starts.with_format("arrow").map(
            pack, batched=True, batch_size=1, remove_columns=["batch_start"], desc=operation_name, **operation_kwargs
        )

    packed = coordinated_dataset_operation(
        pack_rows, dataset=dataset, operation_name=operation_name, num_proc=num_proc, cache_file_name=cache_file_name
    )
    # TRL's own restore: the input's format, its format columns joined by the ones the packer added.
    source_format = documents.format
    added = [name for name in packed.column_names if name not in documents.column_names]
    return packed.with_format(
        source_format["type"],
        columns=source_format["columns"] + added,
        output_all_columns=source_format["output_all_columns"],
        **source_format["format_kwargs"],
    )
