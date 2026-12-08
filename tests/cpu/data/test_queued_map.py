#!/usr/bin/env python
"""``coordinated_queued_map``: a batched map to Arrow tables whose workers take batches from one queue. It writes the
rows ``Dataset.map`` writes, in row order, at any worker count and on every rank, under one cache name. A worker that
dies, a batch that raises or a write that fails ends the map with an error and leaves no cache file. Workers hand their
batches back as Arrow files under the temp directory, none of which outlives the map."""

import errno
import json
import os
import signal
import tempfile
import time
import types

import multiprocess.pool
import pyarrow as pa
import pytest
from accelerate import PartialState
from datasets import Dataset
from datasets.arrow_writer import ArrowWriter

import halo.data.pipeline.coordinated_map as coordination
from halo.data.pipeline.coordinated_map import coordinated_map, coordinated_queued_map
from halo.data.pipeline.map_cache_key import CACHE_KEY_ATTR
from tests.common.gloo import run_gloo_ranks

# Not a multiple of the batch, and several batches for each worker.
_ROW_COUNT = 4_137

_ROWS = Dataset.from_dict({"x": list(range(_ROW_COUNT)), "unread": ["-"] * _ROW_COUNT})

_WORKERS = 4

_RANKS = 2

# Each rank its own node on its own storage.
_PER_NODE_ENV = {"LOCAL_RANK": "0", "LOCAL_WORLD_SIZE": "1", "DIST_SHARED_FILESYSTEM": "0"}

# Set while a map must be served from its cache file: a recompute raises, in a forked worker too.
_FORBID_RECOMPUTE = "TEST_FORBID_QUEUED_MAP_RECOMPUTE"

# A row in the middle of the dataset, so batches on both sides of its own are mapped.
_MARKED_ROW = 2_000

# Far past the slowest test here: a map that waits on a pool it cannot stop never returns.
_STUCK_SECONDS = 300

# The pipe locks of the pool a test started, where a worker forked after them finds them.
_pool_locks: dict = {}


def _odd_squares(batch) -> pa.Table:
    """Leaves out the even rows, so a batch gives fewer rows than it takes."""
    if os.environ.get(_FORBID_RECOMPUTE):
        raise AssertionError("the map ran again instead of reading its cache file")
    return pa.table({"y": pa.array([x * x for x in batch["x"] if x % 2], type=pa.int64())})


def _dies_on_the_marked_row(batch) -> pa.Table:
    if _MARKED_ROW in batch["x"]:
        os._exit(1)
    return pa.table({"y": pa.array(batch["x"], type=pa.int64())})


def _killed_on_the_marked_row(batch) -> pa.Table:
    """Ends as the kernel's out-of-memory killer ends a worker, with no exit of its own."""
    if _MARKED_ROW in batch["x"]:
        os.kill(os.getpid(), signal.SIGKILL)
    return pa.table({"y": pa.array(batch["x"], type=pa.int64())})


def _squares_slowly(batch) -> pa.Table:
    """Slower than the mapping process writes a batch, so the pool always holds unfinished tasks until the last."""
    time.sleep(0.02)
    return pa.table({"y": pa.array([x * x for x in batch["x"]], type=pa.int64())})


def _refuses_the_marked_row(batch) -> pa.Table:
    if _MARKED_ROW in batch["x"]:
        raise ValueError(f"row {_MARKED_ROW} is refused")
    return pa.table({"y": pa.array(batch["x"], type=pa.int64())})


def _tokenizer_threads(batch) -> pa.Table:
    return pa.table({"setting": [os.environ["TOKENIZERS_PARALLELISM"]] * len(batch["x"])})


def _squares_with_a_late_first_batch(batch) -> pa.Table:
    """The batch that holds row 0 returns after every batch handed out with it."""
    if 0 in batch["x"]:
        time.sleep(1)
    return pa.table({"y": pa.array([x * x for x in batch["x"]], type=pa.int64())})


def _no_rows(batch) -> pa.Table:
    return pa.table({"y": pa.array([], type=pa.int64())})


def _batch_kind(batch) -> pa.Table:
    return pa.table({"kind": [type(batch["x"]).__name__] * len(batch["x"])})


def _dies_holding_the_result_lock(batch) -> pa.Table:
    if _MARKED_ROW in batch["x"]:
        _pool_locks["results"].acquire()
        os._exit(1)
    return pa.table({"y": pa.array(batch["x"], type=pa.int64())})


class _Unrebuildable(Exception):
    """Pickles, and cannot be built again from what it pickled."""

    def __init__(self, row: int, why: str):
        super().__init__(f"row {row}: {why}")


def _raises_what_cannot_be_rebuilt(batch) -> pa.Table:
    if _MARKED_ROW in batch["x"]:
        raise _Unrebuildable(_MARKED_ROW, "refused")
    return pa.table({"y": pa.array(batch["x"], type=pa.int64())})


class _LockExposingPool(coordination._QueuedMapPool):
    def _setup_queues(self):
        super()._setup_queues()
        _pool_locks["results"] = self._outqueue._wlock


class _FullDisk(ArrowWriter):
    """Fails each write and then the close, as a writer on a full disk does."""

    def write_table(self, *args, **kwargs):
        raise OSError(errno.ENOSPC, "no space left for the batch")

    def close(self):
        super().close()
        raise OSError(errno.ENOSPC, "no space left for the close")


@pytest.fixture(autouse=True)
def _isolated_cache(monkeypatch, tmp_path):
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path))


@pytest.fixture(autouse=True)
def isolated_temp_dir(monkeypatch, tmp_path):
    temp_dir = tmp_path / "temp"
    temp_dir.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(temp_dir))
    return temp_dir


@pytest.fixture(autouse=True)
def _fails_when_stuck():
    def stuck(signum, frame):
        raise AssertionError(f"the map had not returned after {_STUCK_SECONDS} s")

    held = signal.signal(signal.SIGALRM, stuck)
    signal.alarm(_STUCK_SECONDS)
    yield
    signal.alarm(0)
    signal.signal(signal.SIGALRM, held)


def _arrow(dataset: Dataset) -> pa.Table:
    return dataset.with_format("arrow")[:]


def _single_process_map(rows: Dataset = _ROWS) -> Dataset:
    return coordinated_map(
        rows, _odd_squares, desc="reference", num_proc=1, batched=True, remove_columns=rows.column_names
    )


@pytest.mark.parametrize("num_proc", [1, _WORKERS])
@pytest.mark.parametrize("shuffled", [False, True], ids=["rows-in-file-order", "rows-behind-an-index"])
def test_the_rows_are_those_of_a_dataset_map_in_row_order(num_proc, shuffled):
    rows = _ROWS.shuffle(seed=0) if shuffled else _ROWS
    queued = coordinated_queued_map(rows, _odd_squares, desc="odd squares", num_proc=num_proc)
    reference = _single_process_map(rows)
    assert _arrow(queued) == _arrow(reference)
    assert queued.features == reference.features


def test_the_workers_hand_back_every_batch_as_a_file_the_map_removes(monkeypatch, isolated_temp_dir):
    """A table returned through the pool's pipe is pickled in the worker and rebuilt in the mapping process."""
    read = []
    real_read = coordination._read_batch_file

    def counted_read(path):
        read.append(path)
        return real_read(path)

    monkeypatch.setattr(coordination, "_read_batch_file", counted_read)
    mapped = coordinated_queued_map(_ROWS, _odd_squares, desc="files", num_proc=_WORKERS)
    assert _arrow(mapped) == _arrow(_single_process_map())
    assert len(read) == len(coordination._queued_batch_bounds(_ROW_COUNT, _WORKERS))
    assert not list(isolated_temp_dir.iterdir())


def test_a_batch_that_returns_late_keeps_its_place():
    mapped = coordinated_queued_map(_ROWS, _squares_with_a_late_first_batch, desc="late", num_proc=_WORKERS)
    assert _arrow(mapped).column("y").to_pylist() == [x * x for x in range(_ROW_COUNT)]


def test_a_formatted_input_maps_as_in_a_dataset_map():
    rows = _ROWS.with_format("numpy")
    queued = coordinated_queued_map(rows, _batch_kind, desc="formatted", num_proc=_WORKERS)
    reference = coordinated_map(
        rows, _batch_kind, desc="reference", num_proc=1, batched=True, remove_columns=rows.column_names
    )
    assert _arrow(queued) == _arrow(reference)
    assert queued.format == reference.format


@pytest.mark.parametrize("num_proc", [1, _WORKERS])
def test_a_map_that_keeps_no_row_writes_its_columns_alone(num_proc):
    mapped = coordinated_queued_map(_ROWS, _no_rows, desc="no rows", num_proc=num_proc)
    assert len(mapped) == 0
    assert mapped.features.arrow_schema.field("y").type == pa.int64()


def test_a_map_at_another_worker_count_reads_the_first_ones_file(monkeypatch):
    first = coordinated_queued_map(_ROWS, _odd_squares, desc="odd squares", num_proc=_WORKERS)
    monkeypatch.setenv(_FORBID_RECOMPUTE, "1")
    again = coordinated_queued_map(_ROWS, _odd_squares, desc="odd squares", num_proc=1)
    assert _arrow(again) == _arrow(first)
    assert getattr(again, CACHE_KEY_ATTR) == getattr(first, CACHE_KEY_ATTR)


@pytest.mark.parametrize("batch_fn", [_dies_on_the_marked_row, _killed_on_the_marked_row], ids=["exits", "killed"])
def test_a_worker_that_dies_fails_the_map_and_leaves_no_file(tmp_path, isolated_temp_dir, batch_fn):
    """Only the dead worker's own sentinel wakes the pool to replace it, the change the map raises on."""
    with pytest.raises(RuntimeError, match="died before it returned its batch"):
        coordinated_queued_map(_ROWS, batch_fn, desc="dies", num_proc=_WORKERS)
    assert not list(tmp_path.glob("*.arrow*"))
    assert not list(isolated_temp_dir.iterdir())


def test_the_pool_tends_its_workers_when_one_exits_not_when_a_batch_returns(monkeypatch):
    """A pool thread woken by each result in the pipe spins until the result thread has read it."""
    wakes = []
    tend = multiprocess.pool.Pool._maintain_pool

    def counted(*args):
        wakes.append(None)
        return tend(*args)

    monkeypatch.setattr(multiprocess.pool.Pool, "_maintain_pool", staticmethod(counted))
    mapped = coordinated_queued_map(_ROWS, _squares_slowly, desc="wakes", num_proc=_WORKERS)
    assert _arrow(mapped).column("y").to_pylist() == [x * x for x in range(_ROW_COUNT)]
    # Once as the pool starts and once as its last tasks drain, with room for a drain mid-map on a loaded host.
    assert 1 <= len(wakes) < len(coordination._queued_batch_bounds(_ROW_COUNT, _WORKERS)) // 4


def test_a_worker_that_dies_holding_a_pool_lock_still_fails_the_map(monkeypatch, tmp_path):
    """``Pool.terminate`` waits for that lock without end, so a map that left the stop to it would never raise."""
    monkeypatch.setattr(coordination, "_QueuedMapPool", _LockExposingPool)
    monkeypatch.setattr(coordination, "_POOL_STOP_SECONDS", 1)
    with pytest.raises(RuntimeError, match="died before it returned its batch"):
        coordinated_queued_map(_ROWS, _dies_holding_the_result_lock, desc="dies locked", num_proc=_WORKERS)
    assert not list(tmp_path.glob("*.arrow*"))


@pytest.mark.filterwarnings("ignore::pytest.PytestUnhandledThreadExceptionWarning")
def test_an_error_the_pool_cannot_return_still_fails_the_map(monkeypatch, tmp_path):
    """The pool's result thread dies on such an error, and no batch returns after it."""
    monkeypatch.setattr(coordination, "_POOL_STOP_SECONDS", 1)
    with pytest.raises(RuntimeError, match="stopped returning batches"):
        coordinated_queued_map(_ROWS, _raises_what_cannot_be_rebuilt, desc="unrebuildable", num_proc=_WORKERS)
    assert not list(tmp_path.glob("*.arrow*"))


@pytest.mark.parametrize("num_proc", [1, _WORKERS])
def test_a_write_that_fails_raises_its_error_and_leaves_no_file(monkeypatch, tmp_path, num_proc):
    monkeypatch.setattr(coordination, "ArrowWriter", _FullDisk)
    with pytest.raises(OSError, match="no space left for the batch"):
        coordinated_queued_map(_ROWS, _odd_squares, desc="full disk", num_proc=num_proc)
    assert not list(tmp_path.glob("*.arrow*"))


@pytest.mark.parametrize("num_proc", [1, _WORKERS])
def test_a_batch_that_raises_fails_the_map_with_its_error_and_leaves_no_file(tmp_path, isolated_temp_dir, num_proc):
    with pytest.raises(ValueError, match=f"row {_MARKED_ROW} is refused"):
        coordinated_queued_map(_ROWS, _refuses_the_marked_row, desc="refuses", num_proc=num_proc)
    assert not list(tmp_path.glob("*.arrow*"))
    assert not list(isolated_temp_dir.iterdir())


def test_a_worker_runs_with_tokenizer_threads_off_and_the_mapping_process_keeps_its_setting(monkeypatch):
    """A tokenizer that starts its thread pool in each of ``num_proc`` workers oversubscribes the CPUs."""
    monkeypatch.setenv("TOKENIZERS_PARALLELISM", "true")
    mapped = coordinated_queued_map(_ROWS, _tokenizer_threads, desc="threads", num_proc=_WORKERS)
    assert set(_arrow(mapped).column("setting").to_pylist()) == {"false"}
    assert os.environ["TOKENIZERS_PARALLELISM"] == "true"


class _CollectedLate:
    def __init__(self, pool, fn, args):
        self._pool, self._fn, self._args = pool, fn, args

    def ready(self) -> bool:
        return True

    def get(self):
        self._pool.out -= 1
        return self._fn(*self._args)


class _CountingPool:
    """Maps a batch when its result is collected, and counts the batches handed to it and not yet collected."""

    def __init__(self, workers: int):
        self._pool = [types.SimpleNamespace(pid=pid) for pid in range(workers)]
        self.out = 0
        self.most_out = 0

    def apply_async(self, fn, args) -> _CollectedLate:
        self.out += 1
        self.most_out = max(self.most_out, self.out)
        return _CollectedLate(self, fn, args)


def test_the_pool_never_holds_more_batches_than_its_workers_may_map_ahead(monkeypatch):
    """Every batch handed out and not yet written is a table the mapping process may have to hold: without a bound,
    one slow batch lets the rest of the dataset pile up behind it in memory."""
    monkeypatch.setattr(coordination, "_queued_batch_fn", lambda start: start)
    pool = _CountingPool(workers=3)
    assert list(coordination._queued_results(pool, range(100))) == list(range(100))
    assert pool.most_out == 3 * coordination._QUEUED_BATCHES_AHEAD


@pytest.mark.parametrize("rows, workers", [(_ROW_COUNT, _WORKERS), (100_000, 16), (600, 3), (7, 1)])
def test_the_tasks_take_every_row_once_in_order_and_end_small(rows, workers):
    """A worker that takes a full task as the others run out of rows leaves them idle for that task's length."""
    bounds = coordination._queued_batch_bounds(rows, workers)
    assert [start for start, _ in bounds] == [0, *(stop for _, stop in bounds[:-1])]
    assert bounds[-1][1] == rows
    sizes = [stop - start for start, stop in bounds]
    assert sizes == sorted(sizes, reverse=True)
    full = coordination._QUEUED_BATCH_ROWS
    assert all(stop - start == full for start, stop in bounds if rows - start >= 2 * workers * full)
    assert all(size <= coordination._QUEUED_TAIL_ROWS for size in sizes[-workers:])


def test_a_dataset_of_one_batch_forks_no_pool(monkeypatch):
    def no_pool(*args, **kwargs):
        raise AssertionError("a pool was started for one batch")

    monkeypatch.setattr(coordination, "_QueuedMapPool", no_pool)
    mapped = coordinated_queued_map(_ROWS.select(range(100)), _odd_squares, desc="one batch", num_proc=_WORKERS)
    assert _arrow(mapped).column("y").to_pylist() == [x * x for x in range(100) if x % 2]


def test_an_empty_dataset_maps_as_in_a_dataset_map():
    empty = _ROWS.select(range(0))
    mapped = coordinated_queued_map(empty, _odd_squares, desc="empty", num_proc=_WORKERS)
    assert len(mapped) == 0
    assert mapped.column_names == _single_process_map(empty).column_names


def _map_on_rank(rank: int, out_dir: str, per_node: bool) -> None:
    """Map on this rank, from its node's cache dir under per-node storage; record the rows and the cache name. On a
    shared filesystem only rank 0 may map: the others read its file."""
    PartialState()
    if per_node:
        os.environ["HF_DATASETS_CACHE"] = os.path.join(out_dir, f"node-{rank}")
    elif rank:
        os.environ[_FORBID_RECOMPUTE] = "1"
    mapped = coordinated_queued_map(_ROWS, _odd_squares, desc="ranks", num_proc=_WORKERS)
    record = {"y": _arrow(mapped).column("y").to_pylist(), "name": getattr(mapped, CACHE_KEY_ATTR)}
    with open(os.path.join(out_dir, f"rank-{rank}.json"), "w") as fh:
        json.dump(record, fh)


@pytest.mark.parametrize("per_node", [False, True], ids=["shared-filesystem", "per-node-storage"])
def test_every_rank_holds_the_single_process_rows_under_one_cache_name(tmp_path, per_node):
    reference = coordinated_queued_map(_ROWS, _odd_squares, desc="ranks", num_proc=1)
    expected = {"y": _arrow(_single_process_map()).column("y").to_pylist(), "name": getattr(reference, CACHE_KEY_ATTR)}
    env = {"HF_DATASETS_CACHE": str(tmp_path / "shared"), **(_PER_NODE_ENV if per_node else {})}
    run_gloo_ranks(_map_on_rank, _RANKS, str(tmp_path), per_node, env=env)
    for rank in range(_RANKS):
        assert json.loads((tmp_path / f"rank-{rank}.json").read_text()) == expected


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
