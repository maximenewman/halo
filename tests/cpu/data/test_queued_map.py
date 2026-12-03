#!/usr/bin/env python
"""``coordinated_queued_map``: a batched map to Arrow tables whose workers take batches from one queue. It writes the
rows ``Dataset.map`` writes, in row order, at any worker count and on every rank, under one cache name. A worker that
dies or a batch that raises fails the map and leaves no cache file."""

import json
import os
import types

import pyarrow as pa
import pytest
from accelerate import PartialState
from datasets import Dataset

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


def _odd_squares(batch) -> pa.Table:
    """Leaves out the even rows, so a batch gives fewer rows than it takes."""
    if os.environ.get(_FORBID_RECOMPUTE):
        raise AssertionError("the map ran again instead of reading its cache file")
    return pa.table({"y": pa.array([x * x for x in batch["x"] if x % 2], type=pa.int64())})


def _dies_on_the_marked_row(batch) -> pa.Table:
    if _MARKED_ROW in batch["x"]:
        os._exit(1)
    return pa.table({"y": pa.array(batch["x"], type=pa.int64())})


def _refuses_the_marked_row(batch) -> pa.Table:
    if _MARKED_ROW in batch["x"]:
        raise ValueError(f"row {_MARKED_ROW} is refused")
    return pa.table({"y": pa.array(batch["x"], type=pa.int64())})


def _tokenizer_threads(batch) -> pa.Table:
    return pa.table({"setting": [os.environ["TOKENIZERS_PARALLELISM"]] * len(batch["x"])})


@pytest.fixture(autouse=True)
def _isolated_cache(monkeypatch, tmp_path):
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path))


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


def test_a_map_at_another_worker_count_reads_the_first_ones_file(monkeypatch):
    first = coordinated_queued_map(_ROWS, _odd_squares, desc="odd squares", num_proc=_WORKERS)
    monkeypatch.setenv(_FORBID_RECOMPUTE, "1")
    again = coordinated_queued_map(_ROWS, _odd_squares, desc="odd squares", num_proc=1)
    assert _arrow(again) == _arrow(first)
    assert getattr(again, CACHE_KEY_ATTR) == getattr(first, CACHE_KEY_ATTR)


def test_a_worker_that_dies_fails_the_map_and_leaves_no_file(tmp_path):
    with pytest.raises(RuntimeError, match="died before it returned its batch"):
        coordinated_queued_map(_ROWS, _dies_on_the_marked_row, desc="dies", num_proc=_WORKERS)
    assert not list(tmp_path.glob("*.arrow*"))


@pytest.mark.parametrize("num_proc", [1, _WORKERS])
def test_a_batch_that_raises_fails_the_map_with_its_error_and_leaves_no_file(tmp_path, num_proc):
    with pytest.raises(ValueError, match=f"row {_MARKED_ROW} is refused"):
        coordinated_queued_map(_ROWS, _refuses_the_marked_row, desc="refuses", num_proc=num_proc)
    assert not list(tmp_path.glob("*.arrow*"))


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
    monkeypatch.setattr(coordination, "_queued_batch_fn", lambda start, stop: (start, stop))
    pool = _CountingPool(workers=3)
    bounds = [(start, start + 1) for start in range(100)]
    assert list(coordination._queued_tables(pool, bounds)) == bounds
    assert pool.most_out == 3 * coordination._QUEUED_BATCHES_AHEAD


def test_a_dataset_of_one_batch_forks_no_pool(monkeypatch):
    def no_pool(*args, **kwargs):
        raise AssertionError("a pool was started for one batch")

    monkeypatch.setattr(coordination.multiprocess, "Pool", no_pool)
    mapped = coordinated_queued_map(_ROWS.select(range(100)), _odd_squares, desc="one batch", num_proc=_WORKERS)
    assert _arrow(mapped).column("y").to_pylist() == [x * x for x in range(100) if x % 2]


def test_an_empty_dataset_maps_to_no_rows():
    assert len(coordinated_queued_map(_ROWS.select(range(0)), _odd_squares, desc="empty", num_proc=_WORKERS)) == 0


def _map_on_rank(rank: int, out_dir: str, per_node: bool) -> None:
    """Map on this rank, from its node's cache dir under per-node storage; record the rows and the cache name."""
    PartialState()
    if per_node:
        os.environ["HF_DATASETS_CACHE"] = os.path.join(out_dir, f"node-{rank}")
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
