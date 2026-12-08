"""The preparation tool builds its tokenizer with Python's cyclic garbage collector held off. Qwen2's BPE class is rebuilt
from its ``tokenizer.json`` parsed into Python, and the young collections would promote the merge lists until a full
collection over the whole heap runs mid-load."""

import gc
import os

import pytest
from huggingface_hub import try_to_load_from_cache
from transformers import AutoTokenizer

from halo.data.preprocessed import prepare_dataset_tool
from halo.data.preprocessed.metadata import PreprocessingConfig
from halo.model_loading.tokenizer_setup import paused_garbage_collector
from tests.common.tokenizers import skip_uncached

_REFERENCE = "Qwen/Qwen3-0.6B"


def test_the_tokenizer_builds_with_no_collection(monkeypatch):
    tokenizer_file = try_to_load_from_cache(_REFERENCE, "tokenizer.json")
    if not isinstance(tokenizer_file, str):
        skip_uncached(_REFERENCE, "tokenizer")
    # The snapshot directory, so the load reads the cache and asks the Hub nothing.
    config = PreprocessingConfig(model_name_or_path=os.path.dirname(tokenizer_file), mode="text")
    generations = []

    def record(phase, info):
        if phase == "start":
            generations.append(info["generation"])

    # Recorded over the build alone: once the collector is back on, one young collection of what the build left is due.
    class RecordedBuild:
        @staticmethod
        def from_pretrained(*args, **kwargs):
            gc.callbacks.append(record)
            try:
                return AutoTokenizer.from_pretrained(*args, **kwargs)
            finally:
                gc.callbacks.remove(record)

    monkeypatch.setattr(prepare_dataset_tool, "AutoTokenizer", RecordedBuild)
    assert gc.isenabled()
    tokenizer = prepare_dataset_tool.load_tokenizer(config)
    assert len(tokenizer) > 150_000, "the build must parse Qwen3's full BPE vocabulary and merges"
    assert generations == [], f"{len(generations)} collections ran in the build, {generations.count(2)} of them full"
    assert gc.isenabled()


def test_the_pause_restores_the_collector_state_it_found():
    with pytest.raises(RuntimeError), paused_garbage_collector():
        assert not gc.isenabled()
        raise RuntimeError("the load failed")
    assert gc.isenabled()

    gc.disable()
    try:
        with paused_garbage_collector():
            pass
        assert not gc.isenabled(), "a collector the caller had disabled was enabled by the pause"
    finally:
        gc.enable()


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
