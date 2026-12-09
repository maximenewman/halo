# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: opt-hf
- Model: Qwen/Qwen3-4B-Instruct-2507
- Category (optimization tracks): tokenization
- Reference row (optimization tracks): qwen3-4b-tokenization-cpu16
- Best-use tracks: none
- Team lead: @maximenewman
- Branch of the public fork that holds the final code: opt-hf

## What changed and why

Halo tokenized raw-text rows with `Dataset.map`, which gives each worker one contiguous shard and returns with the slowest worker, and through the tokenizer call, which also computes the character offsets of every token that a text row then throws away. The text path of `tokenize_dataset` now maps batches of up to 250 rows from one queue (`coordinated_queued_map` in `halo/data/pipeline/coordinated_map.py`), and the mapping process writes the tables to one cache file in row order. Each batch is encoded through the backend's `encode_batch_fast`, which gives the same ids without the offsets.

Five changes sit on that queued map:

1. A batch whose texts are all in NFC encodes with the backend's NFC normalizer lifted, since NFC would return each text unchanged. A normalized added token that is not NFC turns the skip off.
2. Over the last rows the tasks shrink, down to 16 rows, so the workers end within one small task of each other. A worker returns its batch as an Arrow file in the node's temp directory, not as a table pickled through the pool's pipe.
3. The map cache key reads the closures of the functions a map captures, so the tokenizer the encode helper holds is part of the key. It hashes the tokenizer's serialized backend with truncation and padding cleared, without parsing it into Python.
4. The preparation tool loads its tokenizer with Python's garbage collector paused.
5. The pool's handler thread wakes only when a worker exits or the pool stops, so it no longer spins on the CPUs the workers map on.

Chat rows, and tokenizers that override the call, keep the old path. The token ids do not change: the kit's `batch_digests` check passed on every repeat of both record runs.

## Result

4,151,893.3 text-tokens/s without the change and 9,972,255.0 with it, a gain of 2.4018, on the row `qwen3-4b-tokenization-cpu16`: 16 map workers on 16 pinned CPUs, 5 interleaved repeats per side after one discarded warm-up, against base `db5cca3f`. This is nibi job 29861631 on node c648 (Intel Xeon 6972P), a CPU node with no GPU that the job held alone. Every repeat passed `inputs`, `batch_digests`, `cold_launches` and `whole_launch`, and the kit's noise margin was 0.0316. The value is the run's raw head rate cut to one decimal, where `report` prints 9,972,255.1.

It is the lower of two runs of the same commit. Rorqual record run 28871706, on node rc12922 (AMD EPYC 9654, no GPU, held alone, 5 interleaved repeats per side, every check passing), read 4,141,780.4 to 10,132,116.2 text-tokens/s, a gain of 2.446.

- whole sample: 4,151,893.3 text-tokens/s without the change, 9,972,255.0 with it

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure qwen3-4b-tokenization-cpu16
```

One GPU slot on an H100 node, though the row runs on CPU only. From an empty cache it takes 1.6 minutes, measured on a nibi CPU node, where the base and the change gave the same batch digest.

## What it builds on

Nothing.

## Limits

Measured at 16 map workers only, and on the Qwen3 row only. Chat-template rows keep the old map, and no run measured them. The NFC skip's gain depends on the text. On an NFD copy of the pinned sample, where 10.3% of the rows change, the stack is 1.062x the queued text map alone (`863cc83f`), against 1.148x on the pinned sample (rorqual probe 28876215, node held alone, medians of 3 cold rounds). Every run of the probe gave the same token digest on both copies. The pinned sample has no row that is not NFC.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @maximenewman, 2026-12-02
