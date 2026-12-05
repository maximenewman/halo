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

Halo tokenized raw-text rows with `Dataset.map`, which hands each worker one contiguous shard and returns with the slowest worker, and through the tokenizer call, which also computes the character offsets of every token that a text row then throws away. The text path of `tokenize_dataset` now maps 250-row batches from one queue (`coordinated_queued_map` in `halo/data/pipeline/coordinated_map.py`). A free worker takes the next batch, so the workers end within one batch of each other, and the mapping process writes the tables to one cache file in row order. Each batch is encoded through the backend's `encode_batch_fast`, which gives the same ids without the offsets. Chat rows, and tokenizers that override the call, keep the old path. The token ids do not change: the kit's `batch_digests` check passed on every repeat.

## Result

3,947,269.3 text-tokens/s without the change and 8,146,934.0 with it, on the row `qwen3-4b-tokenization-cpu16`: 16 map workers on 16 pinned cores of a shared rorqual node that holds one H100 (Intel Xeon Gold 6448Y), 5 interleaved repeats per side after one discarded warm-up, against base `db5cca3f`. Every repeat passed `inputs`, `batch_digests`, `cold_launches` and `whole_launch`. This is rorqual job 28398534, the lower of the two jobs we ran. Job 28394003 read 2.113.

- whole sample: 3,947,269.3 → 8,146,934.0 text-tokens/s

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure qwen3-4b-tokenization-cpu16
```

One GPU slot on an H100 node, though the row runs on CPU only. From an empty cache it takes 2.1 minutes, measured on a nibi CPU node, where the base and the change gave the same batch digest.

## What it builds on

Nothing.

## Limits

Measured at 16 map workers only, on shared nodes. Chat-template rows keep the old map, so SFT on conversations gains nothing from it. The same jobs measured the other seven families of the kit, but those numbers are not this track's headline.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @maximenewman, 2026-12-02
