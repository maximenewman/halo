---
name: assay
description: >-
  Load before launching any training or eval run in this copy, and again before recording its result. Assay
  is the team's measurement harness: `assay lookup` says whether a run (or a neighbour of it) is already known,
  `assay analyze` refuses a launch a no-GPU check can already show is broken, and every number that counts is
  written as a result record that Agora's result commit files under its config hash.
allowed-tools: [Read, Edit, Write, Grep, Glob, Bash]
---

# Assay

Agora ([skills/agora](../agora/SKILL.md)) records what the team learned. Assay makes those records
comparable and trustworthy. It does three things, and a component that does none of them is out of scope:

- it refuses a bad launch,
- it makes a number trustworthy,
- it names the next experiment.

Its core imports only the standard library. It knows about Halo only through
[`assay/adapters/halo.py`](assay/adapters/halo.py), so it can leave this repository as its own project.

Run it with Python 3.12 from the root of the `work` checkout. The token checks need `transformers` and
`jinja2`, and YAML files need `pyyaml`:

```bash
A="uv run -q --no-project --python 3.12 --with pyyaml --with transformers --with jinja2 python skills/assay/scripts/assay.py"
$A --help
```

## The loop, with Agora

1. **Hash the run.**
   ```bash
   $A hash <config.yaml> --data <train.jsonl> --method sft --eval-split <id> --framework-version halo-1.3.0
   ```
   The config hash covers the lowered config, the data's content hash, the eval split, the framework version
   and the harness version. It leaves out the seed and bookkeeping fields such as `output_dir`, logging and
   the dataset path. The family hash covers only the base model and the data.
2. **Look it up before claiming it.**
   ```bash
   $A lookup <same arguments> --seed <n>
   ```
   It prints one status:
   - `new`;
   - `replication`: the hash ran under other seeds, so run it, because replications are what the statistics
     need;
   - `duplicate`: this hash and seed already ran, so read the result instead of running it;
   - `in-flight`: someone has claimed this hash and seed.

   Only admissible results count: a record that is missing, `incomplete` or `error` vouches for nothing, so
   its hash and seed read as not yet run. A claim holds until a result for its seed follows it, and for 48
   hours at most: past that the run is taken to have died, and the claim no longer blocks.

   It also lists the nearest recorded neighbours in the family, with what differs. Three neighbours that
   differ only in learning rate and were all flat is usually enough to skip.
3. **Claim it.** Run `agora.py record wip ... --trailer "Config-Hash: <cfg>" --trailer "Recipe-Family: <fam>"
   --trailer "Seed: <n>"`. A claim without `Seed` claims every seed of the hash.
4. **Gate the launch.**
   ```bash
   $A analyze <spec.yaml>
   ```
   Exit 1 blocks the launch. That happens on `error`, and also on `incomplete`, because a check that could
   not run vouches for nothing. `--record <path>` saves the report keyed by the data's hash. A result about
   the data alone, with no training config, is filed under `--trailer "Data-Sha: <hash>"`.
5. **Record the result.** Write the record (next section) and run `$A validate <record.json>`. It prints the
   path to commit the record at and the four trailers to add to `agora.py record result`.
6. **Check before pushing.** Run `$A check` beside `agora.py check`. It validates every registry commit in
   the history.

## The spec

The spec is YAML or JSON beside the run. Paths in it are relative to the spec itself.

| Key | Meaning |
|---|---|
| `kind` | `sft`, `preference` or `rl` |
| `config` | The Halo config the run launches |
| `train`, `eval` | JSONL rows. Training rows are `messages`; eval rows may be `prompt` |
| `entity_key` | The dotted key of the generating entity, such as `url` or `site`. Train and eval must share no value of it |
| `slice_key` | Optional dotted key, such as `site`. The label share is also measured per value, and any slice under the floor is named |
| `tokenizer` | Hub id of the tokenizer, model config and generation config. The rows render as the config renders them: its `chat_template` (a file found from the repo root or beside the spec) under `force_chat_template`, each row's `tools_field` and `reasoning_effort_field`, `system_prompt` and `interleaved_thinking` |
| `max_length` | Defaults to the config's `max_length` |
| `shadow_metric` | Required for `rl`: a held-out quality metric the reward never sees |
| `prediction`, `expected_consequence` | The band you expect, and the physical consequence that shows the mechanism engaged. Write both before the run |
| `sample` | Rows sampled for token checks (default 2000) |
| `near_duplicate_containment` | Share of an eval prompt's word runs inside one training prompt that counts as a leak (default 0.8) |
| `plugins` | Python files whose `@register_check` functions run too, so a task's own checks live beside the task |

## The checks

| Check | Verdict when it fires | What it catches |
|---|---|---|
| `corpus.termination` | `error` for any row that does not end on a final assistant answer; `sft` only, since RL and preference prompts end on the user | Rows that teach the model never to stop. The rule is per row, so a multi-step agentic trajectory with one answer passes |
| `corpus.label_fraction` | `review` below 5%; `incomplete` when completion masking is on and the config sets no `assistant_message_template` | SFT where the loss, not the data, limits the result. Labels are the tokens Halo's completion mask trains on the one rendering of each row ([`assay/spans.py`](assay/spans.py)): from the marker to the turn's terminator, so a turn the template closes off the terminator set (gpt-oss's earlier answers) and a tool reply inside the model's turn train nothing |
| `corpus.truncation` | `error` when any rendered row exceeds `max_length` | A cut that removes the answer, counted in exact tokens and never estimated as characters ÷ 4 |
| `split.entity` | `error` on a shared value; `incomplete` when rows lack the key | Leakage on the generating entity |
| `split.overlap` | `error` on an exact repeat, or an eval prompt mostly inside a training one | Near duplicates. Word 5-gram runs are hash-sampled one in four, and runs found in more than 50 training prompts are ignored as boilerplate |
| `objective.prediction` | `review` | A run that states nothing it could fail |
| `objective.shadow_metric` | `error` for `rl` | Reward hacking that nobody can see |
| `objective.reference_model` | `review` for a full fine-tune | Forgetting the reference copy. It costs nothing under LoRA |

Each finding names its rows and the prescription from the action map
([`assay/actions.py`](assay/actions.py), printed by `$A actions`). Every tool surveyed only reports. The map
says what to do next, and it grows: a new entry arrives together with the check that raises it.

## Evaluating a model

[`modal/eval_vllm.py`](modal/eval_vllm.py) serves a model with Halo's vLLM image on Modal and scores it on a task
with [`assay/evaluate.py`](assay/evaluate.py). The container only generates. Items, scoring and the record are
built on the launching machine, so a task's scorer never has to exist in the image.

```bash
modal run skills/assay/modal/eval_vllm.py --task <task.py> --task-args 'k=v,k=v' --model <hub id> \
    --family gpt-oss --reasoning low --limit 8 --seeds 0,1,2 --temperature 0.6 --gpu H100 --out <dir>
```

- **A task** is a Python file that defines `NAME`, `PRIMARY_METRIC`, `items(**args)`, `score(item, answer)` and
  `summarize(scores)`. [`tasks/page_records.py`](tasks/page_records.py) is the worked example. `--limit` deals
  items round-robin across slices, so a smoke run of 8 covers every slice.
- **Every item counts.** An item that never reached the model (a failed request, a prompt over the context
  length) is scored as `score(item, "")`, so it is a failure in every metric. `n_reached` says how many came
  back, overall and per slice.
- **A family** ([`assay/adapters/vllm.py`](assay/adapters/vllm.py)) (gpt-oss, nemotron-h, muse-glimmer, gemma4,
  qwen3) names the server flags Halo's model pages give: the reasoning parser, the MoE backend and the chat
  template. It also says how a request asks for a reasoning level. With the parser on, `content` holds the answer alone, and the chain of thought is kept
  apart in each answer row.
- **Seeds** need sampling. Decoding is greedy by default (`--temperature 0`), where every seed gives the same
  answers, so more than one seed at temperature 0 is refused.
- **The verdict** reads the evaluation itself:
  - `error`: no item reached the model;
  - `incomplete`: nothing parsed, so the score measures the decoding, not the model;
  - `review`: items went unanswered, under half parsed, over 10% were cut at the token cap, or the checkout
    had uncommitted changes.

## Comparing two arms

```bash
$A compare --left <arm A answers, one file per seed> --right <arm B answers> --field exact
```

Two arms scored on the same items differ only on the discordant items: one arm right, the other wrong. `compare`
runs McNemar's exact test on those items. Several seeds of an arm pool per item, and the majority decides. A
p-value above 0.05 is reported as `indistinguishable`, never as a ranking. It lists the discordant item ids, the
ones worth reading to see why the arms differ.

## The result record

[`assay/record.py`](assay/record.py) is the public contract. A record carries:

- `config_hash`, `family_hash`, `seed`, `kind` and `verdict`;
- `metrics`, each with `n`, `n_reached` and `split_id`;
- `shadow_metric`;
- `config`, the canonical form, so later runs can diff against it;
- `protocol`, `diagnostics`, `provenance` and `cost`.

The rules it enforces:

- A record marked `incomplete` or `error` is evidence for nothing.
- A metric whose `n_reached` falls short of `n` cannot be `clean`: an item that never reached the model is
  an infrastructure failure, not a model one.
- An RL record names a shadow metric that is not also a primary metric.
- A clean record names the commit it ran from, and that commit holds the code that ran. The runner records
  `git_dirty` and the changed paths; an eval launched from a checkout with uncommitted changes (any tracked
  file, or an untracked file under `skills/assay`) still runs, but its record is `review`, never `clean`.

Records sit at `assay-records/<config_hash>/seed-<n>.json` in the commit that reports them. The registry
reads them back from `git log --all`, as agora.py reads its ledger.

## Tests

```bash
cd skills/assay && uv run -q --no-project --python 3.12 python -m unittest discover -s tests -t .
```
