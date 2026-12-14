# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: ft-gpt-oss
- Model: openai/gpt-oss-20b
- Best-use tracks: none
- Team lead: @maximenewman
- Team: @maximenewman and @saadu7
- Branch of the public fork that holds the final code: ft-gpt-oss, https://github.com/maximenewman/halo/tree/ft-gpt-oss
- Writeup: https://huggingface.co/spaces/halo-maxime-saad/umutima-20b-writeup

## What changed and why

umutima-20b is gpt-oss-20b post-trained to write Triton kernels for PyTorch operations (it is round R6.1 in our
logs). In a tool loop it compiles, tests, benches and
submits a kernel, and a grader checks the submitted kernel against the reference on shapes the model never sees. The
base model often fails to submit at all, or writes host-side PyTorch instead of a kernel.

Training runs in Halo throughout. SFT on 956 rows from gpt-oss-120b episodes comes first. Four rounds of offline GRPO
follow, each on the model's own graded attempts at training tasks with a mean_center group advantage: a failing kernel
scores 0 and a passing one 0.2, rising to 1.0 with its speedup over the reference up to 4x. The fourth trained 2,158
completions in 271 groups over 68 steps.

The last round, R6.1, trains repairs: at training-task states just past a
failing tool reply, the round-4 model samples 8 next turns, each graded on its own kernel, pass 1 and fail 0, and
offline GRPO trains on those groups: 584 fresh replies plus 64 regraded, of which the 44 groups with mixed outcomes
(319 completions on 23 tasks) trained over 10 steps. On 19 held-back repair histories, R6.1 passes 85 of 152 against
round 4's 68. Adapters are merged into bf16, with stochastic rounding from round 3 on and
Halo's round-to-nearest merge before that. The 37 held-out tasks never enter training, and generated tasks whose op
set matches a held-out one are dropped.

## Result

Both models ran in one job, 3 repeats each, with the same generation and grading seeds for both at each repeat. On
36 held-out tasks with 4 attempts each per repeat, the trained model passes 351 of 432 attempts and the released model
110: 120, 116 and 115 against 35, 43 and 32. An attempt that ends without a submit is graded on its last kernel that
passed test, for both models. The model's own submits alone give 305 against 52. kb-16090-reduce_prod, reported
apart, passes 11 of 12 against 1.

Per task, R6.1 beats the base on 33 of the 36 tasks, ties on 3 and trails on none (sign test p = 2.3e-10). The mean
per-task gain is 55.8 points, with a 95% task-bootstrap interval of 48.1 to 62.7, and 58.6 points counting only the
model's own submits.

Settings: up to 12 turns, medium reasoning effort, temperature 1.0, top_p 1.0, 30,000 max tokens per reply, on one
node with two H100 NVL GPUs. A GPU driver hang stopped one base run; it was rerun from the start on its seeds, and the
stopped run counts no attempt. The logs are in competition/results/final-eval-20261214.

## How to reproduce

```bash
bash skills/agora/cluster/heldout_eval.sh halo-maxime-saad/umutima-20b 1
```

It needs 2 H100 GPUs on one node: one serves the model with vLLM and the other grades. The last argument is the
repeat, 1, 2 or 3; openai/gpt-oss-20b in place of the model scores the base. One repeat of umutima-20b took about 59
minutes on two H100 NVL, without the model download. The agents' sessions, with secrets removed, are in
competition/trajectories.tar.gz.

## What it builds on

GPUMODE/KernelBook: 33 of the 37 held-out eval tasks and the KernelBook training tasks come from it.

## Limits

A pass means correct on hidden shapes, not faster: on four of seven showcase tasks torch.compile of the reference is
faster at the largest shape. The held-out tasks also served to choose between checkpoints during development, so the
result measures fresh seeds on familiar tasks; generalization to unseen tasks is not measured. In its 12 attempts per task the
trained model never passed 3 of the 36 scored tasks, and the base never passed 7. R6.1 learned from a fixed pool of
round 4's failures and never from fresh failures of the model being trained, and it left out repair prompts over
8,192 tokens. In paired evals, rounds 3 and 4 were
each level with the round before.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @maximenewman, 2026-12-02
- Rules read and accepted by: @saadu7, 2026-12-14
