# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: ft-gpt-oss
- Model: openai/gpt-oss-20b
- Best-use tracks: none <!-- DRAFT: the participant decides whether to enter modal -->
- Team lead: @maximenewman
- Branch of the public fork that holds the final code: <!-- DRAFT: to fill, for example ft-gpt-oss -->

## What changed and why

gpt-oss-20b learns to write Triton kernels for PyTorch operations. In a tool loop it compiles, tests, benches and
submits a kernel, and a grader checks the submitted kernel against the reference on shapes the model never sees. The
base model often fails to submit at all, or writes host-side PyTorch instead of a kernel.

Training runs in Halo throughout. SFT on 956 rows from gpt-oss-120b episodes comes first. Four rounds of offline GRPO
follow, each on the model's own graded attempts at training tasks with a mean_center group advantage. A failing
kernel scores 0 and a passing one 0.2, rising to 1.0 with its speedup over the reference up to 4x. Adapters are merged
into bf16, with stochastic rounding from round 3 on and Halo's round-to-nearest merge before that. The last round trained 2,158 completions in 271
groups over 68 steps. The 37 held-out tasks never enter training, and generated tasks whose op set matches a held-out
one are dropped.

## Result

PROVISIONAL: single runs, to be replaced by the paired final evaluation (both models in one job, 3 repeats each,
the same generation and grading seeds at each repeat). The manifest's result stays empty until then.

On 36 held-out tasks with 4 attempts each, the trained model passes 115 of 144 and the released model 36. An attempt
that ends without a submit is graded on its last kernel that passed test, for both models. The model's own submits
alone give 100 against 13, and 33 of 36 tasks have a pass against 22.

Settings: up to 12 turns, medium reasoning effort, temperature 1.0, 30,000 max tokens, training seed 0. Each model ran
once under this rule, in separate launches. The base is the MXFP4 checkpoint graded on an H200, and the trained model
is bf16 graded on an H100. A second run of the trained model read 116, and the lower run is reported.

## How to reproduce

```bash
# DRAFT: run.command is empty until the eval harness is on this branch
```

It needs 2 H100 GPUs on one node: one serves the model with vLLM and the other grades.
<!-- DRAFT: minutes once the command is fixed -->

## What it builds on

<!-- DRAFT: the participant names reused published work; builds_on is empty until then. -->

## Limits

So far the base and the trained model were each measured once under the rule, on different grading GPUs and weight
formats; the three repeats the rules require come from the paired final evaluation, which is not run yet. A pass
means correct on hidden shapes, not faster than torch.compile. In paired evals, rounds 3 and 4 were each level with
the round before.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @maximenewman, 2026-12-02
