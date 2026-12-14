Training recipes and data code of the submitted model, R6.1 (gpt-oss-20b, track ft-gpt-oss)

Lineage, each stage a LoRA run merged into bf16 before the next:
  openai/gpt-oss-20b (bf16) -> SFT r2 -> RL r1 -> RL r2 -> RL r3 -> R3-SR -> RL r4 -> r4-sr-seed0 -> R6.1
Rows files are named by their folder in the dataset (finetune.dataset). Every RL stage trains offline GRPO
(scripts/training/grpo/offline.py), which drops groups whose completions all score alike (drop_degenerate_groups), so
an RL rows file holds some groups that gave no gradient. A commit named below is in the team's private history, not in
this branch: where this branch holds a file at another version than the one that ran, the entry says so and gives
the commit that ran. Stochastic-rounding merges use skills/agora/cluster/merge_adapter_sr.py, seed 0.

1. SFT round 2 (model sft-r2)
   Parent:  openai/gpt-oss-20b in bf16
   Rows:    1-sft-r2/sft-r2-rows.jsonl, 956 rows,
            sha256 1fd3b9022e04736b4047142aea6c461a14b663af4a6038ecccf7a582aa3a708f
   Recipe:  sft-r2.nibi-twin.yaml, the config of the twin run nibi 29872230 on the same rows. The lineage run's own
            config is on a Modal volume that can no longer be read (see the file's header).
   Command: torchrun --nproc_per_node=1 --master_port=29511 scripts/training/sft.py <recipe>
   Where:   Modal, one H100, through skills/assay/modal/kernel_sft.py; its commit is not recorded.
   Data:    skills/agora/cluster/sft_assemble.py, with the command that
            skills/agora/results/teacher-gen-20261208/command.txt (in 1af51836) records:
              python3.12 skills/agora/cluster/sft_assemble.py --episodes
                skills/agora/results/teacher-round1-20261207/episodes.jsonl gen-pilot-episodes.jsonl
                gen-rest-episodes.jsonl --held-out skills/agora/results/hill-climb-28780657/tasks.jsonl
                --out sft-r2-rows.jsonl
            The record names no commit; this branch's sft_assemble.py and the generated_ops.py it imports are the
            versions in 1af51836's tree (sft_assemble.py last changed in de579f6c).
            Episodes: gpt-oss-120b in the tool loop of skills/assay/modal/teacher_rows.py and teacher_loop.py.
              Round 1's episodes ran at d5f98aa6 (teacher-round1-20261207/command.txt); this branch's teacher_loop.py
              is that version, its teacher_rows.py a later one (1af51836's).
              gen-rest: command.txt gives teacher_rows.py --tasks gen_rest, but no gen_rest module is in git. NOT
              PINNED.
              gen-pilot: no command is recorded. NOT PINNED.

2. RL round 1 (model sft-rl-r1f-nofloor-lr2e5)
   Parent:  sft-r2
   Rows:    2-rl-r1/rl-r1-rows-fixed.jsonl, 296 groups,
            sha256 4337f253dd092b71177c22b20ea39b30c97764cc2529dc5ae5bd79feb08c972d
   Recipe:  rl-r1-grpo.yaml
   Command: torchrun --nproc_per_node=1 --master_port=29511 scripts/training/grpo/offline.py <recipe>
   Where:   Modal, one H100, through skills/assay/modal/kernel_sft.py at 1d79d7f9; Halo code 5681c166.
   Data:    skills/agora/cluster/grpo_rows.py at 5cc3aed2 (kernel-rl-r1-variants-20261209/README.txt); the command
            line is not recorded. This branch holds a later grpo_rows.py (08a4b127's), which also drops a reply whose
            call arguments fall outside the tool's schema.
            Samples: 8 per task from sft-r2, skills/assay/modal/kernel_eval.py driving
            skills/agora/cluster/kernel_env_eval.py, both at 5681c166 (the export added two halo/ commits), graded
            by the deployed grader, whose grader.py equals 5681c166's (kernel-rl-r1-20261209/README.txt). This
            branch holds later versions of all three.

3. RL round 2 (model sft-rl-r2-lr1e5)
   Parent:  sft-rl-r1f-nofloor-lr2e5
   Rows:    3-rl-r2/rl-r2-rows.jsonl, 296 groups,
            sha256 c234bfa24233a9c48186293290eaa25c544680e1987ad9e7577606fdd7cd81d4
   Recipe:  rl-r2-grpo.yaml
   Command: torchrun --nproc_per_node=1 --master_port=29511 scripts/training/grpo/offline.py <recipe>
   Where:   Modal, one H100, through skills/assay/modal/kernel_sft.py at 762b853d; Halo code 5681c166.
   Data:    skills/agora/cluster/grpo_rows.py at ae1a68d6 (kernel-rl-r2-20261209/README.txt, in d70cfad4). This
            branch holds a later version.
            Samples: from RL round 1 by kernel_eval.py and kernel_env_eval.py at 5681c166, graded on Modal by the
            grader at 6991f8ba. This branch holds later versions of all three.

4. RL round 3 (rorqual job 28967703), merged onto RL round 2 as R3-SR
   Parent:  sft-rl-r2-lr1e5
   Rows:    4-rl-r3/rl-r3-rows.jsonl, 69 groups,
            sha256 45c40aa9e8529999bd8fef16c89b3187a0bd895a9d60e605e2fa4423236ffe56
   Recipe:  rl-r3-grpo.yaml
   Command: torchrun --nproc_per_node=1 --master_port=29511 scripts/training/grpo/offline.py <recipe>
   Where:   rorqual, one H100, through skills/agora/cluster/kernel_sft.sbatch; Halo code 128d3c80.
   Data:    skills/agora/cluster/grpo_rows.py; no record names its commit, but the rows drop off-schema replies,
            which ae1a68d6 added, and every commit from ae1a68d6 to before ce00beeb holds the same file (blob
            eaf6478d). This branch holds a later version.
            Samples from RL round 2: rorqual 28953173 and nibi 29959099 through
            skills/agora/cluster/kernel_env_eval.sbatch, and Hugging Face Jobs r3-hint and r3-plain through
            skills/agora/hf/kernel_env_eval_hf.sh and rollout_job.sh. Each job's code commit is recorded only on the
            clusters and in the bucket. NOT PINNED: the two candidate commits (work 28987fcc through 47f36207, and
            tmp/rl-r3-nibi 0b042927) differ in skills/assay/assay/kernel/grader.py. The 20 hinted groups carry the
            first half of a GPT-6.2 Sol kernel; the hints file the jobs read is not named in git.

5. RL round 4 (run r4-train2), merged into R3-SR as r4-sr-seed0
   Parent:  R3-SR
   Rows:    5-rl-r4/rl-r4-rows.jsonl, 271 groups,
            sha256 2e5336047c6f7429c2153209f6a7ed48cac0ea018f999c962044f128fbee052a
   Recipe:  rl-r4-grpo.yaml
   Command: torchrun --nproc_per_node=1 --master_port=29511 scripts/training/grpo/offline.py <recipe>
   Where:   Hugging Face Jobs, one H200; Halo code 8acdf93f (branch tmp/rl-r4).
   Data:    Samples from R3-SR in sweeps r4-sweep-a and r4-sweep-b2, code 8acdf93f (their env files in
            kernel-rl-r4-hf-20261210): skills/agora/hf/kernel_env_eval_hf.sh and rollout_job.sh, added here at
            8acdf93f. They run kernel_env_eval.py and the grader at 8acdf93f; this branch holds later versions.
            kernel_env_eval_hf.sh sources stage.sh, whose budget check runs budget.py; both changed in e98b00ab
            at the sweep's launch, so their version is NOT PINNED and they are not added.
            Rows: skills/agora/cluster/grpo_rows.py, this branch's version (blob 7d2de08e, the only one that writes
            the rows' group key); no record names its commit. A later step dropped the flat groups and the replies
            without a tool call and added source, sampled_from and hint to each row; its code was never committed.
            NOT PINNED.

6. R6.1, the submitted model (r6.1-sr-seed0)
   Parent:  r4-sr-seed0
   Rows:    6-rl-r6.1/rows.jsonl, 44 groups,
            sha256 53dbde31e2a820117c749ee2e9f39f3e5c3fda0117c7e122f5a74232e4a2595e
   Recipe:  r6.1-grpo.yaml (finetune.recipe)
   Command: torchrun --nproc_per_node=1 --master_port=29511 scripts/training/grpo/offline.py <recipe>
            run by skills/agora/cluster/kernel_train_docker.sh, which skills/agora/results/brev-evals-20261212/
            scripts/r6_loop.sh (round 1) called with METHOD=grpo ADVANTAGE=mean_center EPOCHS=1 LR=1e-5 LORA_R=32
            ACCUMULATE=32 MAX_LENGTH=30000 KL_BETA=0.0 MIN_LOG_PROB=null PG_FORMULATION=reinforce; then the drift
            gate (skills/agora/results/kernel-rl-r2-retrain-20261209/gate.py) and the merge into r6.1-sr-seed0.
   Where:   one H100 NVL on a Brev box, Halo code 8acdf93f in public.ecr.aws/whitecircle/halo:hopper-1.3.0.
   Data:    the scripts below are in this branch at 08a4b127, the commit training recorded, unless the entry says
            otherwise; a bare file name is under skills/agora/results/r6-counts-20261212/.
            States: r6_candidates.py picks the histories of saved multi-turn episodes that have a verified fix,
              and r6_split.py sets the validation tasks aside; both import r6_counts.py. Their outputs, the
              option-b/ and split/ files of r6-counts-20261212 at 08a4b127, are not in this branch.
            Samples: brev-evals-20261212/scripts/r6_job.sh (run r6) on the same box, 8 one-turn replies from
              r4-sr-seed0 at each of the 73 histories, through skills/agora/cluster/kernel_env_eval.sbatch and
              kernel_env_eval.py at 3e53c46e. This branch holds both as 6ac7ef81 (the final eval) left them, their
              only change since 3e53c46e. Its additions are opt-in: without SCHEDULE the sbatch passes no
              --schedule and serves vLLM on GPU 0 as before (VLLM_GPU defaults to 0), and kernel_env_eval.py writes
              branch rows before its schedule code, so they carry history only and the --num_samples check, which
              needs scheduled rows, never fires. An unscheduled run such as R6.1's samples and grades as 3e53c46e's
              did. It differs in two records only: env.txt gains the line "schedule none vllm gpu 0", and each
              trajectory's info gains eval_seeds (attempt null, grading the environment's own random seed). The
              script also imports seed_schedule.py, which this branch holds. r6_job.sh sets REF=3e53c46e, the commit
              the sbatch checks out and runs kernel_env_eval.py from, so a redo with this branch's version sets REF
              to a commit of this branch. The job ran a copy of r6_job.sh that held 0039b80d's change; 08a4b127's
              version adds only a path for ROUND >= 1, which run r6 does not take.
            Grades: r6_requests.py, r6_grade.py (the grader in skills/assay, as this branch holds it, the same at
              3e53c46e and 08a4b127), r6_groups.py and r6_samples.py.
            Rows: r6_rows.py (it imports r6_corrections.py, r6_groups.py, r6_requests.py and grpo_rows.py),
              skills/agora/cluster/grpo_rows.py --branch, the rows check inside r6_loop.sh, r6_audit.py and
              step_plan.py.
            Not added: hard_grade.sh and grader_pilot.sh, which r6_loop.sh ran beside training on the other GPU and
            which fed nothing into R6.1, and the scripts of rounds after R6.1.
