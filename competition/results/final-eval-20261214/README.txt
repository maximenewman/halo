Final paired eval of the base gpt-oss-20b against R6.1, 2026-12-13 21:30 to 2026-12-14 03:39 UTC

What ran
- One job on one Brev box with two H100 NVL GPUs: vLLM on one, the grader on the other.
- Code: eval ref 50877ba42dec8484109debccb3c263b9ae4f72fa, launcher final_eval.sh. After the reboot the job was
  resumed by the launcher of 380e0abe with RESUME=1, on the same plan and seeds.
- The base was downloaded as openai/gpt-oss-20b at revision 6cee5e81ee83917806bbde320786a8fb61efebee, as its
  Hugging Face download metadata on the box records.
- Models, as env.txt hashes them: gpt-oss-20b 6a294973ce982ca7, R6.1 r6.1-sr-seed0 14f5cd208951f239. Each is the
  first 16 hex digits of the sha256 over the model's safetensors.
- 37 held-out tasks x 4 attempts = 148 episodes per run, 3 repeats per model, both models on the same seeds within a
  repeat. The seeds are in seed-schedule.tsv, its sha256 in seed-schedule.tsv.sha256, and each repeat's in
  schedule-rN.tsv. Repeat order: base first in repeats 1 and 3, R6.1 first in repeat 2.
- Up to 12 turns, medium reasoning effort, temperature 1.0, top_p 1.0, 30,000 tokens per reply, FALLBACK=1: an
  episode that ends without a submit is graded on its last kernel that passed its visible test, for both models.
- kb-16090-reduce_prod is reported apart, so each model has 36 x 4 x 3 = 432 scored attempts and 12 apart.

Results, from compare.txt and results.csv
                 auto-submit      submitted by the model   kb-16090-reduce_prod, auto / by the model
  base           110/432 25.46%    52/432 12.04%             1/12 / 0/12
  R6.1           351/432 81.25%   305/432 70.60%            11/12 / 8/12
- Per repeat, auto-submit: base 35, 43, 32; R6.1 120, 116, 115. R6.1 minus base on the same seeds: +85, +73, +83.
- R6.1's lowest repeat against base's highest: 115 against 43.
- Every run has 148 episodes, and no attempt has a grader error.

Files
- results.csv: 888 rows, one per model and scheduled attempt, with the columns model, repeat, task, attempt 0-3,
  pass_auto and pass_submitted. The team's export script writes it from the schedule, so a
  missing episode would show as an empty row; there are none.
  sha256 f534c43bdf7c8530826e3b70e7d15161394f9eb7f8dc8438af975659e89248b3.
- schedule.csv: the 444 scheduled attempts.
  sha256 4f376ef21871915a2418b1cb10c550ce59ba297f24beae93e59038dec2527c9e.
- final-<model>-r<N>/: each run's summary, progress, the schedule it used and env.txt. The episodes' full
  trajectories are not in this folder.
- final-stage.log and final-resume.log: the job's own log before and after the reboot.
- xid-journal-0209.txt.gz: the kernel journal's Xid lines saved at 02:09, 7,721 lines from 01:36 to 02:07.
- The box's hostname is replaced by <brev host> in every file.

Infrastructure stops. No attempt from a stopped run is in the results.
- Base repeat 2 started at 00:07:36 and stopped making progress after 37 of its 148 episodes; the last finished at
  00:50:59. Its directory was archived on the box as final-base-r2-stalled-0030, 5.8 GB, not committed.
- The box was rebooted. The first resume, at 01:30:24, kept the three finished runs and failed to start base
  repeat 2: docker could not create the GPU container until the driver's device nodes were recreated with
  nvidia-modprobe. Archived as final-base-r2-failed-start-0130, not committed.
- The second resume, at 01:33:07, checked both models' hashes against the recorded ones, kept the three finished
  runs, and ran base repeat 2 from the start on its original seeds, then repeat 3. It ended at 03:39:30 with exit 0.
- The box's spend for the whole eval, as the job logged it: $40.10.

Reproducing with this branch
- The numbers above were measured at eval revision 50877ba4 with its final_eval.sh, which runs both models in one
  job. finetune.eval_command, skills/agora/cluster/heldout_eval.sh, runs one model at one repeat with the same
  settings and the same repeat's seeds.
- Two later commits change only how heldout_eval.sh runs, not what it scores: aa3d8fd6 keeps the job's temp path
  short enough for vLLM's socket (a path over 107 characters stopped vLLM at start), and 25f08666 gives each run its
  own temp directory and cleans up its job, containers and copy of the weights on any exit.
- Check on 2026-12-14 at 25f08666, from a fresh clone on the eval box with an empty scratch root and Hugging Face
  cache and no token: heldout_eval.sh openai/gpt-oss-20b 1 downloaded the model from the Hub (13 GB in 13 s),
  started vLLM and the grader, and graded its first 3 episodes by 04:10. A TERM at 04:11 left no job process, no
  container, no GPU process and no copy of the weights. The run was stopped there, so it gives no score.
