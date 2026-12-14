#!/bin/bash
# The training recipe's YAML on stdout, for kernel_sft.sbatch and the Hugging Face training job alike: METHOD=grpo is
# one offline-GRPO pass over grpo_rows.py's groups, anything else LoRA SFT on sft_assemble.py's rows. Reads WORK (the
# folder holding base/ and rows.jsonl, and where run/ goes), LORA_R, ADVANTAGE, PG_FORMULATION, KL_BETA, MIN_LOG_PROB,
# MAX_LENGTH, ACCUMULATE, EPOCHS and LR, and refuses to run with any of them unset.
set -u
: "${WORK:?}" "${METHOD:?}" "${LORA_R:?}" "${PG_FORMULATION:?}" "${KL_BETA:?}" "${MIN_LOG_PROB:?}" "${MAX_LENGTH:?}" \
  "${ACCUMULATE:?}" "${EPOCHS:?}" "${LR:?}" "${ADVANTAGE?}"
if [ "$METHOD" = grpo ]; then
# One on-policy round: the rows are this model's own attempts, so one pass, a constant rate and no KL.
cat <<YAML
model_name_or_path: $WORK/base
dataset:
- $WORK/rows.jsonl
tools_field: tools
reasoning_effort_field: reasoning_effort
chat_template: jinja-templates/gpt-oss/gpt-oss-harmony.jinja
force_chat_template: true
attn_implementation: flex_attention
reset_sinks: false
moe_balancing: none
use_peft: true
lora_r: $LORA_R
lora_alpha: $(( 2 * LORA_R ))
lora_target_modules: [q_proj, k_proj, v_proj, o_proj, gate_up_proj, down_proj]
merge_expert_lora_on_save: true
advantage_method: $ADVANTAGE
drop_degenerate_groups: true
loss_type: dapo
policy_gradient_formulation: $PG_FORMULATION
kl_beta: $KL_BETA
min_log_prob: $MIN_LOG_PROB
use_chunked_grpo_logprobs: true
max_prompt_length: 8192
max_completion_length: $MAX_LENGTH
per_device_train_batch_size: 1
gradient_accumulation_steps: $ACCUMULATE
num_train_epochs: $EPOCHS
gradient_checkpointing: true
gradient_checkpointing_kwargs:
  use_reentrant: false
learning_rate: $LR
lr_scheduler_type: constant
warmup_steps: 0
generate_eval_examples: false
eval_strategy: "no"
remove_unused_columns: false
output_dir: $WORK/run
save_only_model: true
save_strategy: epoch
logging_steps: 1
logging_first_step: true
report_to: none
dataloader_num_workers: 1
seed: 0
YAML
else
cat <<YAML
model_name_or_path: $WORK/base
dataset:
- $WORK/rows.jsonl
conversation_field: messages
tools_field: tools
reasoning_effort_field: reasoning_effort
chat_template: jinja-templates/gpt-oss/gpt-oss-harmony.jinja
force_chat_template: true
train_on_completions_only: true
train_on_last_assistant_only: true
assistant_message_template: "<|start|>assistant"
attn_implementation: flex_attention
reset_sinks: false
moe_balancing: none
use_peft: true
lora_r: $LORA_R
lora_alpha: $(( 2 * LORA_R ))
lora_target_modules: [q_proj, k_proj, v_proj, o_proj, gate_up_proj, down_proj]
merge_expert_lora_on_save: true
per_device_train_batch_size: 1
gradient_accumulation_steps: $ACCUMULATE
num_train_epochs: $EPOCHS
gradient_checkpointing: true
gradient_checkpointing_kwargs:
  use_reentrant: false
learning_rate: $LR
lr_scheduler_type: cosine
warmup_steps: 0.05
max_length: $MAX_LENGTH
output_dir: $WORK/run
save_only_model: true
save_strategy: epoch
logging_steps: 1
logging_first_step: true
liger_kernel_config:
  fused_linear_cross_entropy: true
report_to: none
dataloader_num_workers: 1
seed: 0
YAML
fi
