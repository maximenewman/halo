"""The action map: each diagnostic a check or a run can raise, and the next step it prescribes.

Every other tool reports. This table prescribes, and it grows each time a run teaches something: a new entry
comes with the check that raises it."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Action:
    observation: str
    prescription: str


ACTIONS: dict[str, Action] = {
    "non-terminating": Action(
        "Rows end on a tool call or a non-assistant turn",
        "Drop or complete them: they teach the model never to answer",
    ),
    "low-label-fraction": Action(
        "Label tokens are a low single-digit share of the rendered rows",
        "The loss is the constraint, not the data: do not scale the corpus; shorten prompts or weight the label",
    ),
    "truncated-label": Action(
        "Rendered rows run past max_length, so the cut lands in the answer",
        "Raise max_length, shorten the prompt or drop the rows; never train on a cut answer",
    ),
    "split-leak": Action(
        "Train and eval share a generating entity, or near-identical prompts",
        "Re-split on the entity and drop near duplicates before any number is read",
    ),
    "no-shadow-metric": Action(
        "An RL run declares no metric the reward cannot see",
        "Name a held-out quality metric outside the reward before launch",
    ),
    "no-prediction": Action(
        "The run states no expected band or physical consequence",
        "Write both before the run, so the smoke tier can check the mechanism engaged",
    ),
    "zero-advantage": Action(
        "Many prompts have every sample pass or every sample fail",
        "Filter all-pass and all-fail prompts; enable dynamic sampling",
    ),
    "entropy-collapse-flat-reward": Action(
        "Entropy collapses while reward stays flat",
        "Shortcut-finding: check the gate's coverage before touching hyperparameters",
    ),
    "reward-up-shadow-down": Action(
        "Reward rises while the shadow metric falls",
        "Reward hacking: add or raise the KL penalty, or fix the reward",
    ),
    "lora-b-static": Action(
        "LoRA B matrices stay near zero at the end of training",
        "The adapter did not train: check target modules and learning rate",
    ),
    "length-at-ceiling": Action(
        "Rollout lengths pile at the generation ceiling",
        "Budget, not capability: apply overlong shaping rather than hard truncation",
    ),
    "label-fraction-mismatch": Action(
        "The collator's label fraction differs from the analyzer's",
        "Stop: the corpus is not what you think; find which side is wrong",
    ),
}


def prescribe(action_id: str) -> str:
    """The prescription for an action id; an unknown id raises, so a check cannot cite a missing entry."""
    return ACTIONS[action_id].prescription
