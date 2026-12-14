"""Checks on what a run declares before it starts: a prediction to test, and for RL a metric the reward never
sees and an account of the reference model."""

from assay.actions import prescribe
from assay.analyzer import Context, register_check
from assay.verdict import Finding, Verdict


@register_check("objective.prediction")
def prediction(context: Context) -> list[Finding]:
    missing = [name for name in ("prediction", "expected_consequence") if not getattr(context.spec, name).strip()]
    if missing:
        return [
            Finding(
                "objective.prediction",
                Verdict.REVIEW,
                f"the spec states no {' and no '.join(missing)}",
                action=prescribe("no-prediction"),
            )
        ]
    return [Finding("objective.prediction", Verdict.CLEAN, "a prediction and its physical consequence are stated")]


@register_check("objective.shadow_metric")
def shadow_metric(context: Context) -> list[Finding]:
    if context.spec.kind != "rl":
        return []
    if not context.spec.shadow_metric.strip():
        return [
            Finding(
                "objective.shadow_metric",
                Verdict.ERROR,
                "an RL run declares no shadow metric",
                action=prescribe("no-shadow-metric"),
            )
        ]
    return [Finding("objective.shadow_metric", Verdict.CLEAN, f"shadow metric: {context.spec.shadow_metric}")]


@register_check("objective.reference_model")
def reference_model(context: Context) -> list[Finding]:
    if context.spec.kind not in ("rl", "preference"):
        return []
    if context.spec.uses_peft:
        return [
            Finding(
                "objective.reference_model",
                Verdict.CLEAN,
                "LoRA: the reference model is the base with the adapter disabled and costs no memory",
            )
        ]
    return [
        Finding(
            "objective.reference_model",
            Verdict.REVIEW,
            "full fine-tune: the reference model is a second copy of the weights; count it in the memory plan",
        )
    ]
