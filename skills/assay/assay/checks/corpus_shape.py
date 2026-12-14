"""Checks on what the training rows teach: how they end, what share of tokens carries loss, and where
`max_length` cuts them."""

import statistics

from assay.actions import prescribe
from assay.analyzer import Context, register_check
from assay.corpus import content_of, get_path, messages_of
from assay.verdict import Finding, Verdict

# Kinds whose training rows carry the assistant turns the model learns from.
TARGET_KINDS = ("sft",)
LABEL_FRACTION_FLOOR = 0.05
SHOWN = 5


def _ends_without_answer(messages: list[dict]) -> bool:
    last = messages[-1]
    return last.get("role") != "assistant" or (bool(last.get("tool_calls")) and not content_of(last).strip())


@register_check("corpus.termination")
def termination(context: Context) -> list[Finding]:
    """Every row must end on a final assistant answer. The rule is per row, not a share of turns: a multi-step
    agentic trajectory has many tool-calling turns and one answer, and is the shape such a run is meant to teach.
    Only kinds whose rows carry an assistant target are checked; RL and preference prompts end on the user."""
    if context.spec.kind not in TARGET_KINDS:
        return [
            Finding(
                "corpus.termination",
                Verdict.CLEAN,
                f"not applicable: {context.spec.kind} rows carry no assistant target in `messages`",
            )
        ]
    rows = context.train_rows
    if rows is None:
        return [context.incomplete("corpus.termination", "train")]
    conversations = [(i, messages_of(row)) for i, row in enumerate(rows)]
    conversations = [(i, m) for i, m in conversations if m]
    if not conversations:
        return [Finding("corpus.termination", Verdict.ERROR, f"none of {len(rows)} training rows is a conversation")]
    open_ended = [i for i, m in conversations if _ends_without_answer(m)]
    assistant_turns = sum(1 for _, m in conversations for msg in m if msg.get("role") == "assistant")
    measured = {"rows": len(conversations), "open_ended": len(open_ended), "assistant_turns": assistant_turns}
    if not open_ended:
        return [
            Finding(
                "corpus.termination",
                Verdict.CLEAN,
                f"all {len(conversations)} rows end on a final assistant answer ({assistant_turns} assistant turns)",
                measured,
            )
        ]
    return [
        Finding(
            "corpus.termination",
            Verdict.ERROR,
            f"{len(open_ended)} of {len(conversations)} rows end without a final assistant answer",
            measured,
            locations=[f"train row {i}" for i in open_ended[:SHOWN]],
            action=prescribe("non-terminating"),
        )
    ]


@register_check("corpus.label_fraction")
def label_fraction(context: Context) -> list[Finding]:
    renderings = context.renderings
    if renderings is None:
        return [context.incomplete("corpus.label_fraction", "train", "tokenizer")]
    if not renderings:
        return [Finding("corpus.label_fraction", Verdict.ERROR, "no sampled row renders as a conversation")]
    fraction = _fraction(r for _, r in renderings)
    verdict = Verdict.REVIEW if fraction < LABEL_FRACTION_FLOOR else Verdict.CLEAN
    total = sum(r.total for _, r in renderings)
    findings = [
        Finding(
            "corpus.label_fraction",
            verdict,
            f"label tokens are {fraction:.1%} of {total:,} rendered tokens over {len(renderings)} sampled rows",
            measured={"label_fraction": round(fraction, 4), "tokens": total, "rows": len(renderings)},
            action=prescribe("low-label-fraction") if verdict is Verdict.REVIEW else "",
        )
    ]
    key = context.spec.slice_key
    if key:
        findings.append(_label_fraction_by_slice(context, renderings, key))
    return findings


def _fraction(renderings) -> float:
    total = label = 0
    for rendering in renderings:
        total += rendering.total
        label += rendering.label
    return label / total if total else 0.0


def _label_fraction_by_slice(context: Context, renderings, key: str) -> Finding:
    """The label share within each value of the slice key; a slice under the floor asks for review, because an
    aggregate above it can hide one task family that trains almost nothing."""
    rows = context.train_rows
    unkeyed = sum(get_path(rows[i], key) is None for i, _ in renderings)
    if unkeyed:
        return Finding(
            "corpus.label_fraction",
            Verdict.INCOMPLETE,
            f"{unkeyed} of {len(renderings)} sampled rows lack the slice key `{key}`, so no per-slice share is measured",
            measured={"unkeyed": unkeyed},
        )
    slices: dict[str, list] = {}
    for index, rendering in renderings:
        slices.setdefault(str(get_path(rows[index], key)), []).append(rendering)
    shares = {name: round(_fraction(items), 4) for name, items in sorted(slices.items())}
    low = sorted(name for name, share in shares.items() if share < LABEL_FRACTION_FLOOR)
    return Finding(
        "corpus.label_fraction",
        Verdict.REVIEW if low else Verdict.CLEAN,
        f"label share by `{key}`: " + ", ".join(f"{name} {share:.1%}" for name, share in shares.items()),
        measured={"by_slice": shares, "rows_by_slice": {name: len(items) for name, items in sorted(slices.items())}},
        locations=[f"slice {name}" for name in low],
        action=prescribe("low-label-fraction") if low else "",
    )


@register_check("corpus.truncation")
def truncation(context: Context) -> list[Finding]:
    renderings = context.renderings
    if renderings is None:
        return [context.incomplete("corpus.truncation", "train", "tokenizer")]
    max_length = context.spec.max_length
    if not max_length:
        context.failures["max_length"] = "neither the spec nor the config sets max_length"
        return [context.incomplete("corpus.truncation", "max_length")]
    if not renderings:
        return [Finding("corpus.truncation", Verdict.ERROR, "no sampled row renders as a conversation")]
    lengths = sorted(r.total for _, r in renderings)
    over = [(i, r) for i, r in renderings if r.total > max_length]
    whole = [i for i, r in over if r.final_start is not None and r.final_start >= max_length]
    measured = {
        "max_length": max_length,
        "p50": int(statistics.median(lengths)),
        "p95": lengths[min(len(lengths) - 1, int(0.95 * len(lengths)))],
        "max": lengths[-1],
        "rows_over": len(over),
        "answers_lost_whole": len(whole),
        "rows": len(renderings),
    }
    if not over:
        return [
            Finding("corpus.truncation", Verdict.CLEAN, f"every sampled row fits in {max_length:,} tokens", measured)
        ]
    return [
        Finding(
            "corpus.truncation",
            Verdict.ERROR,
            f"{len(over)} of {len(renderings)} sampled rows exceed {max_length:,} tokens; in {len(whole)} the cut "
            "removes the whole answer, in the rest part of it",
            measured,
            locations=[f"train row {i}: {r.total:,} tokens" for i, r in over[:SHOWN]],
            action=prescribe("truncated-label"),
        )
    ]
