"""Checks that the eval measures something training did not show: no generating entity on both sides, no exact
prompt repeated, and no eval prompt held mostly inside a training one."""

from collections import Counter, defaultdict

from assay.actions import prescribe
from assay.analyzer import Context, register_check
from assay.corpus import get_path, prompt_text, shingles
from assay.verdict import Finding, Verdict

SHINGLE_WIDTH = 5
SHINGLE_KEEP_ONE_IN = 4
MIN_SHINGLES = 8
# A run that sits in this many training prompts is boilerplate (a site footer), not evidence of a shared page.
BOILERPLATE_DOCS = 50
SHOWN = 5


@register_check("split.entity")
def entity(context: Context) -> list[Finding]:
    key = context.spec.entity_key
    if not key:
        context.failures["entity_key"] = "the spec declares no entity_key to split on"
        return [context.incomplete("split.entity", "entity_key")]
    train, held = context.train_rows, context.eval_rows
    if train is None or held is None:
        return [context.incomplete("split.entity", "train", "eval")]
    missing = {name: sum(get_path(r, key) is None for r in rows) for name, rows in (("train", train), ("eval", held))}
    if any(missing.values()):
        return [
            Finding(
                "split.entity",
                Verdict.INCOMPLETE,
                f"rows lack `{key}` (train {missing['train']} of {len(train)}, eval {missing['eval']} of "
                f"{len(held)}), so disjointness on it cannot be shown",
                measured=missing,
                action="Carry the entity key on every row of both splits",
            )
        ]
    shared = sorted({str(get_path(r, key)) for r in train} & {str(get_path(r, key)) for r in held})
    if shared:
        return [
            Finding(
                "split.entity",
                Verdict.ERROR,
                f"{len(shared)} values of `{key}` appear in both train and eval",
                measured={"shared": len(shared)},
                locations=shared[:SHOWN],
                action=prescribe("split-leak"),
            )
        ]
    return [Finding("split.entity", Verdict.CLEAN, f"train and eval share no value of `{key}`")]


@register_check("split.overlap")
def overlap(context: Context) -> list[Finding]:
    train, held = context.train_rows, context.eval_rows
    if train is None or held is None:
        return [context.incomplete("split.overlap", "train", "eval")]
    train_text = [prompt_text(r).strip() for r in train]
    eval_text = [prompt_text(r).strip() for r in held]
    exact_index = {text: i for i, text in enumerate(train_text) if text}
    exact = [(j, exact_index[t]) for j, t in enumerate(eval_text) if t in exact_index]

    train_sets = [shingles(t, SHINGLE_WIDTH, SHINGLE_KEEP_ONE_IN) for t in train_text]
    postings: dict[int, list[int]] = defaultdict(list)
    for i, runs in enumerate(train_sets):
        for run in runs:
            postings[run].append(i)
    threshold = context.spec.near_duplicate_containment
    near, skipped = [], 0
    exact_rows = {j for j, _ in exact}
    for j, text in enumerate(eval_text):
        if j in exact_rows:
            continue
        runs = shingles(text, SHINGLE_WIDTH, SHINGLE_KEEP_ONE_IN)
        if len(runs) < MIN_SHINGLES:
            skipped += 1
            continue
        hits = Counter(
            i for run in runs if len(postings.get(run, ())) <= BOILERPLATE_DOCS for i in postings.get(run, ())
        )
        if not hits:
            continue
        i, shared = hits.most_common(1)[0]
        containment = shared / min(len(runs), max(1, len(train_sets[i])))
        if containment >= threshold:
            near.append((j, i, containment))

    measured = {"eval_rows": len(eval_text), "exact": len(exact), "near": len(near), "too_short": skipped}
    findings = []
    if exact or near:
        findings.append(
            Finding(
                "split.overlap",
                Verdict.ERROR,
                f"{len(exact)} eval prompts repeat a training prompt exactly and {len(near)} share at least "
                f"{threshold:.0%} of their word runs with one",
                measured,
                locations=[f"eval row {j} = train row {i}" for j, i in exact[:SHOWN]]
                + [f"eval row {j} ~ train row {i} ({c:.0%})" for j, i, c in near[:SHOWN]],
                action=prescribe("split-leak"),
            )
        )
    else:
        findings.append(
            Finding(
                "split.overlap",
                Verdict.CLEAN,
                "no eval prompt repeats or sits mostly inside a training one",
                measured,
            )
        )
    if skipped:
        findings.append(
            Finding(
                "split.overlap",
                Verdict.REVIEW,
                f"{skipped} eval prompts are too short for the near-duplicate test and were checked for exact repeats only",
                {"too_short": skipped},
            )
        )
    return findings
