"""The no-GPU launch gate: every registered check runs over one spec, and the most severe finding is the verdict.

A check is a function of the `Context` that returns findings. One that cannot finish returns `incomplete`, never
`clean`, and `incomplete` blocks a launch as `error` does. A task keeps its own checks beside it and names the
files under the spec's `plugins`."""

import importlib.util
import traceback
from collections.abc import Callable
from dataclasses import dataclass, field
from functools import cached_property

from assay import HARNESS_VERSION
from assay.adapters import get_adapter
from assay.corpus import data_sha, messages_of, read_rows
from assay.spec import Spec
from assay.tokens import Rendering, TokenCounter, load_token_counter
from assay.verdict import Finding, Verdict, overall

Check = Callable[["Context"], list[Finding]]

checks: dict[str, Check] = {}


def register_check(name: str) -> Callable[[Check], Check]:
    def add(function: Check) -> Check:
        if name in checks:
            raise ValueError(f"check {name!r} is registered twice")
        checks[name] = function
        return function

    return add


@dataclass
class Context:
    """The spec and what checks read from it, each loaded once. A load that fails records why, and the checks that
    need it report `incomplete` with that reason."""

    spec: Spec
    token_counter: TokenCounter | None = None
    failures: dict[str, str] = field(default_factory=dict)

    @cached_property
    def train_rows(self) -> list[dict] | None:
        return self._rows("train")

    @cached_property
    def eval_rows(self) -> list[dict] | None:
        return self._rows("eval")

    def _rows(self, split: str) -> list[dict] | None:
        path = getattr(self.spec, split)
        if path is None:
            self.failures[split] = f"the spec names no {split} file"
            return None
        try:
            return read_rows(path)
        except (OSError, ValueError) as error:
            self.failures[split] = str(error)
            return None

    @cached_property
    def counter(self) -> TokenCounter | None:
        if self.token_counter is not None:
            return self.token_counter
        if not self.spec.tokenizer:
            self.failures["tokenizer"] = "the spec names no tokenizer"
            return None
        try:
            options = get_adapter(self.spec.adapter).render_options(self.spec.config, self.spec.path.parent)
            return load_token_counter(self.spec.tokenizer, options)
        except Exception as error:  # a missing package, a gated repo or no network all leave counts unmeasured
            self.failures["tokenizer"] = f"{type(error).__name__}: {error}"
            return None

    def sample(self, rows: list[dict]) -> list[tuple[int, dict]]:
        """At most `spec.sample` rows, evenly spaced, with their row numbers."""
        step = max(1, len(rows) // max(1, self.spec.sample))
        return [(index, rows[index]) for index in range(0, len(rows), step)][: self.spec.sample]

    @cached_property
    def renderings(self) -> list[tuple[int, Rendering]] | None:
        """Token renderings of the sampled training conversations; None when there is no counter or no rows."""
        if self.train_rows is None or self.counter is None:
            return None
        out = []
        try:
            for index, row in self.sample(self.train_rows):
                messages = messages_of(row)
                if messages is not None:
                    out.append((index, self.counter.render(messages, row)))
        except ImportError as error:  # a template renderer the tokenizer needs (jinja2) is not installed
            self.failures["tokenizer"] = f"{type(error).__name__}: {error}"
            return None
        return out

    def incomplete(self, check: str, *needs: str) -> Finding:
        failed = [need for need in needs if need in self.failures] or list(needs)
        reasons = "; ".join(f"{need}: {self.failures.get(need, 'unavailable')}" for need in failed)
        return Finding(check, Verdict.INCOMPLETE, f"could not run ({reasons})")


@dataclass
class Report:
    """The analyzer's verdict over one spec. `data_sha` keys it, so a data-only result has a registry key even when
    no training config exists yet."""

    verdict: Verdict
    findings: list[Finding]
    data_sha: str = ""
    tokenizer: str = ""
    harness_version: str = HARNESS_VERSION

    def to_json(self) -> dict:
        return {
            "verdict": self.verdict.label,
            "data_sha": self.data_sha,
            "tokenizer": self.tokenizer,
            "harness_version": self.harness_version,
            "findings": [f.to_json() for f in self.findings],
        }


def load_plugins(spec: Spec) -> None:
    for path in spec.plugins:
        module_spec = importlib.util.spec_from_file_location(f"assay_plugin_{path.stem}", path)
        if module_spec is None or module_spec.loader is None:
            raise ValueError(f"plugin {path} is not a Python file")
        module_spec.loader.exec_module(importlib.util.module_from_spec(module_spec))


def analyze(context: Context, only: set[str] | None = None) -> Report:
    """Runs every registered check (or those named in `only`). A check that raises is an `error` finding that
    carries the traceback's last line, so one broken check never hides the others."""
    findings: list[Finding] = []
    for name, function in checks.items():
        if only and name not in only:
            continue
        try:
            findings.extend(function(context))
        except Exception as error:
            last = traceback.format_exception_only(type(error), error)[-1].strip()
            findings.append(Finding(name, Verdict.ERROR, f"the check itself failed: {last}"))
    files = [path for path in (context.spec.train, context.spec.eval) if path is not None and path.exists()]
    sha = data_sha(files) if files else ""
    return Report(overall(findings), findings, data_sha=sha, tokenizer=context.spec.tokenizer)
