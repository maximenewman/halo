"""The four verdicts every check and every record carries, and the finding a check reports."""

import enum
from dataclasses import dataclass, field


class Verdict(enum.IntEnum):
    """Ordered by severity, so the verdict of many findings is their maximum.

    `incomplete` means a check could not finish. It is never read as a pass: a record or a launch that
    carries it is evidence for nothing."""

    CLEAN = 0
    REVIEW = 1
    INCOMPLETE = 2
    ERROR = 3

    @classmethod
    def parse(cls, text: str) -> "Verdict":
        try:
            return cls[text.upper()]
        except KeyError:
            raise ValueError(f"unknown verdict {text!r}; one of {', '.join(v.label for v in cls)}") from None

    @property
    def label(self) -> str:
        return self.name.lower()

    @property
    def blocks_launch(self) -> bool:
        return self >= Verdict.INCOMPLETE


@dataclass
class Finding:
    """One localized observation: which check, how severe, what it measured and where."""

    check: str
    verdict: Verdict
    message: str
    measured: dict = field(default_factory=dict)
    locations: list[str] = field(default_factory=list)
    action: str = ""

    def to_json(self) -> dict:
        out = {"check": self.check, "verdict": self.verdict.label, "message": self.message}
        if self.measured:
            out["measured"] = self.measured
        if self.locations:
            out["locations"] = self.locations
        if self.action:
            out["action"] = self.action
        return out


def overall(findings: list[Finding]) -> Verdict:
    """The most severe verdict among the findings; clean when there are none."""
    return max((finding.verdict for finding in findings), default=Verdict.CLEAN)
