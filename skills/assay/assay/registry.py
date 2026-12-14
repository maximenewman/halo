"""The experiment registry, read from the pushed history: what is already known and what it cost to learn.

Nothing is stored beside Git. A commit joins the registry by carrying a `Config-Hash:` trailer (Agora's
`record --trailer` writes it); a result commit also names its record file with `Assay-Record:`. Every view is
rebuilt from `git log --all` on each call, as agora.py rebuilds its frontier."""

import json
import subprocess
import time
from dataclasses import dataclass, field
from pathlib import Path

from assay.canonical import Difference, Experiment, diff, distance
from assay.record import Record

_FIELD, _ROW = "\x1f", "\x1e"
_LOG_FORMAT = "%H%x1f%ct%x1f%s%x1f%(trailers:only,unfold)%x1e"
# A claim with no result after this long no longer blocks: the run died or was abandoned.
CLAIM_TTL_SECONDS = 48 * 3600


@dataclass
class Entry:
    commit: str
    time: int
    subject: str
    kind: str
    config_hash: str
    family_hash: str
    seed: int | None
    agent: str
    record_path: str
    record: Record | None = None

    @property
    def is_claim(self) -> bool:
        return self.kind == "wip"

    @property
    def is_admissible_result(self) -> bool:
        """A result whose record loaded and is evidence: an `incomplete` or `error` record vouches for nothing."""
        return not self.is_claim and self.record is not None and self.record.admissible

    def covers(self, seed: int | None) -> bool:
        """Whether this entry speaks for `seed`. A claim without a `Seed:` trailer claims every seed."""
        return self.seed is None or seed is None or self.seed == seed


@dataclass
class Neighbour:
    entry: Entry
    distance: float
    differences: list[Difference]


@dataclass
class Lookup:
    """`status` is `new`, `replication` (the hash has an admissible result under other seeds), `duplicate` (this
    hash and seed have an admissible result), or `in-flight` (an open claim covers this hash and seed). Results
    whose record is missing, `incomplete` or `error` count for nothing. A claim is open until a result for its
    seed follows it, or for `CLAIM_TTL_SECONDS`."""

    status: str
    config_hash: str
    family_hash: str
    exact: list[Entry] = field(default_factory=list)
    family: list[Entry] = field(default_factory=list)
    neighbours: list[Neighbour] = field(default_factory=list)


def _git(repo: Path, *args: str) -> str:
    return subprocess.run(["git", "-C", str(repo), *args], check=True, capture_output=True, text=True).stdout


def _trailers(block: str) -> dict[str, str]:
    out: dict[str, str] = {}
    for line in block.splitlines():
        key, sep, value = line.partition(":")
        if sep and key.strip():
            out.setdefault(key.strip().lower(), value.strip())
    return out


def read_entries(repo: Path) -> list[Entry]:
    """Every commit on every ref that carries a `Config-Hash:` trailer, oldest first, with its record loaded.

    A record path that does not resolve in its commit leaves `record` unset; `assay check` reports it."""
    entries = []
    for row in _git(repo, "log", "--all", "--reverse", f"--format={_LOG_FORMAT}").split(_ROW):
        parts = row.strip("\n").split(_FIELD)
        if len(parts) != 4:
            continue
        sha, committed, subject, block = parts
        trailers = _trailers(block)
        if "config-hash" not in trailers:
            continue
        seed = trailers.get("seed", "")
        entry = Entry(
            commit=sha,
            time=int(committed),
            subject=subject,
            kind=trailers.get("contribution", "").lower(),
            config_hash=trailers["config-hash"],
            family_hash=trailers.get("recipe-family", ""),
            seed=int(seed) if seed.lstrip("-").isdigit() else None,
            agent=trailers.get("agent", ""),
            record_path=trailers.get("assay-record", ""),
        )
        if entry.record_path:
            try:
                entry.record = Record.from_json(json.loads(_git(repo, "show", f"{sha}:{entry.record_path}")))
            except (subprocess.CalledProcessError, ValueError, TypeError, KeyError):
                entry.record = None
        entries.append(entry)
    return entries


def _open_claims(exact: list[Entry], now: float) -> list[Entry]:
    """Claims with no later result, admissible or not, for a seed they cover, and younger than the TTL."""
    return [
        claim
        for claim in exact
        if claim.is_claim
        and now - claim.time < CLAIM_TTL_SECONDS
        and not any(not e.is_claim and e.time >= claim.time and claim.covers(e.seed) for e in exact)
    ]


def lookup(
    experiment: Experiment, seed: int | None, entries: list[Entry], limit: int = 5, now: float | None = None
) -> Lookup:
    """Where this experiment stands against the registry, with its nearest recorded neighbours in its family."""
    config_hash, family_hash = experiment.config_hash, experiment.family_hash
    exact = [e for e in entries if e.config_hash == config_hash]
    results = [e for e in exact if e.is_admissible_result]
    claims = _open_claims(exact, time.time() if now is None else now)
    if seed is not None and any(e.seed == seed for e in results):
        status = "duplicate"
    elif any(claim.covers(seed) for claim in claims):
        status = "in-flight"
    elif results:
        status = "replication"
    else:
        status = "new"
    family = [e for e in entries if e.family_hash == family_hash and e.config_hash != config_hash]
    canonical = experiment.canonical()
    neighbours = []
    for entry in family:
        if not entry.is_admissible_result:
            continue
        differences = diff(canonical, entry.record.config)
        neighbours.append(Neighbour(entry, distance(differences, experiment.weights), differences))
    neighbours.sort(key=lambda n: (n.distance, -n.entry.time))
    return Lookup(status, config_hash, family_hash, exact, family, neighbours[:limit])


def problems(entries: list[Entry]) -> list[str]:
    """Registry rules the history breaks: a result with no loadable record, or one whose record names another hash."""
    found = []
    for entry in entries:
        if entry.is_claim:
            continue
        where = f"{entry.commit[:9]} ({entry.subject[:60]})"
        if not entry.record_path:
            found.append(f"{where}: a result with a Config-Hash names its record with an Assay-Record trailer")
        elif entry.record is None:
            found.append(f"{where}: {entry.record_path} is missing from the commit or is not a record")
        elif entry.record.config_hash != entry.config_hash:
            found.append(f"{where}: the trailer says {entry.config_hash}, the record {entry.record.config_hash}")
        elif entry.record.problems():
            found.append(f"{where}: " + "; ".join(entry.record.problems()))
    return found
