"""Where a number came from: the commit a run launched from, and whether the checkout matched it."""

import subprocess
from pathlib import Path

SHOWN = 20


def _git(repo: Path, *args: str) -> str:
    return subprocess.run(["git", "-C", str(repo), *args], check=True, capture_output=True, text=True).stdout


def git_provenance(repo: Path, own: Path) -> dict:
    """`git_commit` is HEAD of `repo`; `git_dirty` is true when a tracked file differs from it or an untracked file
    sits under `own`, the harness's directory, since then the commit does not hold the code that ran.
    `dirty_paths` names up to `SHOWN` of them."""
    commit = _git(repo, "rev-parse", "HEAD").strip()
    tracked = _git(repo, "status", "--porcelain", "--untracked-files=no").splitlines()
    untracked = _git(repo, "status", "--porcelain", "--untracked-files=all", "--", str(own)).splitlines()
    paths = sorted({line[3:] for line in tracked + untracked if line.strip()})
    return {"git_commit": commit, "git_dirty": bool(paths), "dirty_paths": paths[:SHOWN]}
