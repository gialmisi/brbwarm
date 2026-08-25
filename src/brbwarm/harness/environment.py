"""Recording which libraries produced a result.

A result is only reproducible if it says what made it. Both libraries this study
depends on are installed from working copies that move.

Resolved without importing either library: the install metadata gives a source
directory for an editable install, or the commit outright for one installed from
git, and neither costs the seconds an import would.
"""

import json
import subprocess
from functools import lru_cache
from importlib.metadata import PackageNotFoundError, distribution
from pathlib import Path

# The libraries a result depends on, by distribution name.
TRACKED_PACKAGES = ("brbwarm", "desdeo", "desdeo-brb")

# How long to wait on git before giving up and recording nothing.
_GIT_TIMEOUT_SECONDS = 5


def _git(directory: Path, *arguments: str) -> str | None:
    """Run a git command in *directory*, or return None if it cannot be run."""
    try:
        completed = subprocess.run(
            ["git", "-C", str(directory), *arguments],
            capture_output=True,
            text=True,
            timeout=_GIT_TIMEOUT_SECONDS,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return completed.stdout.strip() if completed.returncode == 0 else None


def _commit_of(package: str) -> str | None:
    """Return the commit a package was installed from, if that is knowable.

    A checkout with uncommitted changes to tracked files is marked, since the
    commit alone would then be a claim the working copy does not support.
    """
    try:
        raw = distribution(package).read_text("direct_url.json")
    except (PackageNotFoundError, OSError):
        return None
    if not raw:
        return None

    record = json.loads(raw)
    committed = record.get("vcs_info", {}).get("commit_id")
    if committed:
        return str(committed)

    url = str(record.get("url", ""))
    if not url.startswith("file://"):
        return None
    directory = Path(url.removeprefix("file://"))
    revision = _git(directory, "rev-parse", "HEAD")
    if revision is None:
        return None
    modified = _git(directory, "status", "--porcelain", "--untracked-files=no")
    return f"{revision}-dirty" if modified else revision


def _version_of(package: str) -> str | None:
    """Return an installed package's version, or None if it is not installed."""
    try:
        return distribution(package).version
    except PackageNotFoundError:
        return None


@lru_cache(maxsize=1)
def library_provenance() -> dict[str, str | None]:
    """Return the version and commit of every library a result depends on.

    Cached: the answer cannot change while a process runs, and a subprocess per
    package per job would be wasted on a sweep of thousands.

    Returns:
        A ``{name}_version`` and ``{name}_commit`` entry per library, with
        hyphens in a name replaced by underscores. A commit is ``None`` when the
        install does not record one, and carries a ``-dirty`` suffix when the
        working copy has uncommitted changes to tracked files.
    """
    provenance: dict[str, str | None] = {}
    for package in TRACKED_PACKAGES:
        key = package.replace("-", "_")
        provenance[f"{key}_version"] = _version_of(package)
        provenance[f"{key}_commit"] = _commit_of(package)
    return provenance
