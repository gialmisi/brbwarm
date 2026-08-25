"""Recording which libraries produced a result."""

import json
import re
import subprocess

import pytest

from brbwarm.harness.environment import (
    TRACKED_PACKAGES,
    _commit_of,
    _version_of,
    library_provenance,
)

COMMIT = re.compile(r"^[0-9a-f]{40}(-dirty)?$")


def _repository(tmp_path, name="checkout"):
    """Return a git repository with one commit in it."""
    directory = tmp_path / name
    directory.mkdir()
    subprocess.run(["git", "init", "-q"], cwd=directory, check=True)
    subprocess.run(["git", "config", "user.email", "t@example.com"], cwd=directory, check=True)
    subprocess.run(["git", "config", "user.name", "t"], cwd=directory, check=True)
    (directory / "a.txt").write_text("one", encoding="utf-8")
    subprocess.run(["git", "add", "-A"], cwd=directory, check=True)
    subprocess.run(["git", "commit", "-qm", "first"], cwd=directory, check=True)
    return directory


class _Distribution:
    """Stands in for install metadata, which is all the resolver reads."""

    def __init__(self, version="1.2.3", direct_url=None):
        self.version = version
        self._direct_url = direct_url

    def read_text(self, name):
        return self._direct_url if name == "direct_url.json" else None


def _patch(monkeypatch, distribution):
    monkeypatch.setattr("brbwarm.harness.environment.distribution", lambda _name: distribution)


def test_every_library_is_reported():
    provenance = library_provenance()
    for package in TRACKED_PACKAGES:
        key = package.replace("-", "_")
        assert f"{key}_version" in provenance
        assert f"{key}_commit" in provenance


def test_the_libraries_this_study_depends_on_are_installed():
    provenance = library_provenance()
    assert provenance["desdeo_version"]
    assert provenance["desdeo_brb_version"]
    assert provenance["brbwarm_version"]


def test_a_reported_commit_is_a_commit():
    for key, value in library_provenance().items():
        if key.endswith("_commit") and value is not None:
            assert COMMIT.match(value), f"{key} is not a commit: {value}"


def test_the_answer_is_cached():
    """A subprocess per package per job would be wasted on a sweep of thousands."""
    assert library_provenance() is library_provenance()


def test_a_commit_is_taken_straight_from_a_git_install(monkeypatch):
    """Pip records it, so nothing needs to be asked of git."""
    _patch(
        monkeypatch,
        _Distribution(
            direct_url=json.dumps(
                {"url": "https://example.com/x.git", "vcs_info": {"commit_id": "a" * 40}}
            )
        ),
    )
    assert _commit_of("anything") == "a" * 40


def test_a_commit_is_read_from_the_checkout_of_an_editable_install(monkeypatch, tmp_path):
    directory = _repository(tmp_path)
    _patch(
        monkeypatch,
        _Distribution(
            direct_url=json.dumps({"url": f"file://{directory}", "dir_info": {"editable": True}})
        ),
    )
    resolved = _commit_of("anything")
    assert resolved is not None
    assert COMMIT.match(resolved)
    assert not resolved.endswith("-dirty")


def test_an_edited_checkout_is_marked(monkeypatch, tmp_path):
    """A commit alone would be a claim the working copy does not support."""
    directory = _repository(tmp_path)
    (directory / "a.txt").write_text("changed", encoding="utf-8")
    _patch(
        monkeypatch,
        _Distribution(
            direct_url=json.dumps({"url": f"file://{directory}", "dir_info": {"editable": True}})
        ),
    )
    assert _commit_of("anything").endswith("-dirty")


def test_an_untracked_file_is_not_an_edit(monkeypatch, tmp_path):
    """Scratch files sitting in a checkout say nothing about what it builds."""
    directory = _repository(tmp_path)
    (directory / "scratch.txt").write_text("ignore me", encoding="utf-8")
    _patch(
        monkeypatch,
        _Distribution(
            direct_url=json.dumps({"url": f"file://{directory}", "dir_info": {"editable": True}})
        ),
    )
    assert not _commit_of("anything").endswith("-dirty")


def test_a_directory_that_is_not_a_repository_reports_nothing(monkeypatch, tmp_path):
    _patch(
        monkeypatch,
        _Distribution(direct_url=json.dumps({"url": f"file://{tmp_path}"})),
    )
    assert _commit_of("anything") is None


@pytest.mark.parametrize("direct_url", [None, "", json.dumps({})])
def test_an_install_recording_no_source_reports_nothing(monkeypatch, direct_url):
    """A wheel from an index carries no commit, and that is not an error."""
    _patch(monkeypatch, _Distribution(direct_url=direct_url))
    assert _commit_of("anything") is None


def test_a_package_that_is_not_installed_reports_nothing(monkeypatch):
    from importlib.metadata import PackageNotFoundError

    def absent(_name):
        raise PackageNotFoundError

    monkeypatch.setattr("brbwarm.harness.environment.distribution", absent)
    assert _commit_of("anything") is None
    assert _version_of("anything") is None
