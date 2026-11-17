import subprocess

import pytest

from p4.freeze import NotFrozenError, assert_frozen
from p4.provenance import sha256_file


def _git(repo, *args):
    subprocess.run(["git", "-C", str(repo), *args], check=True, capture_output=True)


@pytest.fixture
def repo(tmp_path):
    _git(tmp_path, "init", "-q")
    _git(tmp_path, "config", "user.email", "t@t")
    _git(tmp_path, "config", "user.name", "t")
    (tmp_path / "prereg").mkdir()
    note = tmp_path / "prereg" / "preregistration_note.md"
    note.write_text("note v1\n")
    (tmp_path / "prereg" / "NOTE_SHA256").write_text(sha256_file(note))
    _git(tmp_path, "add", ".")
    _git(tmp_path, "commit", "-qm", "init")
    return tmp_path


def test_blocks_without_tag(repo):
    with pytest.raises(NotFrozenError):
        assert_frozen(repo)


def test_passes_when_frozen(repo):
    _git(repo, "tag", "prereg-v1.0")
    assert assert_frozen(repo)


def test_blocks_if_note_edited(repo):
    _git(repo, "tag", "prereg-v1.0")
    (repo / "prereg" / "preregistration_note.md").write_text("edited after freeze\n")
    with pytest.raises(NotFrozenError):
        assert_frozen(repo)


def test_blocks_if_plan_edited(repo):
    plan = repo / "prereg" / "analysis_plan.md"
    plan.write_text("plan v1\n")
    (repo / "prereg" / "PLAN_SHA256").write_text(sha256_file(plan))
    _git(repo, "add", "."); _git(repo, "commit", "-qm", "plan")
    _git(repo, "tag", "prereg-v1.0")
    assert assert_frozen(repo)
    plan.write_text("edited\n")
    with pytest.raises(NotFrozenError):
        assert_frozen(repo)


def test_real_repo_is_frozen():
    import pathlib
    root = pathlib.Path(__file__).resolve().parents[1]
    if subprocess.run(["git", "-C", str(root), "tag", "--list", "prereg-v1.0"], capture_output=True, text=True).stdout.strip() != "prereg-v1.0":
        pytest.skip("not tagged yet")
    assert assert_frozen(root)
