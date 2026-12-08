"""sr2-186 — run-id corpus identity excludes the publication root.

The Metric Contract's run id is ``<corpus-git-sha>+<sr2-git-sha>``: the
corpus part must be stable across everything a run itself publishes.
``run_id()`` consulted ``_dirty("evals/continuity")`` — the whole evals
tree, publication root included — so publishing a run under the default
root dirtied the very directory the corpus part hashes: the next
``run_id()`` flipped from HEAD to the tree hash of ``evals/continuity``.

Frozen contract (Diego, 2026-12-07, option (a)): measure dirtiness and
the tree hash over the corpus inputs only, excluding the publication
root ``evals/continuity/results/`` — not the whole ``evals/continuity``
tree, and not via gitignore.

The rows speak in terms of invariance and dependence: publishing under
``results/`` and editing non-corpus files must never move the run id or
its corpus part, while editing a corpus input must. What a *clean*
corpus tree's corpus part equals (HEAD vs. tree hash) is the
implementation's business — the tests pin it only where the frozen
sibling ``test_continuity_baseline.py`` R2 (clean single-HEAD checkout)
permits, and elsewhere assert stability and dependence instead of an
exact digest.

Each test builds a throwaway git repository mirroring the eval layout
(one corpus member file, one non-corpus file, one file under ``src/sr2``,
a committed file under ``results/``) and monkeypatches the runner's
``_PKG_DIR`` / ``_REPO_ROOT`` module globals, so nothing here touches the
real checkout, its committed run dir, or ``docs/``. Row x4 (existing
suite green, committed baseline untouched) is the orchestrator/G
mechanical check and is deliberately not authored here.
"""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

from evals.continuity import runner as crunner

_EVALS_DIR = "evals/continuity"
_RESULTS_DIR = f"{_EVALS_DIR}/results"


def _git(root: Path, *args: str) -> subprocess.CompletedProcess:
    return subprocess.run(["git", *args], cwd=root, capture_output=True,
                          text=True)


def _write(root: Path, relpath: str, text: str) -> None:
    path = root / relpath
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)


@pytest.fixture
def eval_repo(tmp_path, monkeypatch):
    """Throwaway git repository mirroring evals/continuity, runner rewired.

    Committed state: clean tree; one corpus member file (its content and
    name mirror the real ``pricing.json`` so name-based corpus-member
    implementations agree), one file outside the evals dir and one file
    under the publication root, each with content distinct from HEAD so
    each dirties the tree on its own.
    """
    root = tmp_path / "repo"
    root.mkdir()
    assert _git(root, "init", "-q").returncode == 0
    _git(root, "config", "user.email", "sr2-186@example.invalid")
    _git(root, "config", "user.name", "sr2-186 fixture")
    _write(root, f"{_EVALS_DIR}/pricing.json",
           '{\n  "usd_per_mtok_input": 3.0,\n'
           '  "usd_per_mtok_output": 15.0\n}\n')
    _write(root, "scratch.txt", "committed outside the evals tree\n")
    _write(root, "src/sr2/__init__.py", "# sr2\n")
    _write(root, f"{_RESULTS_DIR}/committed-run/metrics.json",
           '{"marker": "committed"}\n')
    assert _git(root, "add", "-A").returncode == 0
    assert _git(root, "commit", "-q", "-m", "fixture baseline").returncode == 0
    assert _git(root, "status", "--porcelain").stdout.strip() == ""

    monkeypatch.setattr(crunner, "_PKG_DIR", root / _EVALS_DIR)
    monkeypatch.setattr(crunner, "_REPO_ROOT", root)
    return root


def _head(root: Path) -> str:
    proc = _git(root, "rev-parse", "HEAD")
    assert proc.returncode == 0
    return proc.stdout.strip()


def _corpus_part(run_id: str) -> str:
    parts = run_id.split("+")
    assert len(parts) == 2, (
        f"run id {run_id!r} is not '<corpus-part>+<sr2-part>'")
    return parts[0]


def _corpus_edit_variant(tag: str) -> str:
    """Edited pricing.json content: still parses as JSON, includes (and
    so tolerates) both name-based and any-file corpus-membership readings."""
    return ('{\n  "usd_per_mtok_input": 3.0,\n'
            f'  "usd_per_mtok_output": 15.0,\n  "edit": "{tag}"\n}}\n')


def _published_run_dir(root: Path, name: str = "published-run") -> Path:
    """Untracked run dir under the publication root, as run_baseline leaves."""
    run_dir = root / _RESULTS_DIR / name
    run_dir.mkdir(parents=True)
    (run_dir / "metrics.json").write_text('{"observed": true}\n')
    (run_dir / "observations.jsonl").write_text(
        '{"scenario": "x"}\n{"scenario": "y"}\n')
    return run_dir


# ---------------------------------------------------------------------------
# x1 — a published run must not move the corpus part
# ---------------------------------------------------------------------------


def test_x1_run_id_stable_across_publish_to_results(eval_repo):
    """x1: the run id before an untracked run dir lands under results/
    equals the id after; the corpus part is unchanged despite results/
    now holding a run dir. No claim is made about either part's
    clean-tree value, or about the sr2 half."""
    assert _git(eval_repo, "status", "--porcelain").stdout.strip() == ""

    first = crunner.run_id()
    corpus_1 = _corpus_part(first)

    _published_run_dir(eval_repo)

    second = crunner.run_id()
    assert second == first, (
        "x1: run_id() must be identical before and after a run dir exists "
        f"under the publication root; got {first!r} then {second!r}")
    assert _corpus_part(second) == corpus_1, (
        "x1: corpus part must match the pre-publish id even though "
        "results/ now holds an untracked run dir")


def test_x1_dirty_worktree_publish_keeps_tree_hash_corpus_part(eval_repo):
    """x1: with the worktree already dirty outside the corpus (so the
    corpus part has already hashed away from HEAD), publishing under
    results/ must leave the corpus part stable: it is a function of the
    corpus inputs only, and no corpus input changes between the two
    calls. No exact digest is pinned — the clean-corpus value is the
    implementation's business (see test_x1_committed_baseline_run_dir_still_yields_head)."""
    _write(eval_repo, "src/sr2/__init__.py", "# sr2 edited\n")
    first = crunner.run_id()
    corpus_1 = _corpus_part(first)

    _published_run_dir(eval_repo)

    second = crunner.run_id()
    assert second == first, (
        "x1: with the tree already dirty outside the corpus, publishing "
        "under the publication root must leave run_id() identical; got "
        f"{first!r} then {second!r}")
    assert _corpus_part(second) == corpus_1, (
        "x1: the corpus part is stable across the publish and depends "
        "only on the corpus inputs, which are unchanged here")


def test_x1_committed_baseline_run_dir_still_yields_head(eval_repo):
    """x1: a file committed under results/ (as the baseline run dir is)
    likewise keeps the corpus part at HEAD."""
    assert _corpus_part(crunner.run_id()) == _head(eval_repo)


# ---------------------------------------------------------------------------
# x2 — corpus-input edits flip the corpus part; results/-only changes do not
# ---------------------------------------------------------------------------


def test_x2_corpus_input_edit_flips_corpus_part(eval_repo):
    """x2: a baseline id is captured on the clean fixture, then an edit
    to a corpus member (pricing.json) flips the corpus part; a later
    edit to a non-member file (scratch.txt) leaves it where it was. The
    effect is measured as the delta corpus_2 != corpus_1 — no
    precondition about what the clean baseline equals."""
    baseline = crunner.run_id()
    corpus_1 = _corpus_part(baseline)

    _write(eval_repo, f"{_EVALS_DIR}/pricing.json",
           _corpus_edit_variant("corpus"))
    corpus_2 = _corpus_part(crunner.run_id())
    assert corpus_2 != corpus_1, (
        "x2: editing a corpus member (pricing.json) must flip the "
        "corpus part")

    _write(eval_repo, "scratch.txt", "edited outside the evals tree\n")
    assert _corpus_part(crunner.run_id()) == corpus_2, (
        "x2: an edit outside evals/continuity must not move the corpus "
        "part again")


def test_x2_results_only_change_does_not_flip_corpus_part(eval_repo):
    """x2: invariance chain — clean tree, untracked run dir, edited
    tracked file under results/, second untracked run dir — every state
    returns the same run id as the clean-tree baseline."""
    first = crunner.run_id()

    _published_run_dir(eval_repo, name="aaaa-run")
    second = crunner.run_id()
    assert second == first, (
        "x2: an untracked run dir under results/ alone must not change "
        f"run_id(); got {first!r} then {second!r}")

    _write(eval_repo, f"{_RESULTS_DIR}/committed-run/metrics.json",
           '{"observed": "republished over committed"}\n')
    third = crunner.run_id()
    assert third == first, (
        "x2: editing a tracked file under results/ alone must not change "
        f"run_id(); got {first!r} then {third!r}")

    _published_run_dir(eval_repo, name="bbbb-run")
    assert crunner.run_id() == first, (
        "x2: further results/-only churn must keep the run id unchanged")


# ---------------------------------------------------------------------------
# x3 — _dirty("evals/continuity") excludes the publication root
# ---------------------------------------------------------------------------


def test_x3_dirty_evals_excludes_publication_root(eval_repo):
    """x3: results/-only churn leaves the evals-dir probe clean; corpus
    members are still probed."""
    assert crunner._dirty(_EVALS_DIR) is False, (
        "x3: the fixture starts clean")

    _published_run_dir(eval_repo)
    assert crunner._dirty(_EVALS_DIR) is False, (
        "x3: an untracked run dir under the publication root must not "
        "make the evals-dir dirtiness probe report dirty")

    _write(eval_repo, f"{_RESULTS_DIR}/committed-run/metrics.json",
           '{"observed": "republished over committed"}\n')
    assert crunner._dirty(_EVALS_DIR) is False, (
        "x3: modifying a tracked file under the publication root must not "
        "make the evals-dir dirtiness probe report dirty")

    _write(eval_repo, f"{_EVALS_DIR}/scenarios.py", "CORPUS = {'p': 2}\n")
    assert crunner._dirty(_EVALS_DIR) is True, (
        "x3: a corpus member edit must still make the evals-dir "
        "dirtiness probe report dirty")


def test_x3_dirty_scoped_to_the_given_path(eval_repo):
    """x3: the probe's verdict follows its argument — dirty inside
    evals/continuity leaves other scopes clean."""
    _write(eval_repo, f"{_EVALS_DIR}/pricing.json", '{"usd_per_mtok": 2}\n')

    assert crunner._dirty(_EVALS_DIR) is True, (
        "x3: a file inside evals/continuity must make "
        "_dirty('evals/continuity') report dirty")
    assert crunner._dirty("src/sr2") is False, (
        "x3: a change scoped inside evals/continuity must not report "
        "another path dirty")


def test_x3_dirty_publication_root_path_never_dirty(eval_repo):
    """x3: the publication root itself is clean under churn it alone sees."""
    _published_run_dir(eval_repo)
    _write(eval_repo, f"{_RESULTS_DIR}/committed-run/metrics.json",
           '{"observed": "republished over committed"}\n')
    assert crunner._dirty(_RESULTS_DIR) is False, (
        "x3: results/ is excluded from the dirtiness probe, so churn "
        "inside the publication root must not report dirty")
