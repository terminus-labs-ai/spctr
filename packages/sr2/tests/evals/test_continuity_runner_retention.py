"""obsidian-vq2k (sr2-91 follow-up) — run_baseline retention safety.

`run_baseline()` cleans the pinned default results tree of superseded run
dirs; the committed (Git-tracked) published run dir must never be deleted
by a local re-run under a different run id, and nothing may be deleted
when the tracked-paths probe fails (Git absent / not a repository).

The tests monkeypatch ``_tracked_result_dirs`` — the Git probe — rather
than running git inside ``tmp_path``. A real ``run_baseline`` execution
drives the actual retention loop against the default root, so the
consumer is never tested through a fake-shaped seam. The current run's
id is computed before the new run dir exists (the id hashes the corpus
tree, so it is stable only while the tree is unchanged).

WARNING: these tests drive the real default results root
(``evals/continuity/results``) — they create and delete untracked run
dirs in their own worktree's checkout. They must NOT run concurrently
with anything else (another pytest, a ``run_baseline`` run, or a human)
inside the same worktree: a concurrent process could create or remove
run dirs mid-test, and the teardowns remove exactly the dirs they made
but the retention loop under test removes by mtime order, so a
concurrent untracked dir could be deleted out from under it. The
sr2-187 publication-root test below likewise runs a real default-root
``run_baseline`` here and removes its own run dir in teardown.

The keep-both ruling reconciling retention with the publication root's
gitignore (sr2-182 tracked-protection vs sr2-187 gitignore), and the
recorded decision that an explicit ``output_root`` skips retention
entirely, live in ``packages/sr2/docs/evals/continuity-baseline.md``
("Publication-root reconciliation (spctr-12)").
"""

from __future__ import annotations

import logging
import os
import shutil
import subprocess
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from evals.continuity import runner as crunner

REPO_ROOT = Path(__file__).resolve().parents[2]
RESULTS_ROOT = REPO_ROOT / "evals" / "continuity" / "results"
TRACKED_PUBLISHED_DIR = RESULTS_ROOT / (
    "632a16c6f04533b8afec389c569d5515c3256794"
    "+87e75fcb838af14ef35a3a8cbc1d9c5e3f1f286617007163a7e311043e837712"
)

# Two untracked stale run dirs, ordered by mtime (A older than B).
_STALE_A = ("aaaa0000aaaa0000aaaa0000aaaa0000aaaa0000"
            "+b1110000b1110000b1110000b1110000b1110000")
_STALE_B = ("cccc0000cccc0000cccc0000cccc0000cccc0000"
            "+d2220000d2220000d2220000d2220000d2220000")

_ONE_WEEK = timedelta(weeks=1)


def _git(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run(["git", *args], cwd=REPO_ROOT, capture_output=True)


def _make_stale_dir(name: str, age: timedelta) -> Path:
    """Create an untracked stale run dir under the default results root."""
    d = RESULTS_ROOT / name
    d.mkdir(parents=True)
    shutil.copyfile(TRACKED_PUBLISHED_DIR / "metrics.json", d / "metrics.json")
    (d / "observations.jsonl").write_text("")
    ts = (datetime.now(tz=timezone.utc) - age).timestamp()
    os.utime(d, (ts, ts))
    return d


@pytest.fixture
def tracked_probe(monkeypatch):
    """Pin the tracked-paths probe to a faithful copy of the real set.

    Verifies the real probe agrees on the committed published dir (so the
    fake is a true stand-in for this worktree), then replaces it with a
    frozen copy of what the real probe reports — every Git-tracked dir
    under the results root, nested bakeoff ``arms/<arm>/<run-id>/`` dirs
    included (sr2-182 n7). The retention tests therefore never depend on
    the repo's incidental tracked state EXCEPT what the real probe agrees
    on, asserted first; a fake narrower than the real set would let the
    real ``run_baseline`` rmtree committed nested publications and dirty
    the byte-compare and porcelain rows downstream.
    """
    assert TRACKED_PUBLISHED_DIR.is_dir(), (
        "the committed published run dir must exist in this worktree")
    real = crunner._tracked_result_dirs(RESULTS_ROOT)
    assert real is not None and TRACKED_PUBLISHED_DIR in real, (
        f"committed published dir {TRACKED_PUBLISHED_DIR.name!r} "
        "must appear in git ls-files of the results root")
    monkeypatch.setattr(
        crunner, "_tracked_result_dirs", lambda root: set(real))
    yield TRACKED_PUBLISHED_DIR


@pytest.fixture
def stale_dirs():
    """Two untracked stale run dirs; removed again in teardown."""
    stale_a = _make_stale_dir(_STALE_A, _ONE_WEEK)
    stale_b = _make_stale_dir(_STALE_B, _ONE_WEEK / 2)
    try:
        yield stale_a, stale_b
    finally:
        for d in (stale_a, stale_b):
            if d.exists():
                shutil.rmtree(d)


def test_run_baseline_removes_only_untracked_stale_dirs(
        tracked_probe, stale_dirs):
    """AC1: one tracked dir + two untracked stale dirs — the retention
    loop removes only the untracked ones; the tracked dir and its
    artifacts survive."""
    stale_a, stale_b = stale_dirs
    current = RESULTS_ROOT / crunner.run_id()  # before the run dir exists

    run_dir = crunner.run_baseline()
    try:
        assert Path(run_dir) == current, (
            f"AC1: run_baseline must publish to the default root under "
            f"run_id(); got {Path(run_dir)!r}, expected {current!r}")
        assert not stale_a.exists(), (
            "AC1: untracked stale dir A must be removed")
        assert not stale_b.exists(), (
            "AC1: untracked stale dir B must be removed")
        assert TRACKED_PUBLISHED_DIR.is_dir(), (
            "AC1: the Git-tracked published run dir must survive a re-run")
        for fname in ("metrics.json", "observations.jsonl"):
            assert (TRACKED_PUBLISHED_DIR / fname).is_file(), (
                f"AC1: tracked artifact {fname!r} missing after a re-run")
    finally:
        shutil.rmtree(run_dir)


def test_run_baseline_probe_failure_removes_nothing_and_warns(
        tracked_probe, stale_dirs, monkeypatch, caplog):
    """AC1: when the tracked-paths probe fails (Git absent), nothing is
    removed and a warning is logged."""
    stale_a, stale_b = stale_dirs
    current = RESULTS_ROOT / crunner.run_id()  # before the run dir exists

    def _probe_absent(root: Path):
        raise OSError("git: command not found")

    monkeypatch.setattr(crunner, "_tracked_result_dirs", _probe_absent)
    try:
        with caplog.at_level(logging.WARNING,
                             logger="evals.continuity.runner"):
            crunner.run_baseline()
    finally:
        if current.exists():
            shutil.rmtree(current)

    assert stale_a.exists(), "AC1: probe failure must not remove stale dir A"
    assert stale_b.exists(), "AC1: probe failure must not remove stale dir B"
    assert TRACKED_PUBLISHED_DIR.is_dir(), (
        "AC1: probe failure must not remove the tracked dir")
    warnings = [r for r in caplog.records if r.levelno == logging.WARNING]
    assert warnings, "AC1: a warning must be logged when the probe fails"
    assert any("git" in r.getMessage().lower()
               or "tracked" in r.getMessage().lower() for r in warnings), (
        "AC1: the warning must name the tracked-paths probe that failed; "
        f"got {[r.getMessage() for r in warnings]!r}")


def test_tracked_result_dirs_helper_shape():
    """The helper reports the committed published run dir as tracked
    (first path component of each listed file, resolved under the root),
    excludes untracked run-dir names, and returns None outside a
    repository (delete-nothing contract)."""
    tracked = crunner._tracked_result_dirs(RESULTS_ROOT)
    assert tracked is not None, (
        "the results root must sit inside a git repository")
    assert TRACKED_PUBLISHED_DIR in tracked
    assert (RESULTS_ROOT / _STALE_A) not in tracked
    assert (RESULTS_ROOT / _STALE_B) not in tracked
    # Every reported dir is at or below the results root: the protection
    # set covers the nested bakeoff publication dirs (``arms/<arm>/<run-id>``
    # and their parents, sr2-182 n7) in addition to the top-level ones.
    for d in tracked:
        assert RESULTS_ROOT in d.parents or d == RESULTS_ROOT
    assert (RESULTS_ROOT / "arms" / "baseline"
            / "c18ba7a1ed3c770e9f90c4ada59d368986f76b55634e74603ea120aa236fcaa4"
            "+964d32bdd9ad5f60ad9fc97a1bd0b0e7e03cb000") in tracked, (
        "the nested per-arm bakeoff run dir must be protected (a retention "
        "loop must never rmtree a committed publication subtree)")
    # Outside any repository: unknown, not "nothing tracked".
    outside = Path("/proc")
    assert subprocess.run(
        ["git", "-C", str(outside), "rev-parse", "--is-inside-work-tree"],
        capture_output=True).returncode != 0, (
        f"probe sandbox {outside} unexpectedly inside a repository")
    assert crunner._tracked_result_dirs(outside) is None


def test_committed_results_unchanged_by_branch():
    """AC2: the committed published run's bytes match HEAD exactly (the
    branch must not alter them). Paths are converted to repo-root
    relative before the HEAD lookup.

    Every committed file under the results root — including the nested
    ``arms/`` bakeoff publication — is byte-compared against HEAD: the
    retention loop in ``run_baseline`` now protects every Git-tracked dir
    (including nested ones, sr2-182 n7), so a local re-run cannot delete
    or alter any committed publication artifact."""
    proc = _git("ls-files", "-z", "--", "evals/continuity/results")
    assert proc.returncode == 0
    committed = [n.decode() for n in proc.stdout.split(b"\0") if n]
    assert committed, "the published run dir must be Git-tracked"
    for rel in committed:
        at_root = (REPO_ROOT / rel).resolve().relative_to(
            _repo_toplevel()).as_posix()
        blob = _git("cat-file", "blob", f"HEAD:{at_root}")
        assert blob.returncode == 0, f"AC2: {at_root!r} missing from HEAD"
        assert (REPO_ROOT / rel).read_bytes() == blob.stdout, (
            f"AC2: worktree bytes of {rel!r} diverge from HEAD")


def _repo_toplevel() -> Path:
    proc = _git("rev-parse", "--show-toplevel")
    assert proc.returncode == 0
    return Path(proc.stdout.decode().strip())


def _results_prefix() -> str:
    """The results root's repo-root-relative prefix, ``""`` at the root.

    Mirrors the probe's own call: ``rev-parse --show-prefix`` from the
    results root; the output already ends in ``/`` (or is empty at the
    root itself)."""
    proc = _git("-C", str(RESULTS_ROOT), "rev-parse", "--show-prefix")
    assert proc.returncode == 0, (
        f"results root {RESULTS_ROOT} unexpectedly outside a repository")
    return proc.stdout.decode().strip()


def test_tracked_result_dirs_maps_repo_root_relative_listing(
        monkeypatch):
    """AC1: an exported absolute ``GIT_DIR`` makes the probe list
    repo-root-relative names for the whole repository; the helper must
    still report exactly the committed published dir under the results
    root (the base code mapped the repo's first components, e.g.
    ``<root>/.github``, so the published dir was missing and eligible
    for deletion). The listing is simulated as the probe sees it."""
    prefix = _results_prefix()
    # The listing is repo-root-relative (poisoned GIT_DIR view):
    # paths under *root* are ``<prefix><run-dir>/<file>``, other
    # repo paths are unrelated. The arm publication's nested tracked
    # file (``<prefix>arms/<arm>/<run-id>/metrics.json``) joins the
    # simulated listing so the nested-protection branch is exercised in
    # this poisoned view too (sr2-182 n7).
    arms_dir = ("arms/baseline/"
                "c18ba7a1ed3c770e9f90c4ada59d368986f76b55634e74603ea120aa236fcaa4"
                "+964d32bdd9ad5f60ad9fc97a1bd0b0e7e03cb000/metrics.json")
    published_rel = (
        f"{prefix}{TRACKED_PUBLISHED_DIR.name}/metrics.json\0"
        f"{prefix}{TRACKED_PUBLISHED_DIR.name}/observations.jsonl\0"
        f"{prefix}{arms_dir}\0"
    )
    listing = (published_rel
               + ".github/workflows/ci.yml\0.gitignore\0")

    def _fake_run(cmd, *a, **kw):
        import types

        if "ls-files" in cmd:
            return types.SimpleNamespace(returncode=0, stdout=listing)
        if "--show-prefix" in cmd:
            # The poisoned view reports the repo root.
            return types.SimpleNamespace(returncode=0, stdout="")
        if "--is-inside-work-tree" in cmd:
            return types.SimpleNamespace(returncode=0, stdout="true")
        return types.SimpleNamespace(returncode=0, stdout="")

    monkeypatch.setattr(crunner.subprocess, "run", _fake_run)
    tracked = crunner._tracked_result_dirs(RESULTS_ROOT)
    assert tracked is not None, (
        "AC1: the probe must not bail out on a poisoned GIT_DIR view")
    assert TRACKED_PUBLISHED_DIR in tracked, (
        "AC1: the committed published dir must survive a "
        "repo-root-relative listing; the helper would hand the caller "
        f"a set lacking it and the retention loop would rmtree it; "
        f"got {tracked!r}")
    for d in tracked:
        assert RESULTS_ROOT in d.parents, (
            f"AC1: every reported dir must sit at or below the results "
            f"root; got {d!r}")
    assert (RESULTS_ROOT / "packages") not in tracked
    assert (RESULTS_ROOT / ".github") not in tracked


def test_tracked_result_dirs_hostile_git_dir_env(monkeypatch):
    """AC1 (real environment): with ``GIT_DIR`` exported to this
    worktree's absolute git dir, the real probe must either report the
    committed published dir with every dir under the results root, or
    refuse the view and return None (delete nothing). It must never
    return a set that lacks the published dir while still containing
    dirs the retention loop would treat as the tracked set."""
    git_dir = _repo_toplevel() / ".git"
    monkeypatch.setenv("GIT_DIR", str(git_dir))
    monkeypatch.delenv("GIT_WORK_TREE", raising=False)
    tracked = crunner._tracked_result_dirs(RESULTS_ROOT)
    assert tracked is None or (
        TRACKED_PUBLISHED_DIR in tracked
        and all(RESULTS_ROOT in d.parents for d in tracked)), (
        "AC1: under an exported absolute GIT_DIR the helper must either "
        "report the published dir (every dir under the results root, "
        "nested publication dirs included) or return None; "
        f"got {tracked!r}")


def test_publication_root_ignored_keeps_porcelain_clean():
    """sr2-187: a real default-root ``run_baseline`` publishes a new run
    dir under the tracked results root; while the root holds a tracked
    sibling, Git lists each new untracked run dir individually
    (``?? <run-dir>/``), which dirties whole-tree porcelain cleanliness
    gates. The publication root is therefore gitignored (option (a)):
    the run dir is still published on disk — invisibility comes from
    the ignore rule, not removal — and scoped porcelain over the root
    prints nothing."""
    current = RESULTS_ROOT / crunner.run_id()  # before the run dir exists
    try:
        run_dir = crunner.run_baseline()
        assert Path(run_dir) == current, (
            f"the run must publish to the default root under run_id(); "
            f"got {Path(run_dir)!r}, expected {current!r}")
        assert run_dir.is_dir(), (
            "the run dir must exist on disk — invisibility must come "
            "from the ignore rule, not removal")
        assert (run_dir / "observations.jsonl").is_file(), (
            "the run dir must contain observations.jsonl (publication "
            "happened and was not deleted)")
        porcelain = _git("status", "--porcelain",
                         "--", "evals/continuity/results")
        assert porcelain.returncode == 0
        assert porcelain.stdout.decode().strip() == "", (
            "a default-root run must not dirty whole-tree porcelain "
            f"gates over the publication root; got {porcelain.stdout!r}")
        check_ignore = _git("check-ignore", "-q", str(run_dir))
        assert check_ignore.returncode == 0, (
            "the created run dir must be covered by the publication "
            "root's ignore rule (mechanism: gitignore, sr2-187 option "
            "(a))")
    finally:
        if current.exists():
            shutil.rmtree(current)


def test_run_baseline_explicit_root_skips_retention_entirely(tmp_path):
    """spctr-12 AC2 (pinned contract: skip): a ``run_baseline(output_root=
    ...)`` run prunes nothing under the explicit root.

    The root is seeded inside a scratch Git repo (``git init`` under
    tmp_path) with one committed publication-style run dir plus
    stale-looking untracked sibling dirs older than
    ``_PUBLISHED_RUN_RETENTION`` semantics would evict at the default
    root. After the explicit-root run, BOTH the tracked sibling AND the
    untracked stale siblings survive: their survival is what pins
    "retention is skipped for non-default roots" rather than "the run
    removed nothing for some other reason" or "tracked-protection ran
    here". The pinned default-root contract (protect tracked, evict
    untracked stale) is the other test in this module; the ruling to
    keep the skip is recorded in
    ``packages/sr2/docs/evals/continuity-baseline.md``.
    """
    if shutil.which("git") is None:
        pytest.skip("git not installed; cannot seed the scratch repo")
    root = tmp_path / "explicit-results-root"
    root.mkdir()

    # Committed publication-style sibling, HEAD-aged so it does not even
    # look stale.
    tracked_dir = root / crunner.run_id()
    tracked_dir.mkdir()
    shutil.copyfile(TRACKED_PUBLISHED_DIR / "metrics.json",
                    tracked_dir / "metrics.json")
    (tracked_dir / "observations.jsonl").write_text("")
    # Id-independent scratch repo: empty global/system config files, and
    # per-command identity via -c (git 2.47 has no init --config-dir).
    cfg = tmp_path / "empty-git-config"
    cfg.write_text("")

    def _git_at(*args: str) -> subprocess.CompletedProcess:
        env = {**os.environ,
               "GIT_CONFIG_GLOBAL": str(cfg),
               "GIT_CONFIG_SYSTEM": str(cfg)}
        return subprocess.run(["git", *args], cwd=root,
                              capture_output=True, env=env)

    init = _git_at("init", "-q", ".")
    assert init.returncode == 0, init.stderr.decode()
    add = _git_at("add", "-A", "--", tracked_dir.name)
    assert add.returncode == 0, add.stderr.decode()
    commit = _git_at("-c", "user.name=spctr-12 seed",
                     "-c", "user.email=spctr-12@example.invalid",
                     "-c", "commit.gpgsign=false",
                     "commit", "-q", "-m", "seed published run dir")
    assert commit.returncode == 0, commit.stderr.decode()

    # Untracked stale siblings, older than eviction would tolerate, plus
    # one file entry to pin that nothing under the root is pruned.
    stale = root / "stale-untracked-sibling"
    stale.mkdir()
    (stale / "metrics.json").write_text("{}\n")
    stray = root / "stray-file.txt"
    stray.write_text("keep me\n")
    old = (datetime.now(tz=timezone.utc) - 4 * _ONE_WEEK).timestamp()
    for p in (stale, stale / "metrics.json", stray):
        os.utime(p, (old, old))

    # Precondition: the tracked dir is really Git-tracked in the scratch
    # repo, so the test would fail if protection — not the skip — were
    # what saved it from a retention pass pointed at this root.
    ls = _git_at("ls-files", "--", tracked_dir.name)
    assert ls.returncode == 0 and ls.stdout.decode().split(), (
        "spctr-12 AC2: the scratch repo must track the publication dir")

    default_before = sorted(
        d.name for d in RESULTS_ROOT.iterdir() if d.is_dir())
    assert TRACKED_PUBLISHED_DIR.is_dir()

    run_dir = crunner.run_baseline(output_root=root)
    try:
        assert Path(run_dir).parent.resolve() == root.resolve(), (
            "spctr-12 AC2: run_baseline(output_root=...) must publish "
            f"under the explicit root; got {run_dir!r}")
        assert (Path(run_dir) / "metrics.json").is_file(), (
            "spctr-12 AC2: the explicit-root run must still publish")
        assert tracked_dir.is_dir(), (
            "spctr-12 AC2: the Git-tracked sibling under the explicit "
            "root must survive the run")
        for fname in ("metrics.json", "observations.jsonl"):
            assert (tracked_dir / fname).is_file(), (
                f"spctr-12 AC2: tracked sibling artifact {fname!r} "
                "missing after the explicit-root run")
        assert stale.is_dir() and (stale / "metrics.json").is_file(), (
            "spctr-12 AC2: untracked stale siblings must survive too — "
            "retention is skipped for non-default roots; caller-owned "
            "trees are never pruned by the eval runner")
        assert stray.is_file(), (
            "spctr-12 AC2: nothing under an explicit root is pruned")
    finally:
        shutil.rmtree(run_dir, ignore_errors=True)

    # The pinned default root keeps the other half of the contract: its
    # tracked publication dir survives untouched across the whole test.
    assert TRACKED_PUBLISHED_DIR.is_dir(), (
        "spctr-12 AC2: the default root's tracked published dir must be "
        "untouched by an explicit-root run")
    default_after = sorted(
        d.name for d in RESULTS_ROOT.iterdir() if d.is_dir())
    assert default_after == default_before, (
        "spctr-12 AC2: an explicit-root run must not add or remove any "
        f"dir under the default root; before={default_before!r}, "
        f"after={default_after!r}")
