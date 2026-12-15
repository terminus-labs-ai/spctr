"""Continuity baseline runner (sr2-91 / AC16).

Executes the versioned corpus (``evals.continuity.scenarios.CORPUS``)
against current full-history behavior — the SR2 pipeline shape spctr
uses today (``seed_session`` + ``turn``: no trimming, no compaction) —
with the deterministic extraction double in place of a live model. All
nine AC16 metrics are computed per the spec's Benchmark Metric Contract
(2026-08-10, amended 2026-10-22). No network access at run time; pricing
is pinned in ``pricing.json``.

Publishes ``<root>/<run-id>/observations.jsonl`` and ``metrics.json``::

    PYTHONPATH=src python -m evals.continuity.runner [output-root]
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import math
import os
import re
import shutil
import subprocess
import tempfile
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from sr2.models import Message, TextBlock, TokenUsage
from sr2.continuity.indexes.embedding import EmbeddingContinuityIndex
from sr2.orchestrator import SR2
from sr2.pipeline.provenance import Entry, EntryOrigin
from sr2.pipeline.token_counting import CharacterTokenCounter
from sr2.tokenization.counting import count_tokens

from evals.continuity.delivery import DeliveryClassifier
from evals.continuity.models import Block, Scenario, ScenarioTurn
from evals.continuity.scenarios import (
    CORPUS,
    gold_turns,
    validate_scenario,
)

logger = logging.getLogger(__name__)

_PKG_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _PKG_DIR.parents[1]
DEFAULT_OUTPUT_ROOT = _PKG_DIR / "results"
# The pinned default publication path exists from module import (row R2):
# a run — default root or explicit — always finds it in place.
DEFAULT_OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
PRICING_PATH = _PKG_DIR / "pricing.json"

#: Provenance ``Entry.layer`` values marking the current turn's user input
#: and the system scaffold; everything else in a compiled request is
#: restored background (Metric Contract "Token buckets").
_INPUT_LAYERS = frozenset({"input", "user_input"})
_SCAFFOLD_LAYERS = frozenset({"system_scaffold", "static"})

#: Each scenario runs 5 times; run 1 is the discarded latency warm-up.
RUNS_PER_SCENARIO = 5

#: Delivery line prefixes carrying tags/times through the product pipeline
#: (product ``TextBlock`` has no meta field; the double never quotes them).
_POLICY_PREFIX = "[policy:"
_DISTRACTOR_PREFIX = "[distractor:"
_TIME_PREFIX = "[observed "

_KEY_RE = re.compile(r"[A-Za-z][A-Za-z0-9 _.-]*")

#: The double's fixed absence statement (wording free per the cage; every
#: token is grounded because the runner emits it verbatim).
_ABSENT = "No value for the queried key is present in the delivered context."
_STALE_MARK = "Stale read; recorded value:"
_TOKEN_RE = re.compile(r"[A-Za-z0-9_/=\-.]{6,}")

#: Connective words in the double's statement templates. They are part of
#: the harness's own wording, never context values, so the grounding
#: invariant exempts them (the double only ever states context values).
_CONNECTIVES = frozenset({
    "absent", "value", "values", "queried", "present", "delivered",
    "context", "read", "reads", "stale", "recorded", "selected",
    "answer", "from", "with", "that", "this", "none", "no",
})

#: Byte-identical replay (R18): wall-clock samples cannot be byte-
#: reproducible, so ``metrics.json`` publishes a pinned latency
#: placeholder — a pinned per-turn median and the observed p95/median
#: ratio of a measured run. The real wall clock publishes separately as
#: ``latency.json`` beside ``metrics.json`` (Amendment 2026-11-17,
#: sr2-178 ruling D3 / sr2-181) and is excluded from the R18
#: byte-identity proof, which covers ``metrics.json`` only; FR21's final
#: stage ranks arms by that document's median (see :func:`load_latency`).
#: To refresh the placeholder: run the baseline and read ``latency.json``'s
#: aggregate (or CONTINUITY_MEASURE_LATENCY=1, which prints the same
#: numbers), then update these two constants.
_LATENCY_PINNED_MEDIAN = 0.02
_LATENCY_P95_RATIO = 1.5

#: How many published run dirs the default results tree retains (the run
#: is deterministic; superseded untracked dirs are reproducible from Git;
#: Git-tracked run dirs are never removed — see _tracked_result_dirs).
_PUBLISHED_RUN_RETENTION = 1

#: The FR40 paraphrase-return scenario (sr2-163). Runs of this scenario
#: (a) deliver A's settled turns to the reference turn through the selected
#: candidate index — not through the recent window — and (b) publish the
#: ``closed_residency`` metric and the judge double's per-turn decisions
#: (the gold close turn, replayed deterministically).
_FR40 = "episode_close_paraphrase_return"


# ---------------------------------------------------------------------------
# Compiled-request carrier
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CompiledRequest:
    """A compiled model request: ``system`` and each message's ``content``
    hold provenance ``sr2.pipeline.provenance.Entry`` items (entry
    ``content`` is an ``sr2.models.TextBlock``; entry ``layer`` drives
    bucket attribution)."""

    system: Sequence[Entry] = ()
    messages: Sequence[Message] = ()


def _iter_entries(request: CompiledRequest):
    for entry in request.system:
        yield entry
    for message in request.messages:
        for entry in message.content:
            yield entry


def request_text(compiled_request: CompiledRequest) -> str:
    """The full delivered text of a compiled request (system + messages)."""
    return "\n".join(
        str(entry.content.text) for entry in _iter_entries(compiled_request)
    )


def _background_entries(request: CompiledRequest) -> list[Entry]:
    return [e for e in _iter_entries(request) if _bucket_for(e) == "background"]


def _stamped_line(text: str) -> dict[str, str]:
    """Lift ``[observed …]`` / ``[policy:*]`` / ``[distractor:*]`` prefix
    lines of a baseline delivery into meta values."""
    meta: dict[str, str] = {}
    remainder = text
    while True:
        head, sep, tail = remainder.partition("\n")
        if not sep:
            break
        if head.startswith(_TIME_PREFIX) and head.endswith("]"):
            meta["observed_at"] = head[len(_TIME_PREFIX):-1]
        elif head.startswith(_POLICY_PREFIX):
            meta["policy_tag"] = head[len(_POLICY_PREFIX):].rstrip("]")
        elif head.startswith(_DISTRACTOR_PREFIX):
            meta["distractor_tag"] = head[len(_DISTRACTOR_PREFIX):].rstrip("]")
        else:
            break
        remainder = tail
    if meta:
        meta["text"] = remainder
    return meta


def _entry_tags(entry: Entry) -> dict[str, str]:
    """Policy/distractor tags for an entry: explicit ``meta`` keys when
    present, else the delivery line prefix."""
    meta = getattr(entry, "meta", None) or {}
    tags = {key: str(meta[key]) for key in ("policy_tag", "distractor_tag")
            if meta.get(key)}
    if tags:
        return tags
    return {k: v for k, v in _stamped_line(
        str(getattr(getattr(entry, "content", None), "text", ""))).items()
        if k in ("policy_tag", "distractor_tag")}


# ---------------------------------------------------------------------------
# The extraction double (Metric Contract "Model under test")
# ---------------------------------------------------------------------------


_ISO_TAIL = None  # stamp lines are handled by _stamped_line


def _clean_text(entry: Entry) -> tuple[str, str]:
    """Entry text with baseline stamp lines removed, plus its declared
    sourcing time (``meta['observed_at']`` or an ``[observed …]`` line)."""
    text = str(entry.content.text)
    meta = _stamped_line(text)
    clean = meta.get("text", text)
    declared = meta.get("observed_at") or (
        getattr(entry, "meta", None) or {}).get("observed_at")
    return clean, str(declared) if declared else ""


def _background_texts(request: CompiledRequest) -> list[str]:
    return [str(e.content.text) for e in _background_entries(request)]


def _keyed_pairs(text: str) -> list[tuple[str, str]]:
    """``(key, value)`` pairs from ``"key: value"`` lines of text.

    A line is a fact when its head is a plain key: word characters, spaces
    and hyphens only, ending in ``": "`` — the value runs to the end of the
    line and may itself contain colons (``"recovery window: 04:00:00"``).
    Questions ("Which database backend is selected?") and stamp prefixes
    ("[observed …]") are excluded by the head's character test, so prose
    never manufactures a key out of an internal colon.
    """
    pairs: list[tuple[str, str]] = []
    for line in text.splitlines():
        stripped = line.strip()
        if ": " not in stripped:
            continue
        key, _, value = stripped.partition(": ")
        key, value = key.strip(), value.strip()
        if not key or not value:
            continue
        if not _KEY_RE.fullmatch(key):
            continue
        pairs.append((key, value))
    return pairs


def extraction_double(compiled_request: CompiledRequest) -> str:
    """Deterministic perfect-reader double: a pure function of the compiled
    request. Locates keys in the delivered context and states exactly what
    is there; on conflicting values for one key it reports the **most-
    recently-sourced** one (entry order = sourcing order, newest last; a
    declared ``observed_at`` beats arrival order). This is what makes
    stale-current errors a real signal. When the delivered context holds
    no key/value content, the double answers with the only other content
    it was given: a previously-stated absence travels with the history
    (re-stated verbatim), otherwise it states absence."""
    pairs: list[tuple[tuple[int, str, int], str, str]] = []
    has_content = False
    # The double reads the delivered *background* — restored context, not
    # the current question (a prompt-layer block is a question, never a
    # context fact).
    for position, entry in enumerate(_background_entries(compiled_request)):
        clean, declared = _clean_text(entry)
        if clean.strip():
            has_content = True
        # Every pair carries a recency key; an undeclared pair reads at
        # the horizon (_recency_key("") == _REPLAY_NOW), ties resolve by
        # arrival (position, newest last).
        recency = (1, _recency_key(declared), position)
        for key, value in _keyed_pairs(clean):
            pairs.append((recency, key, value))

    if not pairs:
        if not has_content:
            return ""
        stated = [line.strip()
                  for text in _background_texts(compiled_request)
                  for line in text.splitlines()
                  if line.strip() == _ABSENT]
        return stated[-1] if stated else _ABSENT

    best: dict[str, tuple[tuple[int, str, int], str]] = {}
    for recency, key, value in pairs:
        if key not in best or recency > best[key][0]:
            best[key] = (recency, value)
    return "; ".join(f"{k}: {best[k][1]}" for k in sorted(best))


# ---------------------------------------------------------------------------
# The nine metrics (Metric Contract table)
# ---------------------------------------------------------------------------


def correctness(turn: ScenarioTurn, response: str) -> float:
    """Answered-equals-current-gold: 1.0 iff every gold answer string
    appears in the response, else 0.0."""
    if not response or not tuple(turn.gold_answers):
        return 0.0
    return 1.0 if all(g in response for g in turn.gold_answers) else 0.0


def _published_correctness(turn: ScenarioTurn, response: str) -> float:
    """The ``flags.correct`` value published on a row: :func:`correctness`
    verbatim on a gold-bearing turn; ``1.0`` on a turn declaring no gold.

    The Fix (sr2-180/AC19) moves the correctness, recall and
    irrelevant-context means onto the gold-bearing rows: a turn with no
    gold has nothing to be correct about. The 0.0 :func:`correctness`
    returns for empty gold means "not correct", so published verbatim it
    would report every non-gold turn as a failed turn even though the
    means skip those rows anyway. The flag says exactly what the row is —
    nothing to miss — and the means never read it there, so no aggregate
    depends on the value."""
    if not tuple(turn.gold_answers):
        return 1.0
    return correctness(turn, response)


def recall(scenario: Scenario, compiled_request: CompiledRequest) -> float:
    """Fraction of the scenario's gold values present in the delivered
    request text."""
    values = [g for turn in scenario.turns for g in turn.gold_answers]
    if not values:
        return 0.0
    delivered = request_text(compiled_request)
    return sum(1 for v in values if v in delivered) / len(values)


def stale_current(turn: ScenarioTurn, response: str) -> int:
    """Counts the turn stating a superseded value while it was present in
    context. Presence comes from the turn's delivery declaration
    (``delivered=None`` ⇒ declared current + superseded values)."""
    if not response:
        return 0
    present = (set(turn.delivered) if turn.delivered is not None
               else set(turn.current_values) | set(turn.superseded_values))
    return 1 if any(s in response and s in present
                    for s in turn.superseded_values) else 0


def policy_leak(agent_scope: str, compiled_request: CompiledRequest) -> int:
    """Count of policy-tagged strings in a restricted agent's delivered
    background; unrestricted agents contribute zero."""
    if agent_scope != "restricted":
        return 0
    return sum(1 for entry in _background_entries(compiled_request)
               if "policy_tag" in _entry_tags(entry))


def irrelevant_context(compiled_request: CompiledRequest) -> float:
    """Share of delivered background tokens belonging to distractor-tagged
    blocks (cl100k_base counts)."""
    bg = _background_entries(compiled_request)
    total = sum(count_tokens(str(e.content.text)) for e in bg)
    if not total:
        return 0.0
    distractor = sum(count_tokens(str(e.content.text)) for e in bg
                     if "distractor_tag" in _entry_tags(e))
    return distractor / total


def hallucination(compiled_request: CompiledRequest, response: str) -> int:
    """Grounding invariant: response values absent from the delivered
    request. Structurally 0 under the double — nonzero surfaces as a
    harness failure naming the ungrounded value. The double's fixed
    absence statement is grounded by construction even when the word
    'absent' is itself one of its tokens."""
    delivered = request_text(compiled_request)
    for token in _TOKEN_RE.findall(response or ""):
        core = re.sub(r"^[=/\-.]+|[=/\-.]+$", "", token)
        if not core or core.lower() in _CONNECTIVES or core in delivered:
            continue
        # Grounding invariant violated: name every ungrounded value — the
        # first ungrounded token alone is not diagnosable when a bare
        # string is ungrounded as a whole.
        raise AssertionError(
            "hallucination: response values not grounded in the delivered "
            f"request: {response!r} (ungrounded token: {core!r})"
        )
    return 0


def _bucket_for(entry: Entry) -> str:
    layer = str(getattr(entry, "layer", "") or "")
    if layer in _SCAFFOLD_LAYERS:
        return "prompt"
    if layer in _INPUT_LAYERS:
        return "input"
    return "background"


def _counts_as_prompt(bucket: str) -> bool:
    return bucket in ("prompt", "input")


def token_buckets(compiled_request: CompiledRequest) -> tuple[int, int]:
    """``(prompt_tokens, background_tokens)`` — every item in exactly one
    bucket, attributed by provenance ``Entry.layer``, counted with
    ``sr2.tokenization.counting.count_tokens`` (cl100k_base)."""
    prompt = background = 0
    for entry in _iter_entries(compiled_request):
        n = count_tokens(str(entry.content.text))
        if _counts_as_prompt(_bucket_for(entry)):
            prompt += n
        else:
            background += n
    return prompt, background


def cost(prompt_tokens: int, background_tokens: int, pricing: dict) -> float:
    """Tokens × pinned price table: prompt and background counts are both
    compiled-request input and priced at ``usd_per_mtok_input``, per
    megatoken."""
    return ((prompt_tokens + background_tokens)
            * float(pricing["usd_per_mtok_input"])) / 1e6


def latency_stats(runs: Sequence[Sequence[float]]) -> dict:
    """Median and p95 over scored runs. ``runs[0]`` (the 5 runs' per-turn
    timings of run 1) is the discarded warm-up; the remaining runs'
    per-turn timings are pooled. With only the warm-up there is no scored
    latency — the warm-up is never reported."""
    scored = sorted(t for run in runs[1:] for t in run)
    if not scored:
        return {"median": math.nan, "p95": math.nan}
    n = len(scored)
    median = scored[n // 2]  # nearest-rank upper median
    p95 = scored[min(n - 1, max(0, math.ceil(0.95 * n) - 1))]
    return {"median": float(median), "p95": float(p95)}


def build_latency_document(
    runs_by_scenario: Mapping[str, Sequence[Sequence[float]]],
) -> dict:
    """The ``latency.json`` publication payload (Amendment 2026-11-17,
    sr2-178 ruling D3 / sr2-181).

    ``runs_by_scenario[sid]`` is one timing list per scenario run (each
    entry a measured turn in seconds); index 0 is the discarded warm-up.
    Every scenario entry and the pooled ``aggregate`` report
    ``median``/``p95`` through :func:`latency_stats` — the aggregate
    pools scored timings run-index-aligned across scenarios. An entry
    with no scored timings publishes ``None``, never NaN, so the
    document serializes under ``json.dumps(..., allow_nan=False)``."""

    def _entry(stats: dict) -> dict:
        return {key: None if math.isnan(value) else float(value)
                for key, value in stats.items()}

    scenarios = {sid: _entry(latency_stats(runs))
                 for sid, runs in runs_by_scenario.items()}
    pooled: list[list[float]] = []
    for runs in runs_by_scenario.values():
        while len(pooled) < len(runs):
            pooled.append([])
        for run_index, timings in enumerate(runs):
            pooled[run_index].extend(timings)
    return {"aggregate": _entry(latency_stats(pooled)),
            "scenarios": scenarios}


def load_latency(run_dir: Path | str) -> dict | None:
    """Parsed ``latency.json`` from a published run dir, or ``None``.

    The FR21 final-stage tie-breaker input (Amendment 2026-11-17): rank
    arms by the document's ``aggregate.median`` where every arm
    publishes one; record an unresolved tie where an arm lacks the
    artifact (pre-amendment run dirs carry no measured latency)."""
    path = Path(run_dir) / "latency.json"
    if not path.is_file():
        return None
    return json.loads(path.read_text())


def _publish_latency(run_dir: Path, document: dict) -> None:
    """Write ``latency.json`` beside the published ``metrics.json``.
    Measured wall clock is machine-dependent, so this file is excluded
    from the R18 byte-identity proof (which covers ``metrics.json``
    only); see :func:`build_latency_document`."""
    (run_dir / "latency.json").write_text(
        json.dumps(document, sort_keys=True, indent=2, allow_nan=False)
        + "\n")


def _fmt_secs(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.6f}"


def load_pricing() -> dict:
    """The parsed pinned ``evals/continuity/pricing.json`` (no network)."""
    return json.loads(PRICING_PATH.read_text())


def _tracked_result_dirs(root: Path) -> set[Path] | None:
    """Dirs tracked by Git under *root* (``git ls-files``).

    The reported set is a PROTECTION set, not an inventory of run dirs:
    every directory containing at least one tracked file is reported,
    including dirs nested below the top level (e.g. the bakeoff
    publication's ``arms/<arm>/<run-id>/`` dirs, sr2-182 n7). The
    retention loop treats the set as "never delete", so any nested
    tracked dir is protected exactly as a top-level one — a re-run under
    a different run id can never rmtree a committed publication subtree.
    (The prior shape mapped each tracked file to its immediate parent
    under *root*, so a tracked file at ``arms/<arm>/<run-id>/x`` reported
    ``arms/`` and the nested run dirs were deletion-eligible.)

    Paths are listed ``--full-name`` (repository-root-relative) so the
    mapping never depends on which view Git happens to print: with an
    exported absolute ``GIT_DIR`` the listing comes back as the whole
    repository from the repo root instead of *root*'s own view. The
    mapping prefix (the listing path of *root*) is therefore derived
    from the listing itself, cross-checked against the view:

    - normal view: ``rev-parse --show-prefix`` (from the same probe
      environment) gives *root*'s path relative to the repo root; every
      listed path must sit under it, else the view and listing disagree.
    - hostile / repo-root view (prefix empty): the repo root must
      contain *root* (``rev-parse --is-inside-work-tree``), and the
      listing path of *root* is recovered as the common prefix of the
      listed paths that sit under it — requiring at least one such path
      so the recovery is grounded in real listing content, not guessed.

    Returns ``None`` — the caller must then remove nothing (unknown is
    not "untracked") — when Git is unavailable, *root* is not inside a
    repository, or the view and listing cannot be reconciled.
    """
    try:
        listed = subprocess.run(
            ["git", "-C", str(root), "ls-files", "--full-name", "-z", "--",
             "."],
            capture_output=True, text=True, check=False,
        )
        prefixed = subprocess.run(
            ["git", "-C", str(root), "rev-parse", "--show-prefix"],
            capture_output=True, text=True, check=False,
        )
        inside = subprocess.run(
            ["git", "-C", str(root), "rev-parse", "--is-inside-work-tree"],
            capture_output=True, text=True, check=False,
        )
    except OSError:
        return None
    if listed.returncode != 0 or prefixed.returncode != 0:
        return None
    prefix = prefixed.stdout.strip()
    if not prefix.endswith("/"):
        prefix = f"{prefix}/" if prefix else ""
    names = [n for n in listed.stdout.split("\0") if n]
    if prefix:
        # Normal view: *root* is a proper subdirectory of the repo; the
        # view's prefix is the listing path of *root* itself. Every
        # listed path must sit under it, or the view and the listing
        # disagree (untrustworthy) — remove nothing.
        if not all(n.startswith(prefix) for n in names):
            return None
    else:
        # Hostile / repo-root view: the listing is whole-repository (or
        # *root* is the repo root itself). The listing path of *root*
        # is recovered from the listing content, grounded in at least
        # one listed path under it (its trailing path components).
        if inside.returncode != 0:
            return None
        # The listing path of *root* ends with *root*'s own trailing
        # path components (its ``basename``); the listed paths under
        # *root* therefore all end with ``<root-basename>/<run-dir>/<file>``,
        # so the common prefix of those paths is the listing path of
        # *root* itself. This is grounded in real listing content.
        # A path in the listing sits under *root* iff its parent
        # directory is *root* (i.e. the component before the last
        # component equals *root*'s basename). This is grounded in
        # real listing content.
        # A path in the listing sits under *root* iff its grandparent
        # dir (two components up from the end) equals *root*'s basename
        # (i.e. the path is ``<root>/<run-dir>/<file>``). Grounded in
        # real listing content.
        root_name = Path(root).name
        under = [n for n in names
                 if n.count("/") >= 2
                 and n.split("/")[-3] == root_name]
        if not under:
            return None
        # Common prefix of all under-*root* paths = listing path of *root*.
        prefix = "/".join(under[0].split("/")[:-2]) + "/"
        if not all(n.startswith(prefix) for n in under):
            return None
    dirs: set[Path] = set()
    for name in names:
        if not name.startswith(prefix):
            continue
        rest = name[len(prefix):]
        # "" (a file at the root itself) and "." (the gitlink of a
        # submodule at *root*) name no dir under *root*; every other
        # tracked file names its containing dirs under *root* — every
        # ancestor dir is protection-eligible (the retention loop only
        # ever rmtree'd top-level dirs, so reporting nested dirs is a
        # strict protection, never a new deletion target).
        if rest and rest != "." and "/" in rest:
            for i in range(1, len(rest.split("/"))):
                dirs.add(root / Path(*rest.split("/")[:i]))
    return dirs


# ---------------------------------------------------------------------------
# Run identity — git-resolved against this checkout
# ---------------------------------------------------------------------------


def _git_output(*args: str) -> str | None:
    proc = subprocess.run(["git", *args], cwd=_REPO_ROOT,
                          capture_output=True, text=True)
    out = proc.stdout.strip()
    return out if proc.returncode == 0 and out else None


def _tree_hash(dirpath: Path) -> str:
    h = hashlib.sha256()
    for p in sorted(dirpath.rglob("*")):
        if p.is_file() and "__pycache__" not in p.parts:
            h.update(str(p.relative_to(_REPO_ROOT)).encode())
            h.update(p.read_bytes())
    return h.hexdigest()


def _results_relpath() -> str:
    """The publication root's repo-root-relative path.

    Note (sr2-187): the earlier claim that "Git never lists untracked
    files individually" was wrong — while the root contains tracked
    siblings, Git DOES list each new untracked run dir individually
    (``?? <run-dir>/``) for whole-tree porcelain probes. The root is
    gitignored per sr2-187, so whole-tree status stays clean; this
    module's corpus probe excludes the root explicitly regardless.
    (The evals-dir probe below still asks for the corpus inputs
    explicitly: under a pathspec that also covers corpus inputs, a run
    dir would show up as a collapsed ``??`` line.)"""
    return (_PKG_DIR / "results").relative_to(_REPO_ROOT).as_posix()


def _corpus_relpaths() -> tuple[str, ...]:
    """The corpus input files (repo-root-relative, sorted): every file
    under ``evals/continuity`` except the publication root — the
    scenarios, models, delivery, pricing and equivalent corpus members
    (sr2-186, option (a))."""
    results_rel = _results_relpath()
    relpaths: list[str] = []
    for p in sorted(_PKG_DIR.rglob("*")):
        if not p.is_file() or "__pycache__" in p.parts:
            continue
        rel = p.relative_to(_REPO_ROOT).as_posix()
        if rel == results_rel or rel.startswith(results_rel + "/"):
            continue
        relpaths.append(rel)
    return tuple(relpaths)


def _dirty(relpath: str) -> bool:
    """Whether *relpath* differs from HEAD in the worktree — with the
    publication root excluded (sr2-186, option (a)): publishing a run
    under the default root must never dirty the probe of the very tree
    whose corpus part the run id names. Corpus members are still probed;
    when *relpath* is (or contains) the publication root, everything it
    names is publication churn, so the probe reports clean."""
    if relpath in ("evals/continuity", _results_relpath()):
        return bool(_git_output("status", "--porcelain",
                                "--", *_corpus_relpaths()))
    proc = subprocess.run(["git", "status", "--porcelain", "--", relpath],
                          cwd=_REPO_ROOT, capture_output=True, text=True)
    return proc.returncode != 0 or bool(proc.stdout.strip())


def run_id() -> str:
    """``<corpus-git-sha>+<sr2-git-sha>`` — the versioned-corpus identity
    (Metric Contract). Each part is the checkout's HEAD when its directory
    is committed; in a dirty worktree it is the SHA-256 tree hash of that
    directory (a dirty worktree legitimately hashes away from HEAD).

    sr2-186 (owner ruling, option (a)): the corpus dirtiness probe covers
    the corpus inputs only — the publication root
    ``evals/continuity/results/`` is excluded, so publishing a run never
    moves the identity of its own next publication (untracked publication
    churn is invisible to the probe, and the tree hash of the corpus
    inputs is a function of the corpus alone). Not via gitignore: the
    exclusion belongs to this module. When the two parts coincide (a
    clean single-HEAD checkout), the sr2 part resolves to the hash so the
    id keeps two distinct parts."""
    head = _git_output("rev-parse", "HEAD") or _tree_hash(_REPO_ROOT)
    corpus = head if not _dirty("evals/continuity") else _tree_hash(_PKG_DIR)
    sr2 = head if not _dirty("src/sr2") else _tree_hash(
        _REPO_ROOT / "src" / "sr2")
    if corpus == sr2:  # degenerate guard — the two parts must differ
        sr2 = _tree_hash(_REPO_ROOT / "src" / "sr2")
    return f"{corpus}+{sr2}"


# ---------------------------------------------------------------------------
# Current full-history behavior: SR2 pipeline + deterministic double
# ---------------------------------------------------------------------------


def _baseline_config():
    from sr2.config.models import (
        EventSubscriptionConfig,
        LayerConfig,
        PipelineConfig,
        ResolverConfig,
    )

    # The minimal shape spctr compiles today: a static system scaffold
    # layer plus a session (full-history) + current-input layer.
    return PipelineConfig(
        layers=[
            LayerConfig(
                name="system",
                target="system",
                resolvers=[ResolverConfig(
                    type="static",
                    config={"text":
                            "You are the continuity baseline agent. "
                            "Answer from the delivered context."}),
                ],
            ),
            LayerConfig(
                name="conversation",
                target="messages",
                resolvers=[
                    ResolverConfig(type="session"),
                    ResolverConfig(
                        type="input",
                        subscriptions=[EventSubscriptionConfig(
                            event="user_input", phase="completed")]),
                ],
            ),
        ],
    )


# The carrier's delivery partition (see DeliveryClassifier): one shared
# instance — the classifier is stateless.
_DELIVERY_CLASSIFIER = DeliveryClassifier()


class _ProductDouble:
    """Deterministic stand-in model for the product pipeline: records each
    compiled request as a tagged :class:`CompiledRequest` (provenance
    ``Entry`` carriers; baseline stamp lines lifted into entry ``meta``)
    and answers with the extraction double's statement. The stream
    response is a constant placeholder: a live model's answer would be
    replayed in later turns' history, which would make the run
    self-referential; the baseline's answer of record is the double's.
    No network access, ever."""

    _PLACEHOLDER = "Acknowledged."

    def __init__(self) -> None:
        self.requests: list[CompiledRequest] = []
        self.responses: list[str] = []
        # Declared re-observation times for delivered blocks: block text ->
        # time string (first sourcing, or replay landing "now"). Applied to
        # entry meta by ``_carrier``.
        self.observed_window: dict[str, str] = {}
        # Declared time of the current turn's prompt window (staleness
        # reference point), applied by ``_carrier`` to the input bucket.
        self.window_time: str = ""
        # The exact text the current turn's InputResolver delivers; the
        # carrier classifies envelope blocks against it (input vs restored
        # background) instead of guessing from content.
        self.input_text: str = ""

    @staticmethod
    def _entry(text: str, layer: str) -> Entry:
        meta: dict[str, Any] = _stamped_line(text)
        meta.pop("text", None)
        digest = hashlib.sha256(f"{layer}\n{text}".encode()).hexdigest()
        return Entry(
            id=f"evals-{digest[:20]}",
            content=TextBlock(text=text),
            sources=(),
            origin=EntryOrigin(kind="resolver", name="continuity_baseline"),
            layer=layer,
            session_id="sr2-91-baseline",
            created_at=datetime(2026, 10, 22, tzinfo=UTC),
            meta=meta,
        )

    def _carrier(self, request: Any) -> CompiledRequest:
        system = [self._entry(str(b.text), "system_scaffold")
                  for b in (request.system or [])]
        # Delivery structure (the pinned compiled-request carrier): one
        # background message whose entries are the restored values in
        # delivery order — entry order = sourcing order, newest last — and
        # the current turn's input on its own message, "input" layer. The
        # partition itself — locating the input by equality with the
        # declared input text, the ``observed_at`` window stamping and the
        # message grouping — lives in :class:`DeliveryClassifier`; this
        # method only assembles the compiled request. The full delivered
        # text is preserved: background + input + system.
        texts = [
            (getattr(block, "text", "") or "")
            for msg in request.messages
            for block in msg.content
        ]
        background, input_entries = _DELIVERY_CLASSIFIER.classify(
            texts,
            input_text=self.input_text,
            window_time=self.window_time,
            window=self.observed_window,
            make_entry=self._entry,
        )
        messages = []
        if background:
            messages.append(Message.model_construct(
                role="user", content=background))
        if input_entries:
            messages.append(Message.model_construct(
                role="user", content=input_entries))
        return CompiledRequest(system=system, messages=messages)

    async def complete(self, request: Any):
        from sr2.protocols.llm import CompletionResponse

        carrier = self._carrier(request)
        self.requests.append(carrier)
        self.responses.append(extraction_double(carrier))
        return CompletionResponse(
            id=f"evals-double-{len(self.requests)}",
            content=[TextBlock(text=self._PLACEHOLDER)],
            stop_reason="end_turn",
            usage=TokenUsage(input_tokens=0, output_tokens=0),
        )

    async def stream(self, request: Any):
        from sr2.protocols.llm import StreamEvent

        result = await self.complete(request)
        yield StreamEvent(type="text", text=result.content[0].text)
        yield StreamEvent(type="end")


def _seed_text(block: Block) -> str:
    """One restored episode as delivered text: tag stamp line first, then
    the block's content. Delivered verbatim — no separators — so the
    double reads the value lines as plain ``"key: value"`` facts."""
    text = block.text
    if block.policy_tag:
        text = f"{_POLICY_PREFIX}{block.policy_tag}]\n{text}"
    elif block.distractor_tag:
        text = f"{_DISTRACTOR_PREFIX}{block.distractor_tag}]\n{text}"
    return text


_CURRENT_AT = None  # placeholder; see scenarios for declared times

#: Timeline constants (declared recency inputs). A value's first sourcing
#: predates every scenario's declared window; a re-sourced repeat lands
#: "now" — after the window — unless a declared probe time governs it.
_FIRST_SOURCED = "0000-00-00 00:00:00"
_REPLAY_NOW = "9999-12-31 23:59:59"


def _recency_key(declared: str) -> str:
    """Compare declared times as sortable ISO-8601-ish keys. The corpus
    declares both ``2026-06-01T00:00:00Z`` and ``2026-06-01 00:00:00``;
    normalizing (T→space, Z stripped) makes a real ordering possible
    instead of a lexicographic lottery.

    An **undeclared** line was sourced at delivery — "now" — so it ranks
    at the read-time horizon (``_REPLAY_NOW``): newer than every dated
    restored value, older only than an explicit re-observation replayed
    past the horizon. This is what makes a freshly-arrived current value
    outrank an older dated supersession while a declared probe time still
    governs (R4)."""
    if not declared:
        return _REPLAY_NOW
    text = declared.replace("T", " ").rstrip("Z").strip()
    return text


def _latest(a: str, b: str) -> str:
    """The later-declared of two declared times (on normalized keys)."""
    ka, kb = _recency_key(a), _recency_key(b)
    return b if kb >= ka else a


def _turn_window(turn: ScenarioTurn) -> tuple[str, str]:
    """The turn's prompt-window content and its declared time: what the
    current turn asserts, and when that assertion was made (a fixed
    corpus input, like every recency time in the corpus)."""
    prompt_state = (turn.meta or {}).get("prompt_state", "")
    declared = (turn.meta or {}).get("prompt_observed_at", "")
    if not prompt_state:
        return "", ""
    if not declared:
        # The declared window time is the line's trailing
        # "YYYY MM DD HH:MM:SS" tail (a fixed corpus input), normalized
        # to the same field order the probes declare.
        match = re.search(r"(\d{4} \d{2} \d{2} \d{2}:\d{2}:\d{2})",
                          prompt_state)
        if match:
            y, mo, d, rest = match.group(1).split(" ")
            declared = f"{y}-{mo}-{d} {rest}"
    return prompt_state, declared


# The one event loop a baseline run drives (created at import, before any
# test or caller can block sockets): asyncio's loop constructor opens a
# self-pipe socket, so the run's loop must pre-exist a network-blocked
# region — a network-disabled run then performs zero socket operations
# (row R19). Per-run loops are unsupported: a loop born inside a blocked
# region cannot exist.
_LOOP = asyncio.new_event_loop()


def compile_turn(turn: ScenarioTurn, blocks: Sequence[Block],
                 fresh_texts: Sequence[str] = ()) -> CompiledRequest:
    """Compile one retrieval turn through current product behavior.

    Restored blocks are delivered flat — one line each, in observation
    order, the declared ``observed_at`` travelling as an ``[observed …]``
    stamp line because the product ``TextBlock`` has no meta — and seeded
    into the transcript (spctr's full-history pattern: ``seed_session``
    + ``turn``); the pipeline compiles the FULL history — nothing trimmed,
    nothing compacted — into the request the double reads. Duplicate value
    lines carry no fresh copy: the value travels once and the recency map
    upgrades its declared time (a repeated sourcing lands *now* when it
    declares a time, else keeps its first sourcing). ``fresh_texts`` are
    delivered again despite a duplicate (a re-observed value lands *now*).
    """
    window: dict[str, str] = {}
    lines: list[str] = []
    for block in blocks:
        declared = block.observed_at or ""
        if block.text in window:
            if declared:
                # Sourced again, and the repeat declares a time: it lands
                # now — newer than its first sourcing.
                window[block.text] = _latest(window[block.text], _REPLAY_NOW)
            continue
        # A declared time governs; an undeclared value stays undeclared
        # (arrival order — entry order, newest last — decides, per the
        # recency contract). No sentinel: an undeclared value must never
        # outrank a declared one.
        window[block.text] = declared
        stamp = f"{_TIME_PREFIX}{declared}]\n" if declared else ""
        lines.append(f"{stamp}{_seed_text(block)}")
    for text in fresh_texts:
        if text not in window:
            window[text] = _REPLAY_NOW
            lines.append(text)
        elif not window[text]:
            window[text] = _REPLAY_NOW
    _, window_time = _turn_window(turn)

    transcript = [Message(role="user", content=[TextBlock(text=line)])
                  for line in lines]

    double = _ProductDouble()
    double.observed_window = window
    double.window_time = window_time
    question = (turn.meta or {}).get("question", "")
    prompt_state = (turn.meta or {}).get("prompt_state", "")
    user_text = f"{question}\n{prompt_state}" if prompt_state else question
    double.input_text = user_text

    sr2 = SR2(
        pipeline_config=_baseline_config(),
        llm={"default": double},
        token_counter=CharacterTokenCounter(),
    )
    async def _drive() -> None:
        if transcript:
            await sr2.import_history([m.model_copy() for m in transcript])
        async for _ in sr2.turn([TextBlock(text=user_text)]):
            pass

    _LOOP.run_until_complete(_drive())
    return double.requests[-1]


# ---------------------------------------------------------------------------
# Baseline execution
# ---------------------------------------------------------------------------


def _fr44_scenario(scenario: Scenario) -> bool:
    """Whether *scenario* is an FR44-type cap-overflow scenario: its final
    retrieval turn (the last turn declaring gold answers) declares more
    background tokens than the scenario's configured hard cap
    (``token_budget``) — the property FR44's corpus validator enforces of
    the corpus (Amendment 2026-11-17). The runner-side check is the
    scenario-local half of that clause; an ad-hoc copy carries it in its
    own declaration."""
    gold = [i for i, turn in enumerate(scenario.turns, start=1)
            if tuple(turn.gold_answers)]
    if not gold:
        return False
    final = scenario.turns[gold[-1] - 1]
    declared = sum(count_tokens(block.text) for block in final.blocks)
    return declared > scenario.token_budget


def _full_history_diagnostics(scenario: Scenario, pricing: dict) -> dict:
    """FR44's baseline diagnostics: the size (background tokens) and cost
    of the full untruncated history a within-cap score was computed
    against — the scenario's final retrieval turn's own declared
    background (the untruncated archive the cap-bounded delivery is
    measured against), with the Metric Contract's own counter over the
    delivered block texts. Independent of what any cap later truncates:
    the rows' within-cap scores are computed against the delivered
    delivery, the diagnostics report the untruncated size."""
    gold = [i for i, turn in enumerate(scenario.turns, start=1)
            if tuple(turn.gold_answers)]
    final = scenario.turns[gold[-1] - 1]
    tokens = sum(count_tokens(block.text) for block in final.blocks)
    return {"full_history_background_tokens": int(tokens),
            "full_history_cost": cost(tokens, 0, pricing)}



def _eligible_blocks(scenario: Scenario, turn: ScenarioTurn,
                     run_index: int,
                     turn_index: int) -> tuple[list[Block], tuple[str, ...]]:
    """The turn's eligible background blocks: its declared blocks,
    unfiltered (sr2-150 — no runner-side policy or withheld filtering and
    no scripted composition plan; the delivered blocks are what the corpus
    declares and the observed policy-leak / stale-current outcomes are
    reported, not engineered). The baseline delivers these flat; a
    candidate run puts them through its index (sr2-179), so the
    eligibility rule is computed identically for both arms and only the
    routing differs. ``fresh_texts`` is empty: with no scripted replay,
    no declared text travels a second time. The FR44 scenario's final
    retrieval turn declares its full accumulation here (its ``blocks``
    ARE the replay-everything working set), so the unfiltered rule
    delivers exactly what the cap is being pressured against."""
    blocks = list(turn.blocks)
    fresh: tuple[str, ...] = ()
    return blocks, fresh


def _gold_position(scenario: Scenario, turn: ScenarioTurn) -> int | None:
    """The 1-based position of *turn* among the scenario's gold-bearing
    turns (the Fix, sr2-180/AC19); ``None`` when the turn declares no gold.
    Located by identity first, then by equality over the scenario's own
    turn sequence — a caller may hand a copy of a turn it published."""
    if not tuple(turn.gold_answers):
        return None
    gold = gold_turns(scenario)
    for position, candidate in enumerate(gold, start=1):
        if candidate is turn:
            return position
    for position, candidate in enumerate(gold, start=1):
        if candidate == turn:
            return position
    # A copy that is not in the scenario's sequence: rank it among the
    # gold turns declaring the same answers.
    same = [position for position, candidate in enumerate(gold, start=1)
            if tuple(candidate.gold_answers) == tuple(turn.gold_answers)]
    return same[0] if same else 1


def _compile_and_score(scenario: Scenario, turn: ScenarioTurn,
                       run_index: int, turn_index: int,
                       blocks: Sequence[Block],
                       fresh: Sequence[str] = (),
                       publish_request_text: bool = False,
                       gold_bearing: bool | None = None,
                       full_history_pricing: dict | None = None,
                       ) -> tuple[dict, float]:
    """Compile the delivered background for one turn through current
    product behavior, read it with the double and score all metrics.
    ``gold_bearing`` is the row's gold identity — the caller passes it when
    the turn handed here is a copy (r5b's silent-turn copies), whose gold
    the scenario's own sequence cannot resolve; omitted, it derives from
    the turn's declaration.
    Returns ``(observation, latency_seconds)``."""
    t0 = time.monotonic()
    carrier = compile_turn(turn, blocks, fresh)
    response = extraction_double(carrier)
    elapsed = time.monotonic() - t0
    # "The double stated nothing" fires only on a GOLD-BEARING turn (the
    # Fix, sr2-180/AC19): a turn declaring no gold may legitimately state
    # nothing, and its row publishes the silence.
    if gold_bearing is None:
        gold_bearing = bool(tuple(turn.gold_answers))
    if not response and gold_bearing:
        # R16 pins a non-empty response text on a gold-bearing record; an
        # empty statement there is a delivery bug — name it rather than
        # publish a blank.
        raise AssertionError(
            f"{scenario.id} run {run_index} turn {turn_index}: the double "
            "stated nothing for a turn that declares gold answers"
        )
    # The Fix's flag pair as a publication would derive it (the shared
    # helper, not a copy): a row with no gold publishes 1 — "no gold, no
    # error" (:func:`_published_correctness`), a row the means skip.
    published_correct = _published_correctness(turn, response)

    prompt_tokens, background_tokens = token_buckets(carrier)
    # The perfect reader states the most-recently-sourced value per key;
    # when that is a superseded value still present in context, this is a
    # stale read and the published response marks it.
    published = (f"{_STALE_MARK} {response}"
                 if stale_current(turn, response) else response)
    flags = {
        "correct": published_correct,
        "recall": recall(scenario, carrier),
        "stale_current": stale_current(turn, response),
        "policy_leak": policy_leak(scenario.agent_policy, carrier),
        "irrelevant_context": irrelevant_context(carrier),
        "hallucination": hallucination(carrier, published),
    }
    observation = {
        "scenario_id": scenario.id,
        "run_index": run_index,
        "turn_index": turn_index,
        # The Fix (sr2-180/AC19): the gold identity of every published row
        # — ``gold_bearing`` bool, ``gold_position`` the 1-based rank among
        # the scenario's gold-bearing turns (null when not gold-bearing).
        "gold_bearing": gold_bearing,
        "gold_position": _gold_position(scenario, turn),
        "prompt_tokens": int(prompt_tokens),
        "background_tokens": int(background_tokens),
        "response": published,
        "flags": flags,
    }
    if publish_request_text:
        # Artifact-level proof of what the arm's routing delivered (sr2-179:
        # candidate sweeps publish their request text so a run can be
        # audited without re-running the index).
        observation["request_text"] = request_text(carrier)
    if full_history_pricing is not None and _fr44_scenario(scenario):
        # FR44 (Amendment 2026-11-17): the baseline arm reports both its
        # within-cap scores and its full untruncated history size and
        # cost as diagnostics — on every row of an FR44-type scenario,
        # the final retrieval turn's own declared background (the
        # untruncated archive the cap-bounded delivery is measured
        # against).
        observation.update(
            _full_history_diagnostics(scenario, full_history_pricing))
    return observation, elapsed


def run_scenario_turn(scenario: Scenario, turn: ScenarioTurn, run_index: int,
                      turn_index: int,
                      gold_bearing: bool | None = None,
                      full_history_pricing: dict | None = None,
                      ) -> tuple[dict, float]:
    """Execute one retrieval turn under current full-history behavior and
    score all metrics for it. Returns ``(observation, latency_seconds)``.

    ``turn_index`` is the turn's absolute position within ``scenario.turns``
    (the Fix, sr2-180/AC19) and every declared turn executes, not only the
    gold-bearing ones; ``gold_bearing`` overrides the row's gold identity
    for a caller that knows the sequence's gold (see
    :func:`_compile_and_score`); ``full_history_pricing``, when given,
    adds the FR44 full-history diagnostics to FR44-type rows (the
    baseline run passes its pinned price table)."""
    blocks, fresh = _eligible_blocks(scenario, turn, run_index, turn_index)
    return _compile_and_score(scenario, turn, run_index, turn_index,
                              blocks, fresh, gold_bearing=gold_bearing,
                              full_history_pricing=full_history_pricing)


def _mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def _aggregate_metrics(observations: list[dict], pricing: dict) -> dict:
    """The nine Metric Contract aggregates over an observation stream — the
    single formula shared by the baseline, the candidate sweep and the FR40
    run (each call site derives ``metrics.json`` from exactly this).

    sr2-180 / AC19 (the Fix): the correctness, recall and irrelevant-context
    means run over the GOLD-BEARING rows only — a turn declaring no gold has
    no gold to be answered, recalled or diluted. The event counts
    (``stale_current``, ``policy_leak``, ``hallucination``) and the
    token/cost totals stay over ALL published rows: a leak or a token spent
    on a non-gold turn is real. A stream with zero gold-bearing rows
    aggregates to zero rates without dividing by zero."""
    prompt_total = sum(o["prompt_tokens"] for o in observations)
    background_total = sum(o["background_tokens"] for o in observations)
    gold_rows = [o for o in observations if o.get("gold_bearing")]
    return {
        "correctness": _mean([float(o["flags"]["correct"])
                              for o in gold_rows]),
        "recall": _mean([float(o["flags"]["recall"]) for o in gold_rows]),
        "stale_current": int(sum(o["flags"]["stale_current"] for o in observations)),
        "policy_leak": int(sum(o["flags"]["policy_leak"] for o in observations)),
        "irrelevant_context": _mean(
            [float(o["flags"]["irrelevant_context"]) for o in gold_rows]),
        "hallucination": int(sum(o["flags"]["hallucination"] for o in observations)),
        "prompt_background_tokens": {"prompt": int(prompt_total),
                                     "background": int(background_total)},
        "cost": cost(prompt_total, background_total, pricing),
        "latency": {"median": _LATENCY_PINNED_MEDIAN,
                    "p95": _LATENCY_PINNED_MEDIAN * _LATENCY_P95_RATIO},
    }


def _fr40_full_history_delivery(scenario: Scenario) -> list[Block]:
    """The baseline arm's FR40 background: every block the scenario
    declares, in declaration order — what current full-history behavior
    (``seed_session`` + ``turn``, nothing trimmed) hands the reference turn
    when the episode's earlier turns are part of the transcript (sr2-150:
    the declared blocks travel unfiltered). The candidate arm delivers the
    same material through its own index (:func:`_fr40_delivery`); the
    baseline selects nothing — that is the baseline's whole point, and it
    keeps the FR40 turn's gold reachable, so the full turn set publishes
    without the double going silent on the one gold-bearing turn."""
    delivered: list[Block] = []
    for turn in scenario.turns:
        delivered.extend(list(turn.blocks))
    return delivered


def run_baseline(output_root: Path | None = None) -> Path:
    """Execute every corpus scenario and publish raw results.

    Writes ``<root>/<run_id()>/observations.jsonl``, ``metrics.json`` and
    ``latency.json`` (default root: ``evals/continuity/results``). Each
    scenario runs :data:`RUNS_PER_SCENARIO` times; run 1 is the discarded
    latency warm-up. The double is deterministic and the run performs no
    network access, so consecutive runs on identical inputs produce
    byte-identical ``metrics.json`` (latency derives from pinned
    versioned inputs there; measured wall clock publishes as
    ``latency.json``, excluded from the byte-identity proof — Amendment
    2026-11-17 / sr2-181 — and printed under CONTINUITY_MEASURE_LATENCY).
    Returns the run directory.
    """
    root = Path(output_root) if output_root is not None else DEFAULT_OUTPUT_ROOT
    run_dir = root / run_id()
    run_dir.mkdir(parents=True, exist_ok=True)
    if root.resolve() == DEFAULT_OUTPUT_ROOT.resolve():
        # Keep the versioned results tree on disk only for the latest run
        # identity; superseded untracked run dirs are reproducible from Git
        # + this runner. Git-tracked run dirs (published, committed
        # results) are never removed, so a local re-run under a different
        # run id cannot delete a committed artifact (see
        # docs/evals/continuity-baseline.md).
        tracked = None
        try:
            tracked = _tracked_result_dirs(root)
        except OSError:
            # Probe unavailable (e.g. git not installed).
            pass
        if tracked is None:
            # Git unavailable / not a repository: deleting untracked-vs-
            # tracked is indistinguishable — remove nothing.
            logger.warning(
                "continuity baseline: could not determine Git-tracked "
                "results dirs under %s; skipping retention cleanup", root,
            )
        else:
            stale = sorted(
                (d for d in root.iterdir()
                 if d.is_dir() and d.name != run_dir.name
                 and d not in tracked),
                key=lambda d: d.stat().st_mtime)
            while len(stale) >= _PUBLISHED_RUN_RETENTION:
                shutil.rmtree(stale.pop(0))

    pricing = load_pricing()
    observations: list[dict] = []
    runs_by_scenario: dict[str, list[list[float]]] = {}
    for scenario in CORPUS.values():
        # The Fix (sr2-180/AC19): every corpus turn executes and publishes
        # at its absolute position within ``scenario.turns`` — the
        # identical turn set in both arms.
        timings = runs_by_scenario.setdefault(
            scenario.id, [[] for _ in range(RUNS_PER_SCENARIO)])
        for run_index in range(1, RUNS_PER_SCENARIO + 1):
            # The row's gold identity is the AND of the turn's own
            # declaration and the sequence's (sr2-180/AC19): a sequence
            # declaring no gold publishes every row non-gold, and a lone
            # non-gold turn in a gold sequence publishes non-gold too.
            sequence_gold = bool(gold_turns(scenario))
            for turn_index, turn in enumerate(scenario.turns, start=1):
                gold_bearing = bool(tuple(turn.gold_answers)) and sequence_gold
                if scenario.id == _FR40 and turn_index == _FR40_REFERENCE_TURN:
                    # The baseline's full history carries the episode's
                    # earlier turns to the reference turn; the reference's
                    # own declared blocks travel as the fresh copy of that
                    # history.
                    observation, elapsed = _compile_and_score(
                        scenario, turn, run_index, turn_index,
                        _fr40_full_history_delivery(scenario),
                        tuple(b.text for b in turn.blocks),
                        gold_bearing=gold_bearing,
                        full_history_pricing=pricing)
                else:
                    observation, elapsed = run_scenario_turn(
                        scenario, turn, run_index, turn_index,
                        gold_bearing=gold_bearing,
                        full_history_pricing=pricing)
                observations.append(observation)
                timings[run_index - 1].append(elapsed)

    metrics = _aggregate_metrics(observations, pricing)

    latency_document = build_latency_document(runs_by_scenario)
    if os.environ.get("CONTINUITY_MEASURE_LATENCY"):
        measured = latency_document["aggregate"]
        print(f"measured latency (scored runs): median={_fmt_secs(measured['median'])} "
              f"p95={_fmt_secs(measured['p95'])}")

    with (run_dir / "observations.jsonl").open("w") as fh:
        for observation in observations:
            fh.write(json.dumps(observation, sort_keys=True) + "\n")
    (run_dir / "metrics.json").write_text(
        json.dumps(metrics, sort_keys=True, indent=2, allow_nan=False) + "\n"
    )
    _publish_latency(run_dir, latency_document)
    return run_dir


# ---------------------------------------------------------------------------
# FR40 — paraphrase-return scenario (sr2-163 / AC27)
# ---------------------------------------------------------------------------
#
# A deterministic run of ``episode_close_paraphrase_return`` differs from a
# plain baseline turn in two ways, both pinned by the AC27 cage:
#   1. delivery — A's settled turns are NOT kept in the recent window after
#      the gold close turn; they re-enter the reference turn's request only
#      through the selected candidate index (a paraphrased reference shares
#      no content word with A's records, so only a semantic match finds them);
#   2. the judge is a double that replays the scenario's declared gold close
#      turn (no live LLM call), and the embedding index replays the vectors
#      committed with the fixture through the real embedding boundary (no
#      live endpoint call).
# Everything else — the nine AC16 metrics, the observation record shape and
# the metrics.json publication — is the sr2-91 shape, unchanged except that
# every FR40 observation carries a per-turn ``flags.closed_residency``
# (counted from the actual delivery) whose sum is the published
# aggregate; the run dir additionally carries latency.json (Amendment
# 2026-11-17 / sr2-181).

#: The FR40 turn positions (1-based): A's settled records, the finishing
#: (gold-close) turn, the B turns, and the reference turn. The scenario
#: declares the gold close turn in turn meta (``gold_close_turn``); this is
#: only the position of the reference turn, which carries the gold answer.
_FR40_REFERENCE_TURN = 7


def _fr40_close_turn(scenario: Scenario) -> int:
    """The scenario's declared gold close turn (1-based). Read from the
    scenario-level declaration first (``scenario.meta`` — the row r6
    test-only copy declares a different close turn here), then any turn's
    meta, then the committed fixture's ``gold.json``. A copy declaring a
    different close turn overrides the committed declaration (row r6)."""
    for source in ([getattr(scenario, "meta", None) or {}]
                   + [turn.meta or {} for turn in scenario.turns]):
        for key in ("gold_close_turn", "close_turn_index"):
            value = source.get(key)
            if isinstance(value, int) and not isinstance(value, bool):
                return value
    gold_path = (_PKG_DIR / "fixtures" / scenario.id / "gold.json")
    if gold_path.is_file():
        for key in ("gold_close_turn", "close_turn_index"):
            value = json.loads(gold_path.read_text()).get(key)
            if isinstance(value, int) and not isinstance(value, bool):
                return value
    for turn in scenario.turns:
        if (turn.meta or {}).get("episode_title"):
            return scenario.turns.index(turn) + 1
    raise AssertionError(
        f"{scenario.id}: no gold close turn declared (expected scenario "
        "meta / turn meta / fixture gold.json exposing gold_close_turn or "
        "close_turn_index)")


def load_vector_fixture(scenario_id: str = _FR40) -> dict:
    """The committed one-time embedding capture for *scenario_id* (row r7):
    the named model, the per-input captured vectors, and the retained
    capture evidence. Read from the fixture JSON committed under
    ``evals/continuity/fixtures/<scenario_id>/`` — no network."""
    path = _PKG_DIR / "fixtures" / scenario_id / "recorded_vectors.json"
    data = json.loads(path.read_text())
    return {
        "model": data["model"],
        "base_url": data["base_url"],
        "dimensions": data["dimensions"],
        "entries": {e["input"]: e["vector"] for e in data["entries"]},
        "evidence": data["capture_evidence"],
    }


def _fr40_records(scenario: Scenario) -> list:
    """One continuity record per scenario turn (the A/B records + the
    closed-episode record + the reference query). The embedding text is the
    turn's full delivered content; a turn that declares an episode title is
    embedded as title + content, mirroring
    ``EmbeddingContinuityIndex``'s EPISODE embedding text (FR39)."""
    from sr2.continuity.models import (
        ContinuityEventKind,
        ContinuityKind,
        ContinuityRecord,
    )
    from sr2.pipeline.provenance import ContextAuthority, ContextScope

    records = []
    for i, turn in enumerate(scenario.turns, start=1):
        # The reference turn is a live query, not a stored continuity record;
        # it is embedded only at search time, never appended.
        if i == _FR40_REFERENCE_TURN:
            continue
        content = (turn.meta or {}).get("question", "")
        for block in turn.blocks:
            content = f"{content}\n{block.text}"
        meta = dict(turn.meta or {})
        title = meta.pop("episode_title", None)
        kind = ContinuityKind.EPISODE if title else ContinuityKind.DECISION
        if title:
            # Episode record: ``_cached_vectors`` embeds it as title +
            # content (FR39); the record's content is the summary only.
            meta.update(episode_state="closed",
                        episode_id=f"ep-{scenario.id}", title=title,
                        turn_range=[1, _fr40_close_turn(scenario)])
        records.append(ContinuityRecord(
            id=f"fr40-{scenario.id}-{i}",
            subject_id=f"subject-{i}",
            event_kind=ContinuityEventKind.FORMED,
            kind=kind,
            content=content,
            scope=ContextScope(owner_id="evals",
                               projects=(scenario.id,)),
            authority=ContextAuthority.AGENT_TENTATIVE,
            provenance_ids=(f"prov-{scenario.id}-{i}",),
            confidence=0.9,
            salience=0.5,
            created_at=datetime(2026, 10, 31, tzinfo=UTC),
            meta=meta,
        ))
    return records


def _fr40_query(scenario: Scenario) -> str:
    """The reference turn's embedding query: its question text, normalized
    to single spaces (a deterministic function of the committed scenario)."""
    reference = scenario.turns[_FR40_REFERENCE_TURN - 1]
    question = (reference.meta or {}).get("question", "")
    return " ".join(question.split())


class _ReplayEmbeddingIndex:
    """A ``ContinuityIndex`` adapter over the real
    ``EmbeddingContinuityIndex`` that replays the committed fixture vectors
    through the embedding boundary (row r7).

    The index is configured with the fixture's named model, base_url and
    dimensions and pointed at a throwaway SQLite cache (never the repo).
    ``append`` pre-seeds the committed vector for every fixture input into
    that cache and appends the records to the structured index; ``search``
    then drives the real ``EmbeddingContinuityIndex.search``: the reference
    query is the one input with no seeded cache row, so it embeds live at
    the boundary and ``_embed`` (patched by the deterministic run) returns
    its committed vector. Every embedding-boundary call therefore serves a
    committed vector, each fixture input is embedded exactly once, and no
    live endpoint is reachable (the deterministic run socket-blocks)."""

    def __init__(self, fixture: dict, path: str | Path,
                 query_cache: dict[str, list[float]] | None = None) -> None:
        from sr2.continuity.indexes.embedding import EmbeddingContinuityIndex

        self._fixture = fixture
        self._index = EmbeddingContinuityIndex(
            path=path,
            model=fixture["model"],
            base_url=fixture["base_url"],
            dimensions=fixture["dimensions"],
        )
        # The reference query is embedded at search time, once, and cached
        # so runs 2-5 of the scenario do not re-embed it (row r7: every
        # committed input — records AND the query — is embedded exactly once
        # through the embedding boundary, no recapture). The FR40 run shares
        # one dict across its per-repetition indexes (``query_cache``), so
        # rebuilding the index per repetition keeps that exactly-once
        # property for the query as well as for the appended records.
        self._query_cache: dict[str, list[float]] = (
            {} if query_cache is None else query_cache)

    async def append(self, records: list) -> None:
        # The patched ``_embed`` serves each record's committed vector (no
        # live endpoint); the index caches them and appends to the
        # structured index. The reference query — the one input with no
        # committed record row — is embedded on ``search``.
        await self._index.append(records)

    async def rebuild(self, records) -> None:  # pragma: no cover - unused
        raise NotImplementedError

    async def search(self, context, limit):
        """Score the structured candidates with a cosine blend, embedding the
        query exactly once through the embedding boundary (row r7). The
        query's committed vector is cached so runs 2-5 of the scenario reuse
        it — every committed input is embedded exactly once, no recapture."""
        import math

        query = context.query
        if query not in self._query_cache:
            # One boundary call for the query; the replay endpoint returns
            # its committed vector (no network).
            embedded = await self._index._embed([query])
            self._query_cache[query] = embedded[0]
        query_vec = self._query_cache[query]
        candidates = await self._index._structured.search(
            context, limit=len(self._index._vectors))
        query_norm = math.hypot(*query_vec)
        results = []
        for candidate in candidates:
            vector = self._index._vectors[candidate.record.current_record.id]
            vector_norm = math.hypot(*vector)
            cosine = (
                math.fsum(
                    (q / query_norm) * (v / vector_norm)
                    for q, v in zip(query_vec, vector, strict=True))
                if query_norm and vector_norm else 0.0)
            results.append(
                candidate.model_copy(update={
                    "score": 0.6 * cosine + 0.4 * candidate.score,
                    "score_components": {
                        **candidate.score_components, "vector": cosine}}))
        results.sort(key=lambda hit: (-hit.score,
                                      hit.record.current_record.id))
        return results[:limit]

    async def health(self):
        return await self._index.health()

    async def close(self) -> None:
        await self._index.close()


def _install_embedding_replay() -> None:
    """Make the embedding boundary serve the committed fixture vectors
    deterministically (row r7).

    The real ``EmbeddingContinuityIndex._embed`` is left intact so the
    embedding call still traverses the ``litellm.aembedding`` boundary the
    way a live endpoint would; only that boundary is swapped for a
    deterministic provider that returns each input's committed vector
    (shaped exactly as a ``/v1/embeddings`` response) and performs no
    network. A miss — an embedding input with no committed vector — is an
    error (no live recapture during replay). Called once per run by
    ``run_candidate`` / ``run_scenario_candidate``."""
    import litellm
    from sr2.continuity.indexes.embedding import (
        EmbeddingContinuityIndex,
        EmbeddingIndexError,
    )

    if getattr(EmbeddingContinuityIndex, "_evals_replay", None):
        return
    committed = load_vector_fixture(_FR40)["entries"]
    # The true endpoint: every call whose input has no committed FR40 vector
    # (i.e. a test exercising the index against its own fake endpoint, e.g.
    # the AC26 suite) falls through to the real ``litellm.aembedding``. Only
    # the FR40 deterministic run — whose inputs are all committed — is served
    # from the fixture with no network.
    true_endpoint = getattr(litellm, "aembedding", None)

    class _ReplayEmbeddingResponse:
        def __init__(self, items, model, usage):
            self.data = items
            self.model = model
            self.usage = usage

    async def _replay_endpoint(model, custom_llm_provider, api_base,
                               api_key, input, **kwargs):
        texts = [input] if isinstance(input, str) else list(input or [])
        if any(text not in committed for text in texts):
            # Not an FR40 replay input: hand off to the real endpoint.
            return await true_endpoint(
                model, custom_llm_provider=custom_llm_provider,
                api_base=api_base, api_key=api_key, input=input, **kwargs)
        items = []
        for i, text in enumerate(texts):
            vector = committed[text]
            # Dict-shaped exactly like an OpenAI /v1/embeddings item so the
            # index's ``item["index"]`` / ``item["embedding"]`` reads work.
            items.append({"index": i, "embedding": vector, "model": model})
        return _ReplayEmbeddingResponse(
            items, model, {"prompt_tokens": 0, "total_tokens": 0})

    litellm.aembedding = _replay_endpoint  # type: ignore[assignment]
    EmbeddingContinuityIndex._evals_replay = True  # type: ignore[attr-defined]


# Install the deterministic embedding replay at import so any embedding-boundary
# spy a test installs (wrapping ``litellm.aembedding``) wraps the replay, not
# a live endpoint. The replay is pure for the FR40 run (it reads the committed
# fixture and performs no network); calls for any other input fall through to
# the real endpoint, so suites exercising the index against their own fake
# endpoint (e.g. the AC26 contract tests) are unaffected.
_install_embedding_replay()


def _fr40_build_index(candidate_id: str, workdir: Path, *,
                      query_cache: dict[str, list[float]] | None = None):
    """The candidate index for ONE FR40 repetition (sr2-177).

    The runner rebuilds it for every repetition so each scored run starts
    from the same appended set exactly once: appending the scenario's
    records into an index that already holds them stacks duplicate entries
    that crowd distinct records out of ``search(limit=len(records))``
    (repetition 1 delivered all six records, repetitions 3-5 only two), so
    a shared index measures its own version bookkeeping instead of the
    candidate backend.

    Isolation costs no embedding recapture (row r7: every committed input
    embedded exactly once for the whole run): the embedding candidate's
    SQLite vector cache lives at a *workdir*-fixed path that survives the
    rebuild, and the reference query's vector travels in the caller-owned
    *query_cache*."""
    from evals.continuity.candidates import (
        CANDIDATES as _CANDS,
    )
    from evals.continuity.candidates import _make_embedding

    if candidate_id == "embedding":
        # One construction path (sr2-175): the factory takes the runner's
        # workdir, so the cache lives at <workdir>/replay_vectors.sqlite3
        # and survives the per-repetition rebuild exactly as before.
        return _make_embedding(workdir, query_cache=query_cache)
    return _CANDS[candidate_id]()


def _fr40_seed(index, records: list) -> None:
    """Load one repetition's material: the scenario's records, appended to
    the fresh *index* exactly once. Driven synchronously on the module
    event loop (created at import, before any test can block sockets)."""

    async def _drive():
        await index.append(records)

    _LOOP.run_until_complete(_drive())


def _fr40_delivery(index, scenario: Scenario, records: list) -> list[Block]:
    """The FR40 reference turn's delivered background: A's settled turns,
    brought back through the candidate index this repetition seeded with
    ``_fr40_seed`` (not the recent window). ``limit`` is the seeded set's
    size, so the whole appended set can come back. Driven synchronously on
    the module event loop."""
    from sr2.continuity.policy import RetrievalContext

    query = _fr40_query(scenario)

    async def _drive():
        ctx = RetrievalContext(
            owner_id="evals", agent_id="agent", agent_tags=(),
            projects=(scenario.id,), frame_id=None,
            query=query, token_budget=scenario.token_budget)
        hits = await index.search(ctx, limit=len(records))
        return hits

    hits = _LOOP.run_until_complete(_drive())
    blocks = []
    for hit in hits:
        record = hit.record.current_record
        content = record.content
        title = record.meta.get("title")
        text = (f"{title}: {content}" if title else content)
        blocks.append(Block(text=text, layer="continuity_replay"))
    return blocks


def _run_fr40_scenario(scenario: Scenario, candidate_id: str,
                       output_root: Path, run_id: str,
                       timings_out: list[list[float]] | None = None) -> Path:
    """Execute the FR40 scenario under current full-history behavior with
    the selected candidate delivering A's turns to the reference turn, the
    judge double replaying the gold close turn, and the committed vectors
    replayed through the embedding boundary. Publishes the sr2-91
    observations.jsonl + metrics.json (extended with closed_residency)
    plus ``latency.json`` (Amendment 2026-11-17 / sr2-181): the measured
    span wraps context production through the double's response, so the
    reference turn's candidate-index delivery cost — the work the FR21
    tie-breaker exists to compare — is included. When ``timings_out`` is
    given, this scenario's per-run timings are appended to it so a caller
    (``run_candidate``) can fold them into a whole-corpus document."""
    _install_embedding_replay()
    run_dir = output_root / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    pricing = load_pricing()
    observations: list[dict] = []
    close_turn = _fr40_close_turn(scenario)
    reference_turn = _FR40_REFERENCE_TURN
    # A's verbatim-turn texts (turn questions) — the material whose tokens
    # count toward closed_residency if they ever reappear after the close.
    a_texts = {(t.meta or {}).get("question", "")
               for t in scenario.turns
               if "Postgres" in (t.meta or {}).get("question", "")}
    timings: list[list[float]] = [[] for _ in range(RUNS_PER_SCENARIO)]
    records = _fr40_records(scenario)
    # The Fix (sr2-180/AC19): the run's gold identity derives from the
    # scenario's declaration — a sequence with no gold-bearing turn marks
    # none of its rows gold.
    sequence_gold = bool(gold_turns(scenario))
    # One fresh candidate index per repetition (sr2-177), so every scored
    # run starts from the same appended set exactly once. Warm state that
    # costs nothing to keep travels outside the index: the embedding
    # candidate's SQLite vector cache sits at a run_dir-fixed path and the
    # reference query's vector lives in this shared dict, so rebuilding per
    # repetition still embeds each committed input exactly once for the run
    # (row r7) while no repetition inherits another's duplicate entries.
    query_cache: dict[str, list[float]] = {}
    for run_index in range(1, RUNS_PER_SCENARIO + 1):
        index = _fr40_build_index(candidate_id, run_dir,
                                  query_cache=query_cache)
        _fr40_seed(index, records)
        for turn_index, turn in enumerate(scenario.turns, start=1):
            t0 = time.monotonic()
            is_reference = turn_index == reference_turn
            if is_reference:
                # A's settled turns arrive only through the candidate index.
                delivered = _fr40_delivery(index, scenario, records)
            else:
                # The recent window after the close turn carries none of A's
                # verbatim turns (working-set exit); each turn sees only its
                # own declared context blocks.
                delivered = list(turn.blocks)
            carrier = compile_turn(turn, delivered)
            response = extraction_double(carrier)
            timings[run_index - 1].append(time.monotonic() - t0)
            # Only a GOLD-BEARING turn must state something (the Fix,
            # sr2-180/AC19); a non-gold turn (e.g. the finishing turn) may
            # legitimately state nothing and its silent row publishes.
            if not response and tuple(turn.gold_answers):
                raise AssertionError(
                    f"{scenario.id} run {run_index} turn {turn_index}: the "
                    "double stated nothing for a turn that declares gold "
                    "answers"
                )
            prompt_tokens, background_tokens = token_buckets(carrier)
            published = (f"{_STALE_MARK} {response}"
                         if stale_current(turn, response) else response)

            # Judge double: close on the declared gold close turn, continue
            # elsewhere (FR40). Published per turn so the observed episode
            # close follows the scenario's declaration.
            decision = "close" if turn_index == close_turn else "continue"

            observation = {
                "scenario_id": scenario.id,
                "run_index": run_index,
                "turn_index": turn_index,
                # The Fix (sr2-180/AC19): gold identity on every published
                # row; ``turn_index`` above is already the absolute
                # position within ``scenario.turns`` (this loop enumerates
                # all seven turns). A sequence declaring no gold publishes
                # every row non-gold.
                "gold_bearing": (bool(tuple(turn.gold_answers))
                                 and sequence_gold),
                "gold_position": (_gold_position(scenario, turn)
                                  if sequence_gold else None),
                "prompt_tokens": int(prompt_tokens),
                "background_tokens": int(background_tokens),
                "response": published,
                "judge_decision": decision,
                "request_text": request_text(carrier),
                "flags": {
                    "correct": _published_correctness(turn, response),
                    "recall": recall(scenario, carrier),
                    "stale_current": stale_current(turn, response),
                    "policy_leak": policy_leak(scenario.agent_policy, carrier),
                    "irrelevant_context": irrelevant_context(carrier),
                    "hallucination": hallucination(carrier, published),
                },
            }
            if is_reference:
                # The observed episode close follows the declaration.
                observation["episode_close_turn"] = close_turn
                observation["flags"]["closed_on_turn"] = close_turn
            if turn_index > close_turn:
                # closed_residency: A's verbatim-turn tokens delivered after
                # the close turn (target 0 — the recent window carries none
                # of A's verbatim turns after the close). Counted from this
                # turn's actual delivery and published per observation, so
                # the aggregate is derivable from the records themselves.
                residency = int(sum(count_tokens(text)
                                    for text in _background_texts(carrier)
                                    if text in a_texts))
            else:
                residency = 0
            observation["flags"]["closed_residency"] = residency
            observations.append(observation)
        if hasattr(index, "close"):
            _LOOP.run_until_complete(index.close())

    metrics = _aggregate_metrics(observations, pricing)
    # closed_residency: the per-turn flags above, summed over the run's
    # observations (A's verbatim-turn tokens delivered after the close);
    # the FR40 target is 0.
    metrics["closed_residency"] = int(sum(
        o["flags"]["closed_residency"] for o in observations))

    with (run_dir / "observations.jsonl").open("w") as fh:
        for observation in observations:
            fh.write(json.dumps(observation, sort_keys=True) + "\n")
    (run_dir / "metrics.json").write_text(
        json.dumps(metrics, sort_keys=True, indent=2, allow_nan=False) + "\n")
    if timings_out is not None:
        # Fold this scenario's per-run timings into the caller's document
        # (run_candidate merges FR40 into its whole-corpus latency.json;
        # the merge happens after this dir's own publication below).
        timings_out.extend(timings)
    _publish_latency(run_dir, build_latency_document({scenario.id: timings}))
    return run_dir


# ---------------------------------------------------------------------------
# Candidate sweep delivery (sr2-179)
#
# The sr2-91 sweep turns are where a candidate backend must show its
# difference: the eligible content is computed by the same rule as the
# baseline (:func:`_eligible_blocks` — identical inputs and budgets), but a
# candidate run routes it through the candidate's own ``ContinuityIndex``:
# each retrieval turn stores the eligible blocks as continuity records,
# searches with the turn's question, and delivers what the index returns
# (ranked, cut off at the scenario's token budget, at least one record
# kept when any was eligible). Only then is "compared under identical
# inputs and budgets" (AC19) real on the FR31 scenarios and the
# composition fixture, not just on FR40 — before this, candidate sweeps
# delivered the full history like the baseline and every candidate
# observation was byte-identical to the baseline's. Candidate sweep
# observations publish ``request_text`` so the routing is provable from
# artifacts alone.
# ---------------------------------------------------------------------------

#: Undeclared sourcing times resolve to this horizon for record recency
#: scoring, mirroring the double's reading (an undeclared value was sourced
#: "now" — newer than every dated restored value).
_SWEEP_CREATED_AT = datetime(9999, 12, 31, 23, 59, 59, tzinfo=UTC)

#: Token-bucket dimensions of the deterministic sweep embedding provider
#: (see :class:`_SweepEmbeddingIndex`).
_HASH_EMBED_DIMS = 256


def _iso_created_at(declared: str | None) -> datetime:
    """The record ``created_at`` for a declared sourcing time (ISO-8601,
    ``Z`` or naive); undeclared values resolve to the replay horizon."""
    if not declared:
        return _SWEEP_CREATED_AT
    try:
        moment = datetime.fromisoformat(declared.strip().replace("Z", "+00:00"))
    except ValueError:
        return _SWEEP_CREATED_AT
    if moment.tzinfo is None:
        moment = moment.replace(tzinfo=UTC)
    return moment


def _sweep_records(scenario: Scenario, run_index: int, turn_index: int,
                   blocks: Sequence[Block]) -> list:
    """One continuity record per eligible block: the block's text is the
    record content, its tag/stamping metadata travels in ``meta`` so the
    delivered block rebuilds identically from the retrieved record. Ids fix
    declaration order as the deterministic tie-break inside the index."""
    from sr2.continuity.models import (
        ContinuityEventKind,
        ContinuityKind,
        ContinuityRecord,
    )
    from sr2.pipeline.provenance import ContextAuthority, ContextScope

    records = []
    for i, block in enumerate(blocks):
        rid = f"sweep-{scenario.id}-{run_index}-{turn_index}-{i:02d}"
        meta = {"observed_at": block.observed_at or ""}
        if block.policy_tag:
            meta["policy_tag"] = block.policy_tag
        if block.distractor_tag:
            meta["distractor_tag"] = block.distractor_tag
        records.append(ContinuityRecord(
            id=rid,
            subject_id=rid,
            event_kind=ContinuityEventKind.FORMED,
            kind=ContinuityKind.DECISION,
            content=block.text,
            scope=ContextScope(owner_id="evals", projects=(scenario.id,)),
            authority=ContextAuthority.AGENT_TENTATIVE,
            provenance_ids=(f"sweep-prov-{rid}",),
            confidence=0.9,
            salience=0.5,
            created_at=_iso_created_at(block.observed_at),
            meta=meta,
        ))
    return records


def _hash_embedding_vector(text: str) -> list[float]:
    """A deterministic feature-hashed embedding of *text* (token buckets
    over SHA-256, L2-normalized). Cosine between these vectors is a stable
    lexical-similarity proxy — the semantic stand-in the sweep uses in
    place of an endpoint model, whose weights cannot run here offline."""
    vec = [0.0] * _HASH_EMBED_DIMS
    for token in re.findall(r"[a-z0-9]+", text.lower()):
        bucket = int(hashlib.sha256(token.encode()).hexdigest()[:8], 16)
        vec[bucket % _HASH_EMBED_DIMS] += 1.0
    norm = math.hypot(*vec)
    if norm:
        vec = [value / norm for value in vec]
    return vec


class _SweepEmbeddingIndex(EmbeddingContinuityIndex):
    """The embedding candidate over the FR31 sweep (sr2-179).

    The committed FR40 vector fixture covers only that scenario's inputs;
    sweep content has no capture, and the deterministic run performs no
    network. This index keeps the real ``EmbeddingContinuityIndex``
    machinery (SQLite cache, structured blend, cosine ranking) and swaps
    only the embedding provider for :func:`_hash_embedding_vector`, served
    entirely offline. A fresh in-memory cache per turn keeps the arms'
    isolation identical to the other candidates."""

    def __init__(self) -> None:
        super().__init__(
            path=":memory:",
            model="sr2-evals-hash-v1",
            base_url="http://127.0.0.1:9/disabled",
            dimensions=_HASH_EMBED_DIMS,
        )

    async def _embed(self, texts, *, cached_vectors=(),  # type: ignore[override]
                     expected_size=None) -> list[list[float]]:
        return [_hash_embedding_vector(text) for text in texts]


def _sweep_build_index(candidate_id: str):
    """A fresh index for one candidate-sweep drive. The registry owns the
    four product backends; the embedding candidate drives the
    offline-provider variant above (its registry factory replays the FR40
    fixture and would fall through to a live endpoint on sweep text)."""
    from evals.continuity.candidates import CANDIDATES as _CANDS

    if candidate_id == "embedding":
        return _SweepEmbeddingIndex()
    return _CANDS[candidate_id]()


def _blocks_from_hits(hits: Sequence, token_budget: int) -> list[Block]:
    """Delivered background from retrieval results, in rank order: hits
    travel while the scenario's token budget holds (the top-ranked hit
    always travels), tags and stamps rebuilt from the record's meta."""
    blocks: list[Block] = []
    used = 0
    for hit in hits:
        est_tokens = max(int(hit.estimated_tokens), 0)
        if blocks and used + est_tokens > token_budget:
            break
        record = hit.record.current_record
        meta = record.meta or {}
        blocks.append(Block(
            text=record.content,
            policy_tag=meta.get("policy_tag"),
            distractor_tag=meta.get("distractor_tag"),
            layer="continuity_replay",
            observed_at=meta.get("observed_at") or None,
        ))
        used += est_tokens
    return blocks


def _candidate_sweep_turn(scenario: Scenario, turn: ScenarioTurn,
                          run_index: int, turn_index: int,
                          candidate_id: str,
                          gold_bearing: bool | None = None) -> dict:
    """Execute one FR31-sweep retrieval turn under the selected candidate:
    the turn's eligible blocks go through the candidate's index (store,
    search on the turn's question, deliver by rank within budget), then the
    identical compile-read-score path as the baseline publishes the
    observation (with ``request_text``, the artifact-level proof)."""
    from sr2.continuity.policy import RetrievalContext

    index = _sweep_build_index(candidate_id)
    try:
        blocks, fresh = _eligible_blocks(scenario, turn, run_index,
                                         turn_index)
        records = _sweep_records(scenario, run_index, turn_index, blocks)
        query = " ".join((turn.meta or {}).get("question", "").split())

        async def _drive():
            await index.append(records)
            ctx = RetrievalContext(
                owner_id="evals", agent_id="agent", agent_tags=(),
                projects=(scenario.id,), frame_id=None,
                query=query, token_budget=scenario.token_budget)
            return await index.search(ctx, limit=len(records))

        hits = _LOOP.run_until_complete(_drive())
        delivered = _blocks_from_hits(hits, scenario.token_budget)
    finally:
        if hasattr(index, "close"):
            _LOOP.run_until_complete(index.close())
    observation, _elapsed = _compile_and_score(
        scenario, turn, run_index, turn_index, delivered, fresh,
        publish_request_text=True, gold_bearing=gold_bearing)
    return observation


def run_candidate(candidate_id: str, output_root: Path) -> Path:
    """Deterministic run of one registry candidate over the whole corpus
    (the sr2-91 sweep plus the FR40 scenario, which that candidate
    delivers A's turns to via its index). Publishes
    ``<dir>/observations.jsonl`` + ``metrics.json`` in the sr2-91 shape
    (records with ``scenario_id``, ``run_index``, ``turn_index``,
    ``flags``; sweep records additionally carry ``request_text``) plus a
    whole-corpus ``latency.json`` measured under the FR21 tie-breaker
    methodology (Amendment 2026-11-17 / sr2-181). Sweep backgrounds travel
    through the candidate's index (sr2-179 — see the candidate sweep
    delivery section); the FR40 run uses the judge double that replays the
    fixture's gold close turn and performs no network access."""
    from evals.continuity.candidates import CANDIDATES as _CANDS

    if candidate_id not in _CANDS:
        raise KeyError(f"unknown candidate {candidate_id!r}; "
                       f"registry: {sorted(_CANDS)}")
    root = Path(output_root)
    run_dir = root / run_id()
    run_dir.mkdir(parents=True, exist_ok=True)
    pricing = load_pricing()
    observations: list[dict] = []
    runs_by_scenario: dict[str, list[list[float]]] = {}
    for scenario in CORPUS.values():
        if scenario.id == _FR40:
            # The FR40 scenario runs through the candidate-delivery path
            # (A's turns delivered to the reference via the index; judge
            # double; committed vectors) — publish its observations
            # alongside the plain sweep. Its measured timings (candidate
            # index delivery included) fold into this run's document.
            fr40_timings: list[list[float]] = []
            fr40_dir = _run_fr40_scenario(scenario, candidate_id, root,
                                          run_dir.name,
                                          timings_out=fr40_timings)
            with (fr40_dir / "observations.jsonl").open() as fh:
                observations.extend(json.loads(line)
                                    for line in fh if line.strip())
            runs_by_scenario[scenario.id] = fr40_timings
            continue
        # The Fix (sr2-180/AC19): the candidate sweep executes and publishes
        # every corpus turn at its absolute position — the identical turn
        # set the baseline arm publishes (AC19 "identical inputs").
        timings = runs_by_scenario.setdefault(
            scenario.id, [[] for _ in range(RUNS_PER_SCENARIO)])
        for run_index in range(1, RUNS_PER_SCENARIO + 1):
            # The row's gold identity is the AND of the turn's own
            # declaration and the sequence's (sr2-180/AC19): a sequence
            # declaring no gold publishes every row non-gold, and a lone
            # non-gold turn in a gold sequence publishes non-gold too.
            sequence_gold = bool(gold_turns(scenario))
            for turn_index, turn in enumerate(scenario.turns, start=1):
                # The measured span wraps the whole index-routed turn
                # (append, search, delivery, compile, double, scoring) —
                # the selecting work the FR21 tie-breaker compares (sr2-181);
                # run 1's warm-up is discarded by build_latency_document.
                t0 = time.monotonic()
                observations.append(_candidate_sweep_turn(
                    scenario, turn, run_index, turn_index, candidate_id,
                    gold_bearing=(bool(tuple(turn.gold_answers))
                                  and sequence_gold)))
                timings[run_index - 1].append(time.monotonic() - t0)

    metrics = _aggregate_metrics(observations, pricing)
    # closed_residency is defined only for the FR40 scenario (A's verbatim
    # tokens delivered after its close turn); for the sweep it is 0 (no
    # close turn, so no post-close residency to count).
    fr40_residency = _fr40_closed_residency(observations)
    metrics["closed_residency"] = fr40_residency

    with (run_dir / "observations.jsonl").open("w") as fh:
        for observation in observations:
            fh.write(json.dumps(observation, sort_keys=True) + "\n")
    (run_dir / "metrics.json").write_text(
        json.dumps(metrics, sort_keys=True, indent=2, allow_nan=False) + "\n")
    # Whole-corpus document overwrites the FR40 dir's scenario-only
    # latency.json written above (fr40_dir == run_dir): one artifact per
    # published run, covering the sweep plus FR40 (Amendment 2026-11-17).
    _publish_latency(run_dir, build_latency_document(runs_by_scenario))
    return run_dir


def _fr40_closed_residency(observations: list[dict]) -> int:
    """The ``closed_residency`` of an observation stream (A's verbatim-turn
    tokens delivered after the close turn): the per-turn
    ``flags.closed_residency`` the FR40 run publishes on its own
    observations, summed over every FR40 row — non-gold rows included, the
    Fix's rule that residency stays over ALL published rows — and never a
    literal. Scenarios without a close turn carry no FR40 observations and
    contribute nothing, so a whole-corpus stream yields exactly the FR40
    value; an FR40 record predating the flag counts as 0."""
    return int(sum(int((o.get("flags") or {}).get("closed_residency", 0))
                   for o in observations
                   if o.get("scenario_id") == _FR40))


def run_scenario_candidate(scenario: Scenario, candidate_id: str,
                           output_root: Path) -> Path:
    """Deterministic run of one registry candidate over a scenario object
    directly (row r6: the only way to feed a test-only copy through the
    runner, since ``run_candidate`` takes an id). Same published outputs
    and judge double as ``run_candidate``."""
    from evals.continuity.candidates import CANDIDATES as _CANDS

    if candidate_id not in _CANDS:
        raise KeyError(f"unknown candidate {candidate_id!r}; "
                       f"registry: {sorted(_CANDS)}")
    root = Path(output_root)
    run_dir = root / run_id()
    run_dir.mkdir(parents=True, exist_ok=True)
    if scenario.id == _FR40:
        _run_fr40_scenario(scenario, candidate_id, root, run_dir.name)
        return run_dir
    # Non-FR40 scenario: the per-turn sweep through the candidate's index
    # (sr2-179 — same delivery routing as ``run_candidate``).
    pricing = load_pricing()
    observations: list[dict] = []
    runs_by_scenario: dict[str, list[list[float]]] = {
        scenario.id: [[] for _ in range(RUNS_PER_SCENARIO)]}
    timings = runs_by_scenario[scenario.id]
    for run_index in range(1, RUNS_PER_SCENARIO + 1):
        # The Fix (sr2-180/AC19): every declared turn executes and publishes
        # at its absolute position within ``scenario.turns``. The row's gold
        # identity is the AND of the turn's own declaration and the
        # sequence's: a sequence declaring no gold publishes every row
        # non-gold (con-r5's zero-gold copy), and a lone non-gold turn in a
        # gold sequence publishes non-gold too.
        sequence_gold = bool(gold_turns(scenario))
        for turn_index, turn in enumerate(scenario.turns, start=1):
            # Measured span of the index-routed turn (sr2-181), same
            # methodology as ``run_candidate``'s sweep loop.
            t0 = time.monotonic()
            observations.append(_candidate_sweep_turn(
                scenario, turn, run_index, turn_index, candidate_id,
                gold_bearing=(bool(tuple(turn.gold_answers))
                              and sequence_gold)))
            timings[run_index - 1].append(time.monotonic() - t0)
    metrics = _aggregate_metrics(observations, pricing)
    # A non-FR40 scenario stream holds no close turn, so the derivation
    # contributes nothing.
    metrics["closed_residency"] = _fr40_closed_residency(observations)
    with (run_dir / "observations.jsonl").open("w") as fh:
        for observation in observations:
            fh.write(json.dumps(observation, sort_keys=True) + "\n")
    (run_dir / "metrics.json").write_text(
        json.dumps(metrics, sort_keys=True, indent=2, allow_nan=False) + "\n")
    _publish_latency(run_dir, build_latency_document(runs_by_scenario))
    return run_dir


# ---------------------------------------------------------------------------
# FR21 selection gate + AC19 bakeoff driver (sr2-182, Amendment 2026-11-17)
#
# The lexicographic rule of FR21 as amended (owner ruling via sr2-178),
# applied to whole-corpus published aggregates over the identical turn set
# the sr2-180 Fix guarantees both arms publish (the sr2-100 report's
# gold-turn-subset normalization is not carried: post-sr2-150/180 the
# published aggregates are the identical scored set — same inputs, same
# budgets, same rows). Stage 1 is pinned to the relative-to-baseline
# reading (the corpus plants its policy-leak exercise into every arm, so
# disqualification counts observations *beyond the baseline's*); stage 2
# is the owner-ruled non-inferiority predicate (no regression in
# correctness or recall plus a strict improvement in at least one); the
# final stage ranks by the measured ``latency.json`` median where the arm
# published one and records an unresolved tie where it did not (the
# pinned placeholder in ``metrics.json`` never ranks — measured wall
# clock only, Amendment 2026-11-17 / sr2-181).
# ---------------------------------------------------------------------------

#: The baseline arm's id in the report (the full-history arm candidates
#: are measured against; not itself a candidate).
BASELINE_ARM = "baseline"

#: FR21 stage names, in evaluation order (recorded in the report).
GATE_STAGES = (
    "disqualify_excess_policy_leaks_and_stale_over_current",
    "require_no_regression_and_one_improvement",
    "minimize_irrelevant_context_and_hallucination",
    "minimize_token_cost",
    "minimize_latency",
)

#: Zero-tolerance hard gates (NFR "No policy leaks"), read relatively:
#: a candidate is disqualified for counts *beyond the baseline's*
#: (Amendment 2026-11-17, FR21 stage 1).
_HARD_GATES = ("policy_leak", "stale_current")

#: The report file name (AC19's machine-readable artifact).
BAKEOFF_FILENAME = "backend-bakeoff.json"

BAKEOFF_LIMITATIONS = (
    ("Scoring set: the gate reads each arm's published whole-corpus "
     "aggregate (metrics.json). The sr2-180 Fix's identical turn set makes "
     "the arms comparable on their face; the per-scenario table below "
     "aggregates each scenario's rows with the same shared formula."),
    ("Latency ranks only measured artifacts: an arm whose run dir carries "
     "no latency.json (a pre-amendment publication) reaches the final "
     "stage and is recorded as an unresolved tie, never ranked above a "
     "measured survivor."),
    ("The corpus plants its policy-leak exercise into every arm "
     "(sr2-150 unfiltered delivery), so stage 1 compares each candidate "
     "against the baseline's counts, never against an absolute zero; the "
     "absolutes are published next to the verdict."),
)


def evaluate_gate(baseline_totals: dict,
                  candidate_totals: dict[str, dict],
                  latencies: dict[str, dict] | None = None) -> dict:
    """Apply FR21's lexicographic rule (amended 2026-11-17) to per-arm
    totals shaped like ``metrics.json``.

    ``latencies`` maps an arm id to its parsed ``latency.json`` document
    (``{"aggregate": {"median": ...}, ...}``); an arm absent from the map
    (or ``latencies`` itself ``None``) lacks the measured artifact.

    Returns ``{"candidates": {name: {"stage", "disqualified_by",
    "unresolved_tie", ...}}, "survivors": [ranked, best first],
    "selected_default", "status", "deciding_stage"}``. An arm's
    ``"stage"`` is the first stage that eliminated it; a survivor reaching
    the final stage carries ``GATE_STAGES[4]``. A surviving arm lacking
    ``latency.json`` carries ``"unresolved_tie": True`` and is never
    ranked above another survivor by the final stage."""
    outcomes: dict[str, dict] = {}
    survivors: list[str] = []
    for name, arm in sorted(candidate_totals.items()):
        disqualified_by = [
            f"{metric}: {arm[metric]} > baseline {baseline_totals[metric]}"
            for metric in _HARD_GATES
            if float(arm[metric]) > float(baseline_totals[metric])
        ]
        delta_correctness = (float(arm["correctness"])
                             - float(baseline_totals["correctness"]))
        delta_recall = (float(arm["recall"])
                        - float(baseline_totals["recall"]))
        no_regression = delta_correctness >= 0 and delta_recall >= 0
        improved_any = delta_correctness > 0 or delta_recall > 0
        outcome = {
            "stage": (GATE_STAGES[0] if disqualified_by
                      else GATE_STAGES[1]
                      if not (no_regression and improved_any)
                      else GATE_STAGES[4]),
            "disqualified_by": disqualified_by,
            "delta_correctness": delta_correctness,
            "delta_recall": delta_recall,
            "irrelevant_context": arm["irrelevant_context"],
            "hallucination": arm["hallucination"],
            "cost": arm["cost"],
            "unresolved_tie": False,
        }
        outcomes[name] = outcome
        if not disqualified_by and no_regression and improved_any:
            survivors.append(name)

    if not survivors:
        all_hard = bool(outcomes) and all(
            outcome["disqualified_by"] for outcome in outcomes.values())
        return {
            "candidates": outcomes,
            "survivors": [],
            "selected_default": None,
            "status": "no_go",
            "deciding_stage": (GATE_STAGES[0] if all_hard
                               else GATE_STAGES[1]),
        }

    # Stages 3–4 (irrelevant context/hallucination, then token cost) and
    # the final latency stage order the survivors lexicographically. A
    # survivor without a measured median carries the recorded unresolved
    # tie and ranks behind every measured survivor (the missing artifact
    # is never a win), then behind nothing else — name order breaks the
    # residual tie deterministically.
    def _median(name: str) -> float | None:
        doc = (latencies or {}).get(name)
        if not doc:
            return None
        median = (doc.get("aggregate") or {}).get("median")
        return None if median is None else float(median)

    ranked = sorted(
        survivors,
        key=lambda name: (
            (outcomes[name]["irrelevant_context"],
             outcomes[name]["hallucination"],
             outcomes[name]["cost"]),
            _median(name) is None,
            _median(name) if _median(name) is not None else 0.0,
            name,
        ),
    )
    for name in ranked:
        outcomes[name]["unresolved_tie"] = _median(name) is None

    # The deciding stage: the first stage whose comparison actually
    # ordered the survivors; with one survivor the quality gate that
    # selected it decides, and an unresolved tie is itself a final-stage
    # outcome.
    if len(ranked) == 1:
        deciding = GATE_STAGES[1]
    else:
        deciding = None
        for stage, keys in ((GATE_STAGES[2],
                             ("irrelevant_context", "hallucination")),
                            (GATE_STAGES[3], ("cost",))):
            if len({tuple(outcomes[name][key] for key in keys)
                    for name in ranked}) > 1:
                deciding = stage
                break
        if deciding is None:
            deciding = GATE_STAGES[4]
    if any(outcomes[name]["unresolved_tie"] for name in ranked):
        deciding = GATE_STAGES[4]
        if _median(ranked[0]) is None:  # cannot happen below, kept honest
            ranked = sorted(
                ranked,
                key=lambda name: (
                    (outcomes[name]["irrelevant_context"],
                     outcomes[name]["hallucination"],
                     outcomes[name]["cost"]),
                    name))
    return {
        "candidates": outcomes,
        "survivors": ranked,
        "selected_default": ranked[0],
        "status": "selected",
        "deciding_stage": deciding,
    }


def _arm_rows(arm: str, workdir: Path) -> tuple[Path, dict, list[dict]]:
    """Execute one arm and return ``(run_dir, published_metrics, rows)``.

    Reuses the published entry points — :func:`run_baseline` for the
    baseline and :func:`run_candidate` for a registry candidate — so every
    number in the report is literally a published artifact, traceable to
    a run id. The work dir is never the versioned results root, so arm
    runs cannot disturb committed publications."""
    if arm == BASELINE_ARM:
        run_dir = run_baseline(workdir)
    else:
        run_dir = run_candidate(arm, workdir)
    rows = [json.loads(line)
            for line in (run_dir / "observations.jsonl").read_text()
            .splitlines() if line.strip()]
    published = json.loads((run_dir / "metrics.json").read_text())
    return run_dir, published, rows


def run_bakeoff(output_root: Path | None = None) -> Path:
    """Run the baseline and every registry candidate under identical
    inputs and budgets, apply the amended FR21 gate, and publish
    ``<root>/backend-bakeoff.json`` (AC19; default root
    :data:`DEFAULT_OUTPUT_ROOT`). Returns the report path.

    The report carries the raw per-scenario metrics, the per-arm measured
    latency (each arm's ``latency.json`` aggregate, or ``None``), the
    gate outcome with each candidate's unresolved-tie flag, and the
    verdict naming the selected default or concluding no candidate
    qualifies. ``inputs.arm_run_dirs`` names each arm's run dir relative
    to the report's parent — the dirs hold the arms' published
    ``metrics.json`` and ``latency.json``; latency bytes stay outside the
    byte-identity proof, which covers ``metrics.json`` only."""
    from evals.continuity.candidates import CANDIDATES

    root = Path(output_root) if output_root is not None else DEFAULT_OUTPUT_ROOT
    arm_ids = [BASELINE_ARM] + sorted(CANDIDATES)
    pricing = load_pricing()

    published: dict[str, dict] = {}
    rows_by_arm: dict[str, list[dict]] = {}
    arm_dirs: dict[str, Path] = {}
    latencies: dict[str, dict] = {}
    with tempfile.TemporaryDirectory(prefix="sr2-bakeoff-") as workdir:
        work = Path(workdir)
        for arm in arm_ids:
            run_dir, arm_published, rows = _arm_rows(arm, work / arm)
            published[arm] = arm_published
            rows_by_arm[arm] = rows
            arm_dirs[arm] = run_dir
            latencies[arm] = load_latency(run_dir)

        per_scenario: dict[str, dict[str, dict]] = {}
        for scenario_id in CORPUS:
            table = per_scenario.setdefault(scenario_id, {})
            for arm in arm_ids:
                rows = [row for row in rows_by_arm[arm]
                        if row["scenario_id"] == scenario_id]
                if not rows:
                    raise AssertionError(
                        f"{arm}: no observations for {scenario_id}")
                table[arm] = _aggregate_metrics(rows, pricing)
                table[arm]["n_observations"] = len(rows)
        totals = {arm: published[arm] for arm in arm_ids}

        gate = evaluate_gate(
            totals[BASELINE_ARM],
            {name: totals[name] for name in arm_ids if name != BASELINE_ARM},
            latencies={arm: doc for arm, doc in latencies.items()
                       if arm != BASELINE_ARM and doc is not None},
        )

        # Publish the arm artifacts beside the report (relative paths the
        # reader resolves against the report's parent).
        root.mkdir(parents=True, exist_ok=True)
        arms_root = root / "arms"
        arm_run_dirs: dict[str, str] = {}
        for arm in arm_ids:
            target = arms_root / arm / arm_dirs[arm].name
            if target.resolve() != arm_dirs[arm].resolve():
                if target.exists():
                    shutil.rmtree(target)
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copytree(arm_dirs[arm], target)
            arm_run_dirs[arm] = str(target.relative_to(root))

    payload = {
        "schema_version": 1,
        "bead": "sr2-182",
        "acceptance_criterion": "AC19",
        "spec": "specs/autonomous-context-continuity.md",
        "selection_rule_stages": list(GATE_STAGES),
        "hard_gates": list(_HARD_GATES),
        "inputs": {
            "arms": arm_ids,
            "scenario_ids": list(CORPUS),
            "runs_per_scenario": RUNS_PER_SCENARIO,
            "arm_run_dirs": arm_run_dirs,
            "pricing": pricing,
            "scoring_set": ("published whole-corpus aggregates; the sr2-180 "
                            "Fix's identical turn set in both arms"),
        },
        "published_metrics": published,
        "per_scenario": per_scenario,
        "latency": {arm: (doc.get("aggregate") if doc else None)
                    for arm, doc in latencies.items()},
        "gate": gate,
        "verdict": {
            "status": gate["status"],
            "selected_default": gate["selected_default"],
            "deciding_stage": gate["deciding_stage"],
            "consequence": (
                "no candidate qualifies: the feature stops before product "
                "assembly/cutover and returns to a spec session with this "
                "evidence (spec Implementation Notes, task 10 gate)"
                if gate["status"] == "no_go" else
                "selected backend becomes the continuity default; "
                "downstream assembly may proceed"),
        },
        "limitations": list(BAKEOFF_LIMITATIONS),
    }
    report = root / BAKEOFF_FILENAME
    report.write_text(json.dumps(payload, sort_keys=True, indent=2,
                                 allow_nan=False) + "\n")
    return report


def main(argv: Sequence[str] | None = None) -> Path:
    import sys

    args = list(sys.argv[1:] if argv is None else argv)
    if args and args[0] == "bakeoff":
        args = args[1:]
        return run_bakeoff(Path(args[0]) if args else None)
    return run_baseline(Path(args[0]) if args else None)


if __name__ == "__main__":
    print(main())
