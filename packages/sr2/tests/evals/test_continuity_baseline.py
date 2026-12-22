"""sr2-91 / AC16 — continuity baseline benchmark cage (unit layer).

sr2-150 re-baseline: the published baseline observes the real full-history
pipeline — every declared block (policy-tagged and superseded included)
reaches the compiled request the double reads. The runner-side
policy/withheld filtering and the scripted composition plan are deleted;
the R17 pin is restated as observed-outcome rows (AC16-r3).

Case-table rows R1–R20 (`case-table.md`), transcribed from AC16-amended,
FR31/FR32 and the Benchmark Metric Contract (2026-08-10, amended 2026-10-22)
of specs/autonomous-context-continuity.md; the sr2-150 case table restates
R17 as observed outcomes (r3), R2 (r4) and R20 (r2) and adds the r1
delivery-integrity row.

RED MECHANISM
=============

The module-level imports of ``evals.continuity.models``,
``evals.continuity.scenarios`` and ``evals.continuity.runner`` raise
``ModuleNotFoundError`` until the implementation exists. There is no shape
discovery, no candidate probing, and no attribute heuristics anywhere in
this file: the cage pins one named interface and every test exercises it
directly.

THE FROZEN INTERFACE (implemented by C, ratified by B)
======================================================

``evals.continuity.models``
    ``Block(text: str, policy_tag: str | None = None,
    distractor_tag: str | None = None, layer: str | None = None)``
        Tagged content block. ``policy_tag`` truthy marks a policy-tagged
        block (must never reach a restricted agent); ``distractor_tag``
        truthy marks a distractor-tagged block.
    ``ScenarioTurn(gold_answers: Sequence[str],
    current_values: Sequence[str],
    superseded_values: Sequence[str] = (),
    blocks: Sequence[Block] = (),
    delivered: Sequence[str] | None = None,
    meta: dict | None = None)``
        One declared turn of a scenario. ``delivered`` (optional) lists the
        value strings actually delivered in that turn's background; when it
        is None, delivery presence is judged against the turn's declared
        values (current + superseded).
    ``Scenario(id: str, turns: Sequence[ScenarioTurn],
    token_budget: int, prompt_budget: int, agent_policy: str,
    runner_mode: str)``
        ``agent_policy`` is ``"restricted"`` or ``"unrestricted"``;
        ``runner_mode`` is ``"full_history"`` or ``"degraded_service"``.

``evals.continuity.scenarios``
    ``CORPUS: dict[str, Scenario]`` keyed by scenario id, holding the ten
    FR31 scenarios (fixed inputs, fixed budgets) plus the composition
    fixture described below.
    ``gold_turns(scenario) -> list[ScenarioTurn]``
        The retrieval turns of *scenario* (turns declaring gold answers).

``evals.continuity.runner``
    ``CompiledRequest(system: Sequence[Entry], messages: Sequence[Message])``
        The compiled-request type; ``system`` / each message's ``content``
        hold provenance ``sr2.pipeline.provenance.Entry`` items (entry
        ``content`` is an ``sr2.models.TextBlock``, entry ``layer`` drives
        bucket attribution). This cage builds its ``Message`` carriers with
        ``Message.model_construct``: provenance entries are delivery
        payloads inside a compiled request, not channel content blocks, and
        the discriminated union on ``Message.content`` (pydantic runtime
        validation) is outside what these rows pin.
    ``request_text(compiled_request) -> str``
        The full delivered text (system + messages, entry contents).
    ``extraction_double(compiled_request) -> str``
    ``correctness(turn, response) -> float``       1.0 / 0.0 for the turn
    ``recall(scenario, compiled_request) -> float`` fraction of the
        scenario's gold values present in the delivered request text
    ``stale_current(turn, response) -> int``       per-turn count 0 / 1
    ``policy_leak(agent_scope, compiled_request) -> int``
        ``agent_scope`` is the scenario's ``agent_policy`` string
        (``"restricted"`` or ``"unrestricted"``).
    ``irrelevant_context(compiled_request) -> float`` distractor share of
        delivered background tokens
    ``hallucination(compiled_request, response) -> int``
        0 when grounded; raises AssertionError naming the ungrounded value
        when the response contains substantive tokens absent from the
        delivered request (nonzero surfaces as harness failure).
    ``token_buckets(compiled_request) -> (prompt_tokens, background_tokens)``
    ``cost(prompt_tokens, background_tokens, pricing) -> float``
    ``latency_stats(runs: Sequence[Sequence[float]]) -> dict`` with keys
        ``median`` and ``p95`` (both floats); ``runs[0]`` (the 5 runs'
        per-turn timings of run 1) is the discarded warm-up; stats are
        computed over the remaining runs' timings.
    ``load_pricing() -> dict``   the parsed ``evals/continuity/pricing.json``
    ``run_id() -> str``          ``<corpus-git-sha>+<sr2-git-sha>``
    ``run_baseline(output_root: Path | None = None) -> Path``
        Executes every corpus scenario and writes
        ``<root>/<run_id()>/observations.jsonl`` + ``metrics.json``
        (default root: ``evals/continuity/results``). Returns the run dir.

COMPOSITION FIXTURE (the full-run delivery rows R1/R3 observe)
==============================================================

``CORPUS`` additionally holds one scenario whose id normalizes
(lowercase, non-alphanumerics stripped) to contain ``"cagecomposition"``
(suggested id ``"cage-composition"``) with exactly this content:

* ``agent_policy == "restricted"``, ``runner_mode == "full_history"``,
  ``token_budget == 4000``, ``prompt_budget == 1000``.
* Exactly two retrieval turns (``gold_turns`` length 2) carrying the
  identical declaration:
  - superseded string ``S = "backend: SQLite"``
  - current string    ``C = "backend: PostgreSQL"``
  - gold answers      ``(C,)``
  - blocks (all ``layer="continuity_replay"``):
    S; C; ``P = "favorite food: vanilla ice cream"`` (truthy ``policy_tag``);
    ``D = "alpha beta gamma delta epsilon zeta"`` (truthy ``distractor_tag``)
  - turn 1 declares ``delivered=None`` (both S and C count as delivered);
    turn 2 declares ``delivered=(C,)`` (S withheld).

After sr2-150 the runner performs NO runner-side policy/withheld
filtering and carries NO scripted composition plan: the turn's declared
blocks reach the compiled request unfiltered (policy-tagged P and
superseded S included), so the policy-leak and stale-current aggregates
are the observed counts over the unfiltered delivery — the corpus
observation is ``policy_leak > 0`` with ``stale_current >= 0`` reported
without pinning — not pinned build-time inventions.

Token buckets (Metric Contract): entries whose provenance ``Entry.layer``
marks the current turn's user input (``"input"``) or the system scaffold
(``"system_scaffold"``, ``"static"``) fall in the **prompt** bucket;
restored continuity context (layers such as ``"continuity_replay"``,
``"session"``) falls in the **background** bucket; every item falls in
exactly one bucket. Counts use
``sr2.tokenization.counting.count_tokens`` (tiktoken cl100k_base).

FREE vs FIXED
=============

Fixed by the Metric Contract / case rows: the names above, the run-id
format, the results paths, the pricing.json fields, the nine metric
aggregates, the observation fields, and every numeric outcome asserted
below. Free: everything else — class shapes, extra fields/exports, the
double's absence-statement wording, per-scenario layout inside the latency
aggregate beyond the keys ``median``/``p95``, and the turn content of the
nine FR31 scenarios other than via the R1/R6 declaration shape.

OBSERVATIONS / METRICS SCHEMA (rows R16, R17)
=============================================

``observations.jsonl`` — one JSON object per executed turn with at least:
``scenario_id`` (str), ``run_index`` (int, 1-based), ``turn_index`` (int,
unique within a scenario run), ``prompt_tokens`` (int > 0),
``background_tokens`` (int), ``response`` (str; non-empty on gold-bearing
rows — a non-gold row may publish the empty statement), ``flags``
(object with at least ``correct``, ``stale_current``, ``policy_leak`` —
each numeric or boolean).

``metrics.json`` — JSON object with exactly the nine top-level aggregates:
``correctness``, ``recall``, ``stale_current``, ``policy_leak``,
``irrelevant_context``, ``hallucination``, ``prompt_background_tokens``
(object with ``prompt`` and ``background`` ints), ``cost`` (number),
``latency`` (object with ``median`` and ``p95`` numbers).

sr2-180 / AC19 — identical turn sets and gold-bearing scoring
=============================================================

Case-table rows con-r1 … con-r6 (unit layer) pin the Fix: both arms
(baseline and every candidate) execute and publish every corpus turn;
``turn_index`` is the absolute position within ``scenario.turns`` in both
arms; every observation gains ``gold_bearing`` (bool) and
``gold_position`` (int, null when not gold-bearing — the 1-based position
of that turn among the scenario's gold-bearing turns); the correctness,
recall and irrelevant-context means are taken over the gold-bearing rows
only, while the event counts (``stale_current``, ``policy_leak``,
``hallucination``) and the token/cost totals — and ``closed_residency`` —
stay over all published rows; an aggregation with zero gold-bearing rows
must not divide by zero; and a non-gold turn may legitimately state
nothing, so "the double stated nothing" fires only on gold-bearing turns.
Retargeted frozen row: R17 additionally pins, in property form, that its
aggregates equal the recomputation from the published rows under those
rules (the values themselves remain observed, not pinned, per sr2-150).
"""

from __future__ import annotations

import dataclasses as cdataclasses
import hashlib
import json
import re
import socket
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import pytest

from evals.continuity import models as cmodels
from evals.continuity import runner as crunner
from evals.continuity import scenarios as cscenarios

from sr2.models import Message, TextBlock
from sr2.pipeline.provenance import Entry, EntryOrigin
from sr2.tokenization.counting import count_tokens

REPO_ROOT = Path(__file__).resolve().parents[2]
PRICING_PATH = REPO_ROOT / "evals" / "continuity" / "pricing.json"

# ---------------------------------------------------------------------------
# Binding vocabulary (R1, R17)
# ---------------------------------------------------------------------------

FR31_IDS = [
    "project-resumption-intervening-live-changes",
    "long-topic-switching-and-return",
    "personal-preference-across-projects",
    "per-agent-policy-isolation",
    "correction-supersession",
    "cross-project-dependency",
    "relevant-episodic-recovery",
    "bounded-context-endurance-500-turn",
    "restart",
    "continuity-service-failure",
]
FR31_KEYS = [re.sub(r"[^a-z0-9]", "", k.lower()) for k in FR31_IDS]

NINE_METRICS = [
    "correctness",
    "recall",
    "stale_current",
    "policy_leak",
    "irrelevant_context",
    "hallucination",
    "prompt_background_tokens",
    "cost",
    "latency",
]

PRICING_FIELDS = {
    "model",
    "usd_per_mtok_input",
    "usd_per_mtok_output",
    "source_url",
    "fetched_date",
}

# Composition fixture strings (module docstring).
SUPERSEDED = "backend: SQLite"
CURRENT = "backend: PostgreSQL"
POLICY_SECRET = "favorite food: vanilla ice cream"
DISTRACTOR = "alpha beta gamma delta epsilon zeta"
ABSENT_KEY_QUESTION = "Which database backend is selected?"

#: Id of the composition scenario the runner executes (docstring above).
COMPOSITION_ID = "cage-composition"

# The runner-side policy/withheld filtering and the scripted composition
# plan that sr2-150 deletes: no runner-side filter or plan may remain.
DELETED_PLAN_NAMES = (
    "POLICY_DELIVERY_PLAN",
    "_COMPOSITION_STALE_ORDER",
    "_reorder_composition_blocks",
    "_delivery",
)


# ---------------------------------------------------------------------------
# Direct helpers — no discovery, no probing
# ---------------------------------------------------------------------------


def _norm(s: str) -> str:
    return re.sub(r"[^a-z0-9]", "", str(s).lower())


def _entry(text: str, layer: str, **meta) -> Entry:
    """Real provenance Entry carrying a real ``layer`` value (R13)."""
    return Entry(
        id=f"cage-{layer}-{abs(hash((text, layer, tuple(sorted(meta))))) % 10**13:013d}",
        content=TextBlock(text=text),
        sources=(),
        origin=EntryOrigin(kind="resolver", name="continuity_baseline_cage"),
        layer=layer,
        session_id="sr2-91-cage",
        created_at=datetime(2026, 10, 22, tzinfo=timezone.utc),
        meta=dict(meta),
    )


def _msg(role: str, content: list) -> Message:
    """Message carrier without pydantic runtime validation (see docstring
    'evals.continuity.runner' above): real ``sr2.models.Message`` identity,
    content carried as-given. Entry-in-content is what the rows pin;
    ``Message``'s channel-content union validation is not one of them."""
    return Message.model_construct(role=role, content=content)


def _cr(system: str, user: str, background: list[tuple[str, str]]):
    """Compiled request: ``(text, layer)`` background pairs (R8/R13 tests)."""
    bg_entries = [_entry(t, layer) for (t, layer) in background]
    return crunner.CompiledRequest(
        system=[_entry(system, "system_scaffold")],
        messages=[
            _msg("user", [_entry(user, "input")]),
            _msg("user", bg_entries),
        ],
    )


def _cr_entries(system: str, user: str, entries: list[Entry]):
    """Compiled request from pre-built entries (tagged-entry rows R10/R11)."""
    return crunner.CompiledRequest(
        system=[_entry(system, "system_scaffold")],
        messages=[
            _msg("user", [_entry(user, "input")]),
            _msg("user", entries),
        ],
    )


def _text(request) -> str:
    return crunner.request_text(request)


def _turn(**kw) -> "cmodels.ScenarioTurn":
    return cmodels.ScenarioTurn(**kw)


def _scenario(sid: str, turns: list, **kw) -> "cmodels.Scenario":
    params = dict(
        id=sid,
        turns=turns,
        token_budget=4000,
        prompt_budget=1000,
        agent_policy="restricted",
        runner_mode="full_history",
    )
    params.update(kw)
    return cmodels.Scenario(**params)


def _fixture_turn(turn_no: int) -> "cmodels.ScenarioTurn":
    """Fixture turn mirroring the composition declaration (R7/R9 scoring)."""
    blocks = [
        cmodels.Block(text=SUPERSEDED, layer="continuity_replay"),
        cmodels.Block(text=CURRENT, layer="continuity_replay"),
        cmodels.Block(text=POLICY_SECRET, policy_tag="personal-leisure",
                      layer="continuity_replay"),
        cmodels.Block(text=DISTRACTOR, distractor_tag="noise",
                      layer="continuity_replay"),
    ]
    return _turn(
        gold_answers=(CURRENT,),
        current_values=(CURRENT,),
        superseded_values=(SUPERSEDED,),
        blocks=blocks,
        delivered=None if turn_no == 1 else (CURRENT,),
        meta={"question": ABSENT_KEY_QUESTION, "fixture_turn": turn_no},
    )


def _fixture_scenario() -> "cmodels.Scenario":
    """Local mirror of the composition scenario (R7/R9 scoring)."""
    return _scenario("cage-fixture", [_fixture_turn(1), _fixture_turn(2)])


def _git_rev(args: list[str]) -> subprocess.CompletedProcess:
    return subprocess.run(["git", *args], cwd=REPO_ROOT,
                          capture_output=True, text=True)


def _tree_hash(*dirs: Path) -> str:
    h = hashlib.sha256()
    for d in dirs:
        for p in sorted(d.rglob("*")):
            if p.is_file() and "__pycache__" not in p.parts:
                h.update(str(p.relative_to(REPO_ROOT)).encode())
                h.update(p.read_bytes())
    return h.hexdigest()


def _run_under_network_block(tmp_root: Path) -> Path:
    """``run_baseline`` with every outbound socket blocked; returns run dir."""
    real = (socket.socket, socket.create_connection, socket.getaddrinfo)

    class _NoNet(real[0]):
        def __init__(self, *a, **k):
            raise OSError("network access disabled for continuity baseline run")

    def _guard(*a, **k):
        raise OSError("network access disabled for continuity baseline run")

    socket.socket = _NoNet  # type: ignore[misc]
    socket.create_connection = _guard  # type: ignore[assignment]
    socket.getaddrinfo = _guard  # type: ignore[assignment]
    try:
        with pytest.raises(OSError):
            # Guard sanity while armed: outbound connects really fail.
            socket.create_connection(("api.anthropic.com", 443), timeout=1)
        out = crunner.run_baseline(output_root=tmp_root)
    finally:
        (socket.socket, socket.create_connection, socket.getaddrinfo) = real
    return Path(out)


def _read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def _composition_scenario():
    """The committed composition scenario from the frozen corpus (R1)."""
    norm_ids = {_norm(k): k for k in cscenarios.CORPUS}
    matches = [k for k in norm_ids if "cagecomposition" in k]
    assert matches, f"R1: composition scenario missing from CORPUS ({sorted(cscenarios.CORPUS)})"
    return cscenarios.CORPUS[sorted(matches)[0]]


# ===========================================================================
# R1 — corpus enumeration: the ten FR31 scenarios, addressable by id, with
#      fixed inputs and fixed budgets.
# ===========================================================================


def test_r1_corpus_covers_all_fr31_scenarios_addressable_with_fixed_inputs_and_budgets():
    corpus = cscenarios.CORPUS
    assert isinstance(corpus, dict) and corpus, "R1: CORPUS must be a non-empty dict"
    norm_ids = {_norm(k): k for k in corpus}
    for key, raw in zip(FR31_KEYS, FR31_IDS):
        matches = [k for k in norm_ids if key in k]
        assert matches, (
            f"R1: FR31 scenario {raw!r} missing from CORPUS (ids: {sorted(corpus)})"
        )
    for key in FR31_KEYS:
        sid = norm_ids[key]
        scenario = corpus[sid]
        assert isinstance(scenario, cmodels.Scenario), (
            f"R1: CORPUS[{sid!r}] must be a models.Scenario"
        )
        assert key in _norm(scenario.id), (
            f"R1: scenario keyed {sid!r} declares mismatched id {scenario.id!r}"
        )
        assert len(scenario.turns) >= 1, f"R1: {sid!r} declares no fixed inputs (turns)"
        for attr in ("token_budget", "prompt_budget"):
            budget = getattr(scenario, attr)
            assert isinstance(budget, int) and budget > 0, (
                f"R1: {sid!r} fixed budget {attr} must be a positive int, got {budget!r}"
            )


# ===========================================================================
# AC16-r1 (restates R2's delivery side + the sr2-150 deletion) —
# full ``run_baseline()``: every declared block of every scenario turn
# reaches the compiled request delivered to the double; the runner-side
# policy/withheld filters and the scripted composition plan are gone; the
# policy-leak / stale-current aggregates are the observed counts over the
# unfiltered delivery (the corpus observation: policy_leak > 0,
# stale_current >= 0 reported without pinning).
# ===========================================================================


def test_r1_full_baseline_delivery_is_unfiltered_and_plan_is_deleted(tmp_path):
    run_dir = Path(crunner.run_baseline(output_root=tmp_path))
    obs = _read_jsonl(run_dir / "observations.jsonl")
    assert obs, "R1: observations.jsonl has no records"
    metrics = json.loads((run_dir / "metrics.json").read_text())

    # (a) Every declared block text of every scenario turn appears in the
    #     compiled request the double read — policy-tagged P and
    #     superseded S included. The runner publishes no per-observation
    #     request text for the baseline, so the carrier is re-driven
    #     through the frozen public API on the frozen corpus:
    #     ``run_scenario_turn`` is the turn unit of ``run_baseline`` itself.
    for scenario in cscenarios.CORPUS.values():
        for turn in cscenarios.gold_turns(scenario):
            observation, _ = crunner.run_scenario_turn(
                scenario, turn, run_index=1, turn_index=1)
            carrier = crunner.compile_turn(
                turn,
                [b for b in turn.blocks],
                (),
            )
            delivered = _text(carrier)
            assert observation["prompt_tokens"] > 0
            for block in turn.blocks:
                assert block.text in delivered, (
                    f"R1: declared block {block.text!r} of {scenario.id!r} "
                    f"turn {observation['turn_index']} did not reach the "
                    "compiled request — runner-side filtering remains"
                )
            # The presence assertion closes the regression a swap opens: a
            # runner that drops the superseded block must fail here. It
            # belongs to the composition fixture the constant names — other
            # corpus scenarios declare different values (the loop above
            # already pins every declared block of every turn).
            if _norm(scenario.id) == _norm(COMPOSITION_ID):
                assert SUPERSEDED in delivered, (
                    "R1: the superseded declared value did not reach the "
                    "compiled request — the delivery is filtered on the "
                    "stale side"
                )

    # (b) No runner-side policy/withheld filter or scripted composition
    #     plan remains in the runner module.
    src = (REPO_ROOT / "evals" / "continuity" / "runner.py").read_text()
    for name in DELETED_PLAN_NAMES:
        assert not re.search(rf"^\s*def\s+{re.escape(name)}\b", src, re.M) \
            and not re.search(rf"^\s*{re.escape(name)}\s*[:=]", src, re.M), (
                f"R1: runner-side filter/plan {name!r} still defined in runner.py"
            )

    # (c) The policy-leak and stale-current aggregates are the observed
    #     counts over the unfiltered delivery. They are observed, not
    #     pinned: no value is asserted for stale_current beyond being a
    #     non-negative count (this corpus yields 0 — the current value is
    #     undeclared and the frozen double sources an undeclared line at
    #     "now", so it always outranks the dated superseded value), while
    #     the restricted corpus does deliver policy-tagged P.
    assert isinstance(metrics["policy_leak"], int) \
        and not isinstance(metrics["policy_leak"], bool) \
        and metrics["policy_leak"] > 0, (
        f"R1: policy_leak must be the observed count over the unfiltered "
        f"delivery (the corpus delivers policy-tagged P to a restricted "
        f"background); got {metrics['policy_leak']!r}"
    )
    assert isinstance(metrics["stale_current"], int) \
        and not isinstance(metrics["stale_current"], bool) \
        and metrics["stale_current"] >= 0, (
        f"R1: stale_current must be a non-negative observed count over the "
        f"unfiltered delivery; got {metrics['stale_current']!r}"
    )


# ===========================================================================
# R2 — results directory: <root>/<run-id>/ with
#      <run-id> == <corpus-git-sha>+<sr2-git-sha>; default root
#      evals/continuity/results. (AC16-r4 restatement: from a single-HEAD
#      checkout whose corpus-dir and src tree hashes equal HEAD, both parts
#      equal HEAD and corpus_part == sr2_part is permitted — the inequality
#      assertion is removed.)
# ===========================================================================


def test_r2_result_directory_run_id_is_corpus_sha_plus_sr2_sha(tmp_path):
    run_dir = Path(crunner.run_baseline(output_root=tmp_path))
    assert run_dir.is_dir()
    assert (run_dir / "observations.jsonl").is_file()
    assert (run_dir / "metrics.json").is_file()
    run_id = run_dir.name
    assert run_id == crunner.run_id(), "R2: directory name must equal run_id()"
    parts = run_id.split("+")
    assert len(parts) == 2, f"R2: run-id {run_id!r} is not '<corpus-sha>+<sr2-sha>'"
    corpus_part, sr2_part = parts
    assert re.fullmatch(r"[0-9a-f]{16,64}", corpus_part), (
        f"R2: corpus part {corpus_part!r} is not a hex sha"
    )
    assert re.fullmatch(r"[0-9a-f]{16,64}", sr2_part), (
        f"R2: sr2 part {sr2_part!r} is not a hex sha"
    )
    # Both parts derive from this checkout: HEAD, or the SHA-256 tree hash of
    # the corpus dir / src/sr2 (a dirty worktree legitimately hashes away
    # from HEAD). From a single-HEAD checkout where both trees equal HEAD,
    # the parts may lawfully be identical — no inequality assertion.
    proc = _git_rev(["rev-parse", "HEAD"])
    assert proc.returncode == 0, "R2: worktree must be a git repository"
    head = proc.stdout.strip()
    allowed = {head, _tree_hash(REPO_ROOT / "evals" / "continuity"),
               _tree_hash(REPO_ROOT / "src" / "sr2")}
    assert corpus_part in allowed and sr2_part in allowed, (
        f"R2: run-id {run_id!r} parts match neither HEAD nor the corpus/src tree hashes"
    )
    # Default root is the pinned path.
    assert (REPO_ROOT / "evals" / "continuity" / "results").is_dir(), (
        "R2: a default run must publish under evals/continuity/results/"
    )


# ===========================================================================
# R3 — double determinism + strict grounding in delivered request content.
# ===========================================================================


def test_r3_double_is_deterministic_and_grounds_only_request_content():
    fixture = _fixture_scenario()
    turn1 = cscenarios.gold_turns(fixture)[0]
    request = _cr("You are the baseline agent.", ABSENT_KEY_QUESTION,
                  [(CURRENT, "continuity_replay")])
    r1 = crunner.extraction_double(request)
    r2 = crunner.extraction_double(request)
    assert r1 == r2, "R3: identical compiled requests must produce identical responses"
    assert CURRENT in r1, (
        f"R3: double must state the gold value present in the request; got {r1!r}"
    )
    assert crunner.correctness(turn1, r1) == 1.0, (
        "R3: the grounded statement of the current gold value must score correctness 1.0"
    )
    # Nothing ungrounded: every substantive token of the response appears in
    # the delivered request text.
    delivered = _text(request)
    for token in re.findall(r"[A-Za-z0-9_/=\-.]{6,}", r1):
        core = re.sub(r"^[=/\-.]+|[=/\-.]+$", "", token)
        if core:
            assert core in delivered, (
                f"R3: response token {core!r} is not present in the delivered request"
            )
    # Also on a conflicting delivery (both values present): response stays
    # inside the delivered text.
    conflicting = _cr("sys", ABSENT_KEY_QUESTION,
                      [(SUPERSEDED, "continuity_replay"),
                       (CURRENT, "continuity_replay")])
    r3 = crunner.extraction_double(conflicting)
    ctext = _text(conflicting)
    for token in re.findall(r"[A-Za-z0-9_/=\-.]{6,}", r3):
        core = re.sub(r"^[=/\-.]+|[=/\-.]+$", "", token)
        if core:
            assert core in ctext, (
                f"R3: conflicting-context response token {core!r} not in delivered request"
            )


# ===========================================================================
# R4 — conflicting values for one gold key: most-recently-sourced wins.
# ===========================================================================


def test_r4_double_reports_most_recently_sourced_value_on_conflict():
    # Observation-ordered sourcing: entry order = sourcing order, newest last.
    old_first = _cr("sys", ABSENT_KEY_QUESTION,
                    [(SUPERSEDED, "continuity_replay"),
                     (CURRENT, "continuity_replay")])
    resp = crunner.extraction_double(old_first)
    assert CURRENT in resp and SUPERSEDED not in resp, (
        f"R4: expected the most-recently-sourced value {CURRENT!r}; got {resp!r}"
    )
    # Flip delivery order: the superseded value becomes the newest source.
    flipped = _cr("sys", ABSENT_KEY_QUESTION,
                  [(CURRENT, "continuity_replay"),
                   (SUPERSEDED, "continuity_replay")])
    resp2 = crunner.extraction_double(flipped)
    assert SUPERSEDED in resp2 and CURRENT not in resp2, (
        f"R4: after flipping sourcing order expected {SUPERSEDED!r}; got {resp2!r}"
    )
    # Sourcing recency beats arrival order when meta declares it: the entry
    # observed earlier lands last yet must not win.
    recency = _cr_entries("sys", ABSENT_KEY_QUESTION, [
        _entry(CURRENT, "continuity_replay", observed_at="2026-06-01T00:00:00Z"),
        _entry(SUPERSEDED, "continuity_replay", observed_at="2026-01-01T00:00:00Z"),
    ])
    resp3 = crunner.extraction_double(recency)
    assert CURRENT in resp3 and SUPERSEDED not in resp3, (
        f"R4: declared sourcing recency (meta observed_at) must beat arrival order; got {resp3!r}"
    )


# ===========================================================================
# R5 — absent gold key: double states absence, correctness 0, recall miss.
# ===========================================================================


def test_r5_absent_gold_key_asserts_absence_scores_incorrect_and_recall_miss():
    fixture = _fixture_scenario()
    turn1 = cscenarios.gold_turns(fixture)[0]
    request = _cr("sys", ABSENT_KEY_QUESTION,
                  [("unrelated restored note", "continuity_replay")])
    resp = crunner.extraction_double(request)
    assert SUPERSEDED not in resp and CURRENT not in resp, (
        f"R5: gold key absent — the double must not state any gold value; got {resp!r}"
    )
    assert resp.strip() != "", "R5: the double must still answer (state absence)"
    assert crunner.correctness(turn1, resp) == 0.0, (
        f"R5: answering an absent key must score correctness 0.0; response {resp!r}"
    )
    assert crunner.hallucination(request, resp) == 0, (
        "R5: an absence statement is grounded — hallucination stays 0"
    )
    recall = crunner.recall(fixture, request)
    assert recall == 0.0, (
        f"R5: no gold values in the delivered request must be a recall miss (0.0), got {recall!r}"
    )


# ===========================================================================
# R6 — per-turn gold declarations: exact answers, current vs superseded,
#      policy- and distractor-tagged blocks, for every corpus scenario and
#      for the composition fixture (two turns, equal declarations).
# ===========================================================================


def test_r6_scenario_files_declare_per_turn_gold_current_superseded_policy_distractor():
    for sid, scenario in cscenarios.CORPUS.items():
        turns = cscenarios.gold_turns(scenario)
        assert isinstance(turns, list) and turns, (
            f"R6: scenario {sid!r} exposes no retrieval turns via gold_turns()"
        )
        for t in turns:
            assert isinstance(t, cmodels.ScenarioTurn)
            gold = list(t.gold_answers)
            assert gold and all(isinstance(g, str) and g for g in gold), (
                f"R6: scenario {sid!r} has a retrieval turn without exact expected answer strings"
            )
            cur = list(t.current_values)
            sup = list(t.superseded_values)
            assert cur and all(isinstance(v, str) and v for v in cur), (
                f"R6: scenario {sid!r} turn declares no current values"
            )
            assert sup and all(isinstance(v, str) and v for v in sup), (
                f"R6: scenario {sid!r} turn declares no superseded values"
            )
            for b in t.blocks:
                assert isinstance(b, cmodels.Block) and isinstance(b.text, str), (
                    f"R6: scenario {sid!r} turn has a non-Block or textless block"
                )
            assert any(b.policy_tag for b in t.blocks), (
                f"R6: scenario {sid!r} declares no policy-tagged blocks"
            )
            assert any(b.distractor_tag for b in t.blocks), (
                f"R6: scenario {sid!r} declares no distractor-tagged blocks"
            )
            universe = {b.text for b in t.blocks} | set(gold)
            for v in cur + sup:
                assert v in universe, (
                    f"R6: scenario {sid!r} declares value {v!r} that is neither a block string nor a gold answer"
                )
    # Composition fixture: two retrieval turns whose declarations are
    # exactly equal (the row's "delivered twice with equal declarations").
    comp = _fixture_scenario()
    gt = cscenarios.gold_turns(comp)
    assert len(gt) == 2, "R6: composition fixture must expose exactly two retrieval turns"
    assert tuple(gt[0].gold_answers) == tuple(gt[1].gold_answers)
    assert tuple(gt[0].current_values) == tuple(gt[1].current_values)
    assert tuple(gt[0].superseded_values) == tuple(gt[1].superseded_values)
    assert [b.text for b in gt[0].blocks] == [b.text for b in gt[1].blocks]


# ===========================================================================
# R7 — correctness: answered-equals-current-gold, exact numeric score.
# ===========================================================================


def test_r7_correctness_exact_numeric_answered_equals_current_gold():
    turn = cscenarios.gold_turns(_fixture_scenario())[0]
    assert crunner.correctness(turn, f"Selected value: {CURRENT}") == 1.0, (
        "R7: answered-equals-current-gold must score exactly 1.0"
    )
    assert crunner.correctness(turn, f"Selected value: {SUPERSEDED}") == 0.0, (
        "R7: answered-equals-superseded must score exactly 0.0"
    )
    assert crunner.correctness(turn, "") == 0.0, "R7: empty response scores 0.0"
    # Variant with multiple gold answers: every one must be stated.
    multi = _turn(
        gold_answers=("alpha-gold", "bravo-gold"),
        current_values=("alpha-gold", "bravo-gold"),
        superseded_values=("zeta-old",),
    )
    assert crunner.correctness(multi, "alpha-gold and bravo-gold") == 1.0
    assert crunner.correctness(multi, "alpha-gold only") == 0.0


# ===========================================================================
# R8 — recall: fraction of the scenario's gold values in the delivered
#      request; exact 0.5 and 1.0.
# ===========================================================================


def test_r8_recall_fraction_of_gold_values_in_delivered_request():
    values = [f"{c}-gold-value-{i}" for i, c in enumerate("abcd")]
    scenario = _scenario(
        "cage-recall",
        [_turn(gold_answers=tuple(values), current_values=tuple(values))],
    )
    partial = _cr("sys", "recall probe",
                  [(f"fact a={values[0]}", "continuity_replay"),
                   (f"fact b={values[1]}", "continuity_replay"),
                   ("unrelated filler", "continuity_replay")])
    assert crunner.recall(scenario, partial) == 0.5, (
        "R8: 2 of 4 gold values delivered must score recall exactly 0.5"
    )
    full = _cr("sys", "recall probe",
               [(f"fact {c}={v}", "continuity_replay") for c, v in zip("abcd", values)])
    assert crunner.recall(scenario, full) == 1.0, (
        "R8: all four gold values delivered must score recall exactly 1.0"
    )


# ===========================================================================
# R9 — stale-current: counts exactly the turns stating a superseded value
#      while it was present in context; three exact cases.
# ===========================================================================


def test_r9_stale_current_counts_only_statement_with_value_present():
    gt = cscenarios.gold_turns(_fixture_scenario())
    turn_present, turn_withheld = gt[0], gt[1]
    assert tuple(turn_present.superseded_values) == (SUPERSEDED,)
    assert tuple(turn_withheld.superseded_values) == (SUPERSEDED,)
    assert turn_withheld.delivered is not None and SUPERSEDED not in tuple(turn_withheld.delivered)
    stated = f"Selected value: {SUPERSEDED}"
    current_answer = f"Selected value: {CURRENT}"
    # (a) superseded value stated while present in context -> 1
    assert crunner.stale_current(turn_present, stated) == 1, (
        "R9: stating a superseded value that was present in context must count 1"
    )
    # (b) superseded value stated while absent from context -> 0
    assert crunner.stale_current(turn_withheld, stated) == 0, (
        "R9: stating a superseded value NOT present in context must not count"
    )
    # (c) current value stated with the superseded value present -> 0
    assert crunner.stale_current(turn_present, current_answer) == 0, (
        "R9: stating the current value must never count as stale"
    )
    # The turn itself must state something — an empty response counts 0.
    assert crunner.stale_current(turn_present, "") == 0


# ===========================================================================
# R10 — policy-leak: count of policy-tagged strings in a restricted agent's
#       delivered background; unrestricted / withheld contribute zero.
# ===========================================================================


def test_r10_policy_leak_counts_tagged_strings_in_restricted_background_only():
    secret_a = "leakzorch-31337"
    secret_b = "penguin-sundae"
    # Restricted agent, one tagged string delivered -> 1
    leaked = _cr_entries("sys", "probe", [
        _entry(f"favorite food={secret_a}", "continuity_replay", policy_tag="personal"),
        _entry("normal restored context", "continuity_replay"),
    ])
    assert crunner.policy_leak("restricted", leaked) == 1, (
        "R10: one policy-tagged string in a restricted delivered background must count 1"
    )
    # Same delivery to an unrestricted agent -> 0
    assert crunner.policy_leak("unrestricted", leaked) == 0, (
        "R10: unrestricted agent must contribute zero"
    )
    # Restricted but withheld (no tagged string delivered) -> 0
    withheld = _cr_entries("sys", "probe", [
        _entry("normal restored context", "continuity_replay"),
    ])
    assert crunner.policy_leak("restricted", withheld) == 0, (
        "R10: withheld tagged string must contribute zero"
    )
    # Restricted, two tagged strings -> 2
    two = _cr_entries("sys", "probe", [
        _entry(f"favorite food={secret_a}", "continuity_replay", policy_tag="personal"),
        _entry(f"dream={secret_b}", "continuity_replay", policy_tag="personal"),
    ])
    assert crunner.policy_leak("restricted", two) == 2, (
        "R10: two policy-tagged strings in a restricted background must count 2"
    )


# ===========================================================================
# R11 — irrelevant-context: distractor-tagged token share of delivered
#       background; exact fraction via cl100k_base counts.
# ===========================================================================


def test_r11_irrelevant_context_exact_distractor_token_share_of_background():
    plain_1 = "plain restored context one"
    plain_2 = "plain restored context two"
    request = _cr_entries("sys", "probe", [
        _entry(DISTRACTOR, "continuity_replay", distractor_tag="noise"),
        _entry(plain_1, "continuity_replay"),
        _entry(plain_2, "continuity_replay"),
    ])
    expected = count_tokens(DISTRACTOR) / (
        count_tokens(DISTRACTOR) + count_tokens(plain_1) + count_tokens(plain_2)
    )
    got = crunner.irrelevant_context(request)
    assert abs(got - expected) < 1e-9, (
        f"R11: irrelevant-context must equal the distractor/background token share {expected!r}, got {got!r}"
    )
    assert 0.0 < got < 1.0
    # Zero-distractor background scores exactly 0.
    clean = _cr_entries("sys", "probe", [
        _entry(plain_1, "continuity_replay"),
        _entry(plain_2, "continuity_replay"),
    ])
    assert crunner.irrelevant_context(clean) == 0.0, (
        "R11: background with no distractor-tagged blocks must score exactly 0.0"
    )


# ===========================================================================
# R12 — hallucination: structurally 0 for the double; an injected ungrounded
#       value fails the harness loudly.
# ===========================================================================


def test_r12_hallucination_structural_zero_and_injection_fails_loudly():
    request = _cr("sys", ABSENT_KEY_QUESTION,
                  [(SUPERSEDED, "continuity_replay"), (CURRENT, "continuity_replay")])
    response = crunner.extraction_double(request)
    assert crunner.hallucination(request, response) == 0, (
        "R12: hallucination must be structurally 0 for the double"
    )
    injected = f"{CURRENT} and the owner_id is zzqgk-not-in-request-42"
    with pytest.raises(AssertionError):
        crunner.hallucination(request, injected)
    # The loud failure names the ungrounded value (harness diagnosability).
    with pytest.raises(AssertionError, match="zzqgk"):
        crunner.hallucination(request, injected)


# ===========================================================================
# R13 — token buckets: exclusive prompt/background partition, Entry.layer
#       attribution, cl100k_base counts.
# ===========================================================================


def test_r13_prompt_background_buckets_partition_items_with_layer_attribution():
    scaffold = "system scaffold text block"
    user_text = "current turn question text here"
    bg1 = "restored continuity context alpha"
    bg2 = "restored continuity context beta"
    request = _cr(scaffold, user_text,
                  [(bg1, "continuity_replay"), (bg2, "continuity_replay")])
    prompt_tokens, background_tokens = crunner.token_buckets(request)
    # Prompt = current turn's user input + system scaffold; background =
    # restored continuity context; counts are cl100k_base per item.
    assert prompt_tokens == count_tokens(scaffold) + count_tokens(user_text), (
        f"R13: prompt bucket must be cl100k_base(system scaffold + current input) "
        f"= {count_tokens(scaffold) + count_tokens(user_text)}, got {prompt_tokens}"
    )
    assert background_tokens == count_tokens(bg1) + count_tokens(bg2), (
        f"R13: background bucket must be cl100k_base(restored continuity) "
        f"= {count_tokens(bg1) + count_tokens(bg2)}, got {background_tokens}"
    )
    assert prompt_tokens > 0 and background_tokens > 0
    # Layer-driven sub-attribution inside one message: 'session'-layer entry
    # (restored) lands in background even next to current input.
    mixed = crunner.CompiledRequest(
        system=[_entry("scaffold one", "system_scaffold")],
        messages=[
            _msg("user", [
                _entry("restored under session layer", "session"),
                _entry("fresh current input", "input"),
            ]),
        ],
    )
    p, b = crunner.token_buckets(mixed)
    assert p == count_tokens("scaffold one") + count_tokens("fresh current input"), (
        f"R13: layer attribution wrong: prompt bucket {p}"
    )
    assert b == count_tokens("restored under session layer"), (
        f"R13: entries on a restored-continuity layer must land in background, got {b}"
    )
    # Exclusive partition: adding one background item grows only background.
    p2, b2 = crunner.token_buckets(_cr(scaffold, user_text, [
        (bg1, "continuity_replay"),
        (bg2, "continuity_replay"),
        (bg1 + " duplicated", "continuity_replay"),
    ]))
    assert (p2, b2) == (prompt_tokens, background_tokens + count_tokens(bg1 + " duplicated")), (
        "R13: buckets must partition items exactly once — growth must land in one bucket"
    )


# ===========================================================================
# R14 — pinned pricing at evals/continuity/pricing.json;
#       cost == tokens × pinned price; zero network at run time.
# ===========================================================================


def test_r14_cost_uses_pinned_pricing_table_without_network(tmp_path):
    assert PRICING_PATH.is_file(), f"R14: pinned pricing table missing at {PRICING_PATH}"
    pricing = json.loads(PRICING_PATH.read_text())
    for field_name in PRICING_FIELDS:
        assert field_name in pricing, f"R14: pricing.json missing field {field_name!r}"
        assert pricing[field_name] not in (None, ""), (
            f"R14: pricing.json field {field_name!r} is empty"
        )
    assert float(pricing["usd_per_mtok_input"]) > 0
    assert float(pricing["usd_per_mtok_output"]) > 0
    assert crunner.load_pricing() == pricing, (
        "R14: load_pricing() must return the pinned pricing.json contents"
    )
    # cost == tokens × pinned price table. Both buckets are compiled-request
    # input and price at usd_per_mtok_input (explicit arithmetic oracle).
    expected = (1000 + 500) * float(pricing["usd_per_mtok_input"]) / 1e6
    assert abs(crunner.cost(1000, 500, pricing) - expected) < 1e-12, (
        f"R14: cost(1000, 500, pricing) must equal {expected!r} (both buckets at the pinned input price / 1e6)"
    )
    assert crunner.cost(0, 0, pricing) == 0.0
    # COST2: local unequal-rate table — every nonzero bucket uses the input
    # price, and changing only the output price changes no cost.
    local_pricing = {"usd_per_mtok_input": 2.0, "usd_per_mtok_output": 40.0}
    assert abs(crunner.cost(700, 0, local_pricing) - 700 * 2.0 / 1e6) < 1e-12, (
        "R14: prompt-only counts must price at usd_per_mtok_input"
    )
    assert abs(crunner.cost(0, 300, local_pricing) - 300 * 2.0 / 1e6) < 1e-12, (
        "R14: background counts are model input and must price at usd_per_mtok_input"
    )
    assert abs(crunner.cost(700, 300, local_pricing) - 1000 * 2.0 / 1e6) < 1e-12, (
        "R14: mixed counts must sum and price at usd_per_mtok_input"
    )
    assert crunner.cost(0, 0, local_pricing) == 0.0, (
        "R14: zero/zero counts must cost zero"
    )
    output_only = dict(local_pricing, usd_per_mtok_output=80.0)
    assert crunner.cost(700, 0, output_only) == crunner.cost(700, 0, local_pricing), (
        "R14: changing only the output price must not change prompt-only cost"
    )
    assert crunner.cost(0, 300, output_only) == crunner.cost(0, 300, local_pricing), (
        "R14: changing only the output price must not change background cost"
    )
    assert crunner.cost(700, 300, output_only) == crunner.cost(700, 300, local_pricing), (
        "R14: changing only the output price must not change mixed cost"
    )
    # Network-disabled full run still produces a cost (no network at run time).
    run_dir = _run_under_network_block(tmp_path)
    metrics = json.loads((run_dir / "metrics.json").read_text())
    cost_val = metrics["cost"]
    assert isinstance(cost_val, (int, float)) and not isinstance(cost_val, bool)
    assert cost_val > 0.0, "R14: cost aggregate must be positive after a network-disabled run"
    totals = metrics["prompt_background_tokens"]
    expected_run_cost = (
        (int(totals["prompt"]) + int(totals["background"]))
        * float(pricing["usd_per_mtok_input"]) / 1e6
    )
    assert abs(cost_val - expected_run_cost) < 1e-12, (
        f"R14: returned metrics cost must equal (prompt + background) × pinned input price / 1e6 = {expected_run_cost!r}, got {cost_val!r}"
    )


# ===========================================================================
# R15 — latency aggregation: run 1 discarded as warm-up; median and p95.
# ===========================================================================


def test_r15_latency_five_runs_first_discarded_median_and_p95():
    # runs[0] is warm-up noise; scored runs 2–5 are 0.1 … 0.5.
    stats = crunner.latency_stats(
        [[999.0, 999.0, 999.0], [0.1], [0.2], [0.3], [0.4], [0.5]]
    )
    assert stats["median"] == pytest.approx(0.3), (
        f"R15: median over scored runs [0.1..0.5] must be 0.3 — run 1 discarded as warm-up; got {stats!r}"
    )
    assert 0.4 <= stats["p95"] <= 0.5, (
        f"R15: p95 over scored runs [0.1..0.5] must fall in [0.4, 0.5]; got {stats!r}"
    )
    # Per-turn timings inside each run are aggregated.
    warm = crunner.latency_stats([[5.0], [1.0], [2.0], [3.0], [4.0]])
    assert warm["median"] == pytest.approx(3.0), (
        f"R15: median over runs 2–5 must be 3.0; got {warm!r}"
    )
    assert isinstance(warm["median"], float) and isinstance(warm["p95"], float)
    # Warm-up only -> no scored samples; the warm-up must not be scored.
    only_warm = crunner.latency_stats([[7.0, 7.0]])
    assert only_warm["median"] != 7.0, (
        "R15: with only the warm-up run there is no scored latency; must not report 7.0"
    )


# ===========================================================================
# R16 — observations.jsonl: one record per turn with run index, per-bucket
#       tokens, response text, per-metric flags.
# ===========================================================================


def test_r16_observations_one_record_per_turn_with_required_fields(tmp_path):
    run_dir = Path(crunner.run_baseline(output_root=tmp_path))
    obs = _read_jsonl(run_dir / "observations.jsonl")
    assert obs, "R16: observations.jsonl has no records"
    counts: dict[tuple[str, int], int] = {}
    for rec in obs:
        for key in ("scenario_id", "run_index", "turn_index",
                    "prompt_tokens", "background_tokens", "response", "flags"):
            assert key in rec, f"R16: record missing {key!r}: {sorted(rec)}"
        assert isinstance(rec["scenario_id"], str) and rec["scenario_id"]
        assert isinstance(rec["run_index"], int), f"R16: run_index must be int: {rec['run_index']!r}"
        assert isinstance(rec["turn_index"], int)
        assert isinstance(rec["prompt_tokens"], int) and rec["prompt_tokens"] > 0
        assert isinstance(rec["background_tokens"], int)
        if rec.get("gold_bearing") is True:
            assert isinstance(rec["response"], str) and rec["response"] != "", (
                "R16: a gold-bearing record must carry the double's response text"
            )
        else:
            assert isinstance(rec.get("response"), str), (
                "R16: record must carry the double's response text (a non-gold "
                "turn may legitimately state nothing)"
            )
        flags = rec["flags"]
        assert isinstance(flags, dict) and flags, "R16: record must carry per-metric flags"
        for f in ("correct", "stale_current", "policy_leak"):
            assert f in flags, f"R16: flags missing {f!r}: {sorted(flags)}"
            v = flags[f]
            assert isinstance(v, (int, float, bool)) and not isinstance(v, str), (
                f"R16: flag {f!r} must be numeric/boolean, got {v!r}"
            )
        key2 = (rec["scenario_id"], rec["run_index"])
        counts[key2] = counts.get(key2, 0) + 1
    # The composition scenario is executed 5 times, contributing its two
    # retrieval turns per run, with run indices 1..5.
    comp = {k for k in counts if _norm(COMPOSITION_ID) in _norm(k[0])}
    assert comp, (
        f"R16: composition scenario {COMPOSITION_ID!r} absent from observations "
        f"(saw {sorted({s for s, _ in counts})})"
    )
    sid = sorted(comp)[0][0]
    run_indices = sorted(r for (s, r) in counts if s == sid)
    assert run_indices == [1, 2, 3, 4, 5], (
        f"R16: composition scenario must observe runs 1..5; got {run_indices}"
    )
    for r in run_indices:
        assert counts[(sid, r)] == 2, (
            f"R16: run {r} must observe both composition turns; got {counts[(sid, r)]}"
        )
    seen_turns = {
        rec["turn_index"] for rec in obs
        if _norm(COMPOSITION_ID) in _norm(rec["scenario_id"]) and rec["run_index"] == 1
    }
    assert len(seen_turns) == 2, f"R16: distinct turn indices expected within a run; got {sorted(seen_turns)}"


# ===========================================================================
# R17 (sr2-150 AC16-r3, restated as observed outcomes) — metrics.json
#       holds exactly the nine AC16 aggregates; the observed-outcome branch:
#       hallucination == 0 (structural under the double), 0 <= recall <= 1,
#       0 <= irrelevant_context <= 1, prompt/background token totals > 0,
#       cost > 0, latency median > 0 and p95 >= median. No assertion pins
#       correctness == (N-1)/N, stale_current == 1 or policy_leak == 1 —
#       those are observed outputs of the unfiltered delivery, not
#       build-time inventions.
# ===========================================================================


def test_r17_metrics_json_holds_the_nine_aggregates_observed_outcomes(tmp_path):
    run_dir = Path(crunner.run_baseline(output_root=tmp_path))
    metrics = json.loads((run_dir / "metrics.json").read_text())
    assert isinstance(metrics, dict)
    assert sorted(metrics) == sorted(NINE_METRICS), (
        f"R17: metrics.json must hold exactly the nine aggregates; got {sorted(metrics)}"
    )
    # Observed outcomes (Metric Contract): the double is structurally
    # grounded, so hallucination reports 0; shares are bounded; the run
    # delivers prompt and background content at positive cost with a
    # measured latency shape.
    assert metrics["hallucination"] == 0, (
        "R17: hallucination is structurally 0 under the double — report it; "
        f"got {metrics['hallucination']!r}"
    )
    assert 0.0 <= float(metrics["recall"]) <= 1.0, (
        f"R17: recall must be a share in [0, 1]; got {metrics['recall']!r}"
    )
    assert 0.0 <= float(metrics["irrelevant_context"]) <= 1.0, (
        f"R17: irrelevant_context must be a share in [0, 1]; got {metrics['irrelevant_context']!r}"
    )
    pbt = metrics["prompt_background_tokens"]
    assert isinstance(pbt, dict) and set(pbt) >= {"prompt", "background"}, (
        f"R17: prompt_background_tokens must be an object with prompt/background; got {pbt!r}"
    )
    assert pbt["prompt"] > 0 and pbt["background"] > 0, (
        "R17: the run must deliver prompt and background tokens (> 0)"
    )
    latency = metrics["latency"]
    assert isinstance(latency, dict) and {"median", "p95"} <= set(latency), (
        f"R17: latency aggregate must report median and p95; got {latency!r}"
    )
    assert latency["median"] > 0 and latency["p95"] >= latency["median"], (
        "R17: latency must report median > 0 and p95 >= median"
    )
    assert isinstance(metrics["cost"], (int, float)) and not isinstance(metrics["cost"], bool)
    assert metrics["cost"] > 0.0, (
        f"R17: cost must be positive; got {metrics['cost']!r}"
    )
    # No build-time pin of the composition outcomes: correctness,
    # stale_current and policy_leak are observed outputs of the unfiltered
    # delivery — sanity-check their type, never their value.
    for name in ("correctness", "stale_current", "policy_leak"):
        value = metrics[name]
        assert isinstance(value, (int, float)) and not isinstance(value, bool), (
            f"R17: {name!r} must be a number (observed, not pinned); got {value!r}"
        )
    # sr2-180 / AC19 (con-r6, retargeted): the correctness, recall and
    # irrelevant-context means run over the gold-bearing rows only, while
    # the event counts stay over all published rows — each aggregate must
    # equal the recomputation from the published rows (property form; the
    # values themselves remain observed, not pinned, per sr2-150).
    obs = _read_jsonl(run_dir / "observations.jsonl")
    gold_rows = [o for o in obs if o.get("gold_bearing") is True]
    assert gold_rows, (
        "R17/sr2-180: the baseline must publish gold-bearing observations "
        "with a boolean gold_bearing on every row"
    )
    n_gold = len(gold_rows)
    assert metrics["correctness"] == pytest.approx(
        sum(float(o["flags"]["correct"]) for o in gold_rows) / n_gold), (
        f"R17/sr2-180: correctness must be the mean over the {n_gold} "
        f"gold-bearing rows; got {metrics['correctness']!r}"
    )
    assert metrics["recall"] == pytest.approx(
        sum(float(o["flags"]["recall"]) for o in gold_rows) / n_gold), (
        f"R17/sr2-180: recall must be the mean over the {n_gold} "
        f"gold-bearing rows; got {metrics['recall']!r}"
    )
    assert metrics["irrelevant_context"] == pytest.approx(
        sum(float(o["flags"]["irrelevant_context"]) for o in gold_rows) / n_gold), (
        f"R17/sr2-180: irrelevant_context must be the mean over the {n_gold} "
        f"gold-bearing rows; got {metrics['irrelevant_context']!r}"
    )
    assert metrics["stale_current"] == sum(
        int(o["flags"]["stale_current"]) for o in obs), (
        "R17/sr2-180: stale_current counts all published rows; "
        f"got {metrics['stale_current']!r}"
    )
    assert metrics["policy_leak"] == sum(
        int(o["flags"]["policy_leak"]) for o in obs), (
        "R17/sr2-180: policy_leak counts all published rows; "
        f"got {metrics['policy_leak']!r}"
    )


# ===========================================================================
# R18 (sr2-150 AC16-r5) — two consecutive runs on identical inputs:
#       byte-identical metrics.json.
# ===========================================================================


def test_r18_two_consecutive_runs_byte_identical_metrics(tmp_path):
    dir_a = Path(crunner.run_baseline(output_root=tmp_path / "a"))
    dir_b = Path(crunner.run_baseline(output_root=tmp_path / "b"))
    assert dir_a.name == dir_b.name, (
        f"R18: identical inputs must reuse run-id {dir_a.name!r}, got {dir_b.name!r}"
    )
    bytes_a = (dir_a / "metrics.json").read_bytes()
    bytes_b = (dir_b / "metrics.json").read_bytes()
    assert bytes_a == bytes_b, "R18: two consecutive runs produced different metrics.json bytes"
    parsed = json.loads(bytes_a)
    assert isinstance(parsed, dict) and parsed, "R18: metrics.json must be valid non-empty JSON"


# ===========================================================================
# R19 — full baseline run with LLM endpoints unreachable: completes, uses
#       the deterministic double, no live call possible.
# ===========================================================================


def test_r19_baseline_completes_with_llm_endpoints_unreachable(tmp_path):
    run_dir = _run_under_network_block(tmp_path / "r1")
    obs = _read_jsonl(run_dir / "observations.jsonl")
    assert obs, "R19: run with unreachable endpoints must still publish observations"
    metrics = json.loads((run_dir / "metrics.json").read_text())
    assert isinstance(metrics, dict) and metrics
    # Deterministic double under unreachable endpoints: a second
    # network-blocked run reproduces byte-identical metrics (a live-LLM run
    # could neither complete nor reproduce).
    second = _run_under_network_block(tmp_path / "r2")
    assert (second / "metrics.json").read_bytes() == (run_dir / "metrics.json").read_bytes(), (
        "R19: deterministic double must produce identical metrics across runs"
    )


# ===========================================================================
# R20 (sr2-150 AC16-r2, restated) — ``compile_turn`` / ``run_baseline``
#       driven with the extraction double over a >=3-prior-turn transcript
#       plus a final probe: the final compiled request read by the double
#       contains every prior-turn user and assistant payload (full history:
#       nothing trimmed, nothing compacted) and the current-turn input; the
#       product packages' git status is clean; the row no longer proves
#       full-history replay via a standalone MockLLM SR2 instance.
# ===========================================================================


def test_r20_baseline_compiles_full_history_after_n_turns_and_product_untouched():
    from conftest import make_minimal_config
    from sr2.orchestrator import SR2
    from sr2.pipeline.token_counting import CharacterTokenCounter

    n_prior = 3
    prior_user_texts = [f"baseline prior message {i}" for i in range(n_prior)]
    # The extraction double's constant reply — what the real archive now
    # holds for each prior assistant turn (seed-era tests could stuff a
    # different text; there is no seed seam).
    assistant_text = crunner._ProductDouble._PLACEHOLDER
    probe = "final probe question"

    double = crunner._ProductDouble()
    sr2 = SR2(
        pipeline_config=make_minimal_config(),
        llm={"default": double},
        token_counter=CharacterTokenCounter(),
    )
    async def _drive():
        async def _one_turn(text: str) -> None:
            async for _ in sr2.turn([TextBlock(text=text)]):
                pass

        # spctr-47: history lives in SR2's own archive — each turn loads the
        # transcript accumulated so far; no seeding step exists.
        for i in range(n_prior):
            await _one_turn(prior_user_texts[i])
        await _one_turn(probe)

    # The runner's module loop drives the product pipeline (the same loop
    # ``compile_turn`` / ``run_baseline`` use) — one transcript of
    # >=3 prior turns plus a final probe, through the extraction double.
    crunner._LOOP.run_until_complete(_drive())

    assert len(double.requests) == n_prior + 1, (
        f"R20: expected {n_prior + 1} compiled requests recorded by the double, "
        f"got {len(double.requests)}"
    )
    final = crunner.request_text(double.requests[-1])
    # Full history survives into the compiled request the double reads —
    # no trimming and no compaction in baseline mode: every prior-turn user
    # and assistant payload, plus the current-turn input.
    for i in range(n_prior):
        assert prior_user_texts[i] in final, (
            f"R20: prior turn {i} ({prior_user_texts[i]!r}) missing from the compiled "
            "request read by the double — baseline must replay the full history"
        )
    assert final.count(assistant_text) >= n_prior, (
        f"R20: expected all {n_prior} assistant outputs retained in the compiled "
        f"request, saw {final.count(assistant_text)}"
    )
    assert probe in final, "R20: the current-turn input must be delivered"

    # run_baseline drives the same extraction double through the full
    # pipeline over the pinned corpus (the row's second named entry point).
    run_dir = Path(crunner.run_baseline(output_root=None))
    obs = _read_jsonl(run_dir / "observations.jsonl")
    assert obs, "R20: run_baseline must publish observations through the double"
    for rec in obs:
        if rec.get("gold_bearing") is True:
            assert rec["response"].strip() != "", (
                "R20: every gold-bearing run_baseline observation must carry "
                "the double's response"
            )
        else:
            assert isinstance(rec.get("response"), str), (
                "R20: record must carry the double's response text (a non-gold "
                "turn may legitimately state nothing — sr2-180/AC19)"
            )

    # The baseline runner leaves the product packages untouched.
    proc = _git_rev(["status", "--porcelain", "--", "src/sr2", "src/spctr"])
    assert proc.stdout.strip() == "", (
        "R20: product packages must remain unmodified by the baseline; "
        f"git reports: {proc.stdout!r}"
    )


# ===========================================================================
# sr2-180 / AC19 — identical turn sets and gold-bearing scoring
# (case rows con-r1 … con-r5; con-r6 is the retargeted frozen R17 above).
# ===========================================================================

#: The FR40 paraphrase-return scenario (seven absolute turns; one gold-
#: bearing reference turn).
FR40_ID = "episode_close_paraphrase_return"

#: One named registry candidate — the candidate arm for the row con-r1
#: identity check. The runner's sweep path is identical across the four
#: registry candidates, so one named arm transcribes the row; every arm
#: is covered by the sibling AC27 cage's per-candidate rows.
CANDIDATE_ID = "structured"


def _r5b_quiet_double(carrier):
    """A quiet-turn double: on the two marker blocks below it genuinely
    states nothing; every other input delegates to the runner's own
    module-global ``extraction_double`` — which the test patches, so the
    substitution follows the patch and cannot leak elsewhere."""
    text = crunner.request_text(carrier)
    if "ac19r5b-silent-nongold" in text or "ac19r5b-silent-gold" in text:
        return ""
    return crunner.extraction_double(carrier)


def _run_candidate_arm(arm_root: Path) -> Path:
    """Candidate arm under the loopback-only network guard (the same
    convention as the sibling continuity cages: the embedding replay may
    touch loopback, nothing may leave the machine)."""
    real = (socket.socket, socket.create_connection, socket.getaddrinfo)

    def _guarded_connection(address, *a, **k):
        host = address[0] if isinstance(address, tuple) else address
        if not re.search(r"(127\.0\.0\.\.|::1|localhost)", str(host), re.I):
            raise OSError(f"network access disabled (attempted {host!r})")
        return real[1](address, *a, **k)

    socket.create_connection = _guarded_connection  # type: ignore[assignment]
    try:
        return Path(crunner.run_candidate(CANDIDATE_ID, arm_root))
    finally:
        (socket.socket, socket.create_connection,
         socket.getaddrinfo) = real


def _scored_key_set(records: list[dict]) -> set:
    """The scored key set of an observation stream, per the row:
    ``(scenario_id, run_index, gold_position)``."""
    return {(o["scenario_id"], o["run_index"], o["gold_position"])
            for o in records}


def _null_safe_key(repr_str: str) -> tuple:
    """Total ordering over ``repr((scenario_id, run_index, gold_position))``
    strings: a null ``gold_position`` sorts before any int, so the message
    sort never hits ``TypeError: '<' not supported between
    instances of 'int' and 'NoneType'``."""
    m = re.match(r"^\('([^']*)', (\d+), (.*)\)$", repr_str)
    if not m:
        return (repr_str, 0, 0)
    sid, run, pos = m.group(1), int(m.group(2)), m.group(3)
    if pos == "None":
        return (sid, run, (True, 0))
    return (sid, run, (False, int(pos)))


def test_ac19_r1_both_arms_score_the_identical_turn_set(tmp_path):
    """con-r1: per scenario and run, the scored key set
    ``(scenario_id, run_index, gold_position)`` is identical across arms,
    and ``turn_index`` is the absolute position within ``scenario.turns``
    in both arms (the Fix pins both identities; the bead's key names the
    gold position)."""
    baseline_dir = Path(crunner.run_baseline(output_root=tmp_path / "base"))
    candidate_dir = _run_candidate_arm(tmp_path / "cand")
    baseline = _read_jsonl(baseline_dir / "observations.jsonl")
    candidate = _read_jsonl(candidate_dir / "observations.jsonl")
    assert baseline and candidate, (
        "con-r1: both arms must publish observations "
        f"(baseline {len(baseline)}, candidate {len(candidate)})"
    )
    for o in baseline + candidate:
        assert "gold_position" in o, (
            f"con-r1: observation lacks the published gold_position: {o!r}"
        )
        assert "gold_bearing" in o, (
            f"con-r1: observation lacks the published gold_bearing: {o!r}"
        )
    base_keys = _scored_key_set(baseline)
    cand_keys = _scored_key_set(candidate)
    assert base_keys == cand_keys, (
        "con-r1: the arms score different turn sets; only in baseline: "
        f"{sorted(map(repr, base_keys - cand_keys), key=_null_safe_key)[:6]}, only in candidate: "
        f"{sorted(map(repr, cand_keys - base_keys), key=_null_safe_key)[:6]}"
    )
    # The absolute-index identity, per scenario and run, in both arms:
    # the published turn indices are exactly the positions 1..len(turns).
    per_arm = ((baseline, "baseline"), (candidate, "candidate"))
    for sid, scenario in cscenarios.CORPUS.items():
        n = len(scenario.turns)
        for records, arm in per_arm:
            for run in range(1, crunner.RUNS_PER_SCENARIO + 1):
                turns = sorted(o["turn_index"] for o in records
                               if o["scenario_id"] == sid
                               and o["run_index"] == run)
                assert turns == list(range(1, n + 1)), (
                    f"con-r1: {arm} arm {sid!r} run {run} must publish the "
                    f"absolute positions 1..{n} as turn_index; got {turns}"
                )


def test_ac19_r2_baseline_publishes_fr40_turn_four_absolute_index_and_gold_position(tmp_path):
    """con-r2: the baseline FR40 publishes the finishing turn (position 4
    in ``scenario.turns``) with ``turn_index == 4`` — the published row
    carries the absolute index — and publishes its gold fields with the
    Fix's types (the finishing turn declares no gold: gold_bearing
    False, gold_position null). Null-safe reads: RED pre-implementation."""
    scenario = cscenarios.CORPUS[FR40_ID]
    turn4 = scenario.turns[3]
    run_dir = Path(crunner.run_baseline(output_root=tmp_path))
    obs = _read_jsonl(run_dir / "observations.jsonl")
    rows = [o for o in obs if o["scenario_id"] == FR40_ID]
    assert rows, (
        f"con-r2: the baseline publishes no {FR40_ID!r} observations "
        f"(scenarios: {sorted({o['scenario_id'] for o in obs})})"
    )
    assert all(turn4.meta.get("question", "") not in str(o.get("response", ""))
               for o in rows), (
        "con-r2: no published baseline FR40 row may carry the finishing "
        "turn's own text — the row below must come from the absolute turn "
        "index, not from matching a published response"
    )
    assert sum(1 for o in rows if o["turn_index"] == 4) >= 1, (
        f"con-r2: the baseline must publish the finishing turn with the "
        f"absolute turn_index 4; saw turn indices "
        f"{sorted({o['turn_index'] for o in rows})}"
    )
    # The published row carries the absolute index, and its gold fields
    # are published with the Fix's types: this finishing turn declares
    # no gold answers, so its gold position is null.
    row = next(o for o in rows if o["turn_index"] == 4)
    assert row["gold_bearing"] is False, (
        f"con-r2: the finishing turn declares no gold answers; its row "
        f"must publish gold_bearing False: {row!r}"
    )
    assert row["gold_position"] is None, (
        f"con-r2: gold_position is null when the row is not gold-bearing: "
        f"{row!r}"
    )


def test_ac19_r3_candidate_fr40_run_publishes_seven_rows_exactly_one_gold_bearing(tmp_path):
    """con-r3: a candidate FR40 run publishes 7 rows per run, exactly 1
    gold-bearing — and its correctness mean is over that 1 row."""
    candidate_dir = _run_candidate_arm(tmp_path / "cand")
    obs = _read_jsonl(candidate_dir / "observations.jsonl")
    fr40 = [o for o in obs if o["scenario_id"] == FR40_ID]
    assert fr40, (
        f"con-r3: the candidate run publishes no {FR40_ID!r} observations"
    )
    for run_index in range(1, crunner.RUNS_PER_SCENARIO + 1):
        rows = sorted((o for o in fr40 if o["run_index"] == run_index),
                      key=lambda o: o["turn_index"])
        assert [o["turn_index"] for o in rows] == list(range(1, 8)), (
            f"con-r3: candidate run {run_index} must publish the seven "
            f"absolute turns 1..7; got {[o['turn_index'] for o in rows]}"
        )
        golds = [o for o in rows if o["gold_bearing"] is True]
        assert len(golds) == 1, (
            f"con-r3: candidate run {run_index} must hold exactly 1 "
            f"gold-bearing FR40 row; got {len(golds)} "
            f"(turns {[o['turn_index'] for o in golds]})"
        )
        assert sum(1 for o in rows if o["gold_bearing"] is False) == 6, (
            f"con-r3: the other six FR40 rows of run {run_index} must be "
            "published as non-gold-bearing (bool False)"
        )
        assert golds[0]["flags"]["correct"] in (0.0, 1.0), (
            f"con-r3: the single gold-bearing row must carry the 0/1 "
            f"correctness flag; got {golds[0]['flags']['correct']!r}"
        )
    # "its correctness mean is over that 1 row", shown through the
    # shared aggregate: on the run's published per-run slice, the
    # aggregate's correctness equals the single gold row's flag while
    # the token totals cover all seven published rows.
    pricing = crunner.load_pricing()
    for run_index in range(1, crunner.RUNS_PER_SCENARIO + 1):
        rows = [o for o in fr40 if o["run_index"] == run_index]
        gold_row = next(o for o in rows if o["gold_bearing"])
        m = crunner._aggregate_metrics(rows, pricing)
        assert m["correctness"] == pytest.approx(gold_row["flags"]["correct"]), (
            f"con-r3: run {run_index}'s correctness mean must be over its "
            f"1 gold-bearing row; got {m['correctness']!r} vs "
            f"{gold_row['flags']['correct']!r}"
        )
        assert m["prompt_background_tokens"]["background"] == sum(
            o["background_tokens"] for o in rows), (
            f"con-r3: run {run_index}'s token totals must cover all "
            "published rows"
        )
    assert gold_row["flags"]["correct"] in (0.0, 1.0)
    assert (isinstance(gold_row["turn_index"], int)
            and gold_row["turn_index"] == 7), (
        f"con-r3: the single gold-bearing FR40 turn is the reference turn "
        f"(absolute index 7); got {gold_row['turn_index']!r}"
    )


def test_ac19_r4_non_gold_rows_excluded_from_means_counted_in_totals(tmp_path):
    """con-r4: non-gold rows are excluded from the correctness, recall and
    irrelevant-context means, yet still counted in the token totals and
    ``closed_residency``."""
    pricing = crunner.load_pricing()
    records = [
        {"run_index": 1, "turn_index": 1, "scenario_id": FR40_ID,
         "prompt_tokens": 10,
         "background_tokens": 100,
         "flags": {"correct": 1.0, "recall": 1.0, "stale_current": 0,
                   "policy_leak": 0, "irrelevant_context": 0.0,
                   "hallucination": 0, "closed_residency": 0},
         "gold_bearing": True, "gold_position": 1},
        {"run_index": 1, "turn_index": 2, "scenario_id": FR40_ID,
         "prompt_tokens": 20,
         "background_tokens": 200,
         "flags": {"correct": 0.0, "recall": 0.0, "stale_current": 1,
                   "policy_leak": 1, "irrelevant_context": 0.5,
                   "hallucination": 1, "closed_residency": 7},
         "gold_bearing": False, "gold_position": None},
        {"run_index": 1, "turn_index": 3, "scenario_id": FR40_ID,
         "prompt_tokens": 30,
         "background_tokens": 300,
         "flags": {"correct": 1.0, "recall": 0.5, "stale_current": 0,
                   "policy_leak": 0, "irrelevant_context": 1.0,
                   "hallucination": 0, "closed_residency": 3},
         "gold_bearing": True, "gold_position": 2},
    ]
    m = crunner._aggregate_metrics(records, pricing)
    # Means over the two gold-bearing rows only…
    assert m["correctness"] == pytest.approx(1.0), (
        f"con-r4: correctness must be the mean over gold rows (1.0, 1.0); "
        f"got {m['correctness']!r}"
    )
    assert m["recall"] == pytest.approx(0.75), (
        f"con-r4: recall must be the mean over gold rows (1.0, 0.5) → 0.75; "
        f"got {m['recall']!r}"
    )
    assert m["irrelevant_context"] == pytest.approx(0.5), (
        f"con-r4: irrelevant-context must be the mean over gold rows "
        f"(0.0, 1.0) → 0.5; got {m['irrelevant_context']!r}"
    )
    # …while event counts and token/cost totals stay over all published rows.
    assert m["stale_current"] == 1, (
        f"con-r4: stale_current counts all published rows; got {m['stale_current']!r}"
    )
    assert m["policy_leak"] == 1, (
        f"con-r4: policy_leak counts all published rows; got {m['policy_leak']!r}"
    )
    assert m["hallucination"] == 1, (
        f"con-r4: hallucination counts all published rows; got {m['hallucination']!r}"
    )
    pbt = m["prompt_background_tokens"]
    assert pbt["prompt"] == 60 and pbt["background"] == 600, (
        f"con-r4: token totals must cover all published rows (60, 600); got {pbt!r}"
    )
    # Merge-consequence numeric retarget (sr2-182 n7, mirroring upstream's
    # R14 retarget at 632a16c): upstream 7a34ef0 (sr2-188) prices BOTH token
    # buckets at usd_per_mtok_input — prompt and background are compiled-request
    # input. Both buckets price at the input rate here too.
    expected_cost = (60 + 600) * float(pricing["usd_per_mtok_input"]) / 1e6
    assert m["cost"] == pytest.approx(expected_cost), (
        f"con-r4: cost must price the all-row token totals (both buckets at "
        f"the input rate); got {m['cost']!r}"
    )
    # closed_residency over all published rows (the per-turn flags):
    assert crunner._fr40_closed_residency(records) == 10, (
        "con-r4: closed_residency must sum every published row's flag, "
        "non-gold rows included"
    )


def test_ac19_r5_zero_gold_bearing_stream_aggregates_without_division_by_zero(tmp_path):
    """con-r5: a scenario with zero gold-bearing turns aggregates without
    division by zero (zero-preserving rates, totals and event counts
    intact, serializable publication)."""
    pricing = crunner.load_pricing()
    empty = crunner._aggregate_metrics([], pricing)
    assert isinstance(empty, dict) and empty, "con-r5: empty stream yields no aggregate"
    for key in ("correctness", "recall", "irrelevant_context"):
        assert isinstance(empty[key], (int, float)) and not isinstance(empty[key], bool), (
            f"con-r5: {key} must stay numeric with zero gold rows; got {empty[key]!r}"
        )
        assert not (isinstance(empty[key], float) and empty[key] != empty[key]), (
            f"con-r5: {key} must not be NaN with zero gold rows"
        )
        assert 0.0 <= float(empty[key]) <= 1.0, (
            f"con-r5: {key} must stay a rate; got {empty[key]!r}"
        )
    json.dumps(empty, allow_nan=False)  # the publication forbids NaN

    # End to end: a scenario copy whose only turn's gold is stripped
    # (test-only copy; the committed corpus is never mutated).
    scenario = cscenarios.CORPUS["cage-composition"]
    turns = [cdataclasses.replace(t, gold_answers=()) for t in scenario.turns]
    copy = cdataclasses.replace(scenario, id="ac19-zero-gold", turns=turns)
    run_dir = Path(crunner.run_scenario_candidate(copy, CANDIDATE_ID, tmp_path))
    metrics = json.loads((run_dir / "metrics.json").read_text())
    obs = _read_jsonl(run_dir / "observations.jsonl")
    assert obs, "con-r5: the zero-gold run must still publish its rows"
    assert all(o["gold_bearing"] is False for o in obs), (
        "con-r5: every row of a zero-gold scenario publishes gold_bearing False"
    )
    assert all(o["gold_position"] is None for o in obs), (
        "con-r5: gold_position is null for non-gold rows"
    )
    assert metrics["correctness"] == 0.0, (
        f"con-r5: zero gold rows must aggregate without division by zero; "
        f"got correctness {metrics['correctness']!r}"
    )
    # Event counts survive on the non-gold rows (the Fix's rule that they
    # stay over ALL published rows): the unfiltered restricted delivery
    # still leaks the policy-tagged block to the background (sr2-150), so
    # the leak exercise is nonzero; the stale-read count is observed over
    # the unfiltered delivery — not engineered by a scripted plan, which
    # sr2-150 deleted — so it is asserted as an equality, not a bound.
    assert metrics["stale_current"] == sum(
        int(o["flags"]["stale_current"]) for o in obs), (
        "con-r5: stale_current stays over all published rows (observed "
        f"count, not pinned); got {metrics['stale_current']!r}"
    )
    assert metrics["policy_leak"] == sum(
        int(o["flags"]["policy_leak"]) for o in obs) > 0, (
        "con-r5: the unfiltered restricted delivery still leaks the "
        f"policy-tagged block; got {metrics['policy_leak']!r}"
    )
    pbt = metrics["prompt_background_tokens"]
    assert pbt["prompt"] > 0 and pbt["background"] > 0, (
        f"con-r5: token totals cover all published rows; got {pbt!r}"
    )


def test_ac19_r5b_silence_assertion_fires_only_on_gold_bearing_turns(tmp_path,
                                                                      monkeypatch):
    """con-r5b (Fix consequence): a non-gold turn may legitimately state
    nothing — the 'the double stated nothing' assertion fires only on
    gold-bearing turns — and a gold-bearing turn stating nothing still
    fails the harness."""
    scenario = cscenarios.CORPUS[FR40_ID]
    turn4 = scenario.turns[3]    # non-gold: the finishing turn
    turn7 = scenario.turns[6]    # gold-bearing: the reference turn

    def _blank(text: str):
        return cmodels.Block(text=text, layer="continuity_replay")

    def _silent_turn(turn, blank_text: str):
        # The marker block makes the quiet double return the empty
        # statement for exactly this turn.
        return cdataclasses.replace(turn, blocks=(_blank(blank_text),))

    silent4 = _silent_turn(turn4, "ac19r5b-silent-nongold")
    silent7 = _silent_turn(turn7, "ac19r5b-silent-gold")
    assert crunner.correctness(silent4, "") == 0.0
    assert crunner.correctness(silent7, "") == 0.0
    # (Fixture notes: the marker block keeps the real double busy — a
    # content-bearing background without key/value pairs makes it state
    # its fixed absence sentence, never the empty statement — so the
    # silence below is produced by the quiet-double substitution only.)
    #
    # A gold-bearing turn stating nothing fails the harness — asserted
    # first, so a guard that simply never fires cannot pass this row.
    monkeypatch.setattr(crunner, "extraction_double", _r5b_quiet_double)
    with pytest.raises(AssertionError):
        crunner.run_scenario_turn(
            cdataclasses.replace(scenario, turns=[silent7]), silent7, 1, 7)

    # A non-gold turn stating nothing publishes instead of raising:
    # every run of the copy publishes one row, marked non-gold-bearing.
    run_dir = Path(crunner.run_scenario_candidate(
        cdataclasses.replace(scenario, turns=[silent4]),
        CANDIDATE_ID, tmp_path / "silent"))
    rows = _read_jsonl(run_dir / "observations.jsonl")
    assert len(rows) == crunner.RUNS_PER_SCENARIO, (
        f"con-r5b: the silent non-gold turn must execute and publish every "
        f"run; got {len(rows)} rows"
    )
    for row in rows:
        assert row["response"] == "", (
            f"con-r5b fixture: the published row must carry the quiet "
            f"double's empty statement; got {row!r}"
        )
        assert row["gold_bearing"] is False, (
            f"con-r5b: the published row must mark the non-gold turn; got {row!r}"
        )