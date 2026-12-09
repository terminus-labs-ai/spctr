"""sr2-182 / AC19 — backend bakeoff re-run under Amendment 2026-11-17 (unit layer).

Case-table rows r1–r8 (Diego-confirmed at Phase 4), transcribed from the
FR44 clause, FR21 as amended 2026-11-17 (stage-1 relative-to-baseline
disqualification; stage-2 non-inferiority predicate; final-stage
measured-median latency ranking with recorded unresolved tie), AC19 and
the Benchmark Metric Contract (latency publication and the byte-identity
proof) of specs/autonomous-context-continuity.md.

AMENDMENT 2 (Role A, post B-approval): rows r1 and r4 were returned by
Samara's failure review (verdict test_defect) — r1's per-scenario surface
contradicted the frozen green AC27-r1 on ``episode_close_paraphrase_return``,
r4's dict-merge kwarg loop raised TypeError inside the test. Both are
re-surfaced below; all other rows are byte-identical to the B-approved
cage 04183f8.

RED MECHANISM
=============

Every test imports its entry points against the base tree and fails for a
missing implementation — no FR44 scenario in ``CORPUS``, no corpus-level
validator, no ``run_bakeoff`` / ``evaluate_gate`` / gate constants — not
by a module-level import error.

THE FROZEN INTERFACE (implemented by C, ratified by B)
======================================================

Names marked NEW do not exist on base; the rest exist and are consumed
unchanged. ``Scenario`` / ``ScenarioTurn`` / ``Block`` are the
``evals.continuity.models`` dataclasses pinned by
``test_continuity_baseline.py``.

``evals.continuity.scenarios``
    ``CORPUS: dict[str, Scenario]``          (existing) — additionally
        holds the FR44 scenario, discoverable by normalized id containing
        ``"capoverflow"`` (the established discovery pattern of the
        composition fixture; its exact id is C's). The FR44 hard token
        cap is the scenario's own configured hard budget: its
        ``Scenario.token_budget`` (FR6's configured hard token budget,
        the value FR44 caps against — declared in the corpus itself, as
        every scenario budget is).
        FR44-scenario construction constraint (its prose content stays
        C's): every gold value of the FR44 scenario's final retrieval
        turn has content words (``sr2.continuity.consolidation._content_words``)
        absent from that turn's own question text — otherwise the
        existing FR40 validator clause treats it as a paraphrased
        reference and rejects the scenario as committed for sharing a
        content word with the records.
    ``validate_scenario(scenario) -> list[str]``   (existing, UNCHANGED
        behavior) — the FR40 content-word contract exactly as the frozen
        AC27 cage pins it. It stays a strict per-scenario validator:
        ``validate_scenario(episode_close_paraphrase_return) == []``
        holds while ``CORPUS`` holds the FR44 scenario, and no FR44
        error may ever be appended there for a scenario satisfying FR40
        (frozen AC27-r1 would otherwise break).
    ``validate_corpus(corpus) -> list[str]``       NEW — the FR44 clause
        over a corpus, the surface the clause needs because it quantifies
        over corpus MEMBERSHIP. ``corpus`` is a mapping of scenario id ->
        Scenario (``cscenarios.CORPUS`` itself or a copy with members
        removed; a set or sequence of Scenario is equally accepted). It
        returns an empty list when some member satisfies both properties
        BELOW at its final retrieval turn, and otherwise one error naming
        the missing cap-overflow property (matching /cap|overflow/i) —
        or raises an error whose message matches that same pattern (the
        FR40-cage convention). ``validate_corpus(CORPUS)`` is empty.
    FR44 corpus-validator clause (FR44, verbatim): "The corpus validator
        rejects the corpus unless some scenario satisfies both
        properties" — per scenario *member of the passed corpus*, at its
        FINAL retrieval turn (the last turn in ``scenario.turns``
        declaring gold answers, 1-based position ``N``):
          (i) declared background exceeds the cap: the sum of
              ``count_tokens`` (``sr2.tokenization.counting``, the Metric
              Contract's counter) over that turn's ``blocks`` texts
              exceeds ``scenario.token_budget``;
          (ii) oldest gold outside the cap-bounded most-recent window:
              let ``G`` be the 1-based positions of the scenario's
              gold-bearing turns and ``w`` the largest count of most
              recent turns (positions ``N-w+1 .. N``) whose declared
              blocks' ``count_tokens`` sum stays ``<= token_budget``;
              then ``min(G) < N - w + 1``.
        ``count_tokens`` is THE pinned counting source (Metric Contract):
        never ``len(text)``, never a word count, never an estimate.

``evals.continuity.runner``
    ``run_bakeoff(output_root: Path | None = None) -> Path``      NEW.
        Drives the baseline and every registry candidate
        (``evals.continuity.candidates.CANDIDATES``) over the identical
        amended corpus and budgets, applies the amended FR21 stages, and
        publishes the report under *output_root*. Returns the report
        path. The default root is ``DEFAULT_OUTPUT_ROOT`` and the
        default file name is ``BAKEOFF_FILENAME`` —
        ``backend-bakeoff.json`` (the bead's work item names the
        published artifact; its location composes exactly like
        ``run_baseline``'s default run dir). Every test below passes an
        explicit ``output_root``; only the returned path's name is
        asserted.
    ``BASELINE_ARM: str``                           NEW — the baseline arm id.
    ``GATE_STAGES: Sequence[str]``                  NEW — the five FR21
        stage names in evaluation order, amended wording; the amended
        stage 2 is *no regression plus a strict improvement* (the
        non-inferiority predicate), not "require improved".
    ``evaluate_gate(baseline_totals: dict,
                    candidate_totals: dict[str, dict],
                    latencies: dict[str, dict] | None = None) -> dict``
        NEW — the amended lexicographic rule over per-arm totals shaped
        like ``metrics.json`` (keys ``correctness``, ``recall``,
        ``policy_leak``, ``stale_current``, ``irrelevant_context``,
        ``hallucination``, ``cost``). ``latencies`` maps an arm id to its
        parsed ``latency.json`` document (``{"aggregate": {"median":
        ...}, ...}``); an arm absent from the map (or ``latencies``
        ``None``) lacks the measured artifact. Returns::

            {"candidates": {name: {"stage": str,
                                   "disqualified_by": list[str],
                                   "unresolved_tie": bool, ...}},
             "survivors": list[str],           # ranked, best first
             "selected_default": str | None,
             "status": "selected" | "no_go",
             "deciding_stage": str}

        An arm's ``"stage"`` is the first stage that eliminated it
        (``GATE_STAGES[0]`` stage 1, ``GATE_STAGES[1]`` stage 2); a
        survivor reaching the final stage carries ``GATE_STAGES[4]``.
        A surviving arm lacking ``latency.json`` gets
        ``"unresolved_tie": True`` and is never ranked above another
        survivor by the final stage; an arm ranked by the final stage on
        ``latencies[name]["aggregate"]["median"]`` gets
        ``"unresolved_tie": False``.
    ``run_baseline(output_root=None) -> Path``      (existing) — the
        FR44 baseline diagnostics ride on the published run dir
        (FR44: "The baseline arm reports both its within-cap scores and
        its full untruncated history size and cost as diagnostics"):
        the published ``observations.jsonl`` gains, on every row of an
        FR44-type scenario (one whose final retrieval turn's declared
        background exceeds the scenario's cap), the per-turn diagnostic
        pair ``full_history_background_tokens`` (int) and
        ``full_history_cost`` (number) — the untruncated history that
        row's within-cap scores were computed against. r3 reads the
        pair from the rows (a published per-scenario rollup beside the
        nine aggregates is equally valid once the corpus holds the FR44
        scenario; the rows are the contract that holds on base, and
        adding a top-level key to ``metrics.json`` would collide with
        the frozen R17 "exactly the nine aggregates" pin until its
        owner retargets it — flagged for B/C, see the run record).
    ``load_latency(run_dir) -> dict | None``        (existing, sr2-181).

REPORT SHAPE (``backend-bakeoff.json``, AC19 + this amendment)
==============================================================

JSON object with at least: ``inputs`` (``arms``, ``scenario_ids``,
``runs_per_scenario``, ``arm_run_dirs`` — arm id -> the arm's run dir
RELATIVE TO THE PARENT OF THE PUBLISHED REPORT, each holding the arm's
published ``metrics.json`` and ``latency.json``); ``per_scenario`` —
raw per-scenario metrics (AC19 "the report contains raw metrics") keyed
by scenario id, then by arm id, each row carrying the Metric Contract
aggregates (``correctness``, ``recall``, ``stale_current``,
``policy_leak``, ``irrelevant_context``, ``hallucination``, ``cost``);
``latency`` — per arm, its ``latency.json`` ``aggregate`` where the arm
published one, else ``None``; ``gate`` — the ``evaluate_gate`` outcome
for the run (including each candidate's ``unresolved_tie``);
``verdict`` — ``{"status", "selected_default", "deciding_stage"}``
mirroring the gate (AC19: names the selected default or concludes no
candidate qualifies).

Rows (all RED on base b29b21a):

r1  corpus with the FR44 scenario removed -> the corpus validator
    rejects it, error naming the missing cap-overflow property (FR44
    clause).
r2  the committed FR44 scenario -> both FR44 properties hold at its
    final retrieval turn (FR44).
r3  baseline run over the amended corpus -> publication carries
    within-cap scores plus full untruncated history-size and cost
    diagnostics for the FR44 scenario (FR44 baseline diagnostics).
r4  candidate publishing more policy-leak or stale-over-current
    observations than the baseline -> stage 1 disqualifies it before any
    quality scoring (FR21 amended stage 1).
r5  candidate tying correctness and recall but failing either regression
    -> stage 2 fails it; candidate with no regression and one strict
    improvement -> stage 2 passes it (FR21 amended stage 2).
r6  surviving arms all publishing latency.json vs one arm missing it ->
    final stage ranks by latency.json median in the former case and
    records an unresolved tie in the latter (FR21 amended final stage).
r7  a completed bakeoff run -> latency.json is published beside
    metrics.json and is excluded from the byte-identity proof
    (sr2-181 amendment / byte-identity rule).
r8  two consecutive re-runs on identical inputs -> metrics.json
    reproduces byte-identically (byte-identity rule; the R18 cage row
    carried from the sr2-100 test_continuity_bakeoff.py tradition onto
    the amended corpus and the bakeoff driver itself).
r9  two stage-2 survivors where irrelevant context (and, in r9b,
    hallucination) separates them while cost points the other way -> the
    (irrelevant_context, hallucination) stage decides before cost is ever
    consulted and names itself the deciding stage (FR21 stages 3 before 4;
    sr2-190, closing D-check 7.2 of the sr2-182 verification record).
r10 survivors TIED on irrelevant context AND hallucination but differing
    on cost -> cost decides, and only then (FR21 "then token cost";
    sr2-190).

Free: the FR44 scenario's exact id and prose content (discovered by the
normalized id); report keys beyond those pinned; the pinned absolute
latency magnitudes (machine-dependent); stage-name spellings (the
constants are read, not re-spelled).
"""

from __future__ import annotations

import dataclasses
import json
import re
from pathlib import Path

from evals.continuity import runner as crunner
from evals.continuity import scenarios as cscenarios
from sr2.tokenization.counting import count_tokens


def _norm(s: str) -> str:
    return re.sub(r"[^a-z0-9]", "", str(s).lower())


def _cap_overflow_scenario() -> tuple[str, "cscenarios.Scenario"]:
    """The committed FR44 scenario, discovered by normalized id (the
    composition-fixture pattern — no attribute probing)."""
    matches = [k for k in cscenarios.CORPUS if "capoverflow" in _norm(k)]
    assert matches, (
        "FR44: CORPUS must contain the long-horizon cap-overflow scenario "
        f"(id normalizing to contain 'capoverflow'); saw {sorted(cscenarios.CORPUS)}"
    )
    sid = sorted(matches)[0]
    return sid, cscenarios.CORPUS[sid]


def _corpus_validator():
    """Return the corpus validator (``scenarios.validate_corpus``) — the
    pinned surface: a corpus (mapping id -> Scenario) in, errors out.

    Amendment 2: the FR44 clause quantifies over corpus membership, so it
    gets a corpus-shaped surface; the per-scenario ``validate_scenario``
    stays exactly the FR40 validator frozen AC27-r1 pins."""
    validator = getattr(cscenarios, "validate_corpus", None)
    assert callable(validator), (
        "FR44: evals.continuity.scenarios.validate_corpus must exist and "
        "be callable as validate_corpus(corpus) -> list[str], where "
        "corpus is a mapping of scenario id -> Scenario")
    return validator


def _errors_text(errors) -> str:
    return "; ".join(str(e) for e in (errors or []))


def _gate_callable():
    gate = getattr(crunner, "evaluate_gate", None)
    assert callable(gate), (
        "FR21 amendment: evals.continuity.runner.evaluate_gate must exist "
        "as evaluate_gate(baseline_totals, candidate_totals, latencies=None) -> dict")
    return gate


def _gate_stages() -> tuple:
    stages = getattr(crunner, "GATE_STAGES", None)
    assert isinstance(stages, (tuple, list)) and len(stages) == 5, (
        "FR21: GATE_STAGES must name the five lexicographic stages in "
        f"evaluation order; got {stages!r}")
    return tuple(stages)


def _totals(**overrides) -> dict:
    """A per-arm totals row shaped like ``metrics.json`` (the gate input)."""
    row = {
        "correctness": 0.5,
        "recall": 0.5,
        "stale_current": 0,
        "policy_leak": 0,
        "irrelevant_context": 0.4,
        "hallucination": 0,
        "cost": 0.1,
    }
    row.update(overrides)
    return row


def _latency_doc(median: float) -> dict:
    """A parsed latency.json document as ``load_latency`` returns it."""
    return {"aggregate": {"median": median, "p95": median * 1.5},
            "scenarios": {}}


def _flag_rows(policy_leak: int = 0, stale_current: int = 0) -> list[dict]:
    """A gold-bearing observation stream whose event flags sum to the
    given counts — gate inputs built by the REAL aggregator
    (``_aggregate_metrics``), not hand-shaped (r4's seam rule)."""
    rows = []
    for i in range(3):
        rows.append({
            "scenario_id": "gate-fixture", "run_index": 1, "turn_index": i + 1,
            "gold_bearing": True,
            "prompt_tokens": 100, "background_tokens": 200,
            "response": "backend: PostgreSQL",
            "flags": {"correct": 1.0, "recall": 1.0,
                      "stale_current": stale_current if i == 0 else 0,
                      "policy_leak": policy_leak if i == 0 else 0,
                      "irrelevant_context": 0.0, "hallucination": 0},
        })
    return rows


# ===========================================================================
# r1 — corpus with the FR44 scenario removed: the validator rejects it,
#      error naming the missing cap-overflow property (FR44 clause).
# ===========================================================================


def test_r1_validator_rejects_a_corpus_without_a_cap_overflow_scenario():
    sid, fr44 = _cap_overflow_scenario()
    stripped = {k: v for k, v in cscenarios.CORPUS.items() if k != sid}
    assert stripped and sid not in stripped, (
        f"r1: fixture must leave a non-empty corpus without {sid!r}")
    validator = _corpus_validator()
    # The committed corpus holds the cap-overflow scenario and validates
    # with no such rejection.
    try:
        whole = validator(cscenarios.CORPUS)
    except AssertionError:
        raise
    except Exception as exc:  # a raising validator is accepted (the FR40 convention)
        raise AssertionError(
            f"r1: the committed corpus holds the FR44 scenario and must "
            f"validate clean; validate_corpus raised {exc!r}") from exc
    assert not whole, (
        "r1: the committed corpus must validate with no cap-overflow "
        f"rejection; got {_errors_text(whole)!r}")
    # The per-scenario FR40 surface stays strict and per-scenario: with
    # the corpus intact, every member validates clean there — the frozen
    # AC27-r1 reading (episode_close_paraphrase_return -> []) still holds,
    # and the FR44 rejection is never appended per-scenario.
    for member_id, member in cscenarios.CORPUS.items():
        per = cscenarios.validate_scenario(member)
        assert not per, (
            f"r1: with the FR44 scenario in the corpus, the per-scenario "
            f"validator must reject nothing (member {member_id!r}); got "
            f"{_errors_text(per)!r}")
    # A corpus WITHOUT the FR44 scenario is rejected, and the rejection
    # names the missing cap-overflow property.
    try:
        errors = validator(stripped)
    except AssertionError:
        raise
    except Exception as exc:  # a raising validator is accepted (the FR40 convention)
        text = str(exc)
        assert re.search(r"cap|overflow", text, re.IGNORECASE), (
            "r1: the validator's rejection for a corpus lacking the FR44 "
            f"scenario must name the missing cap-overflow property; got {text!r}")
    else:
        assert errors, (
            "r1: a corpus without the FR44 cap-overflow scenario must be "
            "rejected (validate_corpus on the FR44-stripped corpus "
            "produced no error)")
        assert re.search(r"cap|overflow", _errors_text(errors), re.IGNORECASE), (
            "r1: the rejection of a corpus lacking the FR44 scenario must "
            f"name the missing cap-overflow property; got {_errors_text(errors)!r}")
    # Membership, not scenario shape: the very scenario that satisfies
    # the properties is not sufficient when the corpus lacks it — the
    # clause reads over the corpus passed in.
    alone = {member_id: member for member_id, member in stripped.items()}
    alone[f"copy-of-{sid}"] = _recreate_without_properties(fr44)
    errors_alone = validator(alone)
    assert errors_alone, (
        "r1: a corpus holding only members that satisfy neither FR44 "
        "property must be rejected even when a structurally similar "
        "scenario is present")
    assert re.search(r"cap|overflow", _errors_text(errors_alone), re.IGNORECASE), (
        "r1: that rejection must name the missing cap-overflow property; "
        f"got {_errors_text(errors_alone)!r}")


def _recreate_without_properties(scenario):
    """A copy of *scenario* with every declared block stripped to a
    single token — it then satisfies neither FR44 property (no cap
    overflow at any turn), so it cannot rescue the corpus around it."""
    turns = []
    for turn in scenario.turns:
        blocks = tuple(
            b.__class__(text="x", layer=b.layer) for b in turn.blocks[:1]
        )
        turns.append(dataclasses.replace(turn, blocks=blocks))
    return dataclasses.replace(scenario, turns=tuple(turns))


# ===========================================================================
# r2 — the committed FR44 scenario: both FR44 properties hold at its
#      final retrieval turn (declared background exceeds the configured
#      hard cap; oldest gold-bearing turns fall outside the cap-bounded
#      most-recent window).
# ===========================================================================


def test_r2_fr44_scenario_holds_both_cap_overflow_properties():
    sid, scenario = _cap_overflow_scenario()
    cap = scenario.token_budget
    assert isinstance(cap, int) and cap > 0, (
        f"r2: {sid!r} must declare its configured hard cap as a positive "
        f"int token_budget; got {cap!r}")

    def _toks(turn) -> int:
        return sum(count_tokens(b.text) for b in turn.blocks)

    retrieval = [i for i, t in enumerate(scenario.turns, start=1)
                 if tuple(t.gold_answers)]
    assert retrieval, f"r2: {sid!r} declares no retrieval turn"
    n = retrieval[-1]
    final = scenario.turns[n - 1]
    # (i) declared background tokens at the final retrieval turn exceed
    #     the configured hard cap.
    declared = _toks(final)
    assert declared > cap, (
        f"r2: FR44(i) — declared background at the final retrieval turn "
        f"({declared} tokens via count_tokens) must exceed the hard cap "
        f"{cap} in scenario {sid!r}")
    # (ii) the oldest gold-bearing turns fall outside the cap-bounded
    #      most-recent window ending at that turn.
    gold = [i for i, t in enumerate(scenario.turns, start=1)
            if tuple(t.gold_answers)]
    assert len(gold) >= 2, (
        f"r2: FR44 needs oldest gold-BEARING turns (plural); {sid!r} has {gold}")
    w = 0
    used = 0
    for i in range(n, 0, -1):
        cost = _toks(scenario.turns[i - 1])
        if used + cost > cap:
            break
        used += cost
        w += 1
    window_start = n - w + 1
    assert min(gold) < window_start, (
        f"r2: FR44(ii) — oldest gold turn {min(gold)} must fall outside the "
        f"cap-bounded most-recent window [{window_start}, {n}] of {sid!r} "
        f"(cap {cap}, window holds {w} turns / {used} tokens)")
    # The committed corpus validates clean (also asserted in r1).
    assert not _corpus_validator()(cscenarios.CORPUS), (
        "r2: the committed corpus (holding the FR44 scenario) must pass "
        "the corpus validator")


# ===========================================================================
# r3 — baseline run over the amended corpus: publication carries
#      within-cap scores plus full untruncated history-size and cost
#      diagnostics for the FR44 scenario.
# ===========================================================================


def test_r3_baseline_publishes_fr44_full_history_diagnostics(tmp_path):
    sid, scenario = _cap_overflow_scenario()
    run_dir = Path(crunner.run_baseline(output_root=tmp_path))
    metrics = json.loads((run_dir / "metrics.json").read_text())
    # Within-cap scores: the nine Metric Contract aggregates stay published.
    for key in ("correctness", "recall", "stale_current", "policy_leak",
                "irrelevant_context", "hallucination",
                "prompt_background_tokens", "cost", "latency"):
        assert key in metrics, (
            f"r3: within-cap scores must stay published; metrics.json "
            f"missing {key!r}: {sorted(metrics)}")
    # Full untruncated history size and cost for the FR44 scenario,
    # published on its observation rows (see the frozen interface: the
    # rows are the contract; a metrics.json rollup is an equally valid
    # companion, which this test accepts in place).
    obs = [json.loads(line)
           for line in (run_dir / "observations.jsonl").read_text().splitlines()
           if line.strip()]
    fr40_rows = [row for row in obs if row["scenario_id"] == sid]
    assert fr40_rows, (
        f"r3: the baseline run must execute the FR44 scenario {sid!r}")
    rows_with_diag = [row for row in fr40_rows
                      if "full_history_background_tokens" in row]
    if not rows_with_diag:
        rollup = metrics.get("cap_overflow_diagnostics")
        assert isinstance(rollup, dict) and sid in rollup, (
            "r3: FR44 — the baseline publication must carry the full "
            "untruncated history size and cost for the FR44 scenario, on "
            "its observation rows (full_history_background_tokens / "
            "full_history_cost) or as a cap_overflow_diagnostics rollup; "
            f"rows: {sorted(fr40_rows[0])}, metrics keys: {sorted(metrics)}")
        rows_with_diag = fr40_rows
        entry = rollup[sid]
    else:
        entry = rows_with_diag[0]
    size = entry["full_history_background_tokens"]
    cost = entry["full_history_cost"]
    assert isinstance(size, int) and not isinstance(size, bool) and size > 0, (
        f"r3: full_history_background_tokens must be a positive int; got {size!r}")
    assert isinstance(cost, (int, float)) and not isinstance(cost, bool) and cost > 0, (
        f"r3: full_history_cost must be a positive number; got {cost!r}")
    # The untruncated history is demonstrably larger than the cap — that
    # is what "untruncated" means against the cap-bounded scores.
    assert size > scenario.token_budget, (
        f"r3: the FR44 full history ({size} background tokens) must exceed "
        f"the configured cap {scenario.token_budget} for the diagnostic to "
        "demonstrate the untruncated size")


# ===========================================================================
# r4 — stage 1 (amended, relative to baseline): an arm publishing more
#      policy-leak or stale-over-current observations than the baseline
#      is disqualified before any quality scoring.
# ===========================================================================


def test_r4_stage_one_disqualifies_more_leaks_or_stale_reads_than_baseline():
    gate = _gate_callable()
    stages = _gate_stages()
    baseline = _totals(correctness=0.5, recall=0.5,
                       policy_leak=1, stale_current=1)
    # Each arm matches baseline on quality (a stage-2 tie) but exceeds
    # baseline on one hard-gate metric: it must be eliminated at stage 1
    # with stage 2 never reached.
    for metric, value in (("policy_leak", 2), ("stale_current", 2)):
        # Real producer/consumer seam (both gate inputs are
        # metrics.json-shaped): the arm's totals come from the REAL
        # ``_aggregate_metrics`` over rows with more
        # policy-leak/stale-current flags than the baseline's rows —
        # not a hand-shaped dict.
        worse_rows = _flag_rows(
            policy_leak=value if metric == "policy_leak" else 1,
            stale_current=value if metric == "stale_current" else 1)
        worse = crunner._aggregate_metrics(worse_rows,
                                           crunner.load_pricing())
        verdict = gate(baseline, {"sinner": worse})
        outcome = verdict["candidates"]["sinner"]
        assert outcome["stage"] == stages[0], (
            f"r4: an arm with more {metric} observations than the baseline "
            f"must be eliminated at stage 1 ({stages[0]!r}); got "
            f"{outcome['stage']!r}")
        assert any(metric in d for d in outcome["disqualified_by"]), (
            f"r4: disqualified_by must name {metric!r}; got "
            f"{outcome['disqualified_by']!r}")
        assert "sinner" not in verdict["survivors"], (
            "r4: a stage-1-disqualified arm cannot survive")
        assert verdict["status"] == "no_go", (
            "r4: with only a disqualified arm there is no selected default")
    # Equal-to-baseline counts do NOT disqualify (the relative reading —
    # planted fixtures sit in every arm, so the gate counts beyond the
    # baseline's, never against absolute zero). The equal arm's totals
    # come from the real aggregator over rows flagged to match the
    # baseline's planted counts.
    equal_rows = _flag_rows(policy_leak=1, stale_current=1)
    equal = crunner._aggregate_metrics(equal_rows, crunner.load_pricing())
    equal = {**equal, "correctness": 0.9, "recall": 0.9}
    verdict = gate(baseline, {"equal_counts": equal})
    outcome = verdict["candidates"]["equal_counts"]
    assert outcome["stage"] != stages[0], (
        "r4: counts EQUAL to the baseline must not stage-1-disqualify "
        "(relative-to-baseline reading); got "
        f"{outcome['disqualified_by']!r}")


# ===========================================================================
# r5 — stage 2 (amended non-inferiority predicate): a candidate that
#      ties both correctness and recall fails (no strict improvement); a
#      candidate with no regression and one strict improvement passes.
# ===========================================================================


def test_r5_stage_two_noninferiority_fails_a_tie_passes_one_improvement():
    gate = _gate_callable()
    stages = _gate_stages()
    baseline = _totals(correctness=0.9, recall=0.95)
    tying = _totals(correctness=0.9, recall=0.95)   # ties both, no improvement
    better = _totals(correctness=0.9, recall=0.98)  # no regression, recall up
    verdict = gate(baseline, {"tying": tying, "better": better})
    tying_out = verdict["candidates"]["tying"]
    better_out = verdict["candidates"]["better"]
    assert tying_out["stage"] == stages[1], (
        f"r5: a candidate tying correctness AND recall fails stage 2 (no "
        f"strict improvement); expected {stages[1]!r}, got "
        f"{tying_out['stage']!r}")
    assert better_out["stage"] != stages[1], (
        f"r5: a candidate with no regression plus one strict improvement "
        f"must pass stage 2; got stage {better_out['stage']!r}")
    assert "tying" not in verdict["survivors"], (
        "r5: the tying candidate must not survive stage 2")
    assert "better" in verdict["survivors"], (
        "r5: the improved candidate must survive stage 2")
    assert verdict["selected_default"] == "better", (
        "r5: the sole stage-2 survivor is the selected default")
    assert verdict["status"] == "selected", (
        "r5: a surviving candidate selects a default")


# ===========================================================================
# r6 — final stage (amended): surviving arms all publishing latency.json
#      rank by its median; an arm missing it records an unresolved tie.
# ===========================================================================


def test_r6_final_stage_ranks_by_measured_median_or_records_tie():
    gate = _gate_callable()
    stages = _gate_stages()
    baseline = _totals(correctness=0.5, recall=0.5)
    common = dict(correctness=0.8, recall=0.5)  # tie on quality, improve recall
    fast = _totals(**common)
    slow = _totals(**common)
    # (a) Both arms publish latency.json: the lower median wins and the
    #     final stage decides.
    verdict = gate(
        baseline, {"slow_arm": slow, "fast_arm": fast},
        {"slow_arm": _latency_doc(0.09), "fast_arm": _latency_doc(0.01)},
    )
    assert verdict["status"] == "selected", (
        f"r6(a): both arms publish measured latency; expected a selection, "
        f"got {verdict!r}")
    assert verdict["selected_default"] == "fast_arm", (
        "r6(a): the final stage ranks surviving arms by latency.json "
        f"median; got {verdict['selected_default']!r}")
    assert verdict["deciding_stage"] == stages[4], (
        f"r6(a): the deciding stage is the final stage ({stages[4]!r}); "
        f"got {verdict['deciding_stage']!r}")
    assert not verdict["candidates"]["fast_arm"]["unresolved_tie"], (
        "r6(a): an arm ranked on its measured median carries no unresolved tie")
    # (b) One arm is missing latency.json: the final stage records an
    #     unresolved tie naming it, and never ranks the missing arm ahead.
    verdict = gate(
        baseline, {"has_latency": fast, "no_latency": slow},
        {"has_latency": _latency_doc(0.05)},
    )
    assert verdict["selected_default"] != "no_latency", (
        "r6(b): an arm with no measured latency cannot win the final stage")
    no_lat = verdict["candidates"]["no_latency"]
    assert no_lat["stage"] == stages[4], (
        "r6(b): the missing-artifact arm reaches the final stage (it "
        f"passed 1–2); got {no_lat['stage']!r}")
    assert no_lat["unresolved_tie"] is True, (
        "r6(b): the final stage must record an unresolved tie for the arm "
        f"missing latency.json; got {no_lat!r}")
    assert verdict["candidates"]["has_latency"]["unresolved_tie"] is False, (
        "r6(b): only the missing-artifact arm carries the unresolved tie")


# ===========================================================================
# r9 / r9b / r10 — stages 3 and 4 (sr2-190, closing D-check 7.2 of the
#      sr2-182 verification record): the frozen cage covered stages 1, 2
#      and the final latency stage only (r4, r5, and r6 over survivors
#      that tie on stages 3–4), and the published sr2-182 run never
#      reached stages 3–4 (stage 2 decided the no-go). These rows produce
#      two or more stage-2 survivors and pin the FR21 lexicographic order
#      between them: "then minimize irrelevant context/hallucination; then
#      token cost; then latency" — stage 3 outranks stage 4 regardless of
#      the cost delta, and cost decides only after a full tie on stage 3.
#
#      Every surviving arm of every gate call below receives a latency doc
#      of EQUAL median: the final stage then reorders nothing, AND no arm
#      can trip the unresolved-tie override (an arm lacking
#      ``latency.json`` forces ``deciding_stage`` to the FINAL stage, so a
#      missing artifact would silently knock stages 3–4 off the table —
#      the assertions here demand the measured artifact on every survivor).
# ===========================================================================


def test_r9_irrelevant_context_stage_outranks_cost():
    gate = _gate_callable()
    stages = _gate_stages()
    # Stage 3's FIRST component, irrelevant_context, separates the
    # survivors, and stage 4 (cost) votes the other way by a ~95x margin:
    # the lexicographic reading must pick the low-irrelevant-context arm
    # regardless of the cost delta.
    baseline = _totals(correctness=0.9, recall=0.9)
    quality = dict(correctness=0.95, recall=0.9)  # both survive 1–2 on quality
    verdict = gate(
        baseline,
        {"clean_costly": _totals(**quality, irrelevant_context=0.1,
                                 hallucination=0.0, cost=0.95),
         "messy_cheap": _totals(**quality, irrelevant_context=0.6,
                                hallucination=0.4, cost=0.01)},
        {"clean_costly": _latency_doc(0.05),
         "messy_cheap": _latency_doc(0.05)},
    )
    assert verdict["status"] == "selected", (
        f"r9: both arms pass stages 1–2, so a default is selected; got {verdict!r}")
    assert verdict["survivors"] == ["clean_costly", "messy_cheap"], (
        "r9: both arms survive stages 1–2 (equal policy_leak/stale_current, "
        "no regression, one strict improvement), and stage 3 ranks the low "
        "irrelevant-context arm first even though its cost is ~95x higher — "
        "the (irrelevant_context, hallucination) stage is consulted BEFORE "
        f"cost; got {verdict['survivors']!r}")
    assert verdict["selected_default"] == "clean_costly", (
        "r9: FR21 minimizes irrelevant context/hallucination BEFORE token "
        f"cost; the cheaper-but-messy arm cannot win; got "
        f"{verdict['selected_default']!r}")
    assert verdict["deciding_stage"] == stages[2], (
        f"r9: irrelevant_context is what actually separated the survivors, "
        f"so the deciding stage is stage 3 ({stages[2]!r}) — not the cost "
        f"stage and not the final latency stage (both arms carry equal-"
        f"median latency docs); got {verdict['deciding_stage']!r}")
    for arm in ("clean_costly", "messy_cheap"):
        assert verdict["candidates"][arm]["unresolved_tie"] is False, (
            f"r9: {arm!r} carries a measured latency doc, so it records no "
            f"unresolved tie; got {verdict['candidates'][arm]!r}")


def test_r9b_hallucination_component_of_stage_3_outranks_cost():
    gate = _gate_callable()
    stages = _gate_stages()
    # Stage 3's SECOND component: the arms tie on irrelevant_context, and
    # hallucination separates them while cost again votes the other way.
    # Hallucination belongs to stage 3, so it too outranks stage 4.
    baseline = _totals(correctness=0.9, recall=0.9)
    quality = dict(correctness=0.95, recall=0.9)
    verdict = gate(
        baseline,
        {"low_halluc_costly": _totals(**quality, irrelevant_context=0.2,
                                      hallucination=0.0, cost=0.95),
         "high_halluc_cheap": _totals(**quality, irrelevant_context=0.2,
                                      hallucination=1, cost=0.01)},
        {"low_halluc_costly": _latency_doc(0.05),
         "high_halluc_cheap": _latency_doc(0.05)},
    )
    assert verdict["status"] == "selected", (
        f"r9b: both arms pass stages 1–2, so a default is selected; got {verdict!r}")
    assert verdict["survivors"] == ["low_halluc_costly", "high_halluc_cheap"], (
        "r9b: hallucination is a stage-3 component, so the lower-"
        "hallucination arm ranks first even at ~95x the cost — the "
        "irrelevant_context tie does NOT fall through to cost; got "
        f"{verdict['survivors']!r}")
    assert verdict["selected_default"] == "low_halluc_costly", (
        "r9b: FR21 reads 'irrelevant context/hallucination' as one stage "
        "ahead of 'token cost'; the low-hallucination arm wins; got "
        f"{verdict['selected_default']!r}")
    assert verdict["deciding_stage"] == stages[2], (
        f"r9b: hallucination is what actually separated the survivors, so "
        f"the deciding stage is stage 3 ({stages[2]!r}); got "
        f"{verdict['deciding_stage']!r}")
    for arm in ("low_halluc_costly", "high_halluc_cheap"):
        assert verdict["candidates"][arm]["unresolved_tie"] is False, (
            f"r9b: {arm!r} carries a measured latency doc, so it records "
            f"no unresolved tie; got {verdict['candidates'][arm]!r}")


def test_r10_token_cost_decides_only_after_a_full_stage_three_tie():
    gate = _gate_callable()
    stages = _gate_stages()
    # Stage 4 gets its turn exactly when stage 3 does not: the arms tie on
    # BOTH irrelevant_context AND hallucination and differ on cost, so the
    # cheaper arm wins and names the cost stage as the deciding one.
    baseline = _totals(correctness=0.9, recall=0.9)
    quality = dict(correctness=0.95, recall=0.9, irrelevant_context=0.2,
                   hallucination=0)
    verdict = gate(
        baseline,
        {"pricey": _totals(**quality, cost=0.9),
         "thrifty": _totals(**quality, cost=0.02)},
        {"pricey": _latency_doc(0.05), "thrifty": _latency_doc(0.05)},
    )
    assert verdict["status"] == "selected", (
        f"r10: both arms pass stages 1–2, so a default is selected; got {verdict!r}")
    assert verdict["survivors"] == ["thrifty", "pricey"], (
        "r10: a full tie on stage 3 (irrelevant_context AND hallucination) "
        "lets stage 4 rank the survivors by cost, best first — cost is the "
        "last comparator ahead of latency; got "
        f"{verdict['survivors']!r}")
    assert verdict["selected_default"] == "thrifty", (
        "r10: FR21's 'then token cost' applies among stage-3 ties; the "
        f"cheaper arm is the selected default; got "
        f"{verdict['selected_default']!r}")
    assert verdict["deciding_stage"] == stages[3], (
        f"r10: cost is what actually separated the survivors, so the "
        f"deciding stage is stage 4 ({stages[3]!r}) — stage 3 tied and the "
        f"equal-median latency docs never reordered anything; got "
        f"{verdict['deciding_stage']!r}")
    for arm in ("pricey", "thrifty"):
        assert verdict["candidates"][arm]["unresolved_tie"] is False, (
            f"r10: {arm!r} carries a measured latency doc, so it records "
            f"no unresolved tie; got {verdict['candidates'][arm]!r}")


# ===========================================================================
# r7 — a completed bakeoff run: latency.json is published beside
#      metrics.json and is excluded from the byte-identity proof.
# ===========================================================================


def test_r7_bakeoff_publishes_latency_beside_metrics_excluded_from_proof(tmp_path):
    run_bakeoff = getattr(crunner, "run_bakeoff", None)
    assert callable(run_bakeoff), (
        "r7: evals.continuity.runner.run_bakeoff must exist (the AC19 "
        "bakeoff driver)")
    report_path = Path(run_bakeoff(tmp_path / "bakeoff-a"))
    assert report_path.name == "backend-bakeoff.json", (
        f"r7: the report must publish as backend-bakeoff.json; got {report_path.name!r}")
    assert report_path.is_relative_to(tmp_path), (
        f"r7: an explicit output_root must receive the report; got {report_path}")
    first = _read_bakeoff_package(report_path)
    # (a) latency.json sits beside every arm's metrics.json.
    for arm, run_dir in first["_arm_dirs"].items():
        assert (run_dir / "metrics.json").is_file(), (
            f"r7: arm {arm!r} run dir {str(run_dir)!r} lacks metrics.json")
        assert (run_dir / "latency.json").is_file(), (
            f"r7: arm {arm!r} must publish latency.json beside metrics.json "
            f"(Amendment 2026-11-17 / sr2-181) under {str(run_dir)!r}")
        doc = json.loads((run_dir / "latency.json").read_text())
        assert "aggregate" in doc and "median" in doc["aggregate"], (
            f"r7: arm {arm!r} latency.json must carry aggregate.median "
            "measured wall clock")
    # (b) The report's latency section agrees with the tie flags: every
    #     final-stage survivor with no measurement in the report carries
    #     unresolved_tie, and every survivor measured there does not.
    latency_section = first["latency"]
    assert set(latency_section) == set(first["inputs"]["arms"]), (
        f"r7: the report latency section must name every arm; saw "
        f"{sorted(latency_section)} vs {sorted(first['inputs']['arms'])}")
    for arm, row in latency_section.items():
        if row is not None:
            assert "median" in row, (
                f"r7: latency[{arm!r}] must be a latency.json aggregate with "
                f"a median; got {row!r}")
    stages = _gate_stages()
    for arm, outcome in first["gate"]["candidates"].items():
        if outcome["stage"] == stages[4]:
            if latency_section[arm] is None:
                assert outcome["unresolved_tie"] is True, (
                    f"r7: surviving arm {arm!r} without latency.json must "
                    f"carry unresolved_tie=True; got {outcome!r}")
            else:
                assert outcome["unresolved_tie"] is False, (
                    f"r7: surviving arm {arm!r} ranked on measured latency "
                    f"must not claim a tie; got {outcome!r}")
    assert first["verdict"]["selected_default"] not in {
        arm for arm, outcome in first["gate"]["candidates"].items()
        if outcome.get("unresolved_tie")
    }, "r7: an unresolved-tie arm cannot be the selected default"
    # (c) Exclusion from the byte-identity proof: two bakeoff runs on
    #     identical inputs reproduce metrics.json bytes; measured
    #     latency stays a valid separate artifact whose bytes are never
    #     part of the comparison — that is the exclusion.
    second = _read_bakeoff_package(Path(run_bakeoff(tmp_path / "bakeoff-b")))
    for arm in first["_arm_dirs"]:
        metrics_a = (first["_arm_dirs"][arm] / "metrics.json").read_bytes()
        metrics_b = (second["_arm_dirs"][arm] / "metrics.json").read_bytes()
        assert metrics_a == metrics_b, (
            f"r7: arm {arm!r} metrics.json must reproduce byte-identically "
            "across bakeoff re-runs (the proof covers metrics.json only)")
        json.loads((first["_arm_dirs"][arm] / "latency.json").read_text())
        json.loads((second["_arm_dirs"][arm] / "latency.json").read_text())


def _read_bakeoff_package(report_path: Path) -> dict:
    """The parsed report plus ``_arm_dirs``: arm id -> resolved run dir.

    ``inputs.arm_run_dirs`` (pinned in the module docstring) names each
    arm's run dir relative to the report's parent; the resolved location
    must hold that arm's ``metrics.json``.
    """
    report = json.loads(report_path.read_text())
    root = report_path.parent
    arm_dirs: dict[str, Path] = {}
    arm_run_dirs = report["inputs"]["arm_run_dirs"]
    for arm in report["inputs"]["arms"]:
        assert arm in arm_run_dirs, (
            f"r7: inputs.arm_run_dirs must name arm {arm!r}; saw "
            f"{sorted(arm_run_dirs)}")
        base = root / arm_run_dirs[arm]
        assert (base / "metrics.json").is_file(), (
            f"r7: arm {arm!r} run dir {str(base)!r} holds no metrics.json")
        arm_dirs[arm] = base
    report["_arm_dirs"] = arm_dirs
    return report


# ===========================================================================
# r8 — two consecutive re-runs on identical inputs: metrics.json
#      reproduces byte-identically (the byte-identity rule; the cage row
#      carried from the sr2-100 test_continuity_bakeoff.py tradition onto
#      the AMENDED corpus — this run breaks if the FR44 scenario joins
#      the corpus unreproducible).
# ===========================================================================


def test_r8_two_consecutive_baseline_re_runs_metrics_byte_identical(tmp_path):
    dir_a = Path(crunner.run_baseline(output_root=tmp_path / "a"))
    dir_b = Path(crunner.run_baseline(output_root=tmp_path / "b"))
    assert dir_a.name == dir_b.name, (
        f"r8: identical inputs must reuse run-id {dir_a.name!r}, got {dir_b.name!r}")
    bytes_a = (dir_a / "metrics.json").read_bytes()
    bytes_b = (dir_b / "metrics.json").read_bytes()
    assert bytes_a == bytes_b, (
        "r8: two consecutive runs on identical inputs produced different "
        "metrics.json bytes")
    parsed = json.loads(bytes_a)
    assert isinstance(parsed, dict) and parsed, (
        "r8: metrics.json must be valid non-empty JSON")
    # The amended corpus is what reproduces: the FR44 scenario's rows
    # are part of the byte-identical stream.
    sid, _ = _cap_overflow_scenario()
    obs = [json.loads(line)
           for line in (dir_a / "observations.jsonl").read_text().splitlines()
           if line.strip()]
    assert any(row["scenario_id"] == sid for row in obs), (
        f"r8: the baseline run must execute the FR44 scenario {sid!r}")
    obs_b = [json.loads(line)
             for line in (dir_b / "observations.jsonl").read_text().splitlines()
             if line.strip()]
    assert obs == obs_b, (
        "r8: the observation stream carrying the FR44 scenario must "
        "reproduce across re-runs")
