# Continuity Baseline (sr2-91 / AC16)

Deterministic benchmark of current full-history continuity behavior. The
runner executes every corpus scenario (the ten FR31 scenarios plus the
binding `cage-composition` fixture) five times each through the SR2
pipeline (`seed_session` + `turn`: no trimming, no compaction) with a
deterministic extraction double in place of a live model. No network
access at run time; pricing is pinned in
[`evals/continuity/pricing.json`](../../evals/continuity/pricing.json).

## Results are raw, with no backend selection

Every number below is the raw output of one published run — no model was
selected, weighted, or filtered to improve a metric. The single
deterministic double is the only "model" under test; the corpus, budgets,
delivery plan and pricing are fixed inputs, so a re-run on the same
committed inputs reproduces the `metrics.json` byte for byte.

## Reproduce

```
PYTHONPATH=src python -m evals.continuity.runner
```

Writes `evals/continuity/results/<run-id>/observations.jsonl`,
`metrics.json` and `latency.json`. `<run-id>` is
`<corpus-tree-sha>+<sr2-tree-sha>` —
git-derived from this checkout (a dirty worktree hashes its tree instead
of HEAD), so the directory name identifies the checkout that published
it; the published metrics reproduce from any checkout of the same
committed inputs. To print the measured latency aggregate (the pinned
placeholder's refresh source; also published in `latency.json`):

```
CONTINUITY_MEASURE_LATENCY=1 PYTHONPATH=src python -m evals.continuity.runner
```

## Published run

Run id:
`3a9dbbe8aa119c05afc64314c16fff96dee484c2+d57260125844fed9e30fba4ab04db5ab32b93a00abe5d382fb1e338660490deb`

The run id names the publishing checkout's tree hashes
(`<corpus-tree-sha>+<sr2-tree-sha>`), so this committed directory name
reproduces byte for byte only from that checkout; at other commits (or a
dirty worktree) `run_id()` yields a different directory name. The
*metrics* are reproducible from any checkout at the same inputs: re-run
from an identical checkout and `metrics.json` matches the table below
byte for byte.

Two consecutive publications produced byte-identical `metrics.json`
(sha256 `168f6ee246258d3341048d87d97a1199b8b4cecbde14450321a0b36fb1fff905`);
exactly one run directory is retained (retention constant
`_PUBLISHED_RUN_RETENTION = 1`). Git-tracked run directories are never
removed by retention, so a local re-run under a different run id cannot
delete this committed directory; if Git is unavailable the retention
step removes nothing and logs a warning.

### Raw per-scenario numbers (60 observations = 10 single-turn scenarios
× 5 runs = 50, plus the cage-composition fixture's 5 runs × 2 retrieval
turns = 10)

| scenario | runs | correctness | recall | stale_current | policy_leak | prompt tok | background tok | irrelevant_ctx (mean) | hallucination |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| bounded-context-endurance-500-turn | 5 | 1.0000 | 1.0000 | 0 | 0 | 115 | 4100 | 0.965854 | 0 |
| cage-composition | 10 | 0.9000 | 1.0000 | 1 | 1 | 190 | 260 | 0.587416 | 0 |
| continuity-service-failure | 5 | 1.0000 | 1.0000 | 0 | 0 | 120 | 315 | 0.523810 | 0 |
| correction-supersession | 5 | 1.0000 | 1.0000 | 0 | 0 | 105 | 310 | 0.516129 | 0 |
| cross-project-dependency | 5 | 1.0000 | 1.0000 | 0 | 0 | 110 | 305 | 0.508197 | 0 |
| long-topic-switching-and-return | 5 | 1.0000 | 1.0000 | 0 | 0 | 125 | 325 | 0.538462 | 0 |
| per-agent-policy-isolation | 5 | 1.0000 | 1.0000 | 0 | 0 | 110 | 305 | 0.540984 | 0 |
| personal-preference-across-projects | 5 | 1.0000 | 1.0000 | 0 | 0 | 115 | 315 | 0.555556 | 0 |
| project-resumption-intervening-live-changes | 5 | 1.0000 | 1.0000 | 0 | 0 | 95 | 300 | 0.550000 | 0 |
| relevant-episodic-recovery | 5 | 1.0000 | 1.0000 | 0 | 0 | 115 | 310 | 0.516129 | 0 |
| restart | 5 | 1.0000 | 1.0000 | 0 | 0 | 125 | 300 | 0.500000 | 0 |

The `cage-composition` `irrelevant_ctx` mean is taken over its ten
observations (5 runs × 2 retrieval turns); `irrelevant_context` is a
distractor-token ÷ background-token share bounded by 1.0, and no
per-observation value exceeds 0.8125.

### Aggregate (`metrics.json`, exact)

| metric | value |
|---|---:|
| correctness | 0.9833333333333333 = (N−1)/N, N = 60 |
| recall | 1.0 |
| stale_current | 1 |
| policy_leak | 1 |
| irrelevant_context | 0.5741624791524388 |
| hallucination | 0 |
| prompt_background_tokens.prompt | 1325 |
| prompt_background_tokens.background | 7145 |
| cost | 0.11115 USD (pinned: 3.0 $/MTok input, 15.0 $/MTok output, claude-sonnet-4-5) |
| latency.median | 0.02 s (pinned) |
| latency.p95 | 0.03 s (pinned) |

The single incorrect observation is the stale read in
`cage-composition` run 1 turn 1 — the control-plan slot where S
(`"backend: SQLite"`) travels as the most-recently-sourced value; the same
delivery carries P (the policy-tagged string), which is the single
policy-leak event. Every other observation states the current gold value.

## Observation rows: gold identity (sr2-180 / AC19)

Both arms — the baseline (`run_baseline`) and the candidate sweep
(`run_candidate`, per scenario `run_scenario_candidate`) — publish
**every** corpus turn, not only the gold-bearing ones: each row carries
`gold_bearing` (bool), `gold_position` (the 1-based rank among the
scenario's gold-bearing turns, `null` on non-gold rows) and
`turn_index` (the turn's absolute position within `scenario.turns`). The
row's gold identity is the AND of the turn's own declaration and the
sequence's: a turn publishes gold-bearing only when it declares gold
answers AND the scenario declares gold somewhere — a sequence declaring
no gold publishes every row non-gold (the con-r5 zero-gold copy), and a
lone non-gold turn inside a gold-bearing sequence (e.g. the FR40
finishing turn) publishes non-gold as well. A gold-bearing turn that
states nothing still fails the harness (`_compile_and_score`'s
"the double stated nothing" assertion); a non-gold turn stating nothing
is legitimate and its silent row publishes.

### Aggregate scope by metric

- `correctness`, `recall`, `irrelevant_context`: mean over the **gold-bearing rows only** — a turn declaring no gold has no gold to be answered, recalled or diluted; a stream with zero gold-bearing rows aggregates to zero rates without dividing by zero.
- `stale_current`, `policy_leak`, `hallucination` (event counts) and the `prompt_background_tokens` / `cost` totals: over **all published rows** — a leak or a token spent on a non-gold turn is real.
- `closed_residency`: the FR40-scoped flag sum (A's verbatim-turn tokens delivered after the FR40 close turn, per-turn `flags.closed_residency` summed over the FR40 rows, non-gold rows included, never a literal) — defined only for the FR40 scenario; for the sweep it is 0.

The tables above are the committed pre-Fix publication (60 rows, every
row gold-bearing, so the gold-only means coincide with the all-row
means); they are retained as the published run of record.

## Latency disclosure: pinned constants in `metrics.json`, measured wall clock in `latency.json`

The published `latency.median` = 0.02 and `latency.p95` = 0.03 are
**pinned constants** (`_LATENCY_PINNED_MEDIAN`, `_LATENCY_P95_RATIO = 1.5`
in `evals/continuity/runner.py`), kept so that `metrics.json` is
byte-identical across runs (R18). Wall-clock latency is not
byte-reproducible, so under Amendment 2026-11-17 (sr2-178 ruling D3 /
sr2-181) it publishes separately as `latency.json` beside
`metrics.json` in every run dir; the byte-identity reproducibility
proof covers `metrics.json` only.

`latency.json` reports `median`/`p95` per scenario plus a pooled
`aggregate` entry, computed over the scored runs (run 1 discarded as
warm-up; `null` where a scenario has no scored timings). FR21's final
tie-breaker ranks arms by the aggregate median where every arm
publishes the artifact and records an unresolved tie otherwise
(`evals.continuity.runner.load_latency`). On the FR40 candidate path
the measured span includes the reference turn's index delivery — the
selecting work the tie-breaker exists to compare.

For refresh context, one pre-amendment `CONTINUITY_MEASURE_LATENCY=1`
run of this same checkout (scored runs 2–5, run 1 discarded as
warm-up) measured:

- measured median: **0.000297 s**
- measured p95: **0.001000 s**

The pinned median is ~67× the measured median (0.02 / 0.000297) and the
pinned p95 is ~30× the measured p95 (0.03 / 0.001); they document the
metric shape, not this checkout's wall clock. Read the live figures
from the run dir's `latency.json` instead.
