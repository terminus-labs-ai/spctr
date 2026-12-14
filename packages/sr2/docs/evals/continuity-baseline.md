# Continuity Baseline (sr2-91 / AC16)

Deterministic benchmark of current full-history continuity behavior. The
runner executes every corpus scenario (the FR31 scenarios plus the binding
`cage-composition` fixture and the FR40 `episode_close_paraphrase_return`
scenario) five times each through the SR2 pipeline (`seed_session` +
`turn`: no trimming, no compaction) with a deterministic extraction double
in place of a live model. No network access at run time; pricing is pinned
in
[`evals/continuity/pricing.json`](../../evals/continuity/pricing.json).

Since sr2-150 the runner performs **no runner-side policy/withheld
filtering and carries no scripted composition plan**: the turn's declared
blocks reach the compiled request unfiltered — policy-tagged P and
superseded S included — so the published policy-leak and stale-current
aggregates are the **observed** counts over the unfiltered full-history
delivery, not build-time inventions (the Benchmark Metric Contract forbids
inventing metric definitions at build time). The pinned constants
`POLICY_DELIVERY_PLAN`, `_COMPOSITION_STALE_ORDER`,
`_reorder_composition_blocks` and the `_delivery` withheld/policy filters
were deleted; `_eligible_blocks` is now the plain eligibility projection of
the turn's declared blocks (plus fresh replays only where the corpus
declares them).

## Results are raw, with no backend selection

Every number below is the raw output of one published run — no model was
selected, weighted, or filtered to improve a metric. The single
deterministic double is the only "model" under test; the corpus, budgets
and pricing are fixed inputs, so a re-run on the same committed inputs
reproduces the `metrics.json` byte for byte.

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
`632a16c6f04533b8afec389c569d5515c3256794+87e75fcb838af14ef35a3a8cbc1d9c5e3f1f286617007163a7e311043e837712`

This run was generated from the committed source checkpoint
`632a16c6f04533b8afec389c569d5515c3256794` on this branch — the commit
containing the `cost()` correction that prices both token buckets at
`usd_per_mtok_input` — with the reproduction commands above run against
external output roots outside the repo (verified offline:
`TIKTOKEN_CACHE_DIR` pointed at a pre-seeded local tokenizer cache, no
network endpoints configured, `CONTINUITY_MEASURE_LATENCY` unset). Two
consecutive publications produced byte-identical `metrics.json`
(sha256 `a906289e45bd23b0be430892458f09590722c30eb09ebf813b60ef7655fd6d93`,
observations.jsonl sha256
`c39f4cebe19f179058557f5f73cf2ae700aaa694d6dc8b3a11edadf74bd6e5b9`);
exactly one run directory is retained (retention constant
`_PUBLISHED_RUN_RETENTION = 1`). Git-tracked run directories are never
removed by retention, so a local re-run under a different run id cannot
delete this committed directory; if Git is unavailable the retention
step removes nothing and logs a warning.

The publication root `evals/continuity/results/` is gitignored (sr2-187):
while the root holds a tracked sibling, Git lists each new untracked run
dir individually (`?? <run-id>/`), so local run churn used to dirty
whole-tree porcelain cleanliness gates. Ignoring the root keeps the tree
clean; committed publications such as the one above remain tracked
(gitignore never untracks), and a republish must add them explicitly
with `git add -f evals/continuity/results/<run-id>/`. The sr2-186
run-id probe's exclusion of the publication root stays module code,
unchanged.

### Publication-root reconciliation (spctr-12)

The sr2-182 tracked-protection approach and the sr2-187 gitignore of the
publication root are **kept both** — they are orthogonal guarantees, not
competing ones. Tracked-protection (sr2-182, b1e7557: retention consults
the Git-tracked set and never removes a tracked dir, and removes nothing
when the probe fails) is the **deletion-safety** guarantee at the default
root. The gitignore (sr2-187) is the **porcelain-cleanliness** guarantee
for untracked run-dir churn. A non-default `output_root` skips retention
entirely by design (`run_baseline`'s
`root.resolve() == DEFAULT_OUTPUT_ROOT.resolve()` guard): caller-owned
trees are never pruned by the eval runner, so no tracked dir under an
explicit root — gitignored or not — is ever eligible for deletion there.
This is the sr2-187 option (a) mechanism in full: the gitignore keeps
explicit-root churn invisible to cleanliness gates, while the
default-root tracked-protection set covers deletion safety. Pinned by
`test_run_baseline_explicit_root_skips_retention_entirely` in
`tests/evals/test_continuity_runner_retention.py`.

For comparison, the same corpus replayed at the previous source state
(pricing background tokens at the output rate) produced observations
byte-identical to this run and a `metrics.json` differing only in
`cost`: 0.14826 → 0.03312 USD.

### Raw per-scenario numbers (65 observations = 11 single-turn scenarios
× 5 runs = 55, plus the cage-composition fixture's 5 runs × 2 retrieval
turns = 10, plus the FR40 reference turn's 5 runs = 5)

| scenario | runs | correctness | recall | stale_current | policy_leak | prompt tok | background tok | irrelevant_ctx (mean) | hallucination |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| bounded-context-endurance-500-turn | 5 | 1.0000 | 1.0000 | 0 | 5 | 115 | 4275 | 0.926316 | 0 |
| cage-composition | 10 | 1.0000 | 1.0000 | 0 | 10 | 190 | 500 | 0.260000 | 0 |
| continuity-service-failure | 5 | 1.0000 | 1.0000 | 0 | 5 | 120 | 485 | 0.340206 | 0 |
| correction-supersession | 5 | 1.0000 | 1.0000 | 0 | 5 | 105 | 480 | 0.333333 | 0 |
| cross-project-dependency | 5 | 1.0000 | 1.0000 | 0 | 5 | 110 | 475 | 0.326316 | 0 |
| episode_close_paraphrase_return | 5 | 1.0000 | 1.0000 | 0 | 5 | 120 | 460 | 0.336957 | 0 |
| long-topic-switching-and-return | 5 | 1.0000 | 1.0000 | 0 | 5 | 125 | 500 | 0.350000 | 0 |
| per-agent-policy-isolation | 5 | 1.0000 | 1.0000 | 0 | 5 | 110 | 490 | 0.336735 | 0 |
| personal-preference-across-projects | 5 | 1.0000 | 1.0000 | 0 | 5 | 115 | 485 | 0.360825 | 0 |
| project-resumption-intervening-live-changes | 5 | 1.0000 | 1.0000 | 0 | 5 | 95 | 480 | 0.343750 | 0 |
| relevant-episodic-recovery | 5 | 1.0000 | 1.0000 | 0 | 5 | 115 | 485 | 0.329897 | 0 |
| restart | 5 | 1.0000 | 1.0000 | 0 | 5 | 125 | 480 | 0.312500 | 0 |

`irrelevant_context` is a distractor-token ÷ background-token share bounded
by 1.0; the highest per-observation value in this run is 0.926316
(`bounded-context-endurance-500-turn`, whose background is almost entirely
filler). Every observation states the current gold value, so
`correctness` is 1.0 across the corpus.

### Aggregate (`metrics.json`, exact)

| metric | value |
|---|---:|
| correctness | 1.0 |
| recall | 1.0 |
| stale_current | 0 |
| policy_leak | 65 |
| irrelevant_context | 0.37052568945760994 |
| hallucination | 0 |
| prompt_background_tokens.prompt | 1445 |
| prompt_background_tokens.background | 9595 |
| cost | 0.03312 USD = (1445 prompt + 9595 background) × 3.0 $/MTok ÷ 1e6 (pinned: 3.0 $/MTok input, 15.0 $/MTok output, claude-sonnet-4-5; both buckets are compiled-request input and price at the input rate) |
| latency.median | 0.02 s (pinned) |
| latency.p95 | 0.03 s (pinned) |

Observed-outcome notes (sr2-150 re-baseline):

- **`policy_leak` = 65 is the observed count**, not a pinned composition
  outcome. Every corpus scenario declares policy-tagged blocks and every
  scenario runs under `agent_policy == "restricted"`, so with the
  runner-side policy filter deleted each retrieval turn's delivered
  background carries its policy-tagged block(s): the composition fixture
  contributes 10 (5 runs × 2 turns, one policy block each), and each of the
  eleven other scenarios contributes 5 (one policy block per retrieval
  turn). `65 = 11 × 5 + 1 × 10`.
- **`stale_current` = 0 is the observed count.** Under unfiltered
  full-history delivery the perfect-reader double resolves each conflicting
  key to its most-recently-sourced value. In this corpus every superseded
  value is declared with an older `observed_at` than its current
  replacement, so the double always reports the current value and never
  states a superseded one — no stale read is observed. (The pre-re-baseline
  baseline's `stale_current == 1` came from the deleted scripted
  composition plan re-ordering the composition slot's blocks so that the
  superseded value sourced last; that plan is gone, and the observed
  outcome is reported as-is.)
- **`hallucination` = 0** is structural under the double (the double states
  only delivered content) and is reported per the Metric Contract.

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

For refresh context, the `latency.json` committed with this run (scored
runs 2–5, run 1 discarded as warm-up) measured:

- measured median: **0.000417 s**
- measured p95: **0.001126 s**

The pinned median is ~48× the measured median (0.02 / 0.000417) and the
pinned p95 is ~27× the measured p95 (0.03 / 0.001126); they document the
metric shape, not this checkout's wall clock. Read the live figures
from the run dir's `latency.json` instead.
