# BallBuddy v0.4 implementation ledger

## Baseline

- `main` at `b85d47f`, clean tracked worktree at start; BallBuddy rename and dotenv configuration are already in the checkout. No `AGENTS.md` found. `.python-version` pins Python 3.12; `uv.lock` is present.
- `uv run --locked --extra research python -m unittest discover -s tests -v` passed all 23 v0.3 tests before editing.
- Existing cloud path: R2 content-addressed artifacts, D1 lease/heartbeat jobs, artifact download, externally hosted CUDA worker, and CPU fallback. Existing research inputs are local JSONL, and cloud archive is explicit. Existing execution is separate; no execution has been enabled or exercised against real accounts.
- No deployments, paid backfills, purchases or orders are authorized for this implementation. Live provider, R2/D1 and GPU behavior must be reported separately from fixture evidence.

## Implemented and verified offline

| Milestone | Delivered | Evidence |
|---|---|---|
| M0 | v0.4 metadata, Python 3.12 pin, existing dotenv precedence and v0.3 commands preserved | Initial 23-test baseline, `uv lock --check --offline` |
| M1 | Sealed request plans; D1 lease fencing, receipts, allowance and run-cap guards; immutable R2 raw/recovery/canonical objects; local fixture store and bounded cache | Recovery after injected object/SQL failures, duplicate workers and plans, quota exhaustion, ambiguous billing, stale lease, oversized input and cache tests |
| M2 | NBA exact schedule/results, season player logs, team/player traditional boxes from one response, advanced boxes, PBP, and appearance membership partitions; opt-in CBBD games/teams/player stats/plays/lines | Provider fixtures cover exact vs missing tip, transfers, DNP, overtime, CBBD caps, and Parquet schema |
| M3 | Pilot/pregame/dense featured-odds plans, timestamp and bookmaker preservation, exact identity match and unmatched flags, refresh vintages, read-only Kalshi raw archive and paper replay | Schedule and quote fixtures, ambiguous/empty normalization, historical Kalshi pagination, stale/missing replay rejection; no paid pilot |
| M4 | Point-in-time team and player features, dynamic box-score impact and expected minutes, observed-prefix lineup state, independent/informed ensembles, live state ablations, calibration and grouped metrics | Tests cover delayed labels and receipts, odds cutoffs, trades, missing minutes, lineup/substitution invariants and model round-trip |
| M5 | Frozen manifest feature/train/walk-forward/live/calibration/validation tasks, CPU/remote worker routing, immutable candidate registry, native trees, trusted bundles, read-only dashboard | Fixture S3 → D1 → Parquet → trained model → probabilities → dashboard; mocked CUDA queue preference; CPU XGBoost UBJ and CatBoost CBM reload parity; real browser planner screenshot |
| M6 | Runbook, migration steps, cost estimates, recovery procedure and API references | Locked full suite: **58 passed**; `ruff check --select F` on the v0.4 modules/tests passed; dry-run results below |

Full-suite command: `OMP_NUM_THREADS=1 PYTHON_DOTENV_DISABLED=1 uv run --locked --extra research python -m unittest discover -s tests -v`. Non-failing upstream warnings: `hmmlearn`/NumPy deprecation and sparse synthetic HMM transitions; Streamlit display API deprecations.

### Three-season dry runs

| Run | Schedule input | Free schedule / player / PBP calls | Odds calls | Credit upper bound |
|---|---|---:|---:|---:|
| `plan`, 2023-24 to 2025-26 | None; reports coverage gaps | 12 | 0 | 0 |
| `plan`, pilot | 21 synthetic games, seven per season; odds limited to first eligible season | 33 | 14 | 420 |
| `plan`, pregame | Same 21 synthetic exact tips | 33 | 105 | 3,150 |
| `estimate`, two/day | 3 × 180 assumed active days, no observed schedule | Not calculated | 1,080 | 32,400 |

No plan was applied against live credentials. A single unmetered NBA Stats schedule probe returned `ReadError`, so no actual NBA historical fixture was acquired from this workstation. No paid download, deploy, resource creation, remote GPU job, or order was attempted.

## Remaining acceptance gates and implementation limits

- Live verification: need an accessible NBA Stats source or licensed exact schedule/telemetry, scoped R2/D1 test credentials, an explicitly approved sportsbook credit budget, and an NVIDIA host. CBBD and authenticated Kalshi WS are fixture- or documentation-verified only. Validate revision/source delays and run full historical calibration on actual data before interpreting model scores.
- Injury reports are out of scope for v0.4. Rotation estimates use past play and do not imply player health. Live lineup state uses explicit observed fives and substitutions, not final starters. Canonical lineup stints and adjusted plus-minus are not shipped; player effects remain a regularized box-score proxy. NCAA roster and lineup acquisition is not shipped; NCAA games, box scores, plays and reported lines remain opt-in.
- Storage/scale: no compaction service; audit inspects known manifests and expected schedules, not upstream entitlement or exhaustive archive correctness. Season manifests are scanned in batches; feature rows for a selected training set are still materialized in memory. Dense, multi-season PBP needs a sized worker and a real data-volume benchmark. Retention and backups are operator-managed.
- Safety: v0.4 research registry approval is not execution approval. Existing paper/demo separation was preserved. Nothing here validates profitability or a real-money system.
