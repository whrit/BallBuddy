# BallBuddy v0.4 runbook

## Local Mac / Linux

```sh
uv sync --locked --extra research
PYTHON_DOTENV_DISABLED=1 OMP_NUM_THREADS=1 uv run --locked --extra research python -m unittest discover -s tests -v
uv run --locked --extra research ballbuddy-ingest estimate --seasons 3 --active-days 180 --snapshots-per-day 2
uv run --locked --extra research streamlit run src/ballbuddy/dashboard.py --server.address 127.0.0.1
```

The estimate is non-executable. The test suite includes a synthetic end-to-end provider-response pipeline using the real Arrow, SQLite, and model code and an in-memory S3-compatible test double. No credentials are needed. Use **Data & Models v0.4** for coverage, audit history, sealed plans, job and quota state, dataset browsing, player data, odds, experiments and calibration. Catalog access is explicit and read-only. A blank catalog is not a claim about live coverage.

Python 3.12 is selected by `.python-version`. Export values in the shell or set `BALLBUDDY_ENV_FILE=/absolute/path/to/role.env` before starting the process. Environment values win over dotenv. Without an explicit path, the existing cwd-based dotenv discovery remains available for local development. On services set `PYTHON_DOTENV_DISABLED=1` and use the service's environment. Never put sportsbook or exchange credentials in the training environment.

## Existing R2 bucket and D1 database

Provide `CF_ACCOUNT_ID`, `CF_D1_DATABASE_ID`, `CF_D1_TOKEN`, `R2_BUCKET`, `R2_ACCESS_KEY_ID`, `R2_SECRET_ACCESS_KEY`, and optionally `R2_PREFIX`. Do not use global access keys. Run `uv run --locked --extra research ballbuddy-cloud init` to apply additive migrations. This command writes metadata into the configured database; check the target first. No resource creation or deployment is needed. Trainer, collector, and dashboard identities should have separately scoped credentials. The collector's D1/R2 access is write-enabled; use read credentials for the dashboard.

### Acquire games first, then plan dependent datasets

Commands below use three completed seasons as an example. They write to R2/D1 when applied. Review provider access and retention terms before collecting.

```sh
uv run ballbuddy-ingest plan --dataset games,players --from-season 2023-24 --to-season 2025-26 --dry-run --max-credits 0 --output schedules-plan.json
# Review calls. Example: 3 schedule and 9 season/player-log calls; extra headroom is for finite retries.
uv run ballbuddy-ingest apply --plan schedules-plan.json --max-calls 16 --max-credits 0
uv run ballbuddy-ingest worker --run "$(jq -r .id schedules-plan.json)"
uv run ballbuddy-ingest status --run "$(jq -r .id schedules-plan.json)"
uv run ballbuddy-ingest export-schedule --season 2023-24 --season 2024-25 --season 2025-26 --output nba-schedule.json

uv run ballbuddy-ingest plan --dataset plays,teams,advanced --from-season 2023-24 --to-season 2023-24 --schedule nba-schedule.json --dry-run --output telemetry-plan.json
# Review exact per-game totals before applying. Run this on a collector, not the GPU worker.
uv run ballbuddy-ingest apply --plan telemetry-plan.json --max-calls "$(jq -r .calls telemetry-plan.json)" --max-credits 0
uv run ballbuddy-ingest worker --run "$(jq -r .id telemetry-plan.json)"
```

If NBA Stats is unavailable, use a permitted exact-timestamp schedule JSON or Parquet for planning. Supply canonical `game_id`, `league`, `season`, `tip_utc`, `status`, `home_id`, `away_id`, and preferably `home_name`/`away_name`. A date-only result is not a tip. Check `coverage.missing` before applying; separately acquire schedules when odds/PBP requests cannot be generated. Traditional team box score tasks also publish player box scores without a second traditional-box request. Season logs remain the efficient default. Appearance memberships are not official roster intervals.

### Metered NBA odds: stop at the budget review

```sh
uv run ballbuddy-ingest plan --dataset odds --from-season 2023-24 --to-season 2023-24 --odds-policy pilot --pilot-days 7 --schedule nba-schedule.json --max-credits 1000 --dry-run --output odds-pilot.json
jq '{id,calls,credits,coverage}' odds-pilot.json
```

Only **after** approval, configure the actual quota reset bounds and the portion of the account allowance available to BallBuddy. Period strings need offsets. Use one D1 coordinator for one provider credential/account; running the same key against other independent D1 databases bypasses shared budgeting. The planner does not fetch account data or submit paid requests.

```sh
uv run ballbuddy-ingest quota --provider odds --period-start "$PERIOD_START" --period-end "$PERIOD_END" --allowance "$APPROVED_PERIOD_CREDITS"
uv run ballbuddy-ingest apply --plan odds-pilot.json --max-calls "$APPROVED_RUN_CALLS" --max-credits "$APPROVED_RUN_CREDITS" --approve-budget
uv run ballbuddy-ingest worker --role ingestion --run "$(jq -r .id odds-pilot.json)"
uv run ballbuddy-ingest audit --season 2023-24 --schedule nba-schedule.json --record
uv run ballbuddy-ingest quota
```

`pilot` takes at most two league snapshots per selected Eastern NBA game date. Scale via `--pilot-days 30`, then replan with `--odds-policy pregame` as appropriate. `dense` requests five-minute game windows and can cost orders of magnitude more. Planning uses unique UTC request timestamps; credits are an upper bound, not coverage. Per-run caps apply to requests including retries and CBBD split children. Current quotes can be queued with `ballbuddy-ingest sync --once --schedule nba-schedule.json --max-calls N --max-credits 3 --approve-budget`; add `--without-odds --max-credits 0` for NBA refresh without sportsbook calls. The collector must already be running. Rerun sync from a timer only under a pre-approved budget.

| Three-season assumption, 180 game days/season | Requests | Credits at 30/request |
|---|---:|---:|
| Two league snapshots/day | 1,080 | 32,400 |
| Four league snapshots/day | 2,160 | 64,800 |
| Five minutes over 12 hours/day | 77,760 | 2,332,800 |

Published historical access tiers: 20K/$30, 100K/$59, 5M/$119, 15M/$249 per month in USD when checked. Check price, exact reset and current remaining credits before subscribing. There are no per-quote payment or profitability assumptions in these figures. NCAA calls require `--league ncaa` before the subcommand, configured CBBD quota, and explicit budget approval. CBBD lines are reported/opening lines, not timestamped close observations. CBBD is never called during a normal NBA run.

### Collector failure, backup and retention

- Ingestion commands print Rich progress on **stderr** and keep JSON on **stdout**, so `jq`, redirects, and sealed plans still work. Redirected stderr gets timestamped lines rather than animations. Use `ballbuddy-ingest --quiet …` for JSON without progress. The run display counts recorded attempts (including reservations), shows used and reserved credits for the owning run, and counts failed/split tasks separately from successful ones.
- `worker --run "$RUN"` exits successfully when the run completes, and exits nonzero if registration is incomplete or the run settles with failed or unreconciled tasks. Omit `--run` for a long-running collector. `--drain` stops when nothing can run **now**, not necessarily when everything is complete. A pause may be provider pacing, an outstanding reservation, or a run/provider cap; check `status` and `quota` rather than assuming the pause is an HTTP failure.
- `ballbuddy-ingest status --run "$RUN"` distinguishes completion, active tasks, schema failure and uncertain billing. `ballbuddy-ingest resume --run "$RUN"` rechecks a paused run without resetting spend. Reapply the **same** sealed file and caps after interrupted plan registration. Tasks shared between plans are charged to the first owning run.
- If a zero-credit NBA run exhausted its call cap, stop its worker and fix the provider failure first. `ballbuddy-ingest extend-calls --run "$RUN" --max-calls N` raises the **total** cap, not the remaining allowance. It preserves receipts, completed data, and per-task retry limits, and does not send requests. Restart the worker against the same run. Metered runs cannot use this command.
- After fixing a normalization failure, stop old workers and run `ballbuddy-ingest resume --run "$RUN" --replay-failed`, then restart the same worker. It requeues schema failures with saved raw responses. The worker verifies and reprocesses those archives with their original receipt times; it does not fetch them again or add attempts. Missing archives stay failed.
- Verified response journals are immutable. A worker recovering an expired lease resumes from an existing journal rather than calling the provider again. Take old workers offline and compare provider usage before `ballbuddy-ingest reconcile --task "$FINGERPRINT" --charged "$CONFIRMED_COST" --confirmed`; add `--retry` only to authorize another request within the existing caps. Do not claim a timed-out request was free. A missing journal is not proof that nothing was charged.
- Keep the private R2 catalog and D1 metadata backups together. Preserve `raw/`, `receipts/`, `normalized/`, `manifests/`, `research/`, `audits/` and `imports/` referenced by active runs or reports. Verify checksums before restoring; do not reuse archive copies from other provider credentials. Review provider contracts before lifecycle deletion or redistribution. No BallBuddy auto-prune runs on authoritative storage. A task crash can leave harmless orphan objects; operator review is required before deleting them.
- Dashboard verified cache defaults to 2 GiB (`BALLBUDDY_CACHE_BYTES`; `0` disables it). The cap applies to app-owned verified cache blobs, not historical files or the explicit offline store. Cloud ingestion does not spool to disk; it stops if durable writes fail. Scans stream per Parquet partition, but feature construction and training materialize selected rows in memory. Pin narrower seasons/datasets or use a suitably sized worker for dense PBP.
- `infra/ballbuddy-ingest.service` is a Linux CPU collector template. Set `/opt/ballbuddy` and `/etc/ballbuddy/ingest.env` appropriately, with no exchange signing keys. Install/start the service only after reviewing the site configuration. On a Mac run the same worker in a terminal. No GPU is needed for acquisition.

### Kalshi archive and replay

```sh
uv run ballbuddy --venue kalshi --cloud-capture kalshi-cutoff
uv run ballbuddy --venue kalshi --cloud-capture kalshi-markets --series "$SERIES" --historical
uv run ballbuddy --venue kalshi --cloud-capture kalshi-trades --ticker "$TICKER" --historical
uv run ballbuddy --venue kalshi --cloud-capture kalshi-candles --ticker "$TICKER" --start-ts "$START" --end-ts "$END" --period 60
uv run ballbuddy --venue kalshi --cloud-capture kalshi-ws --ticker "$TICKER" --seconds 60
uv run ballbuddy --venue kalshi replay --quotes examples/quotes.jsonl --latency 2
```

The WS command needs appropriate Kalshi market-data credentials and matching URLs. Retain real snapshots and deltas with connection records; trades/candles never become synthetic BBO. The quote replay is hypothetical and applies observed depth, fees, and stale/missing-book rejection. It never places orders.

## Compute, models and inference

Injury reports are no longer collected, shown, or used in research. Player minutes, box scores, dated appearances and observed lineups remain supported. Traditional NBA box-score absence comments are discarded before new responses are stored; only did-not-play information is retained. Previously stored objects and backups are not deleted. Refresh recorded coverage with `ballbuddy-ingest audit --record`, then pin a new manifest, rebuild features, and retrain v0.4 research models before inference.

```sh
uv run ballbuddy-ingest manifest --season 2023-24 --season 2024-25 --season 2025-26
# Set MANIFEST to the reported checksum.
uv run ballbuddy-compute --manifest "$MANIFEST" --task feature-build --compute local --output features.json.gz --reconstructed
uv run ballbuddy-compute --manifest "$MANIFEST" --task train --backend ensemble --compute auto --output research-v04.pkl --reconstructed
uv run ballbuddy-compute --manifest "$MANIFEST" --task walkforward --backend ensemble --compute auto --reconstructed
uv run ballbuddy-compute --manifest "$MANIFEST" --task live-train --regime hmm --compute auto --reconstructed
uv run ballbuddy-compute --predict research-v04.pkl --trust-model --game "$GAME_ID" --features features.json.gz --variant independent --total 222.5
uv run ballbuddy-cloud jobs
uv run ballbuddy-cloud models
```

Use `--as-of` on feature build to set a decision deadline, and `--cutoff` in inference to choose among historical snapshots in the feature artifact. A pregame snapshot built at tip cannot be used for an earlier forecast merely by passing `--cutoff`. `--reconstructed` is separately labeled archive research: where a first historical final/box observation lacks its publication timestamp it can use an embargo rather than the actual archive receipt time. Only opt in when that assumption suits the evaluation. Untimed historical plays are never manufactured into live arrivals; live training may fail for lack of timestamped plays in every split. For replay and live-calibration studies, acquire actual timed events and collect real order-book updates. The market-informed variant is `informed` and is only emitted when training coverage exists.

`--compute local` with a cloud manifest trains locally and publishes a verified R2 artifact with a D1 candidate row. `--state data/ingest-v04 --compute local` reads and publishes in an explicit offline fixture store. `auto` may choose local CPU after a remote failure or cancellation of a queued/expired job; it waits on active remote leases rather than duplicating a job. Native UBJ/CBM artifacts are individual trees; the trusted bundle also contains calibration/residuals, state and feature schemas. v0.4 model files are separate from v0.3 inference files. No promotion happens automatically. `ballbuddy-cloud approve-model "$MODEL_SHA"` is an explicit research registry action and does not arm execution. `ballbuddy-cloud download-research "$ARTIFACT_SHA" out.pkl` verifies the R2 checksum. Never deserialize an unknown model.

On a Linux NVIDIA GPU host, install the driver and NVIDIA Container Toolkit and run `nvidia-smi`. Fill only the restricted cloud settings in `.env.compute`. Run `docker compose -f infra/compose.gpu.yml up -d --build`; `uv run ballbuddy-cloud worker` is the CPU alternative. Inspect actual tree device metrics, not just worker advertisement. Arrow, HMM, calibration and most feature jobs remain CPU work. Docker/cloud credentials and real CUDA have not been verified here.
