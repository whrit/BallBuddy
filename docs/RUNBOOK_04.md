# BallBuddy v0.4 runbook

## Local Mac / Linux

```sh
uv sync --locked --extra research
PYTHON_DOTENV_DISABLED=1 OMP_NUM_THREADS=1 uv run --locked --extra research python -m unittest discover -s tests -v
uv run --locked --extra research ballbuddy-ingest estimate --seasons 3 --active-days 180 --snapshots-per-day 2
env -u PYTHON_DOTENV_DISABLED BALLBUDDY_ENV_FILE="${BALLBUDDY_ENV_FILE:-$PWD/.env}" \
  uv run --locked --extra research streamlit run src/ballbuddy/dashboard.py --server.address 127.0.0.1
```

The estimate is non-executable. The test suite includes a synthetic end-to-end provider-response pipeline using the real Arrow, SQLite, and model code and an in-memory S3-compatible test double. No credentials are needed. Use **Data & Models v0.4** for coverage, audit history, sealed plans, job and quota state, dataset browsing, player data, odds, experiments and calibration. Catalog access is explicit and read-only. A blank catalog is not a claim about live coverage.

In **NBA slate board**, pick an Eastern date and local pregame model version, then select **Load slate**. **Slate forecasts** shows which team each model favors and its win probability. **Matchup detail** compares prices and no-vig probabilities at each book’s exact line. **Display filters** never fetch quotes. **Refresh SportsGameOdds** makes one on-demand quote request for the upcoming slate and saves dashboard-only receipts. No wagers or evaluation writes are needed.

Python 3.12 is selected by `.python-version`. Export values in the shell or set `BALLBUDDY_ENV_FILE=/absolute/path/to/role.env` before starting the process. Environment values win over dotenv. Without an explicit path, the existing cwd-based dotenv discovery remains available for local development. On services set `PYTHON_DOTENV_DISABLED=1` and use the service's environment. Never put sportsbook or exchange credentials in the training environment.

The dashboard command above is for local development with a read-only credentials file. If the NBA board reports a missing setting such as `R2_BUCKET`, restart the dashboard with that command from the checkout, or export the required settings before starting it. On services where dotenv loading is deliberately disabled, keep it disabled and configure the service environment instead.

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

### Compare or import the audited Kaggle NBA snapshot

Extract `Games.csv`, `TeamStatisticsExtended.csv`, `PlayerStatistics.csv`, `PlayerStatisticsExtended.csv`, and `PlayByPlay.parquet` from [Eoin Moore version 571](https://www.kaggle.com/datasets/eoinamoore/historical-nba-data-and-player-box-scores/versions/571) into one directory. The importer checks all five SHA-256 digests. Use a sealed full-game NBA telemetry plan with exact UTC tips and finals.

```sh
uv run --locked --extra research ballbuddy-ingest import-kaggle \
  --plan nba-telemetry.json --source-dir "$KAGGLE_DIR" --output nba-kaggle-overlap.json
```

The default compares D1's published full-game Stats references (including matching request revisions) against the validated snapshot. It requires only D1 credentials and does not fetch or verify the R2 objects again. The JSON identifies each pair as `already_nba`, `already_imported`, `importable`, or `needs_nba`, and reports whether a matching NBA request has a saved raw response. Check for replayable NBA responses before scheduling gap requests.

After reviewing the comparison and upstream reuse rights, rerun with `--apply` and a new output path using a write-enabled collector identity. That writes only missing validated partitions, with separate Kaggle provenance, without changing the sealed run, its queue, or its receipts. If NBA Stats publishes matching coverage later, new catalog selections prefer it; existing pinned manifests remain unchanged. Imported plays support archival analysis, not live-arrival training. The source's event time is not the local receipt time.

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

Regular ingestion and dashboard workflows do not collect, display, or use injury reports. Player minutes, box scores, dated appearances and observed lineups remain supported. Traditional NBA box-score absence comments are discarded before new responses are stored; only did-not-play information is retained. Previously stored objects and backups are not deleted. Refresh recorded coverage with `ballbuddy-ingest audit --record`, then pin a new manifest, rebuild features, and retrain v0.4 research models before inference. The separate historical moneyline lab uses public, published participation statuses only.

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

### Local NBA pregame forecasts

```sh
BALLBUDDY_ENV_FILE="$PWD/.env" uv run --offline --locked --extra research \
  python -m scripts.nba_pregame_forecast --game "$NBA_GAME_ID" --total 225.5
```

This issues a pretip win forecast and projected total, and prices over, under, and push at the supplied line. A line alone is a reference, not a sportsbook quote. To log a supplied quote, add `--book BOOK` and optionally `--moneyline HOME AWAY`, `--total-price OVER UNDER` (American odds), and `--published-at` if the book supplied a timestamp. Local receipt and issuance times are recorded separately.

`--upcoming` logs a first forecast for games in the next 24 hours. It requests current full-game moneyline and totals from Sportsbook Review on first sight and on ticks within 90 minutes of scheduled tip. Each market has its own actual HTTP receipt; no publication time is inferred. Matching offers are priced against the same score draws and saved with book prices, no-vig probabilities, and modeled expected return. Missing or unmatched quotes do not manufacture prices.

Forecasts, quote receipts, and residual calibration stay under `data/nba-pregame-forecasts/`. This does not call paid feeds, place bets, or write to the frozen comparison's state.

### Versioned NBA research models

Run from the checkout. Versions are immutable under `data/nba-models/<regime>/<version>`. Repeat `--model` to select several, or use `--all`. A version trained with `pregame-ensemble` also contains its three components. No model version is promoted to the logger or shadow evaluations.

```sh
uv run --offline --locked --extra research python -m ballbuddy.nba train \
  --regime pregame --version season-v1 --all
uv run --offline --locked --extra research python -m ballbuddy.nba predict \
  --regime pregame --version season-v1 --model bayesian --model pregame-ensemble \
  --date 2026-12-12
uv run --offline --locked --extra research python -m ballbuddy.nba coverage \
  --date 2026-12-12 2026-12-13
```

Pregame uses the verified season feature archive by default. Trees and the pooled Bayesian residuals fit 2022–23 and 2023–24; the blend weights fit 2024–25. All requested models are scored on 2025–26; totals share the same matched lines. These archival lines lack quote clocks and prices. Prediction defaults to the next two Eastern dates and reads saved receipts. Use `--book` to select a sportsbook or `--total GAME_ID=LINE` for a manual reference. It never fetches new quotes or makes up a missing total.

To run the bounded XGBoost search in a new research version:

```sh
OMP_NUM_THREADS=1 PYTHON_DOTENV_DISABLED=1 uv run --offline --locked --extra research \
  python -m ballbuddy.nba train --regime pregame --version season-v2-tuned --all --tune-xgb
```

Each requested tree (including ensemble dependencies) gets 12 configurations on three expanding folds. Validation uses successive blocks of whole 2023–24 Eastern slates. Each fold trains only on earlier slates with results available strictly before the first validation cutoff. The manifest records parameters, fold dates and counts, log loss, Brier, the fixed baseline, and the selection. Winners refit on 2022–23 and 2023–24; 2024–25 remains reserved for blend weights. The 2025–26 scores are a historical comparison, not fresh prospective evidence. Neither `season-v1` nor the running paper study changes.

For a dashboard-only refresh with newly completed games, capture official results with read-only credentials, then train offline:

```sh
VERSION=season-v3-refresh-2026-12-14 # Choose a new name for each refresh.
env -u PYTHON_DOTENV_DISABLED BALLBUDDY_ENV_FILE="${BALLBUDDY_ENV_FILE:-$PWD/.env}" \
  uv run --offline --locked --extra research python -m scripts.nba_pregame_refresh capture --version "$VERSION"
PYTHON_DOTENV_DISABLED=1 OMP_NUM_THREADS=1 \
  uv run --offline --locked --extra research python -m scripts.nba_pregame_refresh train --version "$VERSION"
```

Choose that version under **NBA slate board → Model version**. The refresh keeps the tuned tree parameters, fits on the four completed training seasons and eligible current-season finals, and estimates blend weights from out-of-sample 2025–26 predictions. Current-season totals use only saved paired quotes received 30–90 minutes before tip. Official final receipts make labels eligible for fitting; the existing result embargo still governs feature replay. The version has no independent forward score and does not replace the paper or shadow models.

Under **Display filters**, choose **Both** or **Moneyline** and **Model → All** to see the three team models alongside **Player rotation** and **Injury-adjusted**. The player columns use `injury-alerts-v1` regardless of the team model version. When injury inputs cannot be used, the injury column repeats the rotation probability and labels it **Rotation only**. These columns do not feed the paper screen, parlay checker, or totals.

The slate loads automatically. Click **Load slate** to recheck the schedule and injury reports without fetching new sportsbook quotes. For upcoming same-day games without usable official injury evidence, the board reads one ESPN league snapshot, including inside T−15. **ESPN injury listings** shows reported statuses, update times, and which inputs were passed to the model. An unspecified game-time decision is not treated as out. ESPN previews never change the frozen Results forecasts.

If the official schedule is missing from the catalog or its receipt is older than 26 hours, the dashboard tries NBA Stats directly without publishing a receipt. If that read also fails, the board labels any saved schedule as reference only and skips forecasts and quote requests. Restore the official schedule collector for Results and the T−15 study; a direct dashboard read cannot backfill them.

The slate board’s moneyline paper screen uses the ensemble unless a single model is selected. It checks both teams at the selected books, shows the best qualifying offer by expected return, and passes unless a saved quote is at most 30 minutes old and the probability still beats break-even after a 3 percentage-point haircut. This buffer is a paper rule, not a calibrated confidence bound. The screen is separate from scored study decisions.

Set `SPORTS_ODDS_API_KEY_HEADER` in the dashboard environment and restart. **Refresh SportsGameOdds** requests full-game pregame moneylines and totals for FanDuel, DraftKings, and BetMGM. It makes at most one request per click, with no retries or pagination. The [Amateur plan limits](https://sportsgameodds.com/docs/info/rate-limiting) are 10 requests per minute and 2,500 returned objects per month, with a minimum of one object per response. The button is manual; repeated refreshes still count, and coverage can vary by plan.

If the primary feed has no usable quotes, **Odds API fallback → Refresh with fallback · up to 2 credits** tries SportsGameOdds first, then uses `ODDS_API_KEY` for one [NBA request](https://the-odds-api.com/liveapi/guides/v4/). The board scores each accepted posted total and labels provider update and local receipt times separately. Old or unmatched prices keep their original clocks; the paper screen never prices stale odds. Historical SBR prices remain readable. Neither new feed writes to Results, the T−15 study, SBR coverage, or paper collectors.

Open **Two-leg parlay checker · Paper only** below Slate forecasts. Pick moneylines from two different upcoming games, enter the sportsbook ticket's American odds and quote age, then click **Check paper price**. The checker uses the selected version's forecasts, assumes both games settle normally, and shows independent and stressed expected return. A paper candidate needs a ticket at most five minutes old, a forecast at most 30 minutes old, and positive stressed return. This is not a parlay price feed, a saved paper ticket, or an order.

Open **Hedge calculator · Paper only** on the NBA slate board, even after tip. Choose whether the original is a single, has a winning other leg, or still needs that other leg to win. Enter the placed stake, total winning payout including stake, current opposite-team moneyline, its age, and any sportsbook cash-out offer. **Add now** is new cash required; outcome columns show net P&L after both stakes. Full hedge balances normal wins and losses on the hedged game, not the both-lose outcome while the other leg is unresolved. A full hedge can still show a loss. The calculator never places, refreshes, or saves a ticket.

In-game requires a feature file with observed, timed plays. Build it with the existing `feature-build` command and `--regime hmm`. Use a game snapshot later than the version's training cutoff for prediction; use `--at` with a UTC offset to limit which plays are seen. Both variants are evaluated on the same held-out game snapshots. Only load artifacts you trained or trust.

```sh
uv run --offline --locked --extra research python -m ballbuddy.nba train \
  --regime in-game --version live-v1 --all --features timed-live.json.gz
uv run --offline --locked --extra research python -m ballbuddy.nba predict \
  --regime in-game --version live-v1 --model live-hmm --features timed-live.json.gz \
  --game "$NBA_GAME_ID" --trust-artifact
```

Coverage reports T−30 and T−24h separately, by book and market. Live, preview, and paper receipts remain separate; upcoming cutoffs remain pending. The macOS live collector still uses `StartInterval=300` and the original T−30 protocol. It requests SBR on first sight and within the existing 90-minute window.

For elapsed cutoffs, each origin's daily `capture_window` diagnoses the preceding 30 minutes by game, market, and book. It distinguishes no recorded request, failed request, unmatched fixture, matched fixture without a valid pair, and a valid pair. An older successful response without diagnostic metadata is unresolved unless a valid quote was saved. This window does not change the existing `by_cutoff` counts.

### Pregame paper comparison

```sh
uv run --offline --locked --extra research python -m ballbuddy.nba paper-tick
uv run --offline --locked --extra research python -m ballbuddy.nba paper-report \
  --date 2026-12-12 2026-12-13
```

The separate five-minute paper job writes only to `data/nba-pregame-paper/`. It polls SBR in the 30 minutes **before T−24h**, reads existing live receipts in the 30 minutes **before T−30**, and excludes manual and dashboard preview prices. A missed deadline is never backfilled. The study pins `season-v1`, FanDuel, DraftKings, and BetMGM. Compare paired log loss and Brier against the book's no-vig probabilities; for totals, the no-vig comparison conditions on no push. Each game, market, and cutoff can produce one hypothetical unit at the best positive expected return among eligible offers: use the blend for moneyline and XGBoost for totals. Pushes return the unit. Paper results use observed prices, not confirmed fills.

The report uses the latest logged snapshot before each cutoff. For the overall benchmark it compares all three models on the same quote per game and market (latest receipt, then alphabetical book); per-book results stay separate. Totals pushes are excluded from the binary comparison and retained in separate three-way model scores. The decision ledger preserves the exact quote, model probabilities, and paper bet or no-bet decision at issuance.

Treat reports as provisional. Review once a market and cutoff have 300 distinct paired games, then run any tuning on separate chronological development folds. Don't change the logger, the frozen comparison cutoffs, or `season-v1` based on interim scores.

### Paired pregame versions

```sh
uv run --offline --locked --extra research python -m ballbuddy.nba shadow-tick
uv run --offline --locked --extra research python -m ballbuddy.nba shadow-report \
  --date 2026-12-12 2026-12-13
```

The separate one-minute paper shadow job reads `season-v1` paper snapshots and records `season-v2-tuned` forecasts before the same deadlines. It makes no sportsbook requests. All writes go to `data/nba-pregame-shadow/`; original decisions and cutoffs are unchanged. The report uses the latest snapshot each version actually scored in time and skips missed deadlines. It reports one shared probability comparison per distinct game, market and cutoff, with a per-book breakdown. Each version can separately select one hypothetical unit across the same offers. These are paper outcomes, not fills or trading instructions.

### Forward market comparison

Run the market study tick every five minutes and keep the existing collectors running:

```sh
env -u PYTHON_DOTENV_DISABLED BALLBUDDY_ENV_FILE="${BALLBUDDY_ENV_FILE:-$PWD/.env}" \
  OMP_NUM_THREADS=1 uv run --offline --locked --extra research python -m ballbuddy.nba.pregame_market tick
env -u PYTHON_DOTENV_DISABLED BALLBUDDY_ENV_FILE="${BALLBUDDY_ENV_FILE:-$PWD/.env}" \
  OMP_NUM_THREADS=1 uv run --offline --locked --extra research python -m ballbuddy.nba.pregame_market report
```

The tick reuses existing saved SBR quotes by default. `tick --capture` can request supplemental SBR quotes for due windows. T−24h and T−30 decisions and near-tip observations are recorded separately under `data/nba-pregame-market/`. Close means the last eligible **observed** near-tip price, not a verified sportsbook close. Compare totals prices only at the same points line. An empty cohort or an unfitted blend is not evidence against the market. The report does not backfill forecasts or alter the older studies.

### Historical moneyline and player lab

```sh
OMP_NUM_THREADS=1 PYTHON_DOTENV_DISABLED=1 uv run --offline --locked --extra research \
  python -m ballbuddy.nba pregame-lab --version history-rotation-v2
```

The offline lab caches public historical source snapshots under `data/nba-pregame-lab/` and writes the report and refitted moneyline models under `data/nba-models/pregame-lab/<version>/`. It compares 2, 4, and 6 previous seasons on the same 2022–23 through 2024–25 evaluation games. The player comparison uses the same games and two prior training seasons for each of three arms: team-only, prior player rotations, and rotations plus published participation status. T−24h and T−30 are scored separately. Training uses fixed tree parameters; 2025–26 does not select a model or enter the refits.

Player game logs reconstruct past box scores with an embargo, not with live receipts. The availability dataset uses the [SportsDataverse archive of NBA reports](https://github.com/sportsdataverse/hoopR-nba-stats-data/blob/main/docs/datasets/injury_report.md) by publication time. Only status and join fields are cached; the source reports are not saved. Missing submissions, unmatched listings, and later reports are not treated as confirmed availability. The report records source URLs, checksums, and paired scores with and without linked status. This does not turn on injury ingestion, produce totals or return estimates, or change any dashboard or paper model.

The cache-only challenger run writes to `data/nba-models/historical-challengers/<version>/`:

```sh
OMP_NUM_THREADS=1 PYTHON_DOTENV_DISABLED=1 uv run --offline --locked --extra research \
  python -m ballbuddy.nba.historical_challengers --data-root data --version recency-lineup-v1-2026-12-14
```

Compare uniform and recency-weighted six-season moneyline training on the same rolling validation games. The lineup comparison is T−30 only and uses published reports and past rotations; unavailable evidence is not a healthy lineup. These are historical challenger scores, not forward evidence or a model promotion.

### T−15 injury shadow study

This study does not alter the dashboard, T−30 study, or official ingest. Train the immutable pair from the existing pinned archives:

```sh
PYTHON_DOTENV_DISABLED=1 OMP_NUM_THREADS=1 uv run --offline --locked --extra research \
  python -m ballbuddy.nba.injury_t15 train
```

From the checkout, use the existing read-only catalog configuration and refresh player evidence periodically before tip windows (for example every six hours):

```sh
nba_t15() {
  env -u PYTHON_DOTENV_DISABLED BALLBUDDY_ENV_FILE="${BALLBUDDY_ENV_FILE:-$PWD/.env}" \
    OMP_NUM_THREADS=1 uv run --offline --locked --extra research python -m ballbuddy.nba.injury_t15 "$@"
}
nba_t15 prepare
nba_t15 report
```

Set `GETXAPI_API_KEY` in the environment file before any paid request. `nba_t15 probe` makes one paid account/schema check; `nba_t15 inspect-probe` reuses it to check actual player, team, and official fixture identities. Probe records **cannot** enter the study even if they arrive on time. The first verified account response pins its numeric ID; subsequent requests use it. If independently confirmed, you can set `GETXAPI_NBA_INJURY_USER_ID` before bootstrap.

After approving paid polling, run `nba_t15 tick --capture` every minute. It claims at most one first-page request per shared tip, from T−17 until just before T−15; no pagination or retries. A local study is capped at 100 claimed tip requests plus one isolated probe (at the stated price, up to $0.101). The following tick freezes inputs at T−15 and has two minutes to issue a forecast. A missed issuance is never reconstructed. Without `--capture`, `tick` reuses existing receipts and never makes a paid request.

Use `nba_t15 confirm --game GAME_ID --team TEAM_ID --player PLAYER_ID --status out --published-at ISO_TIME --source OFFICIAL_NBA_URL` to record an official report or team announcement you checked before T−15. This is operator-attested evidence, not automated official-report ingestion. Unconfirmed `out` remains probabilistic, unconfirmed `available` does not clear a player, and absent or unmodelable evidence leaves the baseline unchanged. The report scores winner probabilities on the paired settled games, the subset where the forecast changed, and the subset with at least two fresh no-vig book quotes.

For a dashboard preview outside the study, transcribe a recent [official NBA injury report](https://www.nba.com/players/injury-report) to JSON: `published_at` (ISO timestamp), `source` (report URL), and `games` (official game ID → arrays of `[team name, player name, status, reason]`). With the catalog environment above, run `python -m ballbuddy.nba.injury_preview --game GAME_ID < report.json` through the same `uv run --offline --locked --extra research` environment, once per shared tip. These snapshots appear under **Injury model previews** on the NBA slate board for that date. They do not request X or sportsbook data, change the selected model, or enter study results.

The preview reads verified daily partitions of the regular-season player log as of the feature cutoff, so players who have been out for more than 30 days can still match a current official injury report. It needs eligible past minutes and plus/minus to estimate their impact. The sealed T−15 study is unchanged.

### NBA Results: forecasts, paper bets, and confirmed tickets

The **Results** tab is read-only. The new ledger under `data/nba-results/` starts prospectively: version `season-v3-refresh-2026-12-14` (ensemble and XGBoost), the injury model and its no-injury baseline, and the no-vig market all use T−15 inputs. It records only forecasts issued within two minutes of cutoff and before actual tip; missed windows are never backfilled. The market is the median of complete moneyline pairs from at least two independent books received in the 30 minutes before cutoff. Missing prices don't exclude a model forecast; only shared games enter the market comparison. Official finals supply game winners. Cancelled or changed fixtures are excluded from model scores and voided in the hypothetical ledger.

With the catalog environment above, run `python -m ballbuddy.nba.results serve` through the same `uv run --offline --locked --extra research` environment for a minute-by-minute collector (`tick` runs it once; `report` reads saved results without credentials). It reuses saved sportsbook quotes and makes no X or sportsbook requests. To include injuries, run `python -m ballbuddy.nba.results injury-report < report.json` before T−15 with the official report JSON described above. If only some games in a report are still eligible, submit only those. Missing, conflicting, or unmodelable reports leave the injury forecast at its baseline, not a healthy-lineup prediction. Neither this collector nor the paper screen places bets or changes the older studies or parlay checker.

The paper policy logs at most one hypothetical unit per game and model, at the best qualifying tracked sportsbook price after a three-percentage-point probability haircut. Passes still count in model scores. Paper ROI uses settled, non-void units; real ticket profit uses the sportsbook’s actual payout less accepted stake.

Only import a ticket that was accepted by the book. Run `python -m ballbuddy.nba.result_tickets record --confirmed < ticket.json` with `sportsbook`, `ticket_id`, `accepted_at` (ISO timestamp with offset), `odds_american` (signed integer), `currency` (e.g. `USD`), `stake` (decimal string), and `legs` (one or more objects with `game_id` and the ticket’s `selection`). Run `python -m ballbuddy.nba.result_tickets settle --confirmed < settlement.json` with the same `sportsbook` and `ticket_id`, `settled_at`, `result` (`win`, `loss`, `push`, or `void`), and book `payout` as a decimal string including any returned stake. Do not infer a payout from the winning team or quoted odds. These commands only write local records; they do not contact the book.

To link a separately placed, confirmed hedge, include `"hedge_of": {"sportsbook": "DraftKings", "ticket_id": "DK-1"}` when recording the hedge ticket. Record the original first. Verify the hedge is the opposite full-game moneyline for that leg; the ledger checks the game ID and currency, not the book's settlement rules. Settle each ticket from its own book receipt. Results shows combined net profit only after the original and every linked hedge settle, without double-counting the group in currency totals.

### NBA points props: prospective paper study

Run from the repository root with the official catalog environment above. `GAME_ID` is the ten-digit official NBA game ID. The probe and capture each make **one** SportsGameOdds request for that game only, using `SPORTS_ODDS_API_KEY_HEADER`. `--approve-quota` authorizes that request. No automatic calls, retries, or pagination. A probe never issues forecasts.

```sh
nba_points() { uv run --offline --locked --extra research python -m ballbuddy.nba.points_props "$@"; }
nba_points probe --game GAME_ID --approve-quota
nba_points capture --game GAME_ID --approve-quota
nba_points settle
nba_points report
```

Start with `probe`. Look for nonzero `paired_quotes_by_book` and check `events_returned` and `plan_filter_reported`. A pair must be a full-game player points over/under from the same book at the same posted line, with both sides open and both provider timestamps within 30 minutes of receipt. Zero pairs do not prove the plan lacks props. Successful probes and captures retain normalized pairs and timestamps under `data/nba-points-props/`, not the key or provider body.

Capture within 90 minutes of tip, after regular-season player logs have been published. One forecast per official player per game: first complete pair in DraftKings → FanDuel → BetMGM order, irrespective of predicted edge. The model combines the minutes and scoring-rate distributions of the player's most recent 8–20 eligible appearances for that team. It abstains on ambiguous identities or sparse histories. Forecasts freeze the posted line, both prices, inputs, and issuance time. Missed games cannot be backfilled.

Settle after the official schedule and full-game traditional box are published. A missing player row stays pending; only explicit nonparticipation is a DNP. A player who appeared and scored zero grades against the line. Pushes, DNPs, voids and timing exclusions are separate from wins and losses. No assumption is made about actual sportsbook void or early-exit rules.

Read the paired log loss and calibration first: both forecasts use the identical played, non-push rows and probabilities conditional on no push. Compare results across later games before interpreting hypothetical returns. The fixed paper screen risks one unit only when the model clears the saved price's break-even probability by more than three percentage points. Reported ROI excludes non-decisions. The study does not place bets, import tickets, or change the dashboard or other studies.

