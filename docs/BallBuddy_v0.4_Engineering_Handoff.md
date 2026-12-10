# BallBuddy v0.4 — NBA-first engineering implementation brief

**Prepared:** December 2026  
**Target repository:** ~/Projects/BallBuddy (the user's existing Git checkout)  
**Execution environment:** macOS Apple Silicon M3 Pro, 18 GB RAM; Python 3.12 via uv; optional Linux x86_64 NVIDIA GPU VPS; Cloudflare R2 and D1.  
**Deliverable:** an implemented, tested upgrade in the existing repository, not a greenfield rewrite or another planning-only response.

## 0. Agent instructions

Act as the senior data engineer, ML engineer and platform engineer responsible for delivering BallBuddy v0.4. Work directly in the existing local checkout. Read this entire brief, then inspect the actual source, current git status, AGENTS.md if present, README, pyproject.toml, uv.lock, existing tests, Cloudflare deployment settings, and v0.3 handoff. The user renamed CourtAlpha to BallBuddy and added dotenv loading locally; their current checkout is authoritative. Do not overwrite local edits or reintroduce CourtAlpha names. Do not print or copy secrets, read private keys into logs, commit .env or credentials, or run paid bulk downloads without an explicit quota cap and user approval for the expenditure. Do not create paid resources, start real-money orders, or enable production execution. Keep paper as default. Never bypass provider limits or terms. Do not claim that live verification, GPU training or profitability has been established without evidence.

Implement in small coherent increments, run tests after each increment, maintain docs and a progress ledger. Use the user's existing tooling (uv, Python, Cloudflare), not an unnecessary new framework. Prefer additive migrations and preserve existing datasets and model artifacts; feature schemas and pickles from different versions must not be silently mixed. Before editing, record git status and baseline tests (do not discard user changes). Use an isolated branch if appropriate, without rewriting history. Do not push or deploy without authorization. If some live capability cannot be validated without credentials, implement fixture tests, document the exact blocker and leave it safely disabled. Complete all phases below; defer NCAA *data acquisition*, not the reusable NCAA adapters, tests, or configuration.

### Known v0.3 starting point (verify in checkout)
- src/ballbuddy/{providers,data,quotes,cloud,cloudcli,compute,research,models,ensemble,bayes,walkforward,monitor,matching,discovery,signals,autotrade,execution,dashboard}.py or equivalent.
- Recorder writes local JSONL; cloud archive/upload is manual. Existing cloud Store uses R2 content-addressing plus D1 artifacts/jobs and worker leases. Existing CLI supports collect-games, collect-plays, collect-odds (single historical date), train/train-live, predict/predict-live, walkforward, and remote compute.
- Current Bayesian ratings are approximate team offense/defense and conference shrinkage; existing live model uses score, clock, trailing observations and optional HMM. No complete player/injury pipeline. CBBD games/lines need date partitioning. Existing historical Odds API adapter requests league-level featured markets. Existing v0.3 tests were 23 offline tests before user changes.
- Existing unattended supervisor has bounded IOC execution and incomplete fill/position/settlement reconciliation: do not promote it to production in this release. Preserve CLI safety and approved-model controls.

## 1. Scope and priorities

P0: Cloudflare-first immutable ingestion, deterministic/resumable NBA game/player/play-by-play/odds backfill, quota estimates and limits, incremental updates, data audit, a working NBA model from actual historical data (subject to credentials).
P1: Player/lineup/availability intelligence, market-independent vs market-informed models, game-state calibration, research/evaluation, dashboard and artifact registry.
P2: Implement/test shared NCAA providers including date-partitioned games/player statistics/lines, but default to NBA and do not consume NCAA quota automatically.
P3: Background worker and CUDA-capable remote feature/training workflows; verify on actual host when available. No need for rented GPU for ordinary ingestion/live CPU inference. Keep local fallback and identical environments.

Default historical ranges (configurable, never silently initiate metered requests):
- NBA games, player box scores and team stats: 2015-16 onward.
- NBA play-by-play: 2020-21 onward, initial pilot 2023-24 onward.
- NBA detailed lineup and substitutions: 2023-24 onward, expand once coverage validated.
- NBA historical odds: 2023-24 onward (2023-24, 2024-25, 2025-26, current 2026-27 through last completed date); first pilot 7 dates across one season, then 30 dates, then full.
- Kalshi historical markets/trades/candlesticks where supported: earliest verified basketball coverage only; collect live websocket order book updates now, not pretend past trades are order books.
- NCAA equivalent ranges optional, using CBBD season ending-year convention (2027 = 2026-27). No NCAA calls in NBA-only mode.

## 2. Reference documentation — verify current versions before coding

Provider docs (authoritative):
- NBA library: https://github.com/swar/nba_api and https://github.com/swar/nba_api/tree/master/docs/nba_api/stats/endpoints
- NBA historical player box score: https://github.com/swar/nba_api/blob/master/docs/nba_api/stats/endpoints/boxscoretraditionalv3.md
- NBA historical PBP: https://github.com/swar/nba_api/blob/master/docs/nba_api/stats/endpoints/playbyplayv3.md
- NBA live endpoints: https://github.com/swar/nba_api/tree/master/docs/nba_api/live/endpoints
- NBA official injury reports: https://official.nba.com/ (discover the season-specific injury report archive; verify actual URLs and redistribution rules). Record publication timestamps; do not rely on speculative scraped sources.
- CBBD: https://api.collegebasketballdata.com/getting-started
- CBBD availability: https://api.collegebasketballdata.com/data-availability
- CBBD games: https://api.collegebasketballdata.com/api/games
- CBBD plays: https://api.collegebasketballdata.com/api/plays
- CBBD lines: https://api.collegebasketballdata.com/api/lines
- CBBD quota: https://api.collegebasketballdata.com/api/info
- CBBD tiers: https://collegebasketballdata.com/api-tiers
- Odds API: https://the-odds-api.com/liveapi/guides/v4/
- Odds historical: https://the-odds-api.com/historical-odds-data/
- Odds pricing: https://the-odds-api.com/
- Kalshi: https://docs.kalshi.com/ (read API index, authentication, market history, historical cutoff, trades, candlesticks, orderbook and authenticated websocket specifications)
- R2 boto3: https://developers.cloudflare.com/r2/examples/aws/boto3/
- R2 S3: https://developers.cloudflare.com/r2/api/s3/
- D1 SQL: https://developers.cloudflare.com/d1/sql-api/sql-statements/
- D1 limits: https://developers.cloudflare.com/d1/platform/limits/
- XGBoost GPU: https://xgboost.readthedocs.io/en/stable/gpu/index.html
- CatBoost GPU: https://catboost.ai/docs/en/features/training-on-gpu
- hmmlearn: https://hmmlearn.readthedocs.io/en/stable/
- Arrow Parquet: https://arrow.apache.org/docs/python/parquet.html
- Polars: https://docs.pola.rs/
- DuckDB: https://duckdb.org/docs/stable/
- sklearn calibration: https://scikit-learn.org/stable/modules/calibration.html
- uv: https://docs.astral.sh/uv/
- Python dotenv: https://bbc2.github.io/python-dotenv/
- Docker GPU: https://docs.docker.com/engine/containers/gpu/
- Streamlit: https://docs.streamlit.io/

Update docs/API_REFERENCES.md with retrieval date, endpoint, schema, limits, authentication, actual library version, licensing/retention conditions, and fixture verification outcome. No invented endpoints. NBA stats endpoints may be unreliable or blocked on VPS IPs; backoff and report rather than circumventing access; consider a licensed live provider if necessary.

## 3. Target architecture

             provider APIs / WebSocket
                       |
         ingestion worker (laptop or CPU VPS)
                       |
          quota reservation + task lease (D1)
                       |
     immutable compressed raw responses (R2)
                       |
      schema validation + canonical Parquet (R2)
                       |
      manifest, audit, watermark, checkpoint (D1)
                       |
    feature jobs -> GPU VPS preferred / CPU fallback
                       |
      versioned model, metrics, experiment in R2/D1
                       |
          local/CPU inference & dashboard (read)
                       
R2 canonical bulk storage; D1 metadata and coordination only. No massive play-by-play table in D1. Local cache is bounded, disposable, and never the sole copy of completed cloud-mode data. Training workers have no brokerage credentials. Existing paper/demo execution interface remains isolated.

## 4. Data engineering: concrete implementation

### 4.1 Storage abstraction and commit protocol
Introduce a storage interface with CloudflareStore, LocalStore (explicit offline mode), and fault-injectable fake for tests. Keep backward compatibility with existing Store APIs. Cloud-first mode requires R2/D1 credentials; failures must stop or spool only within a configured cap, never silently pretend local data was persisted. For each provider batch:
1. Canonical request fingerprint (provider, endpoint, normalized filters, selected fields/version, actual snapshot time as relevant; no auth secrets).
2. Atomic task lease and quota reservation.
3. Fetch once; capture HTTP status, provider quota headers, observed/requested time, response schema/version and content hash. Do not serialize raw URL query containing an API key.
4. Compress raw JSON/JSONL with gzip or Zstd; write immutable content-addressed object, checksum over stored bytes, verify via readback or reliable checksum validation. Do not treat multipart ETag as SHA256.
5. Validate/normalize to PyArrow Parquet with Zstd, explicit schema, type coercion, partition by league/dataset/season/date; separate provider raw vs normalized.
6. Commit manifest and progress using D1 transactional/conditional operations. Only mark completed after durable verified raw+canonical persistence. If crash after upload, reconcile orphan blobs/request receipt without unnecessary provider fetch. If success of a billable HTTP request is ambiguous, hold reservation and require reconciliation rather than silently retrying without acknowledging cost.
7. Release bounded spool after verification. Never delete user-owned files or old datasets automatically.

Example key layout: ballbuddy/raw/provider/league/dataset/season/date/sha.json.zst; ballbuddy/normalized/league/dataset/schema=v1/season/date/sha.parquet; features/..., experiments/..., models/.... Use stable content keys and manifest pointers; no in-place rewriting of immutable data. Compact small partitions in separate jobs, preserving lineages. Use Arrow batches / Polars lazy / DuckDB local scans; avoid full dataset in RAM.

### 4.2 D1 migrations and job orchestration
Create additive migrations with indexes, version, and idempotent application:
- ingestion_runs(id, config_hash, status, provider, league, budget, timestamps)
- ingestion_tasks(id, run_id, request_fingerprint UNIQUE scoped to collection vintage, params_json_redacted, status, attempt, lease_token, lease_expiry, next_retry_at, raw_sha, normalized_manifest, error_code)
- request_receipts(fingerprint, attempt, sent_at, observed_at, status, provider_cost, remaining, quota_period, uncertain)
- quota_ledger(provider, account_scope, period, allowance, reserved, used, remaining, reset_at, updated_at)
- dataset_manifests(dataset, league, schema_version, partition, revision, raw_sha, object_key, sha, rows, min/max event time, min/max knowledge time, state)
- identity mappings / aliases (league, provider, provider_id, canonical ID, valid_from/to, confidence, audit)
- experiments/model_versions (dataset hash, config, metrics, feature_schema_hash, code commit, package lock hash, device, version, state, artifact SHA, timestamps)
- watermarks/audit_results with coverage/gap summaries.
Keep D1 queries bounded; use atomic conditional UPDATE RETURNING or equivalent; heartbeat/renew, recover expired leases, fence stale completion. No concurrent double-fetch under ordinary operation; ambiguous lost HTTP responses explicitly accounted for. Do not store private keys or raw payloads in D1.

### 4.3 Quota-aware planning (no paid requests during dry run)
Make CLI plan compute explicit request count and conservative credit upper bound, with budget cap per run and per provider per UTC quota period (provider-specific reset). Require separate apply flag to execute, use --max-calls/--max-credits, allow exact budget threshold and user confirmation before expensive jobs. Reserve worst-case cost atomically before request, reconcile actual billed headers, pause before exhaustion, handle 429 quota vs concurrency, Retry-After, exponential jitter and finite retries; ambiguous transport errors preserve reservation. Never claim paid API requests are free after timeout.

The Odds API:
- featured historical league endpoint /v4/historical/sports/{sport}/odds, NBA sport key basketball_nba, regions=us, markets=h2h,spreads,totals, ISO UTC date, oddsFormat=decimal.
- Cost 10 credits * markets * regions; 3 markets & US = 30 per snapshot (confirm bookmaker filter rules); empty responses may be free. Save x-requests-used/remaining/last. Historical event-specific additional markets cost per event, avoid props in default plan.
- Historical featured coverage June 2020 onward, 5-minute snapshots from September 2022. Returned timestamp <= requested date; preserve both. Historical plan must be paid.
- Pricing observed Dec 2026: 20K/$30, 100K/$59, 5M/$119, 15M/$249 monthly; verify before subscribing. Do not buy anything on user's behalf.
- CBBD /info costs no metered calls; 1,000 free, academic 3,000, Tier 1 5,000/$1, Tier 2 30,000/$5, Tier 3 75,000/$10; check real plan and shared football usage. CBBD cap 3,000 games per request; split date windows automatically when cap reached (down to day / conference/team as needed) with dedup.
- NBA API is not guaranteed reliable/unlimited; use rate limits and backoff; record count/latency, avoid retry storms. Kalshi separate rate limits and endpoint costs: inspect docs.

### 4.4 Historical odds scheduler — critical NBA deliverable
Construct historical NBA schedule with exact UTC tip times and canonical/provider IDs, not date-only NBA LeagueGameFinder times. Use historical events or appropriate schedule metadata; match by team IDs/names/date/time; quarantine ambiguous games. Historical snapshot query returns league-wide events, so group desired timestamps on a five-minute grid to deduplicate across games. Avoid redundant per-game calls, keep raw response (including other events) and normalize every bookmaker/outcome.
Default policy tiers:
- pilot: 7 selected regular-season game dates, 2-4 league snapshots/day around scheduled windows, confirm actual coverage and quota.
- pregame: prior day and near tip (e.g. -6h, -60m, -15m, last pretip available); compute distinct timestamps after merging games, cost exact plan. Use only known-at timestamp for each game. Closing quote is last observed valid quote <= tip, not necessarily actual closing quote. Separate opener first observed vs actual source-provided opening.
- dense live research: 5-minute snapshots during scheduled game windows, opt-in with explicit cap; do not query every hour of empty offseason days. Compare default schedule-based plan with interval-based alternatives.
- For example 3 * 180 NBA active days * 2 * 30 = 32,400 planning credits; four snapshots/day = 64,800; five-minute for 12 hours/day = 2,332,800. Actual per-tip grouping may be larger; compute exact from schedule before run.
- Normalize event ID, teams, tip UTC, bookmaker, market, outcome, line, odds, provider last_update, returned snapshot_at, requested_at, received_at. Enforce event mapping, store line type/side, odds format. Merge identical quotes only with explicit evidence; preserve timestamp observations. Quarantine invalid odds.
- Historical NCAA cheaper source CBBD /lines, same date splitting for provider/opening spread, total, moneyline; semantics and coverage uncertain, not assumed timestamped closing quotes. Implement separately, optional NCAA Odds API.
- Kalshi historical trade/candlestick and live WS capture: archive time, sequence, snapshot/delta, gap/reconnect, bid/ask depth. Never fabricate historical BBO from trades; historical market discovery may use archive cutoff routes. Replay rejects stale/missing orderbook; no claim of high-frequency strategy validation from five-minute sportsbook snapshots.
- Implement incremental refresh of current schedules/results, live quotes, daily time windows, late corrections. Current quotes need time-bucket request fingerprints; do not cache forever. Use watermarks with overlap and versioned corrections.

### 4.5 Data completeness and tests
Audit expected vs acquired games by season, IDs, duplicate keys, missing final scores, PBP counts/final score consistency, timestamp monotonicity/clock/reset/overtime, exact game tips, player stats/player minutes, unmatched odds, per-book coverage, odds before/after tip, availability report coverage, freshness, stale data. Never convert missing values into zero by default. Report gaps by season/dataset/provider and exact re-fetchable tasks. Track raw and canonical bytes, upload success and cache eviction.

## 5. Player intelligence — NBA first

### 5.1 Provider adapters and canonical schemas
NBA: use season-level PlayerGameLogs or equivalent verified batch endpoint before per-game calls; collect team box scores/advanced features, exact schedules/tip times, and historical player roster membership inferred from dated game appearances and verified historical rosters. Current CommonTeamRoster is not historical evidence unless queried with valid season parameter. Validate BoxScoreTraditionalV3 and advanced/usage endpoints on representative game fixtures; optionally batch where possible. Record starting position/role, DNP and status, team at time of game, minutes, FGA/FGM, 3PA/3PM, FTA/FTM, rebounds, AST, STL, BLK, TOV, personal fouls, plus-minus, possession estimates and available advanced stats. Keep player IDs stable across trades. NCAA: implement equivalent provider fixtures and date-batched player/team stats where supported, season roster, plays/substitutions and lineup endpoints subject to coverage; disabled by default.

Canonical tables:
- games (game_id, league, season, tip_utc, final_at, home/away IDs, scores/status, neutral)
- players (league, canonical ID, provider IDs, name metadata, known_at)
- player_game_stats (game ID, player/team IDs, minutes, starter flag, DNP/status, stats, available_at)
- roster_memberships (player, team, valid_from/to, known_at, provenance)
- events (game, sequence, period, game_clock, event UTC/received UTC, score, participants, type, revision)
- lineup_stints (game, home/away five, stint start/end, score change, possessions, known_at, confidence)
- injury_reports (provider report ID, publication UTC, game/player/team, availability category, reason, source)
- odds observations (as specified above).
Keep source ID, schema version, received_at, and knowledge time. Do not infer actual starter/availability from final box score before tip. For live, use only event prefix and report lineups with confidence/missing indicator; reconstruct lineups from initial five and substitutions, handle ambiguous start, corrections, ejections, overtime and foul counts, quarantine inconsistent stints. Persist initial lineups only when actually observed. Research-only reconstructed historical knowledge timestamps must be marked as reconstructed; evaluate realistic availability assumptions separately.

### 5.2 Injuries and expected minutes
NBA official injury report adapter with publication time, versioned source artifact and status parsing; use current season source only after verification; backfill historical availability only where timestamped archived reports exist. Licensed third-party feed optional; no undocumented scraping or invented reports. NCAA injury coverage is sparse: missing status = unknown, not healthy. Feature availability masks, confidence and prior minutes. Project expected minutes from trailing games, recent starts, roles, rest, availability, rotation stability; normalize to 240 regulation team minutes (NBA) / 200 NCAA with uncertainty; do not use future minute totals. Compare minutes forecasts with naive baseline. Record model name and version.

### 5.3 Bayesian player impact
Start with regularized dynamic Gaussian player effects (offense/defense, or clearly labeled box-score proxy until reliable stints exist). Hierarchical priors by league/role/experience; time decay and uncertainty, team transfers, form and shrinkage for rookies/small samples. Where possession/lineup stints available, implement regularized adjusted plus-minus or Bayesian ridge on possession-weighted score differential with lineup design matrix, team/court effects and regularization; ensure identifiability (centering/priors). Fit strictly on earlier completed games. Expose posterior estimates and variance. Use expected minutes to aggregate lineup-adjusted team strength and uncertainty; do not double-count team effects. Compare against v0.3 team-only Bayesian baseline. Full MCMC optional research, not requirement if approximate model provides documented uncertainty.

## 6. Modeling and evaluation

### 6.1 Pregame
Keep independent team-only baseline. Add player-adjusted XGBoost/CatBoost ensemble using expected lineup strength, availability, rest/travel (when verified), trailing player/team efficiency, pace, home court, neutral site, injuries, uncertainty. Create market-independent variant (no odds-derived feature), market-informed variant (no-vig prior, book dispersion, as-of opening/current change). Prevent market look-ahead: only observed <= decision cutoff, not last pregame quote from later than forecast. Fit distribution of final score/margin/total; preserve unconditional push probabilities at integer lines, consistent probabilities across thresholds. Generate home/away winner, spreads, totals, team totals, intervals; evaluate accuracy/uncertainty. Separate NBA and NCAA models.

### 6.2 Live
Train score/clock baseline, boosted trees, HMM with forward filtering only (no future smoothing), continuous state alternative, player/lineup/foul trouble features, possession/pace features. Pregame prior generated strictly as-of tip. State definitions learned on training folds; live prediction uses observed prefix only. Track period, clock, score delta, possession estimate, inferred five, player scoring, substitutions, fouls, rest time, minutes, game state, freshness, missing indicators. Ensure no duplicate future events, proper clock reset, late-game fouling, overtime. Compare incremental benefit of HMM vs no HMM; never assume HMM is better. Terminal final state only when source status confirms final, not just clock zero. Do not use provider outcome probability as training label substitute.

### 6.3 Calibration and temporal validation
Use date/grouped walk-forward splits, training/calibration/test strictly chronological; ratings and feature aggregates update only after known final result, no same-game leakage. Split by entire game not rows. Fit calibration on holdout only; calibrate win and distribution by time remaining buckets (e.g. pregame, first half, Q3, Q4 >5m, <=5m, overtime) with minimum sample support, shrink/pool sparse groups. Evaluate Brier, log loss, reliability calibration curves/ECE, margin/total MAE, distribution coverage/CRPS if supported, calibration by league/period and subgroup. Include market no-vig baseline with exact same timestamps, odds coverage matched, closing line benchmark separately, uncertainty/bootstrap grouped by game. Evaluate market-independent vs market-informed models against baselines; no profit claims. Odds from after prediction cannot be features or simulation fills. Paper replay reports price availability, fees/slippage assumptions, coverage, stale quotes, rejected signals, fill assumptions; no inference that historical snapshot guarantees fill. Preserve model and data provenance.

### 6.4 Experiments and registry
Each run records commit, package lock hash, Python version, random seed, training config, dataset manifests, schema hash, cutoff, splits, metrics, devices, duration, version, artifact hash. Immutable models in R2, D1 manifest, explicit approval stage. For local training in cloud mode upload artifacts and verify automatically; local mode explicit. Serialize XGBoost native JSON/UBJ and CatBoost native formats plus trusted bundle metadata where practical, retain backwards-compatible pickle loading only for trusted internal artifacts; never deserialize arbitrary remote pyfiles. No silent promotion or old feature-width mismatch. Store validation reports JSON/Parquet and reproducible config.

## 7. Infrastructure and UX

- Implement ingestion worker that can run locally or CPU VPS, leases tasks and honors provider concurrency/budget; graceful stop, bounded spool, process health/readable JSON logs, reporting. Support systemd or compose examples, no secret baked into images. Separate training process role from ingestion and execution. Use role-specific .env files / system environment, explicit configuration precedence, preserve no-overwrite dotenv. Avoid auto-discovering arbitrary parent credentials for production; if possible use CLI startup config and explicit env path. Keep .env and PEM/key files excluded.
- Existing D1 GPU job routing: extend job types for feature-build, train, walkforward, live-train, calibration, validation. Remote tasks take manifest references not local paths; validate manifest league and schema. GPU auto-detect + actual CUDA backend reporting; Python 3.12 identical resolved deps across macOS and Linux; CPU fallback if unavailable, not duplicate active job. Investigate portability of native artifacts. Use CPU for I/O, Arrow/Polars and HMM unless an actually accelerated implementation is tested; offload heavy CPU feature engineering to remote worker where appropriate. Do not promise GPU acceleration of all tasks. Worker heartbeat + fencing + cancellation recovery. Docker GPU smoke test when available. No broker creds on training hosts.
- Dashboard: extend existing Streamlit UI with dedicated Data Coverage, Backfill Planner, Ingestion Jobs, Quota & Cost, Dataset Catalog, Player Intel, Historical Odds, Model Comparison, Calibration, Remote Compute pages. Show actual data freshness, work progress, calls reserved/used/remaining/reset, estimates vs actual, coverage/gaps, source lineage. Filters NBA default / NCAA / both, Kalshi / sportsbook / both, bookmaker, season, market, model, time cutoff. Read R2 manifests and bounded cache; no full download by default. Display model probabilities and uncertainty, historical odds evolution, no-vig comparisons, explicit missing state, no fabricated live values. Never expose keys or allow execution from dashboard.
- Add doc runbook for Mac local, CPU VPS collector, GPU VPS worker, backup and recovery, R2 retention and costs; default cache cap e.g. 2 GB with explicit configurable limit; only delete application-owned verified cache files. No unnecessary local bulk dataset. Keep fixtures synthetic and tiny.

## 8. CLI interface contract (adapt to existing conventions, keep old entrypoints)
Implement and document equivalent commands; these are proposed interfaces, not asserted existing:
    ballbuddy-ingest plan --league nba --dataset games,players,plays,odds --from-season 2023-24 --to-season 2026-27 --odds-policy pilot --max-credits 1000 --dry-run
    ballbuddy-ingest apply --plan PLAN_ID --max-credits 1000 --max-calls 1000
    ballbuddy-ingest status --run RUN_ID
    ballbuddy-ingest resume --run RUN_ID
    ballbuddy-ingest worker --role ingestion --league nba
    ballbuddy-ingest audit --league nba --season 2025-26
    ballbuddy-ingest quota
    ballbuddy-ingest sync --league nba --once
    ballbuddy-cloud jobs
    ballbuddy-compute --league nba --manifest MANIFEST_ID --regime pregame --backend ensemble --compute auto --output data/nba/pregame.pkl
    ballbuddy-compute --league nba --manifest MANIFEST_ID --regime hmm --compute auto --output data/nba/live_hmm.pkl
    ballbuddy --league nba predict ... (existing compatibility)
    uv run streamlit run src/ballbuddy/dashboard.py
Support plan file export with request fingerprints, estimated duration, credit upper bound, coverage, config hash; apply refuses changed plan or excessive estimated cost. No actual network during dry-run except explicitly requested free metadata fetch; distinguish estimation from real schedule-backed plan. Provide --offline and fixture path. Incremental scheduler can run unattended within pre-approved ingestion budgets, not trading.

## 9. Implementation milestones and acceptance criteria

M0: repo audit, baseline tests, Python pin, previous version compatibility, documentation.
M1: cloud ingest/storage, D1 migration & fake, quota ledger, immutable commit + recovery, cache. Tests simulate R2 failure, D1 failure, lease expiry, duplicate requests, concurrency, retry, lost response, no credential log, zero network dry run, disk cap.
M2: NBA game and schedule, player season logs/game box scores, historical PBP, first full normalized schema. NCAA date splitting and lines adapter fixture-tested. Verify total cap handling. Unit tests for identity, overtime, game temporal leakage, team transfer, missing minutes.
M3: NBA historical Odds API scheduler, league snapshots, exact dates, quota estimate, raw/canonical storage, no duplicate billed snapshots, preserve bookmaker timestamps. Run a small pilot only after explicit min budget approval. Test 30-credit cost, returned timestamp snapping, empty snapshots, quota exhaustion, resume. Kalshi read-only capture/replay and integration fixtures.
M4: player impact, expected minutes, injuries, lineups, pregame ensemble and live models, feature schemas and as-of tests. Offline synthetic tests for uncertainty, monotonic time, no future availability/odds, lineup consistency, grouped calibration, model metrics and native/pickle compatibility.
M5: cloud compute extensions, automatic model publishing, experiments, inference and dashboard. CPU offline and CUDA mocked routing; real GPU/Cloudflare smoke only on authorized hardware/credentials. Dashboard screenshot/smoke and no secret display.
M6: integration runbook, dry-run 3-year NBA backfill plan with exact observed/assumed counts, small actual historical odds sample if authorized, full test suite, migration notes, artifacts registry, cost table, handoff.

Definition of done: working end-to-end fixture pipeline from provider response -> verified R2 fake -> manifest -> feature data -> model -> probabilities -> dashboard/catalog; actual network smoke if authorized and available, otherwise documented blocker. Every requested feature has implementation/test or explicitly described external dependency that prevents verification; no stub marked complete. Preserve NBA-only operation and NCAA paths, no paid calls during test. Output git diff summary, tests/commands/results, sample CLI output (redacted), documentation, remaining integration checklist, exact next commands for user. Do not end with only a plan: execute the phased coding work on this machine, stopping only for material blockers or budget authorization.

## 10. Recommended first acquisition strategy
First validate 7 historical NBA dates with moneyline/spreads/totals, one US region and all relevant books with verified prices, plus representative games and player box scores. Then run plan for entire 2023-24 onward history. The current three completed NBA seasons at two daily snapshots is roughly 32,400 credits (illustrative; exact schedule dedup matters); 100K plan may suffice for modest pregame coverage, 5M plan if approved for dense in-game collection. No reason to query individual NBA games for featured odds where league-wide snapshots suffice. Do not purchase plan before implementing cost estimator. Use CBBD lines instead of paid historical NCAA snapshots when sufficient; leave NCAA acquisition off for NBA-first. Historical odds and PBP are separate data; both required to test historical market comparisons but full orderbook replay needs genuine recorded orderbook data.

The desired final deliverable is a reliable BallBuddy v0.4 repository, with Cloudflare-first storage and NBA historical odds/player intelligence as first-class datasets — not another separate ZIP based on an outdated version of the user's code.
