# BallBuddy v0.4 — NBA-first basketball research

BallBuddy collects timestamped games, player stats, play-by-play and sportsbook quotes into private Cloudflare R2 and tracks verified manifests and budgets in D1. It supports pregame and live research, an optional NVIDIA training worker, and local CPU inference. NCAA acquisition is opt-in. No orders are placed by ingestion, compute, the dashboard, or paper replay.

Start with the [v0.4 runbook](docs/RUNBOOK_04.md), [implementation ledger](docs/IMPLEMENTATION_04.md), and [provider contracts](docs/API_REFERENCES.md). Historical odds require a sealed plan and explicit credit approval. No credentials are needed to run the offline fixture pipeline.

## Quick start (macOS/Linux; Python 3.12)
```bash
uv sync --locked --extra research
uv run ballbuddy-ingest estimate --seasons 3 --active-days 180 --snapshots-per-day 2
OMP_NUM_THREADS=1 uv run --locked --extra research python -m unittest discover -s tests -v
env -u PYTHON_DOTENV_DISABLED BALLBUDDY_ENV_FILE="${BALLBUDDY_ENV_FILE:-$PWD/.env}" \
  uv run --locked --extra research streamlit run src/ballbuddy/dashboard.py --server.address 127.0.0.1
```
The demo uses synthetic games, not historical outcomes. It saves separate demo artifacts. On your Apple Silicon MacBook, CPU is the automatic choice; CUDA is for an NVIDIA-equipped Linux/Windows host, not MPS. To use a deliberately dependency-light baseline, run demo with --backend baseline. XGBoost is the intended default; CatBoost is optional. The HMM, Kalman filter and NumPy score simulation remain CPU-based. Models are serialized with pickle: load only locally generated trusted artifacts.

## Configuration
Global flags go **before** the subcommand:
- --league nba | ncaa | both (default NBA; NCAA means men's D-I; v0.4 ingestion accepts one league per run)
- --venue kalshi | sportsbook | draftkings | both (default both)
- --root data (raw snapshots, canonical files and model artifacts)
- --device auto | cpu | cuda (on training commands); GPU failure falls back to CPU and reports selected device.
- --backend xgb | catboost | baseline (training commands)
- --regime none | hmm | continuous (live training/prediction)
No credentials needed for demo, tests, or offline replay. Real-money order submission is isolated in the guarded execution CLI, disabled by default. Venue switches control collectors and research workflow, not access restrictions.

## Legacy local research commands
For new data and training, use the runbook above. These v0.3-compatible commands still use local JSONL and trusted local models. Export keys or use `.env`; existing environment variables are never overwritten. Set `BALLBUDDY_ENV_FILE` before startup to select a role-specific file.
```bash
export ODDS_API_KEY='...'
export CBBD_API_KEY='...'
ballbuddy --league both collect-games --nba-season 2024-25 --ncaa-season 2025
ballbuddy --league both collect-games --nba-season 2025-26 --ncaa-season 2026
ballbuddy --league both train --device auto
ballbuddy --league nba predict --home 1610612738 --away 1610612752 --spread -4.5 --total 222.5 --home-total 113.5 --away-total 109.5
ballbuddy --league ncaa predict --home YOUR_CBBD_TEAM_ID --away OPPONENT_CBBD_TEAM_ID --spread -3.5 --total 145.5
```
Home and away IDs are provider-native numeric IDs; use raw games snapshots to resolve IDs. Collect only completed games; train separate league models. Predictions are intended only for future games not already included in ratings; historical evaluation uses chronological as-of ratings. The model trains two score regressors and samples paired held-out residuals to approximate a joint score distribution. Each prediction includes winner probabilities, expected scores, projected spread and total, quantiles, over/under and spread cover/noncover/push probabilities and optional team totals. A negative home spread means the home team gives points. For a whole-number total, yes/no/push are distinct unconditional probabilities. This is an approximation, not exact calibrated confidence or a possession simulator.

## Collect actual market data
```bash
ballbuddy --league both --venue sportsbook collect-odds
ballbuddy --league nba --venue draftkings collect-odds
ballbuddy --venue kalshi kalshi-markets --series SERIES_FROM_EXCHANGE
ballbuddy --venue kalshi kalshi-book --ticker MARKET_TICKER
ballbuddy --venue kalshi kalshi-trades --ticker MARKET_TICKER --historical
export KALSHI_API_KEY_ID='...'
export KALSHI_PRIVATE_KEY_PATH='/path/to/private-key.pem'
ballbuddy --venue kalshi kalshi-ws --ticker MARKET_TICKER --seconds 120
```
Historical Odds API snapshots are paid and use `ballbuddy-ingest plan/apply`, not `collect-odds --date`. Kalshi market identifiers must come from discovery. Prefer demo credentials and matching demo URLs for connectivity tests. Record-only WS captures snapshots, deltas, trades and connection events; pass `--cloud-capture` to archive directly to R2/D1. Never commit API keys or PEM files.

## Pregame-to-live
```bash
ballbuddy --league nba nba-scoreboard
ballbuddy --league nba collect-plays --game GAME_ID --home-id HOME_TEAM_ID --historical
ballbuddy --league ncaa collect-plays --game CBBD_GAME_ID
# Repeat over many completed games spanning training, calibration, test dates.
ballbuddy --league nba train-live --regime none
ballbuddy --league nba train-live --regime hmm
ballbuddy --league nba train-live --regime continuous
# For a current game fetch a fresh snapshot (without --historical)
ballbuddy --league nba collect-plays --game GAME_ID --home-id HOME_TEAM_ID
ballbuddy --league nba predict-live --game GAME_ID --home HOME_TEAM_ID --away AWAY_TEAM_ID --regime hmm --total 222.5
ballbuddy --league nba poll-plays --game GAME_ID --interval 15 --count 20
```
The poll command is capture-only; collect-plays produces the normalized snapshot. Live model inputs include as-of team ratings, score, clock and trailing event-derived observations plus optional causal regime features. Live model predicts remaining points; not production possession parsing. Train-live is a chronological baseline/ablation runner, not automatic live deployment. Real endpoint availability and live schemas need user-key integration testing.

## Local review and paper replay
```bash
ballbuddy --venue kalshi replay --quotes examples/quotes.jsonl
ballbuddy --league nba predict --home HOME_ID --away AWAY_ID --total 220.5 > prediction.json
streamlit run src/ballbuddy/dashboard.py
```
The dashboard reads local game, model, prediction and quote records; JSON export is available from the pricing panels. Replay accepts normalized, already-matched binary quotes with observed timestamp, probability, bid/ask and available depth. It tracks hypothetical fills; no settlement, order routing or exchange connectivity from replay. Supplies no proof of profitability. See docs for completion and latency requirements.

## Documentation
- docs/ARCHITECTURE.md — design, data flow, options, roadmap and research methodology
- docs/API_REFERENCES.md — provider docs, package docs, costs and live-feed recommendation
- docs/HANDOFF.md — dev agent instructions, acceptance criteria, known gaps
- docs/VALIDATION.md — what was actually run

## Legacy release notes
See **docs/RELEASE_02.md**, **docs/CLOUDFLARE.md**, **docs/EXECUTION.md**, **docs/HANDOFF_02.md** for older behavior. The v0.4 runbook supersedes older setup and data collection instructions.
- Cloud: ballbuddy-cloud init / archive / upload / parquet / submit / jobs / worker / download / register-prediction. Use Cloudflare Containers for CPU or external NVIDIA driver-backed GPU workers; R2/D1 for both.
- Execution: ballbuddy-execution defaults to paper, supports demo plus explicitly guarded operator-confirmed production V2 IOC order submit/cancel/read. No autonomous strategy execution or automated sportsbook placement. See EXECUTION.md.
- Dashboard: streamlit run src/ballbuddy/dashboard.py; modes, pregame/live score distributions, quote charts, experiment metrics, cloud catalog, execution audit.
- Additional research commands: ballbuddy --league nba walkforward --folds 4; ballbuddy --league nba simulate-possessions --game GAME_ID; ballbuddy --venue kalshi replay --quotes examples/quotes.jsonl --latency 2 --settlement 1; ballbuddy markout --quotes CONTRACT_QUOTES.jsonl; --backend ensemble on train / train-live / walkforward.
- Multi-game live prediction recording: copy examples/monitor_config.json, replace IDs with real current games, then ballbuddy --league both monitor --config monitor_config.json --interval 15 --count 20. Forecasts are written to data/raw/predictions; no automatic orders. Trained pregame and live bundles must be present. This polls play-by-play, so freshness is not guaranteed.

## Version 0.3
Start with [RELEASE_03.md](docs/RELEASE_03.md) for GPU VPS, automatic compute fallback, Bayesian ratings, discovery, unattended supervisor and validation gates. Retrain v0.2 model files.
