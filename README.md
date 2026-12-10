# BallBuddy v0.2.0 — NBA / NCAA basketball research platform

A Python, paper-first foundation for pregame and live probabilistic basketball modeling, sportsbook quote research and Kalshi market-data capture/replay. This release includes working local research code, not a validated profitable strategy or unattended live betting bot.

## Quick start (macOS/Linux; Python 3.11–3.13)
```bash
uv venv --python 3.12
source .venv/bin/activate
uv pip install -e '.[research]'
# Or python -m pip install -e '.[research]'
courtalpha --league both --venue both demo --device auto
python -m unittest discover -s tests -v
```
The demo uses synthetic games, not historical outcomes. It saves separate demo artifacts. On your Apple Silicon MacBook, CPU is the automatic choice; CUDA is for an NVIDIA-equipped Linux/Windows host, not MPS. To use a deliberately dependency-light baseline, run demo with --backend baseline. XGBoost is the intended default; CatBoost is optional. The HMM, Kalman filter and NumPy score simulation remain CPU-based. Models are serialized with pickle: load only locally generated trusted artifacts.

## Configuration
Global flags go **before** the subcommand:
- --league nba | ncaa | both (default both; NCAA means men's D-I)
- --venue kalshi | sportsbook | draftkings | both (default both)
- --root data (raw snapshots, canonical files and model artifacts)
- --device auto | cpu | cuda (on training commands); GPU failure falls back to CPU and reports selected device.
- --backend xgb | catboost | baseline (training commands)
- --regime none | hmm | continuous (live training/prediction)
No credentials needed for demo, tests, or offline replay. Real-money order submission is isolated in the guarded execution CLI, disabled by default. Venue switches control collectors and research workflow, not access restrictions.

## Collect and train pregame
Set keys in shell environment; .env.example is a template, not automatically loaded.
```bash
export ODDS_API_KEY='...'
export CBBD_API_KEY='...'
courtalpha --league both collect-games --nba-season 2024-25 --ncaa-season 2025
courtalpha --league both collect-games --nba-season 2025-26 --ncaa-season 2026
courtalpha --league both train --device auto
courtalpha --league nba predict --home 1610612738 --away 1610612752 --spread -4.5 --total 222.5 --home-total 113.5 --away-total 109.5
courtalpha --league ncaa predict --home YOUR_CBBD_TEAM_ID --away OPPONENT_CBBD_TEAM_ID --spread -3.5 --total 145.5
```
Home and away IDs are provider-native numeric IDs; use raw games snapshots to resolve IDs. Collect only completed games; train separate league models. Predictions are intended only for future games not already included in ratings; historical evaluation uses chronological as-of ratings. The model trains two score regressors and samples paired held-out residuals to approximate a joint score distribution. Each prediction includes winner probabilities, expected scores, projected spread and total, quantiles, over/under and spread cover/noncover/push probabilities and optional team totals. A negative home spread means the home team gives points. For a whole-number total, yes/no/push are distinct unconditional probabilities. This is an approximation, not exact calibrated confidence or a possession simulator.

## Collect actual market data
```bash
courtalpha --league both --venue sportsbook collect-odds
courtalpha --league nba --venue draftkings collect-odds
courtalpha --league ncaa --venue sportsbook collect-odds --date 2025-03-01T18:00:00Z
courtalpha --venue kalshi kalshi-markets --series SERIES_FROM_EXCHANGE
courtalpha --venue kalshi kalshi-book --ticker MARKET_TICKER
courtalpha --venue kalshi kalshi-trades --ticker MARKET_TICKER --historical
export KALSHI_API_KEY_ID='...'
export KALSHI_PRIVATE_KEY_PATH='/path/to/private-key.pem'
courtalpha --venue kalshi kalshi-ws --ticker MARKET_TICKER --seconds 120
```
Historical Odds API snapshots are paid; review quota headers recorded in raw metadata. Kalshi market identifiers must come from market discovery. Prefer demo credentials and matching demo URLs for connectivity tests. Record-only WS captures snapshots, deltas, trades and connection events. An isolated execution CLI implements authenticated V2 orders; collectors never place orders. Never commit API keys or PEM files.

## Pregame-to-live
```bash
courtalpha --league nba nba-scoreboard
courtalpha --league nba collect-plays --game GAME_ID --home-id HOME_TEAM_ID --historical
courtalpha --league ncaa collect-plays --game CBBD_GAME_ID
# Repeat over many completed games spanning training, calibration, test dates.
courtalpha --league nba train-live --regime none
courtalpha --league nba train-live --regime hmm
courtalpha --league nba train-live --regime continuous
# For a current game fetch a fresh snapshot (without --historical)
courtalpha --league nba collect-plays --game GAME_ID --home-id HOME_TEAM_ID
courtalpha --league nba predict-live --game GAME_ID --home HOME_TEAM_ID --away AWAY_TEAM_ID --regime hmm --total 222.5
courtalpha --league nba poll-plays --game GAME_ID --interval 15 --count 20
```
The poll command is capture-only; collect-plays produces the normalized snapshot. Live model inputs include as-of team ratings, score, clock and trailing event-derived observations plus optional causal regime features. Live model predicts remaining points; not production possession parsing. Train-live is a chronological baseline/ablation runner, not automatic live deployment. Real endpoint availability and live schemas need user-key integration testing.

## Local review and paper replay
```bash
courtalpha --venue kalshi replay --quotes examples/quotes.jsonl
courtalpha --league nba predict --home HOME_ID --away AWAY_ID --total 220.5 > prediction.json
streamlit run src/courtalpha/dashboard.py
```
The dashboard reads local game, model, prediction and quote records; JSON export is available from the pricing panels. Replay accepts normalized, already-matched binary quotes with observed timestamp, probability, bid/ask and available depth. It tracks hypothetical fills; no settlement, order routing or exchange connectivity from replay. Supplies no proof of profitability. See docs for completion and latency requirements.

## Documentation
- docs/ARCHITECTURE.md — design, data flow, options, roadmap and research methodology
- docs/API_REFERENCES.md — provider docs, package docs, costs and live-feed recommendation
- docs/HANDOFF.md — dev agent instructions, acceptance criteria, known gaps
- docs/VALIDATION.md — what was actually run

## v0.2 additions (read first)
See **docs/RELEASE_02.md**, **docs/CLOUDFLARE.md**, **docs/EXECUTION.md**, **docs/HANDOFF_02.md** for current behavior and deployment. These supersede any v0.1 roadmap notes. Full project is not yet production-validated.
- Cloud: courtalpha-cloud init / archive / upload / parquet / submit / jobs / worker / download / register-prediction. Use Cloudflare Containers for CPU or external NVIDIA driver-backed GPU workers; R2/D1 for both.
- Execution: courtalpha-execution defaults to paper, supports demo plus explicitly guarded operator-confirmed production V2 IOC order submit/cancel/read. No autonomous strategy execution or automated sportsbook placement. See EXECUTION.md.
- Dashboard: streamlit run src/courtalpha/dashboard.py; modes, pregame/live score distributions, quote charts, experiment metrics, cloud catalog, execution audit.
- Additional research commands: courtalpha --league nba walkforward --folds 4; courtalpha --league nba simulate-possessions --game GAME_ID; courtalpha --venue kalshi replay --quotes examples/quotes.jsonl --latency 2 --settlement 1; courtalpha markout --quotes CONTRACT_QUOTES.jsonl; --backend ensemble on train / train-live / walkforward.
- Multi-game live prediction recording: copy examples/monitor_config.json, replace IDs with real current games, then courtalpha --league both monitor --config monitor_config.json --interval 15 --count 20. Forecasts are written to data/raw/predictions; no automatic orders. Trained pregame and live bundles must be present. This polls play-by-play, so freshness is not guaranteed.

## Version 0.3
Start with [RELEASE_03.md](docs/RELEASE_03.md) for GPU VPS, automatic compute fallback, Bayesian ratings, discovery, unattended supervisor and validation gates. Retrain v0.2 model files.
