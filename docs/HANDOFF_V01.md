# Handoff to a developer agent

You are taking over BallBuddy, a standalone basketball research project. Read README.md, ARCHITECTURE.md, API_REFERENCES.md and VALIDATION.md first. Keep NBA and NCAA independent; preserve global league/venue selectors. Do not use credentials from logs or enable live trading. Ask for actual keys only through secure environment secrets. Do not bypass platform rules.

## Run immediately
1. Create uv venv with Python 3.12, uv pip install -e '.[research]'; then generate a reproducible uv.lock in your environment.
2. Run python -m unittest discover -s tests -v.
3. Run courtalpha --league both demo --backend xgb --device cpu; compare synthetic output with baseline. Test CUDA separately on an NVIDIA host; ensure actual device via fitted model config.
4. Run real API smoke tests with authorized keys, capture small redacted fixtures with actual receipt times. Validate exact field mappings. Avoid excessive API usage. Do not place any orders.
5. Train with 2+ seasons per league, hold latest season out; do not interpret synthetic metrics as historical performance.

## Next tasks (ordered)
- Add contract tests from live provider examples. NBA stats responses can differ, CBBD ordering must be verified, use stable event IDs and correction-aware snapshot processor. Implement true possession parser, clock/OT and bonus logic, roster and lineup features.
- Add date-aware ratings snapshots, real schedule dates, target-date input and scheduled game discovery. Ensure current-game predictions cannot use final stats from the same game. Expand team rating priors and conference shrinkage.
- Implement out-of-fold pregame prediction features, true possession conditional scoring simulator, separate calibration for each market and game clock. Improve HMM emissions (shot quality residuals rather than raw +/- scoring); compare state-space alternative. Keep all inference causal.
- Build normalized Odds API quote schema with event/market/outcome/line/bookmaker, and Kalshi ticker catalog; explicit team ID map, aliases, event start tolerance and settlement match. Never match just on names or compare mismatched totals.
- Reconstruct orderbooks from raw WS snapshots and deltas, track sequence and resync; cap backpressure, detect stale markets, record exchange timestamps, reconnect, use exact current API format. Add request budget manager.
- Build multi-game as-of event replay with lag and real bid/ask, depth, position limits, venue fee schedule, cancellations, settlement/push, paper ledger persistence; tests for no lookahead, no fills beyond liquidity, no stale quotes. Evaluate with confidence intervals.
- Store compressed Parquet partitions in R2, query via DuckDB, catalog metadata; implement retention policy and budget. Build real-time local terminal.
- Only then add separate short-horizon price forecasts and optional stacking. No real-money integration until all legal/authorization/validation gates met.

## Definition of done for next release
All providers validated with actual fixture responses; separate NBA/NCAA training; per-game temporal holdouts; probabilities sum to 1 by market; whole-number pushes and overtime validated; user can select modes and forecast an upcoming scheduled game or live state; live and pregame predictions timestamped with model version; historical replay reports fees, realistic latency, fills, settlement, uncertainty; real credentials not included; tests and docs run from clean install. No claim of edge until independent real-data evaluation.
