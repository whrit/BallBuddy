# Architecture and broader implementation plan

## Objective
Estimate calibrated basketball outcome distributions before and during games; compare them to independent market prices. NBA and NCAA men's Division I are separate model domains. Sportsbooks and exchange are separate venue semantics; never assume settlement equivalence.

## Components
```mermaid
flowchart TD
    A[NBA and CBBD game feeds] --> B[Raw timestamped capture]
    C[Odds API and Kalshi] --> B
    B --> D[Canonical game and event tables]
    D --> E[Pregame ratings and score models]
    D --> F[Live HMM or continuous filter]
    E --> G[Live remaining-score regression]
    F --> G
    E --> H[Joint score distribution]
    G --> H
    H --> I[Market comparison and replay]
    D --> I
```

Implemented: CLI selectors, read-only data collection, canonical results/event proxy, expanding ratings, two score regressors with paired residual sampling, HMM and continuous feature alternatives, held-out test metrics, quote utilities and depth-limited paper replay. Dashboard shows saved pricing results. The current package deliberately does not claim a complete production platform.

## Modeling
Pregame: league-specific regularized Elo + shrunk points-scored/allowed averages, games played counts, neutral-site indicator. Fit XGBoost or CatBoost; sklearn fallback. Future: opponent-adjusted per-possession offense/defense and tempo, conference partial pooling, returning minutes, player availability, rest, lineups and schedule. Extend Game schema with point-in-time roster/venue records and actual final timestamps. Use season aging/decay and neutral home effects.

Live: trailing event windows estimate net scoring, total scoring and event pacing. Gaussian HMM state ordering based on net scoring dimension, not claimed tactical states. Train on complete training-game sequences using lengths; forward filter for inference (no Viterbi/smoothing over unseen future). Continuous comparator uses causal random-walk filter. Current model uses ratings directly, not out-of-fold pregame ML predictions; add pregame score estimates and confidence as features, trained without leakage.

Final production model: detect true possessions, shot quality, turnovers, free throws, rebound and substitutions. Fit state-conditioned possession probabilities and duration; simulate regulation and overtime with correlated uncertainty. Score regression + residual bootstrap here is the simpler baseline; tie breaker is only an approximate one-point overtime adjustment. Replace with real endgame and overtime behavior. Fit separate live calibration by clock, score regime and league. Never treat inferred state probability as win probability.

## Validation design
- Chronological splits by game day; same-day ratings not updated until all same-day predictions computed.
- Train HMM exclusively on training games; hold calibration/test games separately.
- Compare market no-vig, Elo/logistic baseline, XGB, live without regime, live with HMM, live with continuous filter.
- Evaluate Brier, log loss, reliability diagram, score/margin/total errors, market-specific calibration, performance by game clock and season.
- Current live metrics are snapshot-weighted, not game-weighted; add game-clustered CIs and fixed-time evaluations.
- Build rolling walk-forward folds across seasons; current code uses single 60/20/20 chronological split.
- Formal tests for timestamp, duplicates, correction arrival, future-feature contamination and fair market alignment.
- Archive receipt timestamps, not just vendor event timestamps; replay latency and revisions as received, never reconstruct historical arrival from final play-by-play.
- Report model-only and market-aware ablations independently.

## Trading and sportsbook research
A settlement model estimates actual outcome probabilities. A short-horizon exchange model predicts market mark-outs, a different target. Future: train on executable quotes with market depth, order flow and delayed receipt; compare forward mark-outs, adverse selection, realistic fill rates and fees. Use a no-trade state when data stale, market suspended, ambiguous or outside supported eligibility. Paper execution only until legal, operational, statistical and user authorization gates satisfied. Traditional sportsbook support is data/analysis only, not automated wagering. Cross-market hedges are not risk-free unless definitions, settlement, limits, timing and all costs match.

## Modes
- NBA only: NBA team ratings, scoreboard and event feed; separate model paths.
- NCAA only: CBBD data, NCAA rules/clock and team IDs.
- Both: separate training and collection for both.
- Kalshi only: market capture/replay; no Odds API needed for model.
- Sportsbook only: odds capture and offline comparison, no automated placement.
- DraftKings only: restrict Odds API bookmaker query.
- Both: collect both sources with separate commands, cross-venue alignment future work.

## Storage
Raw append-only JSONL by UTC day, canonical league files, selected serialized artifacts. This works locally today. For low disk use, next implement Parquet partition by source/league/date, DuckDB views and R2 S3-compatible archival via boto3; keep only active days local; checksum before removing any local partition. SQLite/D1 for event and mapping metadata; R2 lifecycle policy and capped caches. Cloud credentials and migration are not included. Retain legal rights to archive data.

## Milestones and gates
1. **P0 provider connectivity**: validate keys, live schema, sample coverage, retry budgets, NBA endpoint access; fixture capture.
2. **P0 pregame model expansion**: possession-adjusted ratings, neutral flags, injuries, roster trends; time-based validation; baseline comparison.
3. **P1 live**: actual possession parser + corrections, time synchronization, full score simulator, probability calibration; HMM ablation.
4. **P1 market layer**: stable event mapping (team aliases + date/start + league, explicit approved overrides), exact contract line and settlement matcher; WebSocket orderbook reconstruction with sequence gaps/resubscribe; stale quote detection. Build synchronized odds/score/market datasets.
5. **P2 validation**: recorded as-of quotes, execution delay, depth, invalid orders and fees; paper portfolio, risk limits and reconciliation; per-game clustered validation.
6. **P2 terminal**: multi-game monitor, mode controls, probability & fair pricing charts, venue comparison, model provenance, paper ledger, alarms.
7. **P3**: short-horizon market forecasting, out-of-fold stacking, separate models by sport/market, ensemble weighting, maker/queue research; only after earlier gates.
8. **Production gated**: never enable real orders without confirmed permission, eligibility, independent validation, legal compliance, explicit user authorization, operational safeguards and kill switch.

No guaranteed returns. A well-calibrated system can still lose money; a paper strategy may fail on real quotes.
