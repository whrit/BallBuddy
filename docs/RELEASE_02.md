# v0.2.0 — what's new
This file supersedes v0.1.0 scope notes where they conflict. The complete v0.2 tree includes all previous code, plus:
- R2 immutable SHA-256 objects, D1 artifact registry and atomic leased training jobs. CPU Cloudflare Container deployment template and portable CPU/NVIDIA remote worker images.
- R2 upload/download, raw archival, JSONL to Zstandard Parquet conversion, prediction metadata registry.
- Reconstructed Kalshi orderbooks with fixed-point levels, sequence validation and reconnect on gaps.
- Explicit cross-provider event/market mapping guard and alias/time-window candidate proposal (approval remains required).
- V2 Kalshi order submission/cancellation/read adapter, isolated paper/demo/production modes, local daily exposure caps, kill switch, idempotent client IDs and unknown-response interlock. Never enable without independent testing. No automatic live orders from the dashboard, no sportsbook automation.
- Experimental possession parser and Monte Carlo simulator, with incomplete free-throw/rebound/lineup handling.
- Expanding walk-forward pregame validation, validation-weighted XGB/CatBoost ensemble, short-horizon quote markout model and paper latency/settlement simulation.
- Multi-panel Streamlit terminal with projected score distribution, line probabilities, game history and regime charts, venue quote inspector, research reports, cloud catalog and execution audit.
- Unit tests for offline core components; no cloud deployment or authenticated provider access demonstrated.

## Deliberately not claimed complete
Exact possession reconstruction, dynamic offense/defense/player/lineup and hierarchical Bayesian models, cross-provider mapping at scale, reliable live clock, full market-aware calibration, model-aware automated execution loop, production multi-account risk and fill reconciliation, strategy profitability and GPU benchmark remain unresolved. No credentials or real data supplied. These are not mere configuration tasks. Follow HANDOFF_02.md.
