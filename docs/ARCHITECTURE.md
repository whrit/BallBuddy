# BallBuddy v0.2 system architecture

For v0.4 R2-first ingestion, manifests, budgets and compute, see [RUNBOOK_04.md](RUNBOOK_04.md). The architecture below describes the supported legacy JSONL workflow.

Provider capture -> raw JSONL -> normalize -> canonical game/event/quote stores -> R2 immutable snapshots and Parquet -> D1 registry and training job requests -> Cloudflare CPU container or external NVIDIA worker -> trained model bundles in R2 -> approved download -> pregame/live pricing and dashboard.

Market capture -> fixed-point Kalshi book reconstruction -> quote timeline -> depth/latency-aware paper replay; approved event/market mappings separately control comparability. Production execution is isolated behind explicit per-order confirmation, exposure checks and audit. No automated sportsbook betting.

Pregame: regularized Elo and shrunk points ratings; XGB, CatBoost, or validation-weighted ensemble predicts both scores. Paired residual sampling generates correlated score outcomes; spread/total/side/push probabilities. Live: causal event features, optional Gaussian HMM or continuous filter, remaining-score regression. Experimental empirical possession simulator independently samples duration/points and approximate OT. Walkforward and markout model are research controls, not proof of edge. Multi-game monitor records forecasts using chosen league models.

See RELEASE_02.md for exact current scope; CLOUDFLARE.md for setup; EXECUTION.md for risk gates; HANDOFF_02.md for technical roadmap and unverified items. ARCHITECTURE_V01.md is historical design rationale, not current implementation status.
