# BallBuddy 0.3 — distributed compute and automatic workflows

## GPU VPS deployment

Recommended: a Linux x86_64 instance with an NVIDIA GPU (16–24 GB VRAM, 8 vCPU,
32 GB RAM as a starting point, not a measured requirement). A GPU is useful for
boosted-tree training and large research batches; HMM fitting, Bayesian filtering,
data ingestion, calibration and small predictions remain CPU tasks. Benchmark CPU
versus GPU before renting continuously. Your M3 Pro has no NVIDIA CUDA; CPU is
the intended fallback. R2 holds immutable artifacts; D1 holds jobs and worker
heartbeats. No inbound public port or SSH from the laptop is needed for dispatch.

On the VPS install Docker and the NVIDIA Container Toolkit; verify:

```sh
nvidia-smi
docker run --rm --gpus all ubuntu nvidia-smi
cp .env.compute.example .env.compute
chmod 600 .env.compute
# Fill R2 and D1 credentials only; never put exchange credentials here.
docker compose -f infra/compose.gpu.yml up -d --build
docker compose -f infra/compose.gpu.yml logs -f
```

On the laptop, create a uv environment with Python 3.12 and install:
```sh
uv sync --extra research
# Export the same restricted R2 and D1 environment, if configured.
uv run courtalpha-cloud init
uv run courtalpha-compute --league nba --dataset data/nba/games.jsonl --backend ensemble --compute auto --output data/nba/pregame.pkl
uv run courtalpha-compute --league ncaa --dataset data/ncaa/games.jsonl --backend xgb --regime walkforward --compute auto --output data/ncaa/walkforward.pkl
```
For live training add --events packed_events.json --regime hmm and output
data/nba/live_hmm.pkl (or league equivalent). Use courtalpha-cloud pack-events.
A worker with nvidia-smi access reports CUDA and receives auto jobs preferentially.
Healthy GPU heartbeat expires after 60 seconds; CPU workers may then claim.
Explicit CPU jobs can run on any worker but train on CPU. Requested CUDA can
fall back to CPU if no GPU is available; actual tree devices appear in metrics.
Auto mode falls back locally on unavailable cloud before submission, a failed
remote job, or after --wait seconds if it atomically cancels a still-queued or expired-lease job.
It waits for an already running remote job (avoid duplicate execution); restart
a healthy worker to reclaim a crashed job after its lease expires. For long jobs
a background heartbeat renews the lease. A duplicate stale computation may
produce an orphan artifact but cannot replace a newer job's result.
Remote mode never silently falls back. Local mode never contacts Cloudflare.
Inspect jobs with courtalpha-cloud jobs; retrieve output with download.
Models are pickle: use a trusted worker, restricted credentials and matching
Python/package versions. Do not load unknown artifacts. Keep a modest local
cache. Remote training uses paid GPU VPS hours, not Cloudflare Workers AI GPU.
For cost: start VPS for batches, shut down after job completion (check cloud
provider billing/storage policies). GPU VPS is not required for live execution.

## Bayesian ratings
Online Gaussian state with attack and defensive points-conceded effects per team,
league-specific scoring baseline, learned home advantage, posterior diagonal
variance, conference-level empirical shrinkage when names are available, and
time decay over 180 days. Same-day features are created before all updates.
The diagonal Gaussian approximation drops posterior covariance between teams,
does not fit player effects or learn possessions/tempo separately, and is not
MCMC. Priors/noise are heuristics to tune using walk-forward validation. Existing
v0.2 model files are not compatible with v0.3 feature widths: retrain pregame
and all live models together; do not mix versions.

## Matching and execution
See MATCHING.md and AUTOTRADE.md. The matcher is automatic for supported,
reviewed templates; unknown formats and ambiguous games are intentionally excluded.
No production orders were sent. No live provider credentials, CUDA GPU, or formal
exchange integration test was available. All real-money features remain off by
default. Sportsbook/DraftKings support remains data and manual execution only.

## Developer handoff / promotion gates
1. Install identical dependency environment on both hosts; run offline tests.
2. Run a small GPU training job, verify CUDA in metrics; kill a worker and verify
   lease recovery; inspect R2 checksums and test fallback with no cloud config.
3. Capture real NBA scoreboard, CBBD games/plays, Odds, and Kalshi series fixtures;
   verify date fields, exact team aliases and settlement rules. Configure audited
   regex templates or use normalized inputs. Measure false matches and quarantine.
4. Retrain and walk-forward on real data, date split and verify calibration, compare
   market baseline, measure latency and fee/slippage. No profit claims.
5. Run persistent paper and Kalshi demo sessions; compare orders/fills, retry
   ambiguity, risk caps, kill switch, account status, rate limits and clock drift.
6. Only after independently verifying rules, legal/account eligibility and
   execution reliability, configure dedicated small funded account, approved
   model hash/tickers and expiring arm. Use monitored single host, persistent DB.
   Stop on unexpected state; manually reconcile before resumption.
7. Future research: hierarchical full covariance/pace/player ratings, calibration
   by time bucket, more licensed real-time feeds, dynamic game-specific fees,
   settlement accounting, full authenticated position/fill reconciliation,
   production-grade cross-process/host fencing, and broader market templates.
