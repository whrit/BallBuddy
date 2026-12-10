# Cloudflare-first data, model and training architecture

The [v0.4 runbook](RUNBOOK_04.md) supersedes the older installation, capture and job flow described below. For new installs against existing resources, start there.

## Design
- R2: immutable raw snapshots, canonical JSONL training datasets, Parquet analytics exports, pickled model bundles, checksums, prediction archives. Store credentials outside source. Do not trust unverified pickles.
- D1: metadata/registry, training jobs with atomic leases, prediction records. No bulk training matrix in D1.
- Cloudflare Containers: CPU Python training worker on paid plan, with current documented CPU/memory tiers; no standard CUDA training instance documented. CUDA training runs remote NVIDIA machine using R2 and D1 directly. Do not assume Workers AI can train arbitrary XGBoost/HMM models.
- Local scratch: temporary collection/cache, not canonical once uploaded and verified. Archive raw files only after they're closed for stable snapshots. No automatic deletion; add lifecycle after verified readback. Parquet conversion uses in-memory data; very large partitions require streaming conversion.

## Setup
Create R2 bucket ballbuddy and D1 database ballbuddy-metadata with Cloudflare UI or Wrangler:
```bash
npx wrangler r2 bucket create ballbuddy
npx wrangler d1 create ballbuddy-metadata
```
Generate scoped R2 access key for this bucket, D1 API token with D1 Write on the account, export CF_ACCOUNT_ID, CF_D1_DATABASE_ID, CF_D1_TOKEN, R2_BUCKET, R2_ACCESS_KEY_ID, R2_SECRET_ACCESS_KEY and R2_PREFIX=ballbuddy. See .env.example. Never share tokens with another agent in chat.
```bash
ballbuddy-cloud init
ballbuddy-cloud archive --root data/raw
ballbuddy-cloud upload data/nba/games.jsonl --league nba
ballbuddy-cloud parquet data/nba/games.jsonl --league nba
ballbuddy-cloud submit --league nba --dataset FROM_UPLOAD_SHA --device auto --backend xgb
ballbuddy-cloud jobs
```
For live jobs package events using ballbuddy-cloud pack-events data/nba/events events.json, upload events.json --kind events --league nba, then submit with --events EVENTS_SHA --regime hmm. Results are stored by checksum. Retrieve approved model SHA with ballbuddy-cloud download SHA data/nba/pregame.pkl. For live models download to corresponding live_REGIME.pkl. Manually approve promotion only after evaluating test metrics; no automatic production promotion.

## CPU training fully in Cloudflare
Template wrangler.jsonc, Dockerfile and infra/cloudflare-worker.js use current durable-object container scheduling. Deploy only after authorizing paid account usage.
```bash
npx wrangler deploy
# Set each credential as a Worker secret; set TRAINER_TOKEN to a high-entropy secret.
npx wrangler secret put CF_ACCOUNT_ID
npx wrangler secret put CF_D1_DATABASE_ID
npx wrangler secret put CF_D1_TOKEN
npx wrangler secret put R2_BUCKET
npx wrangler secret put R2_ACCESS_KEY_ID
npx wrangler secret put R2_SECRET_ACCESS_KEY
npx wrangler secret put R2_PREFIX
npx wrangler secret put TRAINER_TOKEN
# after submitting D1 job, invoke the deployed worker once per job:
curl -X POST -H "Authorization: Bearer $TRAINER_TOKEN" https://YOUR_WORKER_URL/run
```
Worker returns 202 when the CPU worker accepts the trigger, not a trained model; check D1 status. Single instance, one job per trigger. A long-running training job may be interrupted by idle/container limits; stale jobs can be reclaimed after lease expiry (6 hours). No lease heartbeat yet. Configure idle time and monitor billing; the template uses standard-4 and two-hour inactivity, which may incur substantial cost. Prefer external CPU worker for cheaper short jobs. No public dashboard or arbitrary commands exposed. This deployment template is not deployed or integration-tested. Cloudflare instances and configuration evolve; verify exact Wrangler version before running.

## External CUDA compute
On your NVIDIA provider/host:
```bash
docker build -f infra/Dockerfile.cuda -t ballbuddy-gpu .
docker run --rm --gpus all --env-file /secure/ballbuddy.env ballbuddy-gpu --once
```
CPU portable version: docker build -f infra/Dockerfile -t ballbuddy-cpu . ; docker run --rm --env-file /secure/ballbuddy.env ballbuddy-cpu --once
The D1 job decides device auto/cpu/cuda; automatic fallback applies. Only run one worker pool for CUDA-specific jobs (currently claims first queued job, regardless of capability). Use separate D1 queues/databases for dedicated pools if needed. CUDA image tag and driver must be verified against resolved XGBoost build; current upstream CUDA >=12.9 doc. On M3 Pro, CPU. R2/D1 remain canonical regardless of compute.

## References
- R2 boto3: https://developers.cloudflare.com/r2/examples/aws/boto3/
- R2 S3: https://developers.cloudflare.com/r2/get-started/s3/
- D1 Query API: https://developers.cloudflare.com/api/d1/methods/query/
- Containers: https://developers.cloudflare.com/containers/get-started/
- Containers environment: https://developers.cloudflare.com/containers/examples/env-vars-and-secrets/
- Instance limits: https://developers.cloudflare.com/containers/platform/limits/
- Boto3: https://boto3.amazonaws.com/v1/documentation/api/latest/
- Arrow: https://arrow.apache.org/docs/python/
- DuckDB: https://duckdb.org/docs/stable/

Query a verified Parquet artifact with DuckDB: ballbuddy-cloud query PARQUET_SHA --sql "SELECT league, count(*) FROM dataset GROUP BY league". This materializes the object in a temporary directory, checksum-verifies it, then cleans up. Only trusted operator SQL, not a publicly exposed query service. Large partition streaming and direct S3 scans remain future optimizations.
