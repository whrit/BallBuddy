# Repository Guidelines

## Project Overview
BallBuddy (v0.4.0, `src/ballbuddy/__init__.py`) is an NBA-first basketball research tool (NCAA is opt-in). It ingests timestamped games, box scores, play-by-play, injuries and sportsbook/Kalshi quotes. It builds point-in-time features, trains pregame and in-game models, and records paper forecasts, shadow studies and results ledgers, all viewed in a Streamlit dashboard. Real-money orders exist **only** for Kalshi, behind explicit gates. Ingestion, compute, the dashboard and replay never place orders.

## Architecture & Data Flow
```
provider → ingestion worker → D1 lease + quota reservation → immutable raw objects (R2 / LocalStore)
  → schema validation → canonical Parquet → D1 manifest/audit/watermark
  → feature + training jobs (GPU preferred, CPU fallback) → versioned models → local inference + dashboard
```
- **Ingestion** (`src/ballbuddy/ingestion/`): `datasets.py` does pure planning and normalization, and its `fetch()` is the only HTTP boundary. `runner.py` handles resumable runs and D1 leases. `storage.py` provides `encode`, `sha256`, `SQLite`, `LocalStore`, `CloudflareStore` and `_atomic_write`. `progress.py` sends operator output to stderr.
- **Cloud**: `cloud.py` handles R2 and D1. D1 holds metadata only, never bulk play-by-play. `container_server.py` is the Cloudflare container behind `infra/cloudflare-worker.js` (`POST /run` with a bearer `TRAINER_TOKEN`). Training workers never hold brokerage credentials.
- **NBA studies** (`src/ballbuddy/nba/`): pregame forecasting (`pregame*`, `pregame_lab*`, `pregame_xgb`), paper ledgers (`paper`, `paper_report`, `results`, `result_tickets`), injuries (`injury_t15`, `injury_preview`, `injury_alerts`, `espn_injuries`), `points_props` and previews. Run `python -m ballbuddy.nba` for train/predict/paper-tick/shadow-tick. Many `nba/*` modules have their own `__main__` subcommands (tick, prepare, settle, report…).
- **Markets** (`src/ballbuddy/markets/`): quotes, orderbook, pricing, replay, markout.
- **Execution**: `execution.py` and `autotrade.py` handle Kalshi only. Orders are IOC and never retried, with reservations kept in `data/execution.sqlite`.
- **Dashboard**: `dashboard.py` builds the tabs and lazily imports `dashboard_nba.py`, `dashboard_results.py` and `dashboard_v04.py`. It has no order path.
- **`scripts/` is library code too.** Around 20 `nba/` and dashboard modules import `scripts.nba_*` (e.g. `scripts.nba_slate_predict`, `scripts.nba_sbr_quotes`, `scripts.nba_holdout_evaluate`). `scripts/` has no `__init__.py` and isn't installed, so it imports as a namespace package, and code must run from the repo root.

## Key Directories
| Path | Purpose |
|---|---|
| `src/ballbuddy/` | Package: CLIs, providers, models, cloud, execution, dashboard |
| `src/ballbuddy/ingestion/` | v0.4 ingestion pipeline and storage backends |
| `src/ballbuddy/nba/` | NBA forecasting, paper/shadow studies, results, injuries |
| `src/ballbuddy/markets/` | Quote archive, orderbook, pricing, replay |
| `scripts/` | `nba_*` research jobs, run as `python -m scripts.<name>` (forecast, holdout, totals shadow, archive/season pipelines) |
| `tests/` | `unittest` suite, `test_*.py` |
| `data/` | Gitignored state: `nba-models/`, `nba-results/`, `nba-pregame-*`, `nba-holdout-2026-12-10/`, `nba-totals-shadow/`, `ingest-v04/`, `raw/<source>/<date>.jsonl` |
| `infra/` | CPU/CUDA Dockerfiles, `compose.gpu.yml`, systemd units, Cloudflare worker |
| `docs/` | `RUNBOOK_04.md` is current and authoritative; see Important Files |
| `examples/` | Disarmed autotrade, monitor and discovery configs; `quotes.jsonl` replay fixture |

## Development Commands
```bash
uv sync --locked --extra research                    # install (research extra needed for dashboard and tests)
PYTHON_DOTENV_DISABLED=1 OMP_NUM_THREADS=1 uv run --locked --extra research python -m unittest discover -s tests -v
uv run --locked --extra research streamlit run src/ballbuddy/dashboard.py --server.address 127.0.0.1
uv run --offline --locked --extra research python -m scripts.nba_pregame_forecast --upcoming
uv run --locked --extra research python -m ballbuddy.nba <subcommand>
uv run ballbuddy-ingest plan --dry-run               # then human review → apply --max-calls/--max-credits → worker --run
ruff check --select F src tests scripts              # ad hoc; no ruff config or dev deps
```
CLIs from `[project.scripts]`: `ballbuddy`, `ballbuddy-ingest`, `ballbuddy-cloud`, `ballbuddy-compute`, `ballbuddy-execution`, `ballbuddy-autotrade`, `ballbuddy-signals`, `ballbuddy-match`, `ballbuddy-discover`. They print JSON to stdout and progress to stderr (`--quiet` suppresses progress).

## Code Conventions & Common Patterns
- **Safety invariants live in module docstrings** ("no orders", "read-only", "fail closed", "never guess"). Treat them as contracts and keep them true.
- **Style**: mostly unannotated Python, no pydantic, and few dataclasses (mostly `@dataclass(frozen=True)`). Data is plain dicts and tuples. Private helpers are `_name`; module constants are UPPER (`STATE`, `VERSION`, `MODELS`). Newer `nba/` code uses single quotes; match the file you're editing. No formatter is configured.
- **Errors**: fail fast with `ValueError` (validation, often through a `_require(cond, msg)` helper) or `RuntimeError`. Custom exceptions are rare (`Unavailable`, `Gap`). Required env vars go through `providers.required(name)`. There is no `logging`; use stdout JSON and stderr progress.
- **I/O**: sync `httpx.Client` everywhere. asyncio appears only in the Kalshi WebSocket recorder and `ingestion/datasets.py`.
- **Time**: always timezone-aware UTC, and timestamps without an offset are rejected. `ZoneInfo("America/New_York")` is used only for NBA schedule and slate dates.
- **Persistence**: canonical JSON via `storage.encode` (sorted keys, compact, `allow_nan=False`), with identity from `sha256`. Write with `_atomic_write` (temp file, fsync, replace) plus `fcntl.flock`. Artifacts and model versions are immutable: never overwrite them, and respect `PROTECTED_STATES` in `nba/__main__.py`.
- **Dependency injection / test seams**: keyword-only `now=`, `fetch=`, `progress=`, `client=None`, an injected `store` (`LocalStore`/`SQLite` vs `CloudflareStore`) and a `root` path. Add new I/O through these seams rather than hard-coding globals.
- **Config**: importing `ballbuddy` loads `.env` (from `BALLBUDDY_ENV_FILE` or `find_dotenv`) with `override=False`. Services and containers set `PYTHON_DOTENV_DISABLED=1`. Key names are in `.env.example`; never commit `.env`, `*.pem` or `*.key`.
- **Ticket and money handling** (`nba/result_tickets.py`): exact key sets, decimal strings converted to integer cents, and timestamps with an offset.

## Hard Rules (research integrity & money)
- **No leakage**: chronological, whole-game splits only. Features and ratings update only after the final result is known, and only quotes observed at or before the decision cutoff may be used. `--as-of`/`--cutoff` must not backdate. HMMs use forward filtering only.
- **Holdout** (`data/nba-holdout-2026-12-10/protocol.md`): the protocol is frozen with pinned SHAs and scored exactly once (`score-started.json` blocks a rescore). Don't change `season-v1`, cutoffs or loggers because of interim scores. Paper and shadow jobs write only to their own `data/` directory.
- **Metered APIs** (The Odds API, SportsGameOdds, GetXAPI, CBBD): never trigger paid calls silently. Dry-run the plan first and get explicit budget approval (`--approve-budget`). Never backfill missed deadlines.
- **Execution**: paper is the default. Live trading needs `BALLBUDDY_EXECUTION_MODE=production`, `BALLBUDDY_LIVE_ACK`, `--confirm-live` on every order, and caps of $10 per order and $30 per day. Autotrade also needs `BALLBUDDY_AUTOTRADE_ACK`. Never automate confirmation flags, reset the SQLite ledger or caps, or promote autotrade to production.
- **Pickled models**: load only trusted artifacts (`--trust-model` / `--trust-artifact`).

## Important Files
- `pyproject.toml`: deps, `research` extra and console scripts. Build backend is setuptools with a src layout.
- `src/ballbuddy/cli.py`, `ingestcli.py`, `cloudcli.py`, `tradecli.py`, `nba/__main__.py`: entry points.
- `src/ballbuddy/providers.py`: `Recorder`, `REST`, Odds API/CBBD clients, Kalshi signing.
- `src/ballbuddy/ingestion/storage.py`: storage backends and canonical encoding.
- `src/ballbuddy/dashboard.py`, `dashboard_nba.py` (`START_DASHBOARD` launch string).
- `Dockerfile` (Cloudflare container), `infra/Dockerfile` (CPU worker), `infra/Dockerfile.cuda`, `wrangler.jsonc`, `infra/*.service`.
- `.streamlit/config.toml`: theme only.
- Docs: `docs/RUNBOOK_04.md` (current), `docs/API_REFERENCES.md` (v0.4 section), `docs/IMPLEMENTATION_04.md`, `docs/BallBuddy_v0.4_Engineering_Handoff.md`. These are v0.2/v0.3 or historical: `ARCHITECTURE.md`, `CLOUDFLARE.md`, `HANDOFF*.md`, `VALIDATION.md`, `RELEASE_0*.md`, `*_V01.md`. The v0.3 `EXECUTION.md`/`AUTOTRADE.md`/`MATCHING.md` safety gates still apply.

## Runtime/Tooling Preferences
- Python 3.12 (`.python-version`; `pyproject` allows `>=3.11,<3.14`). Use the **uv** package manager with the committed `uv.lock`, and always pass `--locked`. Use `--offline` for offline research jobs.
- Always include `--extra research`: streamlit, pandas, pyarrow, duckdb, boto3, catboost, polars and plotly live there.
- Set `OMP_NUM_THREADS=1` for tests and training reproducibility.
- pytest is not installed, and there are no dev dependencies or ruff config. Don't add tooling unless asked.

## Testing & QA
- **Framework**: stdlib `unittest`. Every test is a `TestCase` subclass, with no `conftest.py`, no `tests/__init__.py` and no coverage tooling.
- **Run** from the repo root (needed for `from scripts import …`):
  ```bash
  OMP_NUM_THREADS=1 uv run --locked --extra research python -m unittest tests.test_nba_paper -v
  OMP_NUM_THREADS=1 uv run --locked --extra research python -m unittest tests.test_nba_paper.<Class>.<test_method>
  ```
- **Naming**: `tests/test_nba_<x>.py` covers `src/ballbuddy/nba/<x>.py` or `scripts/nba_<x>.py`, and `test_dashboard_*.py` covers the dashboard modules. Import modules under aliases (`from ballbuddy.nba import pregame_market as market`, `from scripts import nba_pregame_forecast as forecast`). Method names are long and descriptive.
- **Fixtures**: module-level builders (`fixture()`, `payload()`, `populate(root)`) and constants (`NOW`, `TIP`) using fixed `datetime(..., tzinfo=UTC)`. Temp dirs come from `tempfile.TemporaryDirectory()`, not `tmp_path`.
- **Mocking**: `unittest.mock.patch.object(alias, 'name')` registered via `self.enterContext`/`addCleanup`. Fake HTTP uses `httpx.MockTransport`; provider fetches are faked by patching `datasets.fetch`. Hand-written fakes include `MemoryS3` and `FaultStore(LocalStore)`, and D1 is replaced by local SQLite. Set env with `patch.dict('os.environ', {...})` using fake keys.
- **Offline only**: every test must mock its network calls; nothing isolates the network globally. Skip with `self.skipTest("requires research extra")` when optional deps are missing.
- **Streamlit**: `streamlit.testing.v1.AppTest.from_file/from_string/from_function`, asserting `not app.exception` and checking the rendered HTML (`app.get('html')`).
