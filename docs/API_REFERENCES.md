# Provider and package reference guide
Public docs retrieved 2026-12-09. Package versions below are the observed local locked environment; Linux may resolve platform-specific builds. No authenticated provider requests were made during the upgrade.

## v0.4 contracts and verification

| Provider/service | Verified contract and fixture coverage |
|---|---|
| NBA Stats / NBA CDN | [ScheduleLeagueV2](https://github.com/swar/nba_api/blob/master/docs/nba_api/stats/endpoints/scheduleleaguev2.md) uses exact `gameDateTimeUTC`, not the date-only log or 1900 clock field. [PlayerGameLogs](https://github.com/swar/nba_api/blob/master/src/nba_api/stats/endpoints/playergamelogs.py) supports season batches. See [Traditional V3](https://github.com/swar/nba_api/blob/master/docs/nba_api/stats/endpoints/boxscoretraditionalv3.md), [Advanced V3](https://github.com/swar/nba_api/blob/master/docs/nba_api/stats/endpoints/boxscoreadvancedv3.md), [PBP V3](https://github.com/swar/nba_api/blob/master/docs/nba_api/stats/endpoints/playbyplayv3.md) and [live PBP](https://github.com/swar/nba_api/blob/master/docs/nba_api/live/endpoints/playbyplay.md). One unmetered schedule smoke returned a transport `ReadError`; no live payload or reliable quota verified. Offline fixtures cover clocks, DNPs, trades, nullable timestamps and exact game matching. Verify data terms before retention or distribution. |
| CBBD | [Games](https://api.collegebasketballdata.com/api/games), [plays](https://api.collegebasketballdata.com/api/plays), [lines](https://api.collegebasketballdata.com/api/lines), [info](https://api.collegebasketballdata.com/api/info). Bearer auth; inclusive offset-aware `startDateRange`/`endDateRange`; fixtures test 3,000 games/lines or 1,000 player team-game rows before splitting. `/info` is unmetered; quota shared with CFB, resets first of month UTC. Use `x-calllimit-remaining` and actual account terms. NCAA lines do not have reliable publication timestamps. |
| The Odds API | [V4 guide](https://the-odds-api.com/liveapi/guides/v4/), [coverage](https://the-odds-api.com/historical-odds-data/), [terms](https://the-odds-api.com/terms-and-conditions.html). Header auth; historical NBA odds return the last snapshot at or before requested time. Three featured markets × one US region × 10 = **30 max credits** per historical request. Fixtures cover timestamp snapping, ambiguity, empty results and quota headers. Terms allow storage and model training but prohibit resale or redistribution as raw data. |
| SportsGameOdds | [Events](https://sportsgameodds.com/docs/endpoints/getEvents), [usage limits](https://sportsgameodds.com/docs/info/rate-limiting). Header auth, one bounded NBA pregame page for the dashboard, four full-game market sides. Match official NBA fixture, both sides at the same book, and both provider update clocks; use the older update to measure freshness. |
| Kalshi | [Cutoff](https://docs.kalshi.com/getting_started/historical_data), [archive candles](https://docs.kalshi.com/api-reference/historical/get-historical-market-candlesticks), [order book WS](https://docs.kalshi.com/websockets/orderbook-updates). Candles support 1/60/1440 minutes and at most 5,000 periods per request. WS uses authenticated subscriptions and sequence gap detection. Historical pagination and stale/missing-book rejection tested offline. Review market-data rights before distribution. |
| Cloudflare | [D1 REST](https://developers.cloudflare.com/api/resources/d1/subresources/database/methods/query/), [guarded SQL updates](https://developers.cloudflare.com/d1/sql-api/sql-statements/), [D1 limits](https://developers.cloudflare.com/d1/platform/limits/), [conditional R2 writes](https://developers.cloudflare.com/r2/api/s3/conditional-operations/). Scoped tokens; exercised SQLite and an S3-shaped conditional object/readback fixture, not production Cloudflare. ETag is not a SHA-256. |

Local versions: Python 3.12.12, nba_api 1.12.0, httpx 0.29.0, PyArrow 26.0.1, boto3 1.44.22, scikit-learn 1.10.0, Streamlit 1.68.0, XGBoost 3.4.1, CatBoost 1.2.10, hmmlearn 0.3.3, python-dotenv 1.2.4. References: [Arrow Parquet](https://arrow.apache.org/docs/python/parquet.html), [XGBoost CUDA](https://xgboost.readthedocs.io/en/stable/gpu/index.html), [CatBoost GPU](https://catboost.ai/docs/en/features/training-on-gpu), [uv](https://docs.astral.sh/uv/), [scikit-learn calibration](https://scikit-learn.org/stable/modules/calibration.html), [Docker GPU](https://docs.docker.com/engine/containers/gpu/).

## Legacy reference notes

## Provider contracts
| Provider | Documentation | Implemented operations |
|---|---|---|
| The Odds API | https://the-odds-api.com/liveapi/guides/v4/ | GET /v4/sports/{sport}/odds and scores; historical odds with date |
| CollegeBasketballData | https://api.collegebasketballdata.com/getting-started | Bearer key; GET /games?season=YEAR, /plays/game/{gameId}, /lines |
| CBBD schema and availability | https://api.collegebasketballdata.com/api/games ; https://api.collegebasketballdata.com/api/plays ; https://api.collegebasketballdata.com/data-availability | game IDs, scores, status, play order/clock, coverage |
| NBA | https://github.com/swar/nba_api | leaguegamefinder, scoreboard, live PlayByPlay, historical PlayByPlayV3 |
| NBA live | https://github.com/swar/nba_api/blob/master/docs/nba_api/live/endpoints/playbyplay.md | NBA CDN JSON REST polling |
| NBA historical | https://github.com/swar/nba_api/blob/master/docs/nba_api/stats/endpoints/playbyplayv3.md | Stats API action rows |
| Kalshi | https://docs.kalshi.com/ | markets, orderbook, trades, historical trades |
| Kalshi auth | https://docs.kalshi.com/getting_started/api_keys | RSA-PSS SHA256, timestamp+method+URL path without query |
| Kalshi WS | https://docs.kalshi.com/websockets/orderbook-updates | subscribe orderbook_delta, record raw snapshots and deltas |
| Kalshi book | https://docs.kalshi.com/api-reference/market/get-market-orderbook | public orderbook snapshot |
| Kalshi historical | https://docs.kalshi.com/api-reference/historical/get-historical-trades | paginated historical trades |
| Kalshi fee schedule | https://kalshi.com/fee-schedule ; https://kalshi.com/docs/kalshi-fee-schedule.pdf | standard taker fee, exceptions/rounding |

### Odds API
Sport keys basketball_nba and basketball_ncaab; US regions, h2h, spreads, totals; decimal odds. Bookmaker key draftkings. Historical snapshots returned at/before requested time; documentation states 5-minute intervals since September 2022 and paid plans only. This is NOT tick-level live market replay. Record bookmaker last_update and receipt timestamps. Check x-requests-remaining and x-requests-last; quota varies by plan. Current collect-odds uses one requested snapshot; orchestrated budgeted schedule is future work. Player props use event-specific odds endpoints, not implemented.

### CBBD
Free API key is available subject to access restrictions. Verify tier limits and live data availability/lag before paying for other feeds. Games schema includes status final, homeTeamId, awayTeamId, homePoints, awayPoints, neutralSite and startDate. Plays endpoint includes clock, period, scores, isHomeTeam, play type, wallclock, shotInfo, participants and onFloor; current adapter intentionally omits provider homeWinProbability. Historical play coverage is uneven; verify per season. Polling is not a guaranteed low-latency stream. Confirm correct game sequencing against real samples; use stable IDs and revisions rather than final record position for production. NCAA men's D-I scope only.

### NBA: do we need another API?
Not to prototype: nba_api uses public NBA REST/CDN endpoints; scoreboard and live play-by-play are polled, not WebSocket. Poll at a polite cadence (start 10–15s, measure freshness), respect service terms and throttling. Stats endpoints can timeout or rate-limit; no guaranteed SLA, reliable clock or entitlement. Public historical NBA data is useful for research but replaying final snapshots cannot replicate real arrival latency.

For serious low-latency live work, procure a licensed feed **only after** measuring whether incremental predictive value survives realistic data delays. Recommended candidate: Sportradar NBA Push Events, Push Statistics, Push Game Clock, which are streaming HTTP push feeds (not necessarily WebSocket). Realtime customer add-on, contact vendor for pricing/access. REST recovery still required. Docs:
- https://developer.sportradar.com/basketball/docs/nba-ig-push
- https://developer.sportradar.com/basketball/v5/reference/push-events
- https://developer.sportradar.com/basketball/reference/nba-push-statistics
Also ask about NCAA men's play-by-play latency/coverage. A paid feed cannot guarantee profits. The Odds API provides odds and scores, not granular possession telemetry or live play-by-play.

### Kalshi
REST and WS endpoints configurable via env. Keep demo credentials separate from production. Use public market discovery, not hardcoded sports tickers. API signature path includes /trade-api/...; signing key stays on host. Market depth and fees must be modeled from exact series and contract. Binary settlement: yes $1 or $0, verify cancellations/pushes/settlement terms per contract before comparing with sportsbook. Standard taker fee 0.07*C*P*(1-P) plus rounding/multiplier; no assumption maker is free. Replay example applies conservative cent rounding, not exact exchange fee reconciliation for fractional prices. Capture incoming WS messages, validate acknowledgement and sequence before using reconstructed books; reconnect and discard stale state. REST historical trades do not reconstruct unfilled order queues. This release records messages and compares manually normalized quotes only.

## Dependencies used
| Package | Docs | Role |
|---|---|---|
| Python | https://docs.python.org/3/ | CLI, datetime, JSON, unittest, asyncio |
| setuptools | https://setuptools.pypa.io/en/latest/ | build / editable installation |
| uv | https://docs.astral.sh/uv/ | recommended environment manager |
| NumPy | https://numpy.org/doc/stable/ | feature arrays, simulation, filters |
| scikit-learn | https://scikit-learn.org/stable/ | baseline regressor and scoring |
| XGBoost | https://xgboost.readthedocs.io/en/stable/ ; https://xgboost.readthedocs.io/en/stable/gpu/ | hist + device=cuda/cpu |
| CatBoost | https://catboost.ai/docs/en/features/training-on-gpu | optional task_type GPU/CPU |
| hmmlearn | https://hmmlearn.readthedocs.io/en/stable/api.html | GaussianHMM fit and parameters |
| httpx | https://www.python-httpx.org/ | REST timeouts and requests |
| cryptography | https://cryptography.io/en/latest/hazmat/primitives/asymmetric/rsa/ | RSA-PSS signatures |
| websockets | https://websockets.readthedocs.io/en/stable/ | asyncio WS connection |
| nba_api | https://github.com/swar/nba_api | NBA data (transitive pandas and requests) |
| Streamlit | https://docs.streamlit.io/ | optional local dashboard |

### Future stack (not required/implemented)
Polars https://docs.pola.rs/ ; DuckDB https://duckdb.org/docs/stable/ ; Arrow https://arrow.apache.org/docs/python/ ; Cloudflare R2 https://developers.cloudflare.com/r2/api/s3/ ; boto3 https://boto3.amazonaws.com/v1/documentation/api/latest/ ; PyMC https://www.pymc.io/projects/docs/en/stable/ ; Plotly https://plotly.com/python/ . Add when needed, lock and CI test resolved versions.

## Regulatory and operational references
New York state restricts automated mobile sports wagering; see https://gaming.ny.gov/subchapter-b-casino-gaming-parts-5300-5330 . Kalshi sports-contract legal status is disputed; as of December 9, 2026, a New York court order bars under-21 users located in New York from sports-related contracts: https://ag.ny.gov/press-release/2026/attorney-general-james-and-governor-hochul-secure-court-order-banning-kalshi . Guarded operator-confirmed Kalshi orders are shipped, disabled by default; no sportsbook automation shipped. Confirm local eligibility, current rules and terms before any use with actual funds.

## v0.2 addition (supersedes old execution statements)
Cloudflare R2 and D1, Container docs in CLOUDFLARE.md; Kalshi V2 order and cancel docs in EXECUTION.md. PyArrow, boto3, pandas and Plotly are now used in the optional research/cloud install. Polars is optional tooling; DuckDB query is implemented via temporary verified Parquet downloads. See https://pandas.pydata.org/docs/ and https://plotly.com/python/ . For Streamlit use https://docs.streamlit.io/ .

## 0.3 additions (reviewed 2026-12-09)
- Docker GPU access: https://docs.docker.com/engine/containers/gpu/
- Compose GPU devices: https://docs.docker.com/compose/how-tos/gpu-support/
- NVIDIA Container Toolkit: https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html
- D1 SQL: https://developers.cloudflare.com/d1/sql-api/sql-statements/
- Kalshi book: https://docs.kalshi.com/api-reference/market/get-market-orderbook
- Kalshi market: https://docs.kalshi.com/api-reference/market/get-market
- Kalshi balance: https://docs.kalshi.com/api-reference/portfolio/get-balance
- Kalshi V2 orders: https://docs.kalshi.com/api-reference/orders/create-order-v2
- Kalshi positions: https://docs.kalshi.com/api-reference/portfolio/get-positions
