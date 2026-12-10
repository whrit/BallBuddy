# Execution: paper, demo, production
Real-money order submission code is available but **OFF by default**. It is operator-confirmed IOC limit ordering, not autonomous trading. The software has not been authenticated against Kalshi. Production use requires eligible account/location, current venue terms, legal review, successful demo testing, verified market status/fill reconciliation and independent model validation. New York restricts automated conventional sportsbook betting; DraftKings and sportsbook mode remain analysis/manual only.

Paper (default) does not send requests:
```bash
courtalpha-execution submit --ticker EXAMPLE --side bid --count 1 --price .50
```
Paper submit is an intent audit, not fill simulation; replay command simulates fills from quotes.
Demo: set COURTALPHA_EXECUTION_MODE=demo and demo credentials; same command uses demo endpoint. Test cancel and read orders. Never provide production key to demo or vice versa.

Production enablement requires COURTALPHA_EXECUTION_MODE=production, COURTALPHA_LIVE_ACK=I_ACCEPT_REAL_MONEY_RISK, production credentials, and --confirm-live for each explicit submission/cancellation. Do not automate this flag or link to dashboard actions. Set COURTALPHA_MAX_ORDER_DOLLARS and COURTALPHA_MAX_DAY_DOLLARS intentionally. Default caps $10 and $30. Single process/account audit DB per mode. If any request is uncertain, mark unknown and block subsequent submits until reconciled. Read current orders through 'courtalpha-execution orders'; reconcile exchange fills/positions before further operation. Do not delete or edit ledger to bypass. No automatic reconciliation command yet; this is a real blocker to unattended production.

Kill switch: create data/production/KILL_SWITCH; it prevents new submissions but does not cancel resting orders. IOC only, no resting order management. Dedicated key/account and no parallel tools. Local SQLite caps do not include positions from other applications or historical cumulative exposure. Daily gross cap is conservative, not a loss guarantee. Cancellation endpoint uses --confirm-live in production. Treat order accepted as distinct from filled. No retry of ambiguous submissions. No order was sent during development.

V2 uses POST /portfolio/events/orders, side bid/ask from YES perspective, fixed-point count/price, immediate_or_cancel and taker_at_cross. Legacy write path removed. API refs:
- https://docs.kalshi.com/api-reference/orders/create-order-v2
- https://docs.kalshi.com/api-reference/orders/cancel-order-v2
- https://docs.kalshi.com/api-reference/orders/get-orders
- https://docs.kalshi.com/websockets/orderbook-updates
- https://docs.kalshi.com/getting_started/api_keys
