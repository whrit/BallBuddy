# Unattended execution
Separate small always-on CPU VPS from expensive GPU worker. Never share broker
credentials with training. Run all programs with a restricted account and
persistent data directory, synced clock, monitoring, and exclusive control of
the dedicated Kalshi account. This is a conservative implementation, not
certified production infrastructure.

After discovery and trusted model training, run:
```sh
courtalpha-signals --mapping data/mappings.json --output data/signals.json --root data --regime hmm --trust-models
courtalpha-autotrade --config examples/auto_config.json --signals data/signals.json --mapping data/mappings.json --root data
```
Signals are generated from fresh event timestamps (no fabricated timestamps),
a trusted pregame/live bundle hash (SHA256 of concatenated pickle bytes), and
mapped provider team IDs. Only live moneyline, YES buys, IOC orders. Paper mode
uses public market/book reads or injected paper_market/paper_book fixtures; the
exchange demo can be used with corresponding demo market data. No brokerage
credentials needed for tests. Paper is an order-intent log, not fill accounting.

For real execution configure COURTALPHA_EXECUTION_MODE=production,
COURTALPHA_LIVE_ACK=I_ACCEPT_REAL_MONEY_RISK and
COURTALPHA_AUTOTRADE_ACK=I_AUTHORIZE_UNATTENDED_REAL_MONEY_ORDERS.
Set approved_models / approved_tickers, an armed_until UTC timestamp less than
24h ahead, dedicated_account_confirmed, explicit small gross caps. Review
infra/courtalpha-autotrade.service; intentionally no auto-restart after error.
Never automatically reset SQLite or risk caps. Create data/production/KILL_SWITCH
to stop future orders (does not cancel existing orders). Existing manual execution
CLI remains separate; do not use concurrently. Each ticker can be attempted once
for the lifetime of the ledger; conservative full possible loss, daily gross and
lifetime gross caps, fee buffer, fresh book/market rules, stale signal rejection,
minimum edge, depth and spread guards. Resting orders and unexplained positive/negative open positions cause stop; balance checked.
Uncertain HTTP response or IOC outcome is recorded unknown, blocking further
orders. No automated retry. Inspect exchange orders, fills and positions manually
before resolving. Full fill/position reconciliation and robust distributed
fencing are not implemented; use one host and one process. No automatic exits,
settlement accounting or P&L recycling. Never run unattended until all live/demo
promotion gates in RELEASE_03.md pass. No guarantees of profits or safety.
