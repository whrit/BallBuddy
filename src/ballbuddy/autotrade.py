"""Unattended single-account supervisor. Explicitly armed; never auto-retries orders."""

import argparse, json, os, time, uuid, math, fcntl
from datetime import datetime, timezone
from pathlib import Path
from decimal import Decimal
from .execution import Execution
from .matching import rule_hash, instant
from .markets.pricing import fee


def age(t):
    return (datetime.now(timezone.utc) - instant(t)).total_seconds()


class Supervisor:
    def __init__(self, execution, config):
        self.e = execution
        self.c = config
        self.cap = float(config["lifetime_gross_limit"])
        self.max_contracts = int(config["max_contracts"])
        self.min_edge = float(config["min_edge"])
        if (
            not 0 < self.cap <= 10000
            or not 1 <= self.max_contracts <= 100
            or not 0.01 <= self.min_edge <= 0.5
        ):
            raise ValueError("invalid risk configuration")
        self.e.gate.db.execute(
            "CREATE TABLE IF NOT EXISTS signals (id TEXT PRIMARY KEY, ticker TEXT UNIQUE)"
        )
        self.e.gate.db.commit()

    def arm(self):
        if (self.e.gate.root / "KILL_SWITCH").exists():
            raise RuntimeError("kill switch")
        if self.e.mode == "production":
            if (
                os.getenv("BALLBUDDY_AUTOTRADE_ACK")
                != "I_AUTHORIZE_UNATTENDED_REAL_MONEY_ORDERS"
                or os.getenv("BALLBUDDY_LIVE_ACK") != "I_ACCEPT_REAL_MONEY_RISK"
            ):
                raise PermissionError("production not armed")
            if (
                not 0
                < (
                    instant(self.c["armed_until"]) - datetime.now(timezone.utc)
                ).total_seconds()
                <= 86400
            ):
                raise PermissionError("arm expires within 24 hours")
            if not self.c.get("dedicated_account_confirmed"):
                raise PermissionError("dedicated account required")
            # No resting orders permitted; no pagination ambiguity.
            orders = self.e.request(
                "GET", "/portfolio/orders", params={"status": "resting", "limit": 100}
            )
            if "orders" not in orders or orders["orders"] or orders.get("cursor"):
                raise RuntimeError("resting orders or incomplete response")
            positions = self.e.request(
                "GET",
                "/portfolio/positions",
                params={"count_filter": "position", "limit": 100},
            )
            if "market_positions" not in positions or positions.get("cursor"):
                raise RuntimeError("incomplete position response")
            ledger = {
                ticker: Decimal(str(json.loads(raw).get("fill_count", 0)))
                for ticker, raw in self.e.gate.db.execute(
                    "SELECT ticker,response FROM orders WHERE status='accepted'"
                )
            }
            for pos in positions["market_positions"]:
                qty = Decimal(str(pos["position_fp"]))
                if qty < 0 or qty > ledger.get(pos["ticker"], 0):
                    raise RuntimeError("unreconciled exchange exposure")
        if self.e.gate.db.execute(
            "SELECT COUNT(*) FROM orders WHERE status IN ('pending','unknown')"
        ).fetchone()[0]:
            raise RuntimeError("unknown order state")

    def step(self, signal, mapping):
        self.arm()
        if (
            not mapping.get("approved")
            or mapping.get("market") != "h2h"
            or mapping.get("settlement") != "binary_identical"
            or mapping.get("outcome") not in ("home", "away")
        ):
            return "unsupported mapping"
        if any(
            signal.get(k) != mapping.get(k) for k in ("game_id", "league", "ticker")
        ):
            return "identity mismatch"
        if signal.get("model_sha") not in self.c["approved_models"] or not 0 <= age(
            signal["observed_at"]
        ) <= self.c.get("max_signal_age", 30):
            return "unapproved or stale forecast"
        if not 0 <= age(signal["source_at"]) <= self.c.get("max_signal_age", 30):
            return "stale source"
        p = float(signal["home_win"])
        p = p if mapping["outcome"] == "home" else 1 - p
        if not math.isfinite(p) or not 0 <= p <= 1:
            return "invalid forecast"
        ticker = mapping["ticker"]
        if ticker not in self.c["approved_tickers"]:
            return "ticker not in allowlist"
        if self.e.gate.db.execute(
            "SELECT 1 FROM signals WHERE ticker=?", (ticker,)
        ).fetchone():
            return "already attempted"
        # Live market metadata is fetched directly, not user-provided quotes.
        start = time.monotonic()

        def get(path):
            if self.e.mode != "paper":
                return self.e.request("GET", path)
            r = self.e.transport().get(self.e.base + path)
            r.raise_for_status()
            return r.json()

        market = signal.get("paper_market") if self.e.mode == "paper" else None
        if market is None:
            market = get("/markets/" + ticker)["market"]
        if (
            market.get("ticker") != ticker
            or market.get("status") not in ("active", "open")
            or rule_hash(market) != mapping["rule_hash"]
        ):
            return "market/rules changed"
        book = signal.get("paper_book") if self.e.mode == "paper" else None
        if book is None:
            book = get("/markets/" + ticker + "/orderbook")
        if time.monotonic() - start > 5 or age(signal["source_at"]) > self.c.get(
            "max_signal_age", 30
        ):
            return "stale fetch"
        levels = book["orderbook_fp"]
        yes = levels["yes_dollars"]
        no = levels["no_dollars"]
        if not yes or not no:
            return "empty book"
        bid, bdepth = max((Decimal(x), Decimal(y)) for x, y in yes)
        nb, ndepth = max((Decimal(x), Decimal(y)) for x, y in no)
        ask = 1 - nb
        if not Decimal(0) < bid < ask < Decimal(1) or ask - bid > Decimal(
            str(self.c.get("max_spread", 0.08))
        ):
            return "wide/crossed book"
        # Conservative buy-YES only, one attempt per ticker, full cost reserved forever.
        count = min(self.max_contracts, int(ndepth))
        if count < 1:
            return "insufficient depth"
        cost = float(ask) * count + fee(float(ask), count) + 0.02
        if p - float(ask) - fee(float(ask), count) / count < self.min_edge:
            return "no edge"
        used = self.e.gate.db.execute(
            "SELECT COALESCE(SUM(exposure),0) FROM orders"
        ).fetchone()[0]
        if used + cost > self.cap:
            return "lifetime limit"
        if self.e.mode == "production":
            balance = self.e.request("GET", "/portfolio/balance")
            if not isinstance(balance.get("balance"), int) or balance[
                "balance"
            ] < math.ceil(cost * 100):
                return "insufficient balance"
            # Recheck authorization and staleness immediately before reservation.
            self.arm()
            if (
                age(signal["source_at"]) > self.c.get("max_signal_age", 30)
                or time.monotonic() - start > 5
            ):
                return "stale before order"
        cid = str(uuid.uuid5(uuid.NAMESPACE_URL, "ballbuddy:" + ticker))
        self.e.gate.db.execute("INSERT INTO signals VALUES (?,?)", (cid, ticker))
        self.e.gate.db.commit()
        return self.e.submit(ticker, "bid", count, ask, confirm=True, client_id=cid)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    p.add_argument("--signals", required=True)
    p.add_argument("--mapping", required=True)
    p.add_argument("--root", default="data")
    p.add_argument("--interval", type=int, default=10)
    p.add_argument("--once", action="store_true")
    a = p.parse_args()
    if a.interval < 5:
        p.error("minimum 5 seconds")
    e = Execution(a.root)
    lock = (e.gate.root / "supervisor.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)

    def load(p):
        return json.loads(Path(p).read_text())

    s = Supervisor(e, load(a.config))
    while True:
        s.arm()
        mappings = {m["ticker"]: m for m in load(a.mapping)["matches"]}
        for signal in load(a.signals):
            if signal["ticker"] in mappings:
                print(
                    json.dumps(s.step(signal, mappings[signal["ticker"]]), default=str),
                    flush=True,
                )
        if a.once:
            return
        time.sleep(a.interval)


if __name__ == "__main__":
    main()
