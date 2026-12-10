"""Guarded Kalshi V2 order submission. No automated sportsbook orders.
IOC only; single dedicated process/account recommended; sends only explicit operator requests.
"""

import os, sqlite3, uuid, json
from pathlib import Path
from datetime import datetime, timezone
from decimal import Decimal
from urllib.parse import urlsplit
import httpx
from .providers import kalshi_headers
from .markets.pricing import fee

PROD = "https://external-api.kalshi.com/trade-api/v2"
DEMO = "https://external-api.demo.kalshi.co/trade-api/v2"


class Gate:
    def __init__(self, root="data"):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(self.root / "execution.sqlite", timeout=15)
        self.db.execute(
            "CREATE TABLE IF NOT EXISTS orders(id TEXT PRIMARY KEY, day TEXT, ticker TEXT, exposure REAL, status TEXT, response TEXT)"
        )
        self.db.commit()

    def reserve(self, ticker, count, price, side, client_id, mode):
        if (self.root / "KILL_SWITCH").exists():
            raise RuntimeError("kill switch enabled")
        if (
            not isinstance(count, int)
            or not 1 <= count <= 1000
            or side not in ("bid", "ask")
            or not Decimal(0) < price < Decimal(1)
        ):
            raise ValueError("invalid order")
        # Reserve full possible loss for YES bid or YES ask (NO exposure), plus max fee buffer.
        amount = (
            float(count * (price if side == "bid" else 1 - price))
            + fee(float(price), count)
            + 0.02
        )
        max_order = float(os.getenv("BALLBUDDY_MAX_ORDER_DOLLARS", "10"))
        max_day = float(os.getenv("BALLBUDDY_MAX_DAY_DOLLARS", "30"))
        if not 0 < amount <= max_order or not 0 < max_day <= 100000:
            raise ValueError("order risk cap")
        day = datetime.now(timezone.utc).date().isoformat()
        self.db.execute("BEGIN IMMEDIATE")
        try:
            if self.db.execute(
                "SELECT COUNT(*) FROM orders WHERE status IN ('pending','unknown')"
            ).fetchone()[0]:
                raise RuntimeError("unreconciled order; stop and reconcile")
            used = self.db.execute(
                "SELECT COALESCE(SUM(exposure),0) FROM orders WHERE day=?", (day,)
            ).fetchone()[0]
            if used + amount > max_day:
                raise ValueError("daily gross order exposure cap")
            self.db.execute(
                "INSERT INTO orders VALUES(?,?,?,?,?,?)",
                (client_id, day, ticker, amount, "pending", None),
            )
            self.db.commit()
        except Exception:
            self.db.rollback()
            raise

    def update(self, client_id, status, response):
        self.db.execute(
            "UPDATE orders SET status=?,response=? WHERE id=?",
            (status, json.dumps(response), client_id),
        )
        self.db.commit()


class Execution:
    def __init__(self, root="data", client=None):
        self.mode = os.getenv("BALLBUDDY_EXECUTION_MODE", "paper")
        if self.mode not in ("paper", "demo", "production"):
            raise ValueError("bad execution mode")
        self.base = DEMO if self.mode == "demo" else PROD
        self.client = client
        self.gate = Gate(Path(root) / self.mode)

    def transport(self):
        if self.client is None:
            self.client = httpx.Client(timeout=15)
        return self.client

    def request(self, method, path, payload=None, params=None):
        url = self.base + path
        headers = kalshi_headers(method, urlsplit(url).path)
        r = self.transport().request(
            method, url, headers=headers, json=payload, params=params
        )
        if r.is_error:
            raise RuntimeError(
                f"Kalshi HTTP {r.status_code}; check order state before retrying"
            )
        return r.json()

    def submit(self, ticker, side, count, price, confirm=False, client_id=None):
        price = Decimal(str(price))
        cid = client_id or str(uuid.uuid4())
        if not price.is_finite() or price.quantize(Decimal(".0001")) != price:
            raise ValueError("price must be finite and <=4 decimal places")
        if self.mode == "production":
            if (
                os.getenv("BALLBUDDY_LIVE_ACK") != "I_ACCEPT_REAL_MONEY_RISK"
                or not confirm
            ):
                raise PermissionError(
                    "explicit live mode and operator confirmation required"
                )
            # Never submit using stale market state: verify public market is active.
            r = self.transport().get(self.base + "/markets/" + ticker)
            r.raise_for_status()
            market = r.json()["market"]
            if market.get("status") not in ("active", "open"):
                raise RuntimeError("market inactive")
        payload = {
            "ticker": ticker,
            "side": side,
            "count": f"{count:.2f}",
            "price": f"{price:.4f}",
            "client_order_id": cid,
            "time_in_force": "immediate_or_cancel",
            "self_trade_prevention_type": "taker_at_cross",
        }
        self.gate.reserve(ticker, count, price, side, cid, self.mode)
        if self.mode == "paper":
            result = {"paper": True, "payload": payload, "filled": False}
            self.gate.update(cid, "paper", result)
            return result
        try:
            result = self.request("POST", "/portfolio/events/orders", payload)
            if self.mode == "production" and (
                not result.get("order_id")
                or Decimal(str(result.get("remaining_count", "NaN"))) != 0
            ):
                raise RuntimeError("IOC outcome not verified")
            self.gate.update(cid, "accepted", result)
            return result
        except Exception:
            self.gate.update(
                cid,
                "unknown",
                {"reason": "submission outcome uncertain; do not retry blindly"},
            )
            raise

    def orders(self):
        if self.mode == "paper":
            return {"orders": []}
        return self.request("GET", "/portfolio/orders")

    def cancel(self, order_id, confirm=False):
        if self.mode == "paper":
            raise ValueError("paper has no exchange orders")
        if self.mode == "production" and (
            not confirm or os.getenv("BALLBUDDY_LIVE_ACK") != "I_ACCEPT_REAL_MONEY_RISK"
        ):
            raise PermissionError("confirm live cancellation")
        return self.request("DELETE", "/portfolio/events/orders/" + order_id)
