"""Reconstruct fixed-point order books per connection/session; fail closed on sequence gaps."""

from decimal import Decimal
from datetime import datetime, timezone


class Gap(RuntimeError):
    pass


class Books:
    def __init__(self):
        self.reset()

    def reset(self):
        self.books = {}
        self.seqs = {}
        self.sids = {}
        self.updated = {}

    def apply(self, message, received_at=None):
        kind = message.get("type")
        m = message.get("msg", {})
        sid = message.get("sid")
        seq = message.get("seq")
        if kind not in ("orderbook_snapshot", "orderbook_delta"):
            return
        if sid is None or seq is None:
            raise Gap("missing sequence")
        seq = int(seq)
        if sid in self.seqs and seq != self.seqs[sid] + 1:
            self.reset()
            raise Gap("sequence gap; resubscribe for fresh snapshots")
        self.seqs[sid] = seq
        t = m["market_ticker"]
        if kind == "orderbook_snapshot":
            self.books[t] = {
                s: {
                    Decimal(p): Decimal(q)
                    for p, q in m.get(s + "_dollars_fp", [])
                    if Decimal(q) > 0
                }
                for s in ("yes", "no")
            }
            self.sids[t] = sid
        else:
            if t not in self.books or self.sids[t] != sid:
                raise Gap("delta without snapshot")
            levels = self.books[t][m["side"]]
            p = Decimal(m["price_dollars"])
            q = levels.get(p, Decimal(0)) + Decimal(m["delta_fp"])
            if q < 0:
                self.reset()
                raise Gap("negative level")
            if q == 0:
                levels.pop(p, None)
            else:
                levels[p] = q
        self.updated[t] = received_at or datetime.now(timezone.utc).isoformat()

    def quote(self, ticker, now=None, max_age=10):
        if ticker not in self.books:
            return None
        t = datetime.fromisoformat(self.updated[ticker])
        now = now or datetime.now(timezone.utc)
        if (now - t).total_seconds() > max_age or now < t:
            return None
        y, n = self.books[ticker]["yes"], self.books[ticker]["no"]
        if not y or not n:
            return None
        bid = max(y)
        ask = 1 - max(n)
        if bid > ask:
            return None
        return {
            "ticker": ticker,
            "bid": float(bid),
            "ask": float(ask),
            "bid_depth": float(y[bid]),
            "ask_depth": float(n[1 - ask]),
            "received_at": self.updated[ticker],
        }
