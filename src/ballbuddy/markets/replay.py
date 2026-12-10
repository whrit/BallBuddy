"""Single-contract replay, with optional delayed execution and settlement."""

from dataclasses import dataclass
from math import isfinite
from datetime import datetime
from .pricing import fee


@dataclass
class PaperPosition:
    quantity: int = 0
    cash: float = 0.0
    fills: int = 0


def replay(
    rows,
    threshold=0.05,
    quantity=10,
    budget=100.0,
    latency_seconds=0.0,
    settlement=None,
    *,
    max_quote_age=30.0,
    slippage=0.0,
):
    if (
        threshold <= 0
        or quantity <= 0
        or budget <= 0
        or latency_seconds < 0
        or max_quote_age <= 0
        or not 0 <= slippage < 1
    ):
        raise ValueError("invalid controls")
    if settlement not in (None, 0, 1):
        raise ValueError("settlement must be binary")
    position = PaperPosition(cash=budget)
    last = None
    ledger = []
    pending = None
    peak = budget
    max_drawdown = 0.0
    coverage = {
        "rows": 0,
        "executable_quotes": 0,
        "rejected_quotes": 0,
        "stale_quotes": 0,
        "rejected_signals": 0,
    }
    for r in rows:
        t = datetime.fromisoformat(r["received_at"].replace("Z", "+00:00"))
        if t.tzinfo is None or (last is not None and t <= last):
            raise ValueError("timestamps must strictly increase and be timezone-aware")
        last = t
        coverage["rows"] += 1
        source = r.get("book_observed_at") or r.get("observed_at")
        if source:
            source = datetime.fromisoformat(source.replace("Z", "+00:00"))
            if (
                source.tzinfo is None
                or source > t
                or (t - source).total_seconds() > max_quote_age
            ):
                coverage["stale_quotes"] += 1
                pending = None
                continue
        if any(
            r.get(key) is None
            for key in ("probability", "ask", "bid", "ask_depth", "bid_depth")
        ) or r.get("gap"):
            coverage["rejected_quotes"] += 1
            pending = None
            continue
        p, ask, bid = float(r["probability"]), float(r["ask"]), float(r["bid"])
        if not 0 <= p <= 1 or not 0 < bid <= ask < 1:
            raise ValueError("bad quote")
        if any(
            not isfinite(float(r[key])) or float(r[key]) < 0
            for key in ("ask_depth", "bid_depth")
        ):
            coverage["rejected_quotes"] += 1
            continue
        coverage["executable_quotes"] += 1
        ask, bid = min(0.9999, ask + slippage), max(0.0001, bid - slippage)
        if pending is None:
            if position.quantity == 0 and p - ask > threshold:
                pending = (t, "buy", p)
            elif position.quantity > 0 and bid - p > threshold:
                pending = (t, "sell", p)
        if pending and (t - pending[0]).total_seconds() >= latency_seconds:
            _, side, signal = pending
            previous_fills = position.fills
            if side == "buy":
                q = min(quantity, int(r["ask_depth"]))
                while q > 0 and q * ask + fee(ask, q) > position.cash:
                    q -= 1
                if q > 0 and signal > ask + fee(ask, q) / q + threshold:
                    cost = q * ask + fee(ask, q)
                    position.cash -= cost
                    position.quantity = q
                    position.fills += 1
                    ledger.append(
                        {
                            "time": r["received_at"],
                            "side": "buy",
                            "qty": q,
                            "price": ask,
                            "fee": fee(ask, q),
                        }
                    )
            else:
                q = min(position.quantity, int(r["bid_depth"]))
                if q > 0 and q * bid - fee(bid, q) > q * signal:
                    position.cash += q * bid - fee(bid, q)
                    position.quantity -= q
                    position.fills += 1
                    ledger.append(
                        {
                            "time": r["received_at"],
                            "side": "sell",
                            "qty": q,
                            "price": bid,
                            "fee": fee(bid, q),
                        }
                    )
            coverage["rejected_signals"] += position.fills == previous_fills
            pending = None
        equity = position.cash + position.quantity * bid
        peak = max(peak, equity)
        max_drawdown = max(max_drawdown, peak - equity)
    if settlement is not None:
        position.cash += position.quantity * settlement
        position.quantity = 0
        peak = max(peak, position.cash)
        max_drawdown = max(max_drawdown, peak - position.cash)
    return {
        "cash": position.cash,
        "open_quantity": position.quantity,
        "fills": position.fills,
        "max_marked_drawdown": max_drawdown,
        "realized_pnl": position.cash - budget if position.quantity == 0 else None,
        "ledger": ledger,
        "coverage": coverage,
        "assumptions": {
            "latency_seconds": latency_seconds,
            "max_quote_age": max_quote_age,
            "slippage_per_contract": slippage,
            "fees": "configured Kalshi taker approximation",
        },
        "note": "Hypothetical IOC top-of-book fills; no queue priority or live order guarantee.",
    }
