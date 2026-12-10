"""Single-contract replay, with optional delayed execution and settlement."""
from dataclasses import dataclass
from datetime import datetime
from .market import fee
@dataclass
class PaperPosition:
    quantity:int=0
    cash:float=0.
    fills:int=0

def replay(rows,threshold=.05,quantity=10,budget=100.,latency_seconds=0.,settlement=None):
    if threshold<=0 or quantity<=0 or budget<=0 or latency_seconds<0:raise ValueError("invalid controls")
    if settlement not in (None,0,1):raise ValueError("settlement must be binary")
    position=PaperPosition(cash=budget);last=None;ledger=[];pending=None
    peak=budget;max_drawdown=0.
    for r in rows:
        t=datetime.fromisoformat(r["received_at"].replace("Z","+00:00"))
        if t.tzinfo is None or (last is not None and t<=last):raise ValueError("timestamps must strictly increase and be timezone-aware")
        last=t
        p,ask,bid=float(r["probability"]),float(r["ask"]),float(r["bid"])
        if not 0<=p<=1 or not 0<bid<=ask<1:raise ValueError("bad quote")
        if pending is None:
            if position.quantity==0 and p-ask>threshold:pending=(t,"buy",p)
            elif position.quantity>0 and bid-p>threshold:pending=(t,"sell",p)
        if pending and (t-pending[0]).total_seconds()>=latency_seconds:
            _,side,signal=pending
            if side=="buy":
                q=min(quantity,int(r["ask_depth"]))
                while q>0 and q*ask+fee(ask,q)>position.cash:q-=1
                if q>0 and signal>ask+fee(ask,q)/q+threshold:
                    cost=q*ask+fee(ask,q);position.cash-=cost;position.quantity=q;position.fills+=1
                    ledger.append({"time":r["received_at"],"side":"buy","qty":q,"price":ask,"fee":fee(ask,q)})
            else:
                q=min(position.quantity,int(r["bid_depth"]))
                if q>0 and q*bid-fee(bid,q)>q*signal:
                    position.cash+=q*bid-fee(bid,q);position.quantity-=q;position.fills+=1
                    ledger.append({"time":r["received_at"],"side":"sell","qty":q,"price":bid,"fee":fee(bid,q)})
            pending=None
        equity=position.cash+position.quantity*bid
        peak=max(peak,equity);max_drawdown=max(max_drawdown,peak-equity)
    if settlement is not None:
        position.cash+=position.quantity*settlement;position.quantity=0
        peak=max(peak,position.cash);max_drawdown=max(max_drawdown,peak-position.cash)
    return {"cash":position.cash,"open_quantity":position.quantity,"fills":position.fills,"max_marked_drawdown":max_drawdown,"realized_pnl":position.cash-budget if position.quantity==0 else None,"ledger":ledger,"note":"Hypothetical IOC top-of-book fills; no queue priority or live order guarantee."}
