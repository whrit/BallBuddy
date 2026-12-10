"""Capability-aware cloud training dispatch with atomic queued-job cancellation."""
import argparse,json,os,pickle,time,socket,uuid,threading
from pathlib import Path
from .cloud import Store,work_once
from .data import Game,Event,read_jsonl
from .research import train,fit_live
from .walkforward import walkforward
from .models import cuda_available

def run_task(games,events,device,backend,regime):
    if regime=="pregame": return train(games,device,backend)
    if regime=="walkforward": return {"metrics":walkforward(games,device,backend),"league":games[0].league}
    return fit_live(games,events,device,backend,regime)

def local(args):
    games=list(read_jsonl(args.dataset,Game))
    if not games or any(g.league!=args.league for g in games):raise ValueError("dataset league mismatch")
    events={k:[Event(**e) for e in v] for k,v in json.loads(Path(args.events).read_text()).items()} if args.events else {}
    return pickle.dumps(run_task(games,events,args.device,args.backend,args.regime))

def dispatch(args):
    if args.compute=="local":return local(args)
    try:
        store=Store();store.d1.init()
        dataset=store.put(Path(args.dataset).read_bytes(),"dataset",args.league)
        events=store.put(Path(args.events).read_bytes(),"events",args.league) if args.events else None
    except Exception:
        if args.compute=="remote":raise
        return local(args)
    # Once enqueue is attempted, never silently duplicate the job.
    job=store.d1.enqueue(args.league,args.backend,args.device,args.regime,dataset,events)
    print("Cloud job:",job,flush=True)
    deadline=time.monotonic()+args.wait
    while True:
        row=store.d1.query("SELECT * FROM jobs WHERE id=?",(job,))[0]
        if row["status"]=="complete":return store.get(row["model_sha"])
        if row["status"] in ("failed","cancelled"):
            if args.compute=="auto":return local(args)
            raise RuntimeError(row.get("error") or row["status"])
        if args.compute=="auto" and time.monotonic()>deadline:
            if store.d1.cancel_queued(job):return local(args)
            # Active remote lease: wait, never run duplicate local training.
        time.sleep(5)

def worker(store,once=False,poll=10):
    device="cuda" if cuda_available() else "cpu"
    name=socket.gethostname()+"-"+uuid.uuid4().hex[:8]
    stop=threading.Event()
    def heartbeat():
        while not stop.is_set():
            try:store.d1.heartbeat(name,device)
            except Exception as e:print("heartbeat:",type(e).__name__,flush=True)
            stop.wait(15)
    t=threading.Thread(target=heartbeat,daemon=True);t.start()
    try:
        while True:
            store.d1.heartbeat(name,device)
            try:print(json.dumps(work_once(store,device=device),default=str),flush=True)
            except Exception as e:print("job error:",type(e).__name__,flush=True)
            if once:return
            time.sleep(max(5,poll))
    finally:stop.set();t.join(timeout=2)

def main():
    p=argparse.ArgumentParser();p.add_argument("--dataset",required=True);p.add_argument("--events");p.add_argument("--league",choices=["nba","ncaa"],required=True);p.add_argument("--backend",choices=["xgb","catboost","ensemble","baseline"],default="ensemble");p.add_argument("--device",choices=["auto","cpu","cuda"],default="auto");p.add_argument("--regime",choices=["pregame","none","hmm","continuous","walkforward"],default="pregame");p.add_argument("--compute",choices=["auto","remote","local"],default="auto");p.add_argument("--wait",type=int,default=120);p.add_argument("--output",required=True);a=p.parse_args()
    if a.regime not in ("pregame","walkforward") and not a.events:p.error("events required")
    data=dispatch(a);path=Path(a.output);path.parent.mkdir(parents=True,exist_ok=True);tmp=path.with_name(path.name+".tmp");tmp.write_bytes(data);tmp.replace(path)
if __name__=="__main__":main()
