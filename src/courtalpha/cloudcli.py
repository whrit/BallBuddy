import argparse,json,pickle,time
from pathlib import Path
from .cloud import Store,D1,work_once,parquet_bytes
from .data import read_jsonl
def main():
    p=argparse.ArgumentParser(prog="courtalpha-cloud");s=p.add_subparsers(dest="cmd",required=True)
    s.add_parser("init");a=s.add_parser("archive");a.add_argument("--root",default="data/raw")
    a=s.add_parser("upload");a.add_argument("file");a.add_argument("--kind",default="dataset");a.add_argument("--league",choices=["nba","ncaa"])
    a=s.add_parser("query");a.add_argument("sha");a.add_argument("--sql",default="SELECT * FROM dataset LIMIT 20")
    a=s.add_parser("parquet");a.add_argument("file");a.add_argument("--league",choices=["nba","ncaa"])
    a=s.add_parser("submit");a.add_argument("--league",choices=["nba","ncaa"],required=True);a.add_argument("--dataset",required=True);a.add_argument("--events");a.add_argument("--backend",choices=["xgb","catboost","ensemble","baseline"],default="xgb");a.add_argument("--device",choices=["auto","cpu","cuda"],default="auto");a.add_argument("--regime",choices=["pregame","none","hmm","continuous","walkforward"],default="pregame")
    a=s.add_parser("worker");a.add_argument("--once",action="store_true");a.add_argument("--poll",type=int,default=15)
    s.add_parser("jobs")
    a=s.add_parser("register-prediction");a.add_argument("file");a.add_argument("--league",required=True,choices=["nba","ncaa"]);a.add_argument("--game",required=True);a.add_argument("--model-sha",required=True)
    a=s.add_parser("download");a.add_argument("sha");a.add_argument("file")
    a=s.add_parser("pack-events");a.add_argument("directory");a.add_argument("file")
    args=p.parse_args()
    if args.cmd=="pack-events":
        Path(args.file).write_text(json.dumps({f.stem:list(read_jsonl(f)) for f in Path(args.directory).glob("*.jsonl")}));return
    if args.cmd=="init":D1().init();return
    store=Store()
    if args.cmd=="archive":obj=store.archive(args.root)
    elif args.cmd=="upload":obj={"sha":store.put(Path(args.file).read_bytes(),args.kind,args.league)}
    elif args.cmd=="query":
        from .analytics import query_parquet
        obj=query_parquet(store,args.sha,args.sql)
    elif args.cmd=="parquet":obj={"sha":store.put(parquet_bytes(list(read_jsonl(args.file))),"parquet",args.league)}
    elif args.cmd=="submit":
        if args.regime not in ("pregame","walkforward") and not args.events:p.error("live training needs event dataset SHA")
        obj={"job":store.d1.enqueue(args.league,args.backend,args.device,args.regime,args.dataset,args.events)}
    elif args.cmd=="register-prediction":
        import uuid
        from .providers import utcnow
        data=json.loads(Path(args.file).read_text());store.d1.artifact(args.model_sha);id=uuid.uuid4().hex
        store.d1.query("INSERT INTO predictions VALUES (?,?,?,?,?,?)",(id,args.league,args.game,utcnow(),args.model_sha,json.dumps(data)));obj={"id":id}
    elif args.cmd=="jobs":obj=store.d1.query("SELECT * FROM jobs ORDER BY created_at DESC LIMIT 100")
    elif args.cmd=="download":Path(args.file).write_bytes(store.get(args.sha));obj={"file":args.file}
    elif args.cmd=="worker":
        from .compute import worker
        store.d1.init();worker(store,args.once,args.poll);return
    print(json.dumps(obj,indent=2,default=str))
if __name__=="__main__":main()
