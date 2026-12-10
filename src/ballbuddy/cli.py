import argparse, asyncio, json, pickle
from pathlib import Path
from .providers import Recorder, Odds, CBBD, NBA, Kalshi, record_ws
from .data import (
    Game,
    Event,
    nba_games,
    ncaa_games,
    nba_events,
    ncaa_events,
    save_jsonl,
    read_jsonl,
)
from .research import train, fit_live
from .models import price
from .demo import demo_games


def leagues(s):
    return ["nba", "ncaa"] if s == "both" else [s]


def dump(obj):
    print(json.dumps(obj, indent=2, default=str))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--league", choices=["nba", "ncaa", "both"], default="nba")
    p.add_argument(
        "--venue",
        choices=["kalshi", "sportsbook", "draftkings", "both"],
        default="both",
    )
    p.add_argument("--root", default="data")
    sub = p.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("collect-games")
    a.add_argument("--nba-season", default="2025-26")
    a.add_argument("--ncaa-season", type=int, default=2026)
    a = sub.add_parser("collect-odds")
    a.add_argument("--date")
    a.add_argument("--markets", default="h2h,spreads,totals")
    a = sub.add_parser("collect-plays")
    a.add_argument("--game", required=True)
    a.add_argument("--home-id")
    a.add_argument("--historical", action="store_true")
    a = sub.add_parser("replay")
    a.add_argument("--quotes", required=True)
    a.add_argument("--latency", type=float, default=0)
    a.add_argument("--settlement", type=int, choices=[0, 1])
    a = sub.add_parser("nba-scoreboard")
    a = sub.add_parser("kalshi-markets")
    a.add_argument("--series", required=True)
    a.add_argument("--historical", action="store_true")
    a = sub.add_parser("kalshi-book")
    a.add_argument("--ticker", required=True)
    a = sub.add_parser("kalshi-trades")
    a.add_argument("--ticker", required=True)
    a.add_argument("--historical", action="store_true")
    a = sub.add_parser("kalshi-ws")
    a.add_argument("--ticker", nargs="+", required=True)
    a.add_argument("--seconds", type=int, default=60)
    sub.add_parser("kalshi-cutoff")
    a = sub.add_parser("kalshi-candles")
    a.add_argument("--ticker", required=True)
    a.add_argument("--start-ts", type=int, required=True)
    a.add_argument("--end-ts", type=int, required=True)
    a.add_argument("--period", type=int, choices=[1, 60, 1440], default=1)
    p.add_argument(
        "--cloud-capture",
        action="store_true",
        help="archive Kalshi read-only captures directly to R2/D1",
    )
    a = sub.add_parser("poll-plays")
    a.add_argument("--game", required=True)
    a.add_argument("--interval", type=float, default=15)
    a.add_argument("--count", type=int, default=10)
    for name in ("train", "train-live", "demo"):
        a = sub.add_parser(name)
        a.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
        a.add_argument(
            "--backend",
            choices=["xgb", "catboost", "ensemble", "baseline"],
            default="xgb",
        )
        if name == "train-live":
            a.add_argument(
                "--regime", choices=["none", "hmm", "continuous"], default="none"
            )
    a = sub.add_parser("predict-live")
    a.add_argument("--game", required=True)
    a.add_argument("--regime", choices=["none", "hmm", "continuous"], default="none")
    a.add_argument("--home", required=True)
    a.add_argument("--away", required=True)
    a.add_argument("--spread", type=float, default=0)
    a.add_argument("--total", type=float)
    a.add_argument("--home-total", type=float)
    a.add_argument("--away-total", type=float)
    a = sub.add_parser("monitor")
    a.add_argument("--config", required=True)
    a.add_argument("--interval", type=float, default=15)
    a.add_argument("--count", type=int, default=10)
    a = sub.add_parser("walkforward")
    a.add_argument("--folds", type=int, default=4)
    a.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    a.add_argument(
        "--backend", choices=["xgb", "catboost", "ensemble", "baseline"], default="xgb"
    )
    a = sub.add_parser("markout")
    a.add_argument("--quotes", nargs="+", required=True)
    a.add_argument("--horizon", type=int, default=30)
    a.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    a.add_argument(
        "--backend", choices=["xgb", "catboost", "ensemble", "baseline"], default="xgb"
    )
    a = sub.add_parser("simulate-possessions")
    a.add_argument("--game", required=True)
    a.add_argument("--seconds", type=float)
    a.add_argument("--total", type=float, default=220.5)
    a.add_argument("--spread", type=float, default=0)
    a = sub.add_parser("predict")
    a.add_argument("--home", required=True)
    a.add_argument("--away", required=True)
    a.add_argument("--spread", type=float, default=0)
    a.add_argument("--total", type=float)
    a.add_argument("--home-total", type=float)
    a.add_argument("--away-total", type=float)
    args = p.parse_args()
    root = Path(args.root)
    r = Recorder(root / "raw")
    ls = leagues(args.league)
    if args.cmd.startswith("kalshi-") and args.venue not in ("kalshi", "both"):
        p.error("Kalshi disabled by venue")
    if args.cmd == "collect-odds":
        if args.date:
            p.error(
                "historical odds require ballbuddy-ingest plan/apply and explicit budget approval"
            )
        if args.venue == "kalshi":
            p.error("sportsbook collection disabled by venue")
        from .markets.quotes import normalize_odds
        from .providers import utcnow

        for league in ls:
            payload = Odds(r).odds(
                league,
                args.date,
                args.markets,
                "draftkings" if args.venue == "draftkings" else None,
            )
            quotes = list(normalize_odds(payload, league, utcnow()))
            path = root / league / "quotes" / (utcnow().replace(":", "-") + ".jsonl")
            save_jsonl(path, quotes)
            dump({"league": league, "quotes": len(quotes), "path": str(path)})
    elif args.cmd == "collect-games":
        for league in ls:
            g = (
                nba_games(NBA(r).games(args.nba_season))
                if league == "nba"
                else ncaa_games(CBBD(r).games(args.ncaa_season))
            )
            # Preserve other seasons, replace matching IDs.
            path = root / league / "games.jsonl"
            merged = (
                {x.game_id: x for x in read_jsonl(path, Game)} if path.exists() else {}
            )
            merged.update({x.game_id: x for x in g})
            save_jsonl(path, merged.values())
            dump({"league": league, "games": len(g), "total": len(merged)})
    elif args.cmd == "collect-plays":
        if len(ls) != 1:
            p.error("select a single league for game ID")
        league = ls[0]
        if league == "nba":
            if not args.home_id:
                p.error("NBA requires --home-id")
            payload = (
                {
                    "game": {
                        "gameId": args.game,
                        "actions": NBA(r).historical_plays(args.game),
                    }
                }
                if args.historical
                else NBA(r).plays(args.game)
            )
            events = nba_events(payload, args.home_id)
        else:
            events = ncaa_events(CBBD(r).plays(args.game))
        save_jsonl(root / league / "events" / (args.game + ".jsonl"), events)
        dump({"events": len(events)})
    elif args.cmd == "poll-plays":
        import time

        if len(ls) != 1:
            p.error("select a single league")
        if args.interval < 5 or not 1 <= args.count <= 10000:
            p.error("interval >=5 and count 1..10000")
        provider = NBA(r) if ls[0] == "nba" else CBBD(r)
        for i in range(args.count):
            provider.plays(args.game)
            if i + 1 < args.count:
                time.sleep(args.interval)
    elif args.cmd == "replay":
        from .markets.replay import replay

        if args.venue not in ("kalshi", "both"):
            p.error("replay needs Kalshi venue")
        dump(
            replay(
                read_jsonl(args.quotes),
                latency_seconds=args.latency,
                settlement=args.settlement,
            )
        )
    elif args.cmd == "nba-scoreboard":
        dump(NBA(r).scoreboard())
    elif args.cmd.startswith("kalshi-"):
        if args.cloud_capture:
            from .ingestion.storage import CloudflareStore
            from .markets.archive import MarketArchive

            store = CloudflareStore()
            # Fail before reaching the provider if the catalog has not been migrated.
            store.d1.query("SELECT sha FROM market_captures LIMIT 0")
            r = MarketArchive(store)
        try:
            kalshi = Kalshi(r)
            if args.cmd == "kalshi-markets":
                dump(list(kalshi.markets(args.series, historical=args.historical)))
            elif args.cmd == "kalshi-book":
                dump(kalshi.book(args.ticker))
            elif args.cmd == "kalshi-trades":
                dump(list(kalshi.trades(args.ticker, args.historical)))
            elif args.cmd == "kalshi-cutoff":
                dump(kalshi.historical_cutoff())
            elif args.cmd == "kalshi-candles":
                dump(
                    kalshi.historical_candles(
                        args.ticker, args.start_ts, args.end_ts, args.period
                    )
                )
            else:
                asyncio.run(record_ws(r, args.ticker, args.seconds))
        finally:
            if args.cloud_capture:
                r.flush()
    elif args.cmd in ("train", "train-live", "demo"):
        for league in ls:
            path = root / league
            path.mkdir(parents=True, exist_ok=True)
            if args.cmd == "demo":
                games = demo_games(league)
                save_jsonl(path / "demo_games.jsonl", games)
            else:
                games = list(read_jsonl(path / "games.jsonl", Game))
            if args.cmd == "train-live":
                ev = {
                    f.stem: list(read_jsonl(f, Event))
                    for f in (path / "events").glob("*.jsonl")
                }
                bundle = fit_live(games, ev, args.device, args.backend, args.regime)
            else:
                bundle = train(games, args.device, args.backend)
            name = (
                "demo.pkl"
                if args.cmd == "demo"
                else "live_" + args.regime + ".pkl"
                if args.cmd == "train-live"
                else "pregame.pkl"
            )
            with (path / name).open("wb") as f:
                pickle.dump(bundle, f)
            dump(
                {
                    "league": league,
                    "artifact": str(path / name),
                    "metrics": bundle["metrics"],
                }
            )
            if args.cmd == "demo":
                g = games[-1]
                prior = bundle["ratings"].features(g)
                dump(
                    price(
                        bundle["model"].simulate(prior),
                        total=220 if league == "nba" else 145,
                    )
                )
    elif args.cmd == "monitor":
        from .monitor import monitor

        config = json.loads(Path(args.config).read_text())
        monitor(
            [g for g in config if g["league"] in ls], root, args.interval, args.count
        )
    elif args.cmd == "walkforward":
        from .walkforward import walkforward

        for league in ls:
            dump(
                {
                    "league": league,
                    "folds": walkforward(
                        list(read_jsonl(root / league / "games.jsonl", Game)),
                        args.device,
                        args.backend,
                        args.folds,
                    ),
                }
            )
    elif args.cmd == "markout":
        from .markets.markout import train_markout

        z = train_markout(
            [list(read_jsonl(f)) for f in args.quotes],
            args.device,
            "xgb" if args.backend == "ensemble" else args.backend,
            args.horizon,
        )
        dump(z["metrics"])
    elif args.cmd == "simulate-possessions":
        from .possession import parse_events, PossessionSimulator

        if len(ls) != 1:
            p.error("select single league")
        events = list(
            read_jsonl(root / ls[0] / "events" / (args.game + ".jsonl"), Event)
        )
        last = events[-1]
        simulator = PossessionSimulator().fit(parse_events(events))
        seconds = args.seconds if args.seconds is not None else last.remaining
        dump(
            price(
                simulator.simulate(seconds, current=(last.home_score, last.away_score)),
                args.spread,
                args.total,
            )
        )
    elif args.cmd in ("predict", "predict-live"):
        if len(ls) != 1:
            p.error("select single league")
        league = ls[0]
        with (root / league / "pregame.pkl").open("rb") as f:
            b = pickle.load(f)
        g = Game(league, "future", "", args.home, args.away, 0, 0)
        x = b["ratings"].features(g)
        if args.cmd == "predict-live":
            import numpy as np
            from .data import live_rows

            with (root / league / ("live_" + args.regime + ".pkl")).open("rb") as f:
                live = pickle.load(f)
            events = list(
                read_jsonl(root / league / "events" / (args.game + ".jsonl"), Event)
            )
            rows = live_rows(events, league, x)
            e, f, o = rows[-1]
            if live["regime"] is not None:
                f = np.r_[f, live["regime"].filter([o for e, f, o in rows])[-1]]
            scores = live["model"].simulate(f, current=(e.home_score, e.away_score))
        else:
            scores = b["model"].simulate(x)
        dump(
            price(
                scores,
                args.spread,
                args.total
                if args.total is not None
                else (220 if league == "nba" else 145),
                args.home_total,
                args.away_total,
            )
        )


if __name__ == "__main__":
    main()
