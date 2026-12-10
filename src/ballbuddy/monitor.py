"""Live multi-game prediction capture, no execution; configured IDs and trained models."""

import json, pickle, time
from pathlib import Path
from dataclasses import asdict
import numpy as np
from .providers import NBA, CBBD, Recorder, utcnow
from .data import Game, nba_events, ncaa_events, live_rows, save_jsonl
from .models import price


def monitor(config, root="data", interval=15, count=10):
    if interval < 5 or not 1 <= count <= 10000:
        raise ValueError("poll bounds")
    root = Path(root)
    rec = Recorder(root / "raw")
    providers = {}
    models = {}
    for game in config:
        lg = game["league"]
        regime = game.get("regime", "none")
        if lg not in ("nba", "ncaa") or regime not in ("none", "hmm", "continuous"):
            raise ValueError("config")
        if lg not in providers:
            providers[lg] = NBA(rec) if lg == "nba" else CBBD(rec)
        key = (lg, regime)
        if key not in models:
            with (root / lg / "pregame.pkl").open("rb") as f:
                pre = pickle.load(f)
            with (root / lg / ("live_" + regime + ".pkl")).open("rb") as f:
                live = pickle.load(f)
            models[key] = (pre, live)
    for iteration in range(count):
        for g in config:
            try:
                lg = g["league"]
                gid = str(g["game_id"])
                regime = g.get("regime", "none")
                provider = providers[lg]
                raw = provider.plays(gid)
                events = nba_events(raw, g["home"]) if lg == "nba" else ncaa_events(raw)
                if not events:
                    continue
                save_jsonl(root / lg / "events" / (gid + ".jsonl"), events)
                pre, live = models[(lg, regime)]
                prior = pre["ratings"].features(
                    Game(
                        lg,
                        gid,
                        g.get("start", ""),
                        str(g["home"]),
                        str(g["away"]),
                        0,
                        0,
                        g.get("neutral", False),
                    )
                )
                rows = live_rows(events, lg, prior)
                e, f, o = rows[-1]
                states = None
                if live["regime"] is not None:
                    states = live["regime"].filter([o for e, f, o in rows])[-1]
                    f = np.r_[f, states]
                scores = live["model"].simulate(f, current=(e.home_score, e.away_score))
                forecast = price(
                    scores,
                    g.get("spread", 0),
                    g.get("total", 220.5 if lg == "nba" else 145.5),
                )
                rec.write(
                    "predictions",
                    lg,
                    {
                        "game_id": gid,
                        "sequence": e.sequence,
                        "clock": e.remaining,
                        "current": [e.home_score, e.away_score],
                        "regime": regime,
                        "state": states.tolist() if states is not None else None,
                        "forecast": forecast,
                    },
                )
            except Exception as ex:
                rec.write(
                    "predictions",
                    "error",
                    {"game_id": g["game_id"], "error": type(ex).__name__},
                )
        if iteration + 1 < count:
            time.sleep(interval)
