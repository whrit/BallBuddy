"""Produce fresh forecasts from matched provider games; no orders here."""

import argparse, hashlib, json, pickle, time
from pathlib import Path
import numpy as np
from .providers import NBA, CBBD, Recorder, utcnow
from .data import Game, nba_events, ncaa_events, live_rows
from .models import price
from .matching import instant


def generate(root, mappings, regime):
    rec = Recorder(root / "raw")
    models = {}
    providers = {}
    result = []
    for m in mappings:
        lg = m["league"]
        gid = m["game_id"]
        if not m.get("approved") or m["market"] != "h2h":
            continue
        try:
            if lg not in models:
                pre = (root / lg / "pregame.pkl").read_bytes()
                live = (root / lg / ("live_" + regime + ".pkl")).read_bytes()
                models[lg] = (
                    pickle.loads(pre),
                    pickle.loads(live),
                    hashlib.sha256(pre + live).hexdigest(),
                )
                providers[lg] = NBA(rec) if lg == "nba" else CBBD(rec)
            pre, live, sha = models[lg]
            raw = providers[lg].plays(gid)
            ev = nba_events(raw, m["home"]) if lg == "nba" else ncaa_events(raw)
            if not ev or ev[-1].remaining <= 0 or not ev[-1].observed_at:
                continue
            e = ev[-1]
            instant(e.observed_at)
            prior = pre["ratings"].features(
                Game(lg, gid, m["start"], m["home"], m["away"], 0, 0)
            )
            rows = live_rows(ev, lg, prior)
            _, f, _ = rows[-1]
            if live["regime"] is not None:
                f = np.r_[f, live["regime"].filter([o for _, _, o in rows])[-1]]
            forecast = price(
                live["model"].simulate(f, current=(e.home_score, e.away_score))
            )
            result.append(
                {
                    "league": lg,
                    "game_id": gid,
                    "ticker": m["ticker"],
                    "model_sha": sha,
                    "observed_at": utcnow(),
                    "source_at": e.observed_at,
                    "home_win": forecast["home_win"],
                }
            )
        except Exception as ex:
            rec.write("signals", "error", {"game_id": gid, "type": type(ex).__name__})
    return result


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--mapping", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--root", default="data")
    p.add_argument("--regime", choices=["none", "hmm", "continuous"], default="hmm")
    p.add_argument("--trust-models", action="store_true", required=True)
    p.add_argument("--interval", type=int, default=10)
    p.add_argument("--once", action="store_true")
    a = p.parse_args()
    while True:
        result = generate(
            Path(a.root), json.loads(Path(a.mapping).read_text())["matches"], a.regime
        )
        path = Path(a.output)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(result))
        tmp.replace(path)
        if a.once:
            return
        time.sleep(max(5, a.interval))


if __name__ == "__main__":
    main()
