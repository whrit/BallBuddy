"""Recurring provider discovery using explicitly reviewed series templates."""

import argparse, json, re, time
from pathlib import Path
from .providers import Odds, Kalshi, NBA, CBBD, Recorder
from .matching import automatic, odds_events, namekey, rule_hash, instant


def schedule_nba(raw):
    for g in raw["scoreboard"]["games"]:
        s = g.get("gameTimeUTC")
        if not s:
            continue

        def name(t):
            return t["teamCity"] + " " + t["teamName"]

        yield {
            "league": "nba",
            "game_id": str(g["gameId"]),
            "home": name(g["homeTeam"]),
            "away": name(g["awayTeam"]),
            "start": s,
            "home_id": str(g["homeTeam"]["teamId"]),
            "away_id": str(g["awayTeam"]["teamId"]),
        }


def schedule_ncaa(raw):
    for g in raw:
        if not g.get("startDate") or not g.get("homeTeam") or not g.get("awayTeam"):
            continue
        yield {
            "league": "ncaa",
            "game_id": str(g["id"]),
            "home": g["homeTeam"],
            "away": g["awayTeam"],
            "start": g["startDate"],
            "home_id": str(g["homeTeamId"]),
            "away_id": str(g["awayTeamId"]),
        }


def contracts_from_catalog(markets, events, template, aliases):
    """Template fields must be validated against actual series fixtures before arm.
    Market event title must expose home/away/date explicitly, rules fullmatch.
    """
    lg = template["league"]
    out = []
    rules = {}
    quarantine = []

    def key(s):
        return aliases.get(lg, {}).get(namekey(s), namekey(s))

    for m in markets:
        try:
            x = re.fullmatch(template["title_regex"], m["title"])
            if not x:
                raise ValueError("title")
            x = x.groupdict()
            if not re.fullmatch(
                template["primary_rules_regex"], m.get("rules_primary", "")
            ) or not re.fullmatch(
                template["secondary_rules_regex"], m.get("rules_secondary", "")
            ):
                raise ValueError("rules")
            # Require explicit ISO date in reviewed market title pattern; no close-time substitution.
            hits = [
                e
                for e in events
                if e["league"] == lg
                and key(e["home"]) == key(x["home"])
                and key(e["away"]) == key(x["away"])
                and instant(e["start"]).date().isoformat() == x["date"]
            ]
            if len(hits) != 1:
                raise ValueError("event identity")
            e = hits[0]
            yes = key(m["yes_sub_title"])
            outcome = (
                "home"
                if yes == key(e["home"])
                else "away"
                if yes == key(e["away"])
                else None
            )
            if outcome is None:
                raise ValueError("outcome")
            c = {
                **{k: e[k] for k in ("league", "home", "away", "start")},
                "ticker": m["ticker"],
                "market": "h2h",
                "outcome": outcome,
                "line": None,
                "rules_primary": m.get("rules_primary", ""),
                "rules_secondary": m.get("rules_secondary", ""),
            }
            rules[rule_hash(c)] = "binary_identical"
            out.append(c)
        except (KeyError, ValueError, TypeError):
            quarantine.append(
                {
                    "ticker": m.get("ticker"),
                    "reason": "unsupported series template or ambiguous event",
                }
            )
    return out, rules, quarantine


def discover(c, root):
    rec = Recorder(root / "raw")
    odds = Odds(rec)
    kalshi = Kalshi(rec)
    games = []
    events = []
    contracts = []
    rules = {}
    quarantine = []
    aliases = c.get("aliases", {})
    for lg in c["leagues"]:
        games += list(
            schedule_nba(NBA(rec).scoreboard())
            if lg == "nba"
            else schedule_ncaa(CBBD(rec).games(c["ncaa_season"]))
        )
        events += list(odds_events(odds.odds(lg, bookmakers=c.get("bookmakers")), lg))
    for t in c["series"]:
        ms = list(kalshi.markets(t["series_ticker"]))
        cs, rs, qs = contracts_from_catalog(ms, events, t, aliases)
        contracts += cs
        rules.update(rs)
        quarantine += qs
    result = automatic(games, events, contracts, rules, aliases)
    result["quarantine"] += quarantine
    byid = {g["game_id"]: g for g in games}
    for m in result["matches"]:
        g = byid[m["game_id"]]
        m.update(home=g["home_id"], away=g["away_id"])
    return result


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    p.add_argument("--root", default="data")
    p.add_argument("--output", required=True)
    p.add_argument("--interval", type=int, default=300)
    p.add_argument("--once", action="store_true")
    a = p.parse_args()
    c = json.loads(Path(a.config).read_text())
    root = Path(a.root)
    path = Path(a.output)
    while True:
        result = discover(c, root)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(result, indent=2))
        tmp.replace(path)
        if a.once:
            return
        time.sleep(max(60, a.interval))


if __name__ == "__main__":
    main()
