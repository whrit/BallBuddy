"""Explicit approved identity and settlement mapping; never guess based on fuzzy names."""

from dataclasses import dataclass
from datetime import datetime


@dataclass(frozen=True)
class Mapping:
    league: str
    game_id: str
    odds_event_id: str
    ticker: str
    market: str
    outcome: str
    line: float | None
    settlement: str
    approved: bool = False


def match(mapping, quote, contract):
    if not mapping.approved:
        raise ValueError("mapping needs operator approval")
    if (
        quote["league"],
        quote["event_id"],
        quote["market"],
        quote["outcome"],
        quote.get("line"),
    ) != (
        mapping.league,
        mapping.odds_event_id,
        mapping.market,
        mapping.outcome,
        mapping.line,
    ):
        raise ValueError("sportsbook mismatch")
    if (
        contract.get("ticker") != mapping.ticker
        or contract.get("settlement") != mapping.settlement
    ):
        raise ValueError("contract mismatch")
    if mapping.settlement != "binary_identical":
        raise ValueError("push/cancellation rules require separate model")
    return True


def candidates(games, events, aliases, hours=8):
    """Propose, never approve, joins by provider ID aliases and scheduled UTC start.
    NBA legacy date-only historical results are not adequate for exact live joins.
    """
    out = []
    for g in games:
        try:
            t = datetime.fromisoformat(g["start"].replace("Z", "+00:00"))
        except (KeyError, ValueError):
            continue
        if t.tzinfo is None:
            continue
        for e in events:
            if g["league"] != e["league"]:
                continue
            if (
                aliases.get(e["home"]) != g["home"]
                or aliases.get(e["away"]) != g["away"]
            ):
                continue
            u = datetime.fromisoformat(e["start"].replace("Z", "+00:00"))
            if u.tzinfo is None:
                continue
            dt = abs((t - u).total_seconds())
            if dt <= hours * 3600:
                out.append(
                    {
                        "game_id": g["game_id"],
                        "event_id": e["event_id"],
                        "offset_seconds": dt,
                        "approved": False,
                    }
                )
    return sorted(out, key=lambda r: r["offset_seconds"])


import re, unicodedata, hashlib, json
from collections import Counter


def namekey(s):
    return re.sub(
        r"[^a-z0-9]",
        "",
        unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode().lower(),
    )


def instant(s):
    t = datetime.fromisoformat(s.replace("Z", "+00:00"))
    if t.tzinfo is None:
        raise ValueError("timezone missing")
    return t


def rule_hash(m):
    return hashlib.sha256(
        json.dumps(
            [m.get("rules_primary", ""), m.get("rules_secondary", "")],
            separators=(",", ":"),
            ensure_ascii=False,
        ).encode()
    ).hexdigest()


def automatic(games, events, contracts, approved_rules, aliases=None, tolerance=1800):
    """Exact normalized schedule join, then exact typed market join.
    Inputs documented in MATCHING.md. Unknown or conflicting evidence is quarantined.
    """
    aliases = aliases or {}

    def key(league, name):
        n = namekey(name)
        return aliases.get(league, {}).get(n, n)

    def identity(x):
        return (x["league"], key(x["league"], x["home"]), key(x["league"], x["away"]))

    def nearby(a, b):
        return (
            abs((instant(a["start"]) - instant(b["start"])).total_seconds())
            <= tolerance
        )

    pairs = []
    rejected = []
    for g in games:
        hits = [e for e in events if identity(e) == identity(g) and nearby(g, e)]
        if len(hits) != 1:
            rejected.append(
                {"game": g["game_id"], "reason": "schedule ambiguous or missing"}
            )
            continue
        pairs.append((g, hits[0]))
    counts = Counter(e["event_id"] for g, e in pairs)
    matches = []
    for c in contracts:
        hits = [
            (g, e)
            for g, e in pairs
            if counts[e["event_id"]] == 1
            and identity(c) == identity(g)
            and nearby(c, g)
        ]
        if (
            len(hits) != 1
            or c.get("market") not in ("h2h", "spreads", "totals")
            or approved_rules.get(rule_hash(c)) != "binary_identical"
        ):
            rejected.append(
                {"ticker": c["ticker"], "reason": "identity or settlement not verified"}
            )
            continue
        g, e = hits[0]
        market = c["market"]
        line = c.get("line")
        outcome = c["outcome"]
        if (
            market == "h2h"
            and (line is not None or outcome not in ("home", "away"))
            or market != "h2h"
            and (
                not isinstance(line, (float, int))
                or line % 1 != 0.5
                or outcome
                not in (("home", "away") if market == "spreads" else ("over", "under"))
            )
        ):
            rejected.append(
                {"ticker": c["ticker"], "reason": "unsupported line/outcome"}
            )
            continue
        # Odds event's offered market must match the exact outcome and line.
        if not any(
            q["market"] == market and q["outcome"] == outcome and q.get("line") == line
            for q in e.get("offers", [])
        ):
            rejected.append(
                {"ticker": c["ticker"], "reason": "no identical sportsbook offer"}
            )
            continue
        matches.append(
            {
                **Mapping(
                    g["league"],
                    g["game_id"],
                    e["event_id"],
                    c["ticker"],
                    market,
                    outcome,
                    line,
                    "binary_identical",
                    True,
                ).__dict__,
                "rule_hash": rule_hash(c),
                "start": g["start"],
            }
        )
    counts = Counter(m["ticker"] for m in matches)
    return {
        "matches": [m for m in matches if counts[m["ticker"]] == 1],
        "quarantine": rejected
        + [
            {"ticker": k, "reason": "duplicate ticker"}
            for k, v in counts.items()
            if v > 1
        ],
    }


def odds_events(payload, league):
    for e in payload:
        offers = []
        for b in e.get("bookmakers", []):
            for m in b.get("markets", []):
                for o in m.get("outcomes", []):
                    side = (
                        "home"
                        if o["name"] == e["home_team"]
                        else "away"
                        if o["name"] == e["away_team"]
                        else o["name"].lower()
                    )
                    offers.append(
                        {"market": m["key"], "outcome": side, "line": o.get("point")}
                    )
        yield {
            "league": league,
            "event_id": e["id"],
            "home": e["home_team"],
            "away": e["away_team"],
            "start": e["commence_time"],
            "offers": offers,
        }


def main():
    import argparse
    from pathlib import Path

    p = argparse.ArgumentParser()
    p.add_argument("--games", required=True)
    p.add_argument("--events", required=True)
    p.add_argument("--contracts", required=True)
    p.add_argument("--rules", required=True)
    p.add_argument("--aliases")
    p.add_argument("--output", required=True)
    a = p.parse_args()

    def load(x):
        return json.loads(Path(x).read_text())

    result = automatic(
        load(a.games),
        load(a.events),
        load(a.contracts),
        load(a.rules),
        load(a.aliases) if a.aliases else {},
    )
    Path(a.output).write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
