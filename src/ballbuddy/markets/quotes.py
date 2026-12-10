"""Normalize Odds API data without guessing cross-provider game identifiers."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Quote:
    event_id: str
    league: str
    start: str
    home: str
    away: str
    bookmaker: str
    market: str
    outcome: str
    line: float | None
    decimal: float
    updated_at: str
    received_at: str
    snapshot_at: str


def normalize_odds(payload, league, received_at):
    # historical envelope's timestamp is the original snapshot, not the fetch timestamp.
    snapshot_at = received_at
    if isinstance(payload, dict):
        snapshot_at = payload["timestamp"]
        payload = payload["data"]
    for event in payload:
        for book in event.get("bookmakers", []):
            for market in book.get("markets", []):
                for o in market.get("outcomes", []):
                    if float(o["price"]) <= 1:
                        continue
                    yield Quote(
                        event["id"],
                        league,
                        event["commence_time"],
                        event["home_team"],
                        event["away_team"],
                        book["key"],
                        market["key"],
                        o["name"],
                        o.get("point"),
                        float(o["price"]),
                        market.get("last_update", book.get("last_update", "")),
                        received_at,
                        snapshot_at,
                    )
