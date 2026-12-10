"""Provider adapters. Raw snapshots preserve receipt timestamps and revisions."""

import os, json, time, base64, asyncio
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlsplit
import httpx

SPORTS = {"nba": "basketball_nba", "ncaa": "basketball_ncaab"}


def utcnow():
    return datetime.now(timezone.utc).isoformat()


def required(name):
    value = os.getenv(name)
    if not value:
        raise RuntimeError(f"Set {name} first")
    return value


class Recorder:
    def __init__(self, root="data/raw"):
        self.root = Path(root)

    def write(self, source, kind, payload, **meta):
        now = utcnow()
        p = self.root / source / (now[:10] + ".jsonl")
        p.parent.mkdir(parents=True, exist_ok=True)
        row = dict(
            received_at=now, source=source, kind=kind, meta=meta, payload=payload
        )
        with p.open("a") as f:
            f.write(json.dumps(row, default=str, separators=(",", ":")) + "\n")
        return row


class REST:
    def __init__(self, base, recorder, source, headers=None):
        self.client = httpx.Client(
            base_url=base.rstrip("/") + "/", headers=headers, timeout=30
        )
        self.recorder, self.source = recorder, source

    def get(self, path, params=None):
        for attempt in range(4):
            try:
                r = self.client.get(path.lstrip("/"), params=params)
            except (httpx.TimeoutException, httpx.NetworkError):
                if attempt == 3:
                    raise
                time.sleep(2**attempt)
                continue
            if (r.status_code == 429 or r.status_code >= 500) and attempt < 3:
                retry = r.headers.get("Retry-After", "")
                time.sleep(min(60, float(retry) if retry.isdigit() else 2**attempt))
                continue
            # Avoid including API keys in exception URLs.
            if r.is_error:
                raise RuntimeError(f"{self.source}: HTTP {r.status_code} on {path}")
            payload = r.json()
            self.recorder.write(
                self.source,
                path,
                payload,
                quota={
                    k: v for k, v in r.headers.items() if k.startswith("x-requests-")
                },
            )
            return payload


class Odds(REST):
    def __init__(self, recorder):
        super().__init__("https://api.the-odds-api.com/v4", recorder, "odds")
        self.key = required("ODDS_API_KEY")

    def odds(self, league, date=None, markets="h2h,spreads,totals", bookmakers=None):
        prefix = "historical/" if date else ""
        p = {
            "apiKey": self.key,
            "regions": "us",
            "markets": markets,
            "oddsFormat": "decimal",
            "dateFormat": "iso",
        }
        if bookmakers:
            p["bookmakers"] = bookmakers
        if date:
            p["date"] = date
        return self.get(f"{prefix}sports/{SPORTS[league]}/odds", p)

    def scores(self, league):
        return self.get(
            f"sports/{SPORTS[league]}/scores", {"apiKey": self.key, "daysFrom": 1}
        )


class CBBD(REST):
    def __init__(self, recorder):
        super().__init__(
            "https://api.collegebasketballdata.com",
            recorder,
            "cbbd",
            {"Authorization": "Bearer " + required("CBBD_API_KEY")},
        )

    def games(self, season):
        return self.get("games", {"season": season})

    def plays(self, game):
        return self.get(f"plays/game/{int(game)}")

    def lines(self, season):
        return self.get("lines", {"season": season})


class NBA:
    def __init__(self, recorder):
        self.recorder = recorder

    def scoreboard(self):
        from nba_api.live.nba.endpoints import scoreboard

        obj = scoreboard.ScoreBoard().get_dict()
        self.recorder.write("nba", "scoreboard", obj)
        return obj

    def plays(self, game):
        from nba_api.live.nba.endpoints import playbyplay

        obj = playbyplay.PlayByPlay(game_id=game).get_dict()
        self.recorder.write("nba", "plays", obj)
        return obj

    def games(self, season):
        from nba_api.stats.endpoints import leaguegamefinder

        obj = (
            leaguegamefinder.LeagueGameFinder(
                league_id_nullable="00", season_nullable=season
            )
            .get_data_frames()[0]
            .to_dict("records")
        )
        self.recorder.write("nba", "games", obj)
        return obj

    def historical_plays(self, game):
        from nba_api.stats.endpoints import playbyplayv3

        obj = (
            playbyplayv3.PlayByPlayV3(game_id=game)
            .play_by_play.get_data_frame()
            .to_dict("records")
        )
        self.recorder.write("nba", "historical_plays", obj)
        return obj


class Kalshi(REST):
    def __init__(self, recorder):
        super().__init__(
            os.getenv("KALSHI_REST", "https://external-api.kalshi.com/trade-api/v2"),
            recorder,
            "kalshi",
        )

    def markets(self, series, status="open", *, historical=False):
        cursor = None
        while True:
            params = {"series_ticker": series, "limit": 1000}
            if status and not historical:
                params["status"] = status
            if cursor:
                params["cursor"] = cursor
            result = self.get("historical/markets" if historical else "markets", params)
            yield from result.get("markets", [])
            cursor = result.get("cursor")
            if not cursor:
                break

    def book(self, ticker):
        return self.get(f"markets/{ticker}/orderbook")

    def historical_cutoff(self):
        return self.get("historical/cutoff")

    def historical_candles(self, ticker, start, end, period):
        import re

        if (
            not re.fullmatch(r"[A-Z0-9_-]+", ticker)
            or period not in (1, 60, 1440)
            or end < start
            or end - start > period * 60 * 5000
        ):
            raise ValueError("invalid ticker, range or candlestick interval")
        return self.get(
            f"historical/markets/{ticker}/candlesticks",
            dict(start_ts=start, end_ts=end, period_interval=period),
        )

    def trades(self, ticker, historical=False):
        cursor = None
        while True:
            p = {"ticker": ticker, "limit": 1000}
            if cursor:
                p["cursor"] = cursor
            result = self.get(
                "historical/trades" if historical else "markets/trades", p
            )
            yield from result.get("trades", [])
            cursor = result.get("cursor")
            if not cursor:
                break


def kalshi_headers(method, path):
    from cryptography.hazmat.primitives import serialization, hashes
    from cryptography.hazmat.primitives.asymmetric import padding

    key = serialization.load_pem_private_key(
        Path(required("KALSHI_PRIVATE_KEY_PATH")).read_bytes(), password=None
    )
    ts = str(int(time.time() * 1000))
    signature = key.sign(
        (ts + method.upper() + path.split("?")[0]).encode(),
        padding.PSS(
            mgf=padding.MGF1(hashes.SHA256()), salt_length=padding.PSS.DIGEST_LENGTH
        ),
        hashes.SHA256(),
    )
    return {
        "KALSHI-ACCESS-KEY": required("KALSHI_API_KEY_ID"),
        "KALSHI-ACCESS-TIMESTAMP": ts,
        "KALSHI-ACCESS-SIGNATURE": base64.b64encode(signature).decode(),
    }


async def record_ws(recorder, tickers, seconds=60):
    from websockets.asyncio.client import connect

    url = os.getenv("KALSHI_WS", "wss://external-api-ws.kalshi.com/trade-api/ws/v2")
    deadline = time.monotonic() + seconds
    from .markets.orderbook import Books, Gap

    delay = 1
    while time.monotonic() < deadline:
        try:
            async with connect(
                url,
                additional_headers=kalshi_headers("GET", urlsplit(url).path),
                open_timeout=10,
            ) as ws:
                await ws.send(
                    json.dumps(
                        {
                            "id": 1,
                            "cmd": "subscribe",
                            "params": {
                                "channels": ["orderbook_delta", "trade"],
                                "market_tickers": tickers,
                            },
                        }
                    )
                )
                recorder.write("kalshi", "connection", {"tickers": tickers})
                books = Books()
                delay = 1
                while time.monotonic() < deadline:
                    try:
                        msg = await asyncio.wait_for(
                            ws.recv(),
                            timeout=min(15, max(0.01, deadline - time.monotonic())),
                        )
                    except asyncio.TimeoutError:
                        continue
                    decoded = json.loads(msg)
                    row = recorder.write("kalshi", "ws", decoded)
                    books.apply(decoded, row["received_at"])
                    ticker = decoded.get("msg", {}).get("market_ticker")
                    if ticker:
                        quote = books.quote(ticker)
                        if quote:
                            recorder.write("kalshi", "quote", quote)
        except (OSError, TimeoutError, Gap) as err:
            recorder.write("kalshi", "disconnect", {"error": type(err).__name__})
            await asyncio.sleep(min(delay, max(0, deadline - time.monotonic())))
            delay = min(30, delay * 2)
