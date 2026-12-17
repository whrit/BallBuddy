"""BallBuddy local research terminal. No real-money submission via UI."""

import json, os, pickle, sys
from pathlib import Path
import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
from ballbuddy.data import Game, Event, read_jsonl, live_rows
from ballbuddy.models import price
from ballbuddy.possession import parse_events, PossessionSimulator
from ballbuddy.markets.pricing import quote_compare
from ballbuddy.markets.replay import replay

# Streamlit's console entry point adds the app directory, not the checkout.
checkout = str(Path(__file__).resolve().parents[2])
if checkout not in sys.path:
    sys.path.append(checkout)

st.set_page_config(
    page_title="BallBuddy | Basketball research", layout="wide",
    page_icon="🏀", initial_sidebar_state="collapsed",
)
st.html("""
<style>
.block-container { padding-top: 3.4rem; max-width: 83rem; }
[data-testid="stMetric"] {
    border: 1px solid color-mix(in srgb, currentColor 14%, transparent);
    border-radius: .5rem; padding: .85rem 1rem; font-variant-numeric: tabular-nums;
}
.bb-brand { display: flex; align-items: center; gap: .7rem; padding-bottom: .35rem; }
.bb-brand i {
    width: 1.85rem; height: 1.85rem; flex: none; border-radius: .45rem;
    display: grid; place-items: center; color: #fff; background: #24539a;
}
.bb-brand i::before {
    content: ""; width: .95rem; height: .95rem; border: 1px solid; border-radius: 50%;
    background: linear-gradient(currentColor, currentColor) center / 1px 100% no-repeat,
        linear-gradient(currentColor, currentColor) center / 100% 1px no-repeat;
}
.bb-brand strong { font-size: 1.4rem; font-weight: 750; letter-spacing: -.045em; }
.bb-brand span { margin-left: auto; font-size: .8rem; }
@media (max-width: 560px) {
    .block-container { padding-inline: 1rem; }
    .bb-brand span { display: none; }
}
</style>
<div class="bb-brand">
  <i aria-hidden="true"></i>
  <strong>BallBuddy</strong><span>Research workspace · Read-only</span>
</div>
""")
with st.sidebar:
    st.header("Research workspace")
    root = Path(st.text_input("Data directory", "data"))
    league = st.radio(
        "League", ["nba", "ncaa", "both"], format_func=lambda x: x.upper()
    )
    venue = st.selectbox(
        "Venue coverage", ["both", "kalshi", "sportsbook", "draftkings"]
    )
    st.divider()
    st.caption(
        "Execution is not available in this dashboard. The guarded CLI defaults to paper."
    )
    st.caption("Use only trusted local model artifacts; pickle loads can execute code.")
    trust = st.checkbox("Trust models from this directory")
    st.caption(
        "Cloud credentials are read from the environment, never entered in this UI."
    )
leagues = ["nba", "ncaa"] if league == "both" else [league]
(nba_board, nba_results, overview, pregame, live_game, markets, research, cloud, audit, catalog) = st.tabs(
    [
        "NBA slate board",
        "Results",
        "Overview",
        "Pregame pricing",
        "Live game",
        "Markets",
        "Research lab",
        "Cloud / Models",
        "Execution audit",
        "Data & Models v0.4",
    ]
)
with nba_board:
    from ballbuddy.dashboard_nba import render as render_nba

    render_nba(root)
with nba_results:
    from ballbuddy.dashboard_results import render as render_results

    render_results(root)
with catalog:
    from ballbuddy.dashboard_v04 import render

    render(root, leagues)


def load_model(lg, name):
    path = root / lg / name
    if not trust or not path.exists():
        return None
    with path.open("rb") as f:
        return pickle.load(f)


def games(lg):
    p = root / lg / "games.jsonl"
    return list(read_jsonl(p, Game)) if p.exists() else []


def render_pricing(scores, spread, total, ht, at):
    d = price(scores, spread, total, ht, at)
    a, b, c, e = st.columns(4)
    a.metric("HOME WIN", f"{d['home_win']:.1%}")
    b.metric("AWAY WIN", f"{d['away_win']:.1%}")
    c.metric("PROJECTED SCORE", f"{d['expected_home']:.1f} – {d['expected_away']:.1f}")
    e.metric(
        "TOTAL / MARGIN", f"{d['expected_total']:.1f} / {d['expected_margin']:+.1f}"
    )
    cc = st.columns(2)
    for col, label, series in [
        (cc[0], "Final margin", scores[:, 0] - scores[:, 1]),
        (cc[1], "Final total", scores.sum(1)),
    ]:
        fig = px.histogram(
            x=series, nbins=45, labels={"x": label}, color_discrete_sequence=["#5389c7"]
        )
        fig.update_layout(
            height=290, margin=dict(l=20, r=20, t=15, b=20), showlegend=False
        )
        col.plotly_chart(fig, use_container_width=True)
    rows = []
    for key in ("home_spread", "over_total", "home_over", "away_over"):
        q = d.get(key)
        if q:
            rows.append(
                {
                    "market": key,
                    "line": q["line"],
                    "yes": q["yes"],
                    "no": q["no"],
                    "push": q["push"],
                }
            )
    st.dataframe(
        pd.DataFrame(rows).style.format(
            {"yes": "{:.1%}", "no": "{:.1%}", "push": "{:.1%}"}
        ),
        use_container_width=True,
        hide_index=True,
    )
    st.download_button(
        "Export forecast JSON",
        json.dumps(d, indent=2),
        "forecast.json",
        key="export" + str(st.session_state.get("panel", "pre")),
    )
    return d


with overview:
    st.subheader("Research overview")
    rows = []
    for lg in leagues:
        g = games(lg)
        b = load_model(lg, "pregame.pkl")
        rows.append(
            {
                "league": lg.upper(),
                "historical games": len(g),
                "normalized games with plays": len(
                    list((root / lg / "events").glob("*.jsonl"))
                ),
                "pregame model": "available"
                if (root / lg / "pregame.pkl").exists()
                else "not trained",
                "test Brier": b["metrics"]["brier"] if b else None,
            }
        )
    st.dataframe(rows, use_container_width=True, hide_index=True)
    x, y, z = st.columns(3)
    x.metric("Games", sum(r["historical games"] for r in rows))
    y.metric("Play-by-play games", sum(r["normalized games with plays"] for r in rows))
    z.metric("Venue", venue.upper())
    st.info(
        "This terminal displays locally collected data and model outputs. Empty panels indicate missing data, not zero market activity. No live orders can originate here."
    )
with pregame:
    st.subheader("Pregame probability distribution")
    lg = st.selectbox("Prediction league", leagues, key="prelg")
    b = load_model(lg, "pregame.pkl")
    team_ids = sorted({x for g in games(lg) for x in (g.home, g.away)})
    if not b or len(team_ids) < 2:
        st.info("Train or download a trusted pregame model and collect games first.")
    else:
        c = st.columns(3)
        h = c[0].selectbox("Home team ID", team_ids, key="preh")
        a = c[1].selectbox("Away team ID", team_ids, index=1, key="prea")
        neutral = c[2].checkbox("Neutral site")
        s, t, u, v = st.columns(4)
        spread = s.number_input("Home handicap", value=-3.5, step=0.5)
        total = t.number_input(
            "Game total", value=220.5 if lg == "nba" else 145.5, step=0.5
        )
        ht = u.number_input(
            "Home total", value=112.5 if lg == "nba" else 73.5, step=0.5
        )
        at = v.number_input(
            "Away total", value=108.5 if lg == "nba" else 71.5, step=0.5
        )
        if h == a:
            st.warning("Choose different teams.")
        else:
            st.session_state["panel"] = "pre"
            f = b["ratings"].features(Game(lg, "future", "", h, a, 0, 0, neutral))
            scores = b["model"].simulate(f)
            render_pricing(scores, spread, total, ht, at)
            st.caption(
                "Forecast assumes this game has not yet contributed to the training dataset. Model uncertainty and future lineup changes are not fully represented."
            )
with live_game:
    st.subheader("Live game state and regime inference")
    lg = st.selectbox("Live league", leagues, key="livelg")
    files = list((root / lg / "events").glob("*.jsonl"))
    if not files:
        st.info("Collect play-by-play snapshots first.")
    else:
        game_id = st.selectbox("Game ID", [x.stem for x in files])
        events = list(read_jsonl(root / lg / "events" / (game_id + ".jsonl"), Event))
        last = events[-1]
        a, b, c = st.columns(3)
        a.metric("Home", last.home_score)
        b.metric("Away", last.away_score)
        c.metric("Clock seconds", round(last.remaining))
        frame = pd.DataFrame([e.__dict__ for e in events])
        frame["margin"] = frame.home_score - frame.away_score
        st.plotly_chart(
            px.line(frame, x="sequence", y=["home_score", "away_score"]),
            use_container_width=True,
        )
        st.plotly_chart(
            px.line(frame, x="sequence", y="margin"), use_container_width=True
        )
        st.caption(
            "Source events may be delayed or revised. This is a captured snapshot, not a guaranteed live feed."
        )
        regime = st.selectbox("Regime model", ["none", "hmm", "continuous"])
        p = load_model(lg, "pregame.pkl")
        model = load_model(lg, "live_" + regime + ".pkl")
        ids = sorted({x for g in games(lg) for x in (g.home, g.away)})
        if p and model and len(ids) > 1:
            h = st.selectbox("Home ID", ids, key="lh")
            a = st.selectbox("Away ID", ids, index=1, key="la")
            prior = p["ratings"].features(Game(lg, "future", "", h, a, 0, 0))
            rows = live_rows(events, lg, prior)
            e, f, o = rows[-1]
            if model["regime"] is not None:
                states = model["regime"].filter([o for e, f, o in rows])
                f = np.r_[f, states[-1]]
                st.plotly_chart(
                    px.line(
                        pd.DataFrame(states),
                        labels={"index": "Event", "value": "State estimate"},
                    ),
                    use_container_width=True,
                )
            scores = model["model"].simulate(f, current=(e.home_score, e.away_score))
            st.session_state["panel"] = "live"
            render_pricing(scores, 0, 220.5 if lg == "nba" else 145.5, None, None)
        if st.button("Run empirical possession simulation (experimental)"):
            try:
                sim = PossessionSimulator().fit(parse_events(events))
                scores = sim.simulate(
                    last.remaining, current=(last.home_score, last.away_score), n=5000
                )
                st.json(price(scores, total=220.5 if lg == "nba" else 145.5))
            except ValueError as e:
                st.warning(str(e))
        st.dataframe(frame.tail(100), use_container_width=True, hide_index=True)
with markets:
    st.subheader("Venue market data")
    if venue != "kalshi":
        files = [p for lg in leagues for p in (root / lg / "quotes").glob("*.jsonl")]
        if files:
            f = st.selectbox(
                "Sportsbook snapshot",
                sorted(files, reverse=True),
                format_func=lambda x: str(x),
            )
            df = pd.DataFrame(list(read_jsonl(f)))
            if venue == "draftkings":
                df = df[df.bookmaker == "draftkings"]
            if not df.empty:
                df["break_even"] = 1 / df.decimal
                filt = st.multiselect(
                    "Markets",
                    sorted(df.market.unique()),
                    default=sorted(df.market.unique()),
                )
                df = df[df.market.isin(filt)]
                st.dataframe(df, use_container_width=True, hide_index=True)
        else:
            st.info("No normalized sportsbook snapshots.")
    if venue in ("both", "kalshi"):
        files = sorted((root / "raw" / "kalshi").glob("*.jsonl"), reverse=True)
        if files:
            f = st.selectbox("Kalshi capture", files)
            quotes = [r["payload"] for r in read_jsonl(f) if r["kind"] == "quote"]
            if quotes:
                df = pd.DataFrame(quotes)
                ticker = st.selectbox("Contract", sorted(df.ticker.unique()))
                df = df[df.ticker == ticker]
                st.plotly_chart(
                    px.line(df, x="received_at", y=["bid", "ask"]),
                    use_container_width=True,
                )
                st.dataframe(df.tail(100), use_container_width=True, hide_index=True)
            else:
                st.info("No reconstructed quotes in this capture.")
        else:
            st.info("No Kalshi recordings.")
    st.caption(
        "Do not compare offers unless event, outcome, line and settlement rules match."
    )
with research:
    st.subheader("Model experiments and paper replay")
    results = []
    for lg in leagues:
        for name in (
            "pregame.pkl",
            "live_none.pkl",
            "live_hmm.pkl",
            "live_continuous.pkl",
        ):
            b = load_model(lg, name)
            if b:
                results.append({"league": lg, "model": name, **b["metrics"]})
    if results:
        df = pd.DataFrame(results)
        st.dataframe(df, use_container_width=True)
        st.plotly_chart(
            px.bar(df, x="model", y="brier", color="league", barmode="group"),
            use_container_width=True,
        )
    else:
        st.info("No trusted model metrics available.")
    f = st.file_uploader("Paper replay: aligned quote JSONL", type=["jsonl"])
    if f:
        try:
            out = replay([json.loads(x) for x in f.getvalue().splitlines() if x])
            st.json({k: v for k, v in out.items() if k != "ledger"})
            st.dataframe(out["ledger"], use_container_width=True)
        except Exception as e:
            st.warning(str(e))
with cloud:
    st.subheader("Cloudflare model registry and training")
    st.caption(
        "D1 job state; R2 immutable dataset and model artifacts. External CUDA workers may claim the same queue."
    )
    if st.button("Refresh Cloudflare job catalog"):
        try:
            from ballbuddy.cloud import D1

            jobs = D1().query("SELECT * FROM jobs ORDER BY created_at DESC LIMIT 100")
            st.dataframe(jobs, use_container_width=True)
        except Exception as e:
            st.warning(type(e).__name__ + ": cloud connection failed")
    st.code(
        "ballbuddy-cloud upload data/nba/games.jsonl --league nba\nballbuddy-cloud submit --league nba --dataset SHA\nballbuddy-cloud worker --once",
        language="bash",
    )
with audit:
    st.subheader("Execution audit")
    st.warning(
        "Paper is the default. No order submission from this dashboard. Live execution is guarded and requires operator confirmation."
    )
    import sqlite3

    for mode in ("paper", "demo", "production"):
        p = root / mode / "execution.sqlite"
        if p.exists():
            with sqlite3.connect(f"file:{p}?mode=ro", uri=True) as db:
                st.markdown("**" + mode.upper() + "**")
                st.dataframe(
                    pd.read_sql_query(
                        "SELECT * FROM orders ORDER BY rowid DESC LIMIT 100", db
                    ),
                    use_container_width=True,
                )
    st.caption(
        "Use the execution CLI for demo orders, production operator confirmation and reconciliation. Audit data is not guaranteed to match exchange fills until reconciled."
    )

with cloud:
    st.subheader("Distributed worker routing")
    st.caption(
        "Training can be dispatched with ballbuddy-compute; GPU workers poll D1. No exchange credentials on trainers."
    )
    if st.button("Refresh worker health", key="workers"):
        try:
            from ballbuddy.cloud import D1

            st.dataframe(
                D1().query(
                    "SELECT id,device,seen FROM workers ORDER BY seen DESC LIMIT 50"
                ),
                hide_index=True,
            )
        except Exception as e:
            st.warning("Worker registry unavailable: " + type(e).__name__)
with markets:
    st.subheader("Automated identity and settlement mapping")
    mp = root / "mappings.json"
    if mp.exists():
        d = json.loads(mp.read_text())
        a, b = st.columns(2)
        a.metric("Verified matches", len(d["matches"]))
        b.metric("Quarantined", len(d["quarantine"]))
        st.dataframe(d["matches"], hide_index=True)
        st.dataframe(d["quarantine"], hide_index=True)
    else:
        st.caption("No discovery output yet. See docs/MATCHING.md.")
with audit:
    st.subheader("Unattended supervisor signals")
    signal_path = root / "signals.json"
    if signal_path.exists():
        st.dataframe(json.loads(signal_path.read_text()), hide_index=True)
    else:
        st.caption("No signal file yet.")
    st.warning(
        "This dashboard cannot arm, authorize, or submit orders. Inspect durable execution journal and configured risk caps."
    )
