"""Explicit, bounded reads for the v0.4 Streamlit research workspace."""

import json
import os
from datetime import datetime, timezone

import pandas as pd
import plotly.express as px
import streamlit as st

from ballbuddy.ingestion.catalog import manifests, read_rows
from ballbuddy.ingestion.runner import Ingestion, seal_plan
from ballbuddy.ingestion.storage import CloudflareStore, LocalStore, VerifiedCache

PAGES = [
    "Data Coverage",
    "Backfill Planner",
    "Ingestion Jobs",
    "Quota & Cost",
    "Dataset Catalog",
    "Player Intel",
    "Historical Odds",
    "Model Comparison",
    "Calibration",
    "Remote Compute",
]


def _table(rows, empty="No records for this selection."):
    if rows:
        st.dataframe(rows, hide_index=True, use_container_width=True)
    else:
        st.info(empty)


def _planner(league, season):
    from ballbuddy.ingestion.datasets import plan

    st.caption(
        "Planning never calls a provider. A schedule with exact UTC tips is required for executable historical odds plans."
    )
    start = st.text_input("First season", season, key="bb_first_season")
    dataset = st.multiselect(
        "Datasets",
        ["games", "players", "plays", "odds"],
        default=["games", "players", "plays", "odds"],
    )
    policy = st.selectbox("Odds policy", ["pilot", "pregame", "dense"])
    source = st.file_uploader(
        "Exact UTC schedule JSON", type=["json"], key="bb_plan_schedule"
    )
    if st.button("Calculate plan"):
        schedule = json.loads(source.getvalue()) if source else []
        if not isinstance(schedule, list):
            raise ValueError("schedule must be a JSON array")
        result = seal_plan(
            plan(league, dataset, start, season, schedule=schedule, odds_policy=policy),
            league,
            schedule,
        )
        items = st.columns(2)
        items[0].metric("Requests", result["calls"])
        items[1].metric("Conservative credits", result["credits"])
        st.json(result.get("coverage", {}), expanded=False)
        st.download_button(
            "Download sealed plan",
            json.dumps(result, indent=2),
            "ballbuddy-plan.json",
            mime="application/json",
        )


def _experiments(store, leagues):
    return [
        row
        for league in leagues
        for row in store.d1.query(
            """SELECT artifact_sha,league,kind,manifest_sha,
        schema_sha,state,metrics,created_at FROM research_experiments e WHERE league=?
        AND (job_id IS NULL OR EXISTS (SELECT 1 FROM jobs j WHERE j.id=e.job_id AND j.status='complete'))
        ORDER BY created_at DESC LIMIT 30""",
            (league,),
        )
    ]


def _observations(store, refs, dataset, root):
    cache = VerifiedCache(
        root / "cache", int(os.getenv("BALLBUDDY_CACHE_BYTES", str(2 * 1024**3)))
    )
    available = {r["id"]: r for r in refs if r["rows"]}
    if not available:
        st.info("No nonempty partitions for this selection.")
        return
    chosen = st.multiselect(
        "Partitions to read (maximum 12)",
        list(available),
        max_selections=12,
        format_func=lambda id: (
            f"{available[id]['partition']} · {available[id]['rows']:,} rows · {id[:10]}"
        ),
        default=[next(iter(available))],
    )
    if not chosen:
        return
    rows = []
    for id in chosen:
        ref = available[id]
        if ref["bytes"] > 64 * 1024**2 or ref["rows"] > 100_000:
            st.warning(
                f"Partition {id[:10]} is too large for interactive review. Use batch analytics."
            )
            continue
        rows.extend(read_rows(store, ref, cache=cache))
    if not rows:
        return
    table = pd.DataFrame(rows)
    if dataset == "odds" and "bookmaker" in table:
        books = sorted(table.bookmaker.dropna().unique())
        if books:
            book = st.selectbox("Bookmaker", books)
            table = table.loc[table["bookmaker"] == book]
        available_markets = sorted(table.market.dropna().unique())
        if available_markets:
            market = st.selectbox("Market", available_markets)
            table = table.loc[table["market"] == market]
        if "event_id" in table:
            events = sorted(table.event_id.dropna().unique())
            if events:
                event = st.selectbox("Provider event", events)
                table = table.loc[table["event_id"] == event]
        cutoff = st.text_input(
            "As-of UTC cutoff (ISO 8601, optional)", key="bb_odds_cutoff"
        )
        if cutoff:
            before = datetime.fromisoformat(cutoff)
            if before.tzinfo is None:
                raise ValueError("cutoff needs an explicit UTC offset")
            table = table.loc[
                pd.to_datetime(table["known_at"], utc=True, format="mixed") <= before
            ]
        if "snapshot_at" in table and "odds" in table:
            chart = table.dropna(subset=["snapshot_at", "odds", "side"]).sort_values(
                "snapshot_at"
            )
            if not chart.empty:
                st.plotly_chart(
                    px.line(
                        chart, x="snapshot_at", y="odds", color="side", markers=True
                    ),
                    use_container_width=True,
                )
        st.caption(
            "Historical snapshots are observations, not tick data or executable prices. Unmatched rows have no game ID."
        )
    else:
        if "player_id" in table:
            player = st.text_input("Player ID or name", key="bb_player_query")
            if player:
                matched = table.player_id.astype(str).str.contains(
                    player, case=False, regex=False
                )
                if "name" in table:
                    matched |= table.name.fillna("").str.contains(
                        player, case=False, regex=False
                    )
                table = table.loc[matched]
        st.caption(
            "Box scores are postgame observations. Missing minutes are unknown, not zero."
        )
    st.dataframe(table.head(1000), hide_index=True, use_container_width=True)


def render(root, leagues):
    st.subheader("Data & Models · v0.4")
    page = st.selectbox("Research view", PAGES, key="bb_v04_page")
    league = st.selectbox("Dataset league", leagues, key="bb_v04_league")
    now = datetime.now(timezone.utc)
    year = now.year if now.month >= 9 else now.year - 1
    season = st.text_input(
        "Season",
        f"{year}-{(year + 1) % 100:02}" if league == "nba" else str(year + 1),
        key=f"bb_v04_season_{league}",
    )
    try:
        if page == "Backfill Planner":
            _planner(league, season)
            return
        source = st.radio(
            "Catalog source",
            ["Cloudflare", "Offline fixture"],
            horizontal=True,
            key="bb_v04_source",
        )
        if not st.checkbox("Read catalog", key="bb_v04_read"):
            st.info(
                "Select Read catalog to load indexed metadata. The dashboard cannot apply a backfill or place orders."
            )
            return
        if source == "Offline fixture":
            state = root / "ingest-v04"
            if not (state / "metadata.sqlite").is_file():
                st.info("No initialized fixture store under this data directory.")
                return
            store = LocalStore(state)
        else:
            store = CloudflareStore()
        if page == "Quota & Cost":
            st.caption(
                "Configured period allowances and reservations. A timeout is not a refund."
            )
            _table(Ingestion(store).quota())
        elif page == "Ingestion Jobs":
            runs = store.d1.query(
                """SELECT id,league,status,max_calls,max_credits,created_at FROM ingestion_run_progress
                WHERE league=? ORDER BY created_at DESC LIMIT 50""",
                (league,),
            )
            _table(runs)
            if runs:
                run = st.selectbox("Run", [x["id"] for x in runs])
                result = Ingestion(store).status(run)
                st.json(result["spend"])
                _table(result["tasks"])
        elif page == "Remote Compute":
            _table(
                store.d1.query(
                    "SELECT id,league,backend,device,regime,status,created_at,model_sha FROM jobs WHERE league=? ORDER BY created_at DESC LIMIT 50",
                    (league,),
                )
            )
            _table(
                store.d1.query(
                    "SELECT id,device,seen FROM workers ORDER BY seen DESC LIMIT 50"
                )
            )
        elif page in {"Model Comparison", "Calibration"}:
            records = _experiments(store, [league])
            _table(
                [{k: v for k, v in row.items() if k != "metrics"} for row in records]
            )
            if records:
                models = {row["artifact_sha"]: row for row in records}
                model = st.selectbox("Experiment", list(models))
                metrics = json.loads(models[model]["metrics"])
                if page == "Calibration":
                    variants = {
                        k: v
                        for k, v in metrics.items()
                        if isinstance(v, dict) and v.get("curve")
                    }
                    if variants:
                        variant = st.selectbox("Calibration variant", list(variants))
                        groups = {
                            "All test data": variants[variant],
                            **variants[variant].get("by_period", {}),
                        }
                        label = st.selectbox("Game state", list(groups))
                        chart = px.scatter(
                            groups[label]["curve"],
                            x="forecast",
                            y="observed",
                            size="count",
                            range_x=[0, 1],
                            range_y=[0, 1],
                            labels={
                                "forecast": "Mean forecast",
                                "observed": "Observed win rate",
                            },
                        )
                        chart.add_shape(
                            type="line", x0=0, y0=0, x1=1, y1=1, line_dash="dot"
                        )
                        st.plotly_chart(chart, use_container_width=True)
                st.json(metrics, expanded=page == "Calibration")
        elif page in {"Player Intel", "Historical Odds"}:
            datasets = (
                ["odds"]
                if page == "Historical Odds"
                else ["players", "boxscores", "advanced", "roster_memberships"]
            )
            dataset = st.selectbox(
                "Observation dataset", datasets, key="bb_v04_dataset"
            )
            _observations(
                store, manifests(store, league, season, dataset), dataset, root
            )
        elif page == "Data Coverage":
            refs = store.d1.query(
                "SELECT * FROM dataset_watermarks WHERE league=? AND season=? AND dataset<>'injuries'",
                (league, season),
            )
            _table(refs)
            reports = store.d1.query(
                "SELECT report_sha,created_at FROM ingestion_audits WHERE league=? AND season=? ORDER BY created_at DESC LIMIT 1",
                (league, season),
            )
            if reports:
                sha = reports[0]["report_sha"]
                data = store.get(f"audits/{sha}.json", sha)
                if data:
                    report = json.loads(data)
                    if "injuries" not in report["gaps"]:
                        st.json(report, expanded=False)
        else:
            _table(manifests(store, league, season))
    except Exception as exc:
        st.warning(
            f"{page} unavailable ({type(exc).__name__}). Check the selected store, input file and migration state."
        )
