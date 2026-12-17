"""Versioned NBA in-game score ensembles on timed feature snapshots."""

import gzip
import hashlib
import json
import pickle
from collections import defaultdict
from contextlib import chdir
from itertools import chain
from math import isfinite
from pathlib import Path
from tempfile import TemporaryDirectory

from .. import intelligence as live

MODELS = ("live-ensemble", "live-hmm")
_REGIME: dict[str, str] = dict(zip(MODELS, ("none", "hmm"), strict=True))


def _load(path, *, hash_source=False):
    if path is None:
        raise ValueError("live models require --features with timed NBA feature rows")
    raw = path.read_bytes()
    payload = json.loads(gzip.decompress(raw) if raw.startswith(b"\x1f\x8b") else raw)
    if (
        not isinstance(payload, dict)
        or payload.get("league") != "nba"
        or payload.get("regime") not in {"none", "live", "hmm", "continuous"}
        or payload.get("feature_schema") != live._schema(payload["regime"])
        or not isinstance(payload.get("reconstructed"), bool)
        or not isinstance(payload.get("rows"), list)
    ):
        raise ValueError("expected a current NBA live feature payload from feature-build")
    return payload, hashlib.sha256(raw).hexdigest() if hash_source else None


def _timing(payload):
    return "reconstructed_archive" if payload["reconstructed"] else "receipt_timed"


def _clock(value):
    stamp = live._time(value)
    if stamp is None:
        raise ValueError("live features require observed timestamps")
    return stamp


def _histories(payload, game=None, at=None):
    games = defaultdict(list)
    for row in payload["rows"]:
        if game is not None and row["game_id"] != game:
            continue
        cutoff = _clock(row["cutoff"])
        if at is not None and cutoff > at:
            continue
        if (
            row["league"] != "nba"
            or row["regime"] != payload["regime"]
            or row["schema_version"] != payload["feature_schema"]["version"]
            or row["reconstructed"] != payload["reconstructed"]
        ):
            raise ValueError("live feature row does not match payload metadata")
        if not row["final"]:
            tip, event = _clock(row["tip_utc"]), _clock(row.get("event_at"))
            if not tip <= event <= cutoff:
                raise ValueError("live snapshots require observed event times at or before cutoff")
        # The shared predictor uses lexical ordering for UTC timestamps.
        row["cutoff"] = cutoff.isoformat()
        games[row["game_id"]].append(row)
    for rows in games.values():
        rows.sort(key=lambda row: row["cutoff"])
        if any(a["cutoff"] == b["cutoff"] for a, b in zip(rows, rows[1:])):
            raise ValueError("duplicate live snapshot cutoff for a game")
    return games


def _hmm(train_rows, histories):
    last = {row["game_id"]: row["cutoff"] for row in train_rows}
    sequences = [
        [row["observation"] for row in histories[game] if row["cutoff"] <= through]
        for game, through in last.items()
    ]
    if sum(map(len, sequences)) < 12:
        raise ValueError("HMM needs at least 12 training snapshots")
    state = live.Regime().fit(sequences)
    # Sparse training games can leave a zero transition row.
    transitions = state.model.transmat_
    transitions += 1e-6
    transitions /= transitions.sum(axis=1, keepdims=True)
    return state


def train(out: Path, selected: tuple[str, ...], args):
    payload, data_sha256 = _load(args.features, hash_source=True)
    histories = {
        game: snapshots
        for game, rows in _histories(payload).items()
        if (snapshots := [r for r in rows if not r["final"]])
        and any(_clock(r["event_at"]) > _clock(r["tip_utc"]) for r in snapshots)
    }
    rows = [row for game in histories.values() for row in game]
    if not rows:
        raise ValueError("no timed NBA in-game snapshots; archival clock-only plays are insufficient")
    for row in rows:
        if row["target"] is not None:
            if _clock(row.get("label_at")) <= _clock(row["cutoff"]):
                raise ValueError("a live training label must become known after its snapshot")
    fit, cal, test = live.date_split(rows)
    splits = {
        name: {
            "first_date": part[0]["date"],
            "last_date": part[-1]["date"],
            "games": len({r["game_id"] for r in part}),
            "snapshots": len(part),
        }
        for name, part in (("train", fit), ("calibration", cal), ("test", test))
    }
    training_cutoff = max(_clock(row["label_at"]) for row in chain(fit, cal)).isoformat()
    heldout_sha256 = hashlib.sha256(
        json.dumps([(r["game_id"], r["cutoff"]) for r in test]).encode()
    ).hexdigest()
    y, cy = live._remaining_points(fit), live._remaining_points(cal)
    models = {}
    for model_id in selected:
        regime = _REGIME[model_id]
        schema = live._schema(regime)
        names = schema["independent"]
        state, states = None, {}
        if regime == "hmm":
            for game, history in histories.items():
                if any(
                    row.get("state_steps") != step for step, row in enumerate(history, 1)
                ):
                    raise ValueError(
                        f"HMM requires complete feature history for game {game}"
                    )
            state = _hmm(fit, histories)
            states = live._state_features(histories, state)
        x, cx = (live._matrix(part, names, states) for part in (fit, cal))
        # The single-threaded CLI reuses CatBoost's fitter, which writes logs to cwd.
        with TemporaryDirectory() as scratch, chdir(scratch):
            model = live._fit_model(
                x, y, cx, cy, getattr(args, "device", "cpu"), "ensemble"
            )
        calibration = live._calibrate(cal, cy - model.predict(cx))
        metrics, _ = live._report(
            test, model.predict(live._matrix(test, names, states)), calibration
        )
        artifact = f"{model_id}.pkl"
        bundle = {
            "league": "nba",
            "regime": regime,
            "reconstructed": payload["reconstructed"],
            "feature_schema": schema,
            "state": state,
            "models": {
                "independent": {
                    "schema": names,
                    "model": model,
                    "calibration": calibration,
                },
            },
        }
        with (out / artifact).open("wb") as file:
            pickle.dump(bundle, file)
        models[model_id] = {
            "artifact": artifact,
            "feature_schema": {"version": schema["version"], "names": names},
            "calibration": {
                "method": "paired_clock_scaled_residual_bootstrap",
                "games_by_period": calibration["support"],
                "pooled_snapshots": len(calibration["pooled"]),
            },
            "training_cutoff": training_cutoff,
            "data_sha256": data_sha256,
            "reconstructed": payload["reconstructed"],
            "metrics": {**metrics, "devices": model.devices},
            "timing_basis": _timing(payload),
            "evidence": "provided_feature_payload",
        }
    return {"models": models, "splits": splits, "heldout_sha256": heldout_sha256}


def _totals(values):
    totals = {}
    for value in values:
        game, sep, line = value.partition("=")
        try:
            total = float(line)
        except ValueError:
            total = 0
        if not game or not sep or not isfinite(total) or total <= 0:
            raise ValueError(f"invalid total {value!r}; expected GAME_ID=positive finite line")
        if game in totals:
            raise ValueError(f"multiple totals for game {game}")
        totals[game] = total
    return totals


def predict(version: Path, manifest: dict, selected, args):
    if not args.trust_artifact:
        raise ValueError("live model pickle requires --trust-artifact (trusted local versions only)")
    payload, _ = _load(args.features)
    at = live._time(args.at)
    histories = _histories(payload, args.game, at)
    if not histories:
        raise ValueError("no live NBA feature snapshots for the requested game and cutoff")
    totals = _totals(args.total)
    if unknown := totals.keys() - histories.keys():
        raise ValueError(f"total has no matching live game: {', '.join(sorted(unknown))}")
    bundles = {}
    for model_id in selected:
        if model_id not in _REGIME:
            raise ValueError(f"unknown live model: {model_id}")
        if manifest["models"][model_id]["artifact"] != f"{model_id}.pkl":
            raise ValueError("invalid live artifact filename")
        with (version / f"{model_id}.pkl").open("rb") as file:
            bundles[model_id] = pickle.load(file)
    games = []
    for game, history in sorted(histories.items()):
        latest = history[-1]
        models = {}
        for model_id, bundle in bundles.items():
            cutoff = _clock(latest["cutoff"])
            trained = _clock(manifest["models"][model_id]["training_cutoff"])
            if cutoff <= trained:
                raise ValueError("live snapshot must be later than the model training cutoff")
            price = live.predict(
                bundle,
                {**latest, "regime": _REGIME[model_id]},
                history=history[:-1],
                **({"total": totals[game]} if game in totals else {}),
            )
            if game not in totals:
                del price["over_total"]
            models[model_id] = price
        games.append({"game_id": game, "cutoff": latest["cutoff"], "models": models})
    return {"games": games, "timing_basis": _timing(payload)}
