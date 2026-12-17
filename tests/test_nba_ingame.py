import gzip
import json
import pickle
import unittest
from argparse import Namespace
from contextlib import chdir
from datetime import datetime, timezone
from pathlib import Path
from statistics import mean
from tempfile import TemporaryDirectory

from ballbuddy.intelligence import build_features
from ballbuddy.nba import ingame


def _stamp(day, hour=18, minute=0):
    return datetime(2025, 1, day, hour, minute, tzinfo=timezone.utc)


def _payload():
    # Fixture clocks exercise causal replay; these aren't archival observations.
    games, plays = [], []
    for day in range(1, 8):
        final = _stamp(day, 21).isoformat()
        games.append({
            "game_id": str(day), "league": "nba", "home_id": "A", "away_id": "B",
            "tip_utc": _stamp(day).isoformat(), "status": "final", "final_at": final,
            "known_at": final, "received_at": final,
            "home_points": 103 + day * 2, "away_points": 110 - day,
        })
        for step in range(1, 5):
            stamp = _stamp(day, minute=step).isoformat()
            plays.append({
                "game_id": str(day), "provider": "nba", "period": 1, "sequence": step,
                "clock": 720 - 60 * step, "team_id": "A" if step % 2 else "B", "kind": "shot",
                "home_score": step * (2 + day % 3), "away_score": step + day % 2,
                "event_at": stamp, "known_at": stamp, "received_at": stamp,
            })
    return build_features({"games": games, "plays": plays}, "nba", regime="live")


class LiveModelsTest(unittest.TestCase):
    def test_paired_holdout_cutoff_and_training_only_regime(self):
        payload = _payload()
        at = _stamp(7, minute=2)
        with TemporaryDirectory() as tmp, chdir(tmp):
            root = Path(tmp)
            features = root / "features.json.gz"
            features.write_bytes(gzip.compress(json.dumps(payload).encode()))
            args = Namespace(
                features=features, game="7", at=at, total=["7=223.5"], trust_artifact=False
            )
            with self.assertRaisesRegex(ValueError, "--trust-artifact"):
                ingame.predict(root, {}, ingame.MODELS, args)
            manifest = ingame.train(root, ingame.MODELS, args)
            for model_id, model in manifest["models"].items():
                self.assertEqual(
                    (model["metrics"]["games"], model["metrics"]["snapshots"]), (2, 8)
                )
                with (root / model["artifact"]).open("rb") as file:
                    bundle = pickle.load(file)
                members = bundle["models"]["independent"]["model"].members
                self.assertEqual(
                    [type(m.models[0]).__module__.split(".")[0] for m in members],
                    ["xgboost", "catboost"],
                )
                if model_id == "live-hmm":
                    observations = [
                        r["observation"]
                        for r in payload["rows"]
                        if int(r["game_id"]) <= 4 and not r["final"]
                    ]
                    for actual, column in zip(bundle["state"].mean, zip(*observations), strict=True):
                        self.assertAlmostEqual(actual, mean(column))
                else:
                    self.assertIsNone(bundle["state"])
            args.trust_artifact = True
            output = ingame.predict(root, manifest, ingame.MODELS, args)
            (game,) = output["games"]
            self.assertEqual(game["cutoff"], at.isoformat())
            for forecast in game["models"].values():
                self.assertFalse(forecast["final"])
                self.assertEqual(forecast["over_total"]["line"], 223.5)
            args.features = root / "prefix.json"
            payload["rows"] = [
                r for r in payload["rows"] if r["game_id"] == "7" and r["cutoff"] <= at.isoformat()
            ]
            args.features.write_text(json.dumps(payload))
            args.at = None
            self.assertEqual(ingame.predict(root, manifest, ingame.MODELS, args), output)
