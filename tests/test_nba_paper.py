import json
import unittest
from datetime import UTC, datetime, timedelta
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from ballbuddy.ingestion.storage import encode, sha256
from ballbuddy.nba import paper


class PaperCollectionTests(unittest.TestCase):
    def test_only_timely_live_or_paper_receipts_can_be_logged(self):
        at = datetime(2026, 12, 12, 1, tzinfo=UTC)
        tip = at + timedelta(hours=24, minutes=5)
        match = {'game_id': 'g', 'tip_utc': tip.isoformat(), 'status': 'scheduled', 'home_id': 'H', 'away_id': 'A'}
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            version = root / 'version'
            version.mkdir()
            (version / 'payload').write_bytes(b'test artifact')
            (version / 'manifest.json').write_bytes(encode({
                'format': 1, 'version': paper.VERSION, 'regime': 'pregame',
                'models': dict.fromkeys(paper.MODELS, {}), 'files': {'payload': sha256(b'test artifact')},
            }))
            state = root / paper.STATE
            live = root / 'nba-pregame-forecasts'
            preview = root / 'nba-slate-preview'
            cutoff = tip - timedelta(hours=24)

            def receipt(folder, book, stamp, line):
                quotes = folder / 'quotes'
                quotes.mkdir(parents=True, exist_ok=True)
                (quotes / f'2026-12-12-{book}.json').write_bytes(encode({
                    'source': 'sportsbookreview',
                    'responses': [{'market': 'total', 'received_at': stamp.isoformat(), 'http_status': 200}],
                    'quotes': [{'game_id': 'g', 'tip_utc': tip.isoformat(), 'source': 'sportsbookreview',
                                'market': 'total', 'received_at': stamp.isoformat(), 'line': line,
                                'bookmaker': book, 'prices_american': {'over': 120, 'under': -135}}],
                }))

            receipt(preview, 'betmgm', at, 221.5)
            receipt(live, 'draftkings', cutoff + timedelta(seconds=1), 220.5)
            dist = {'over': .55, 'under': .35, 'push': .10}
            output = {'g': {}}, {('g', 220): dict.fromkeys(('bayesian', 'xgb-totals', 'pregame-ensemble'), dist)}
            with patch.object(paper.live, 'current_schedule', return_value=({'g': match}, 'schedule')), \
                 patch.object(paper.sbr, 'capture', side_effect=lambda *_: receipt(state, 'fanduel', at, 220)) as capture, \
                 patch.object(paper.pregame, 'score_slate', return_value=output) as score:
                self.assertEqual(paper.tick(state, live, version, None, now=lambda: at)['recorded'], 1)
                first, = (state / 'decisions').glob('*.json')
                row, = json.loads(first.read_bytes())
                self.assertEqual(row['cutoff'], 'day_ahead')
                self.assertEqual([(q['bookmaker'], q['line']) for q in row['quotes']], [('fanduel', 220)])
                self.assertEqual(row['decisions']['total']['price_american'], 120)
                self.assertEqual(paper.tick(state, live, version, None, now=lambda: cutoff)['recorded'], 0)
                clocks = iter((at + timedelta(minutes=1), at + timedelta(minutes=1), cutoff + timedelta(seconds=1)))
                self.assertEqual(paper.tick(state, live, version, None, now=lambda: next(clocks))['recorded'], 0)
                self.assertEqual(sorted((state / 'decisions').glob('*.json')), [first])
                self.assertEqual(capture.call_count, 2)
                self.assertEqual(score.call_count, 2)
