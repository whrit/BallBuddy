"""One-shot NBA injury evidence for the T−15 shadow study."""

import fcntl
import hashlib
import json
import os
import re
import unicodedata
from collections import Counter, defaultdict
from contextlib import contextmanager
from datetime import UTC, datetime, timedelta
from email.utils import parsedate_to_datetime
from pathlib import Path
from tempfile import NamedTemporaryFile
from zoneinfo import ZoneInfo

import httpx


ACCOUNT = 'NBAInjuryAlert'
ENDPOINT = 'https://api.getxapi.com/twitter/user/tweets'
_EASTERN = ZoneInfo('America/New_York')
_FRESHNESS = timedelta(hours=8)
_T15 = timedelta(minutes=15)
_T17 = timedelta(minutes=17)


def _now():
    return datetime.now(UTC)


def _clock(value):
    try:
        stamp = datetime.fromisoformat(value) if isinstance(value, str) else value
        if isinstance(stamp, datetime) and stamp.utcoffset() is not None:
            return stamp.astimezone(UTC)
    except (ValueError, OverflowError):
        pass
    return None


def _publication(value):
    if not isinstance(value, str):
        return None
    try:
        return _clock(parsedate_to_datetime(value))
    except (ValueError, OverflowError):
        return _clock(value)


def _numeric(value):
    return isinstance(value, str) and re.fullmatch(r'[1-9][0-9]*', value) is not None


def _account(value):
    return isinstance(value, str) and value.casefold() == ACCOUNT.casefold()


def _read(path):
    if path.is_symlink():
        raise ValueError('Injury evidence path must not be a symlink')
    try:
        return json.loads(path.read_text())
    except FileNotFoundError:
        return None


def _sync_dir(path):
    fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _persist(path, value):
    with NamedTemporaryFile(dir=path.parent, mode='w', encoding='utf-8', delete=False) as stream:
        staged = Path(stream.name)
        try:
            json.dump(value, stream, separators=(',', ':'))
            stream.flush()
            os.fsync(stream.fileno())
            staged.replace(path)
            _sync_dir(path.parent)
        finally:
            staged.unlink(missing_ok=True)


def _normalize(payload, pin):
    if not isinstance(payload, dict) or not isinstance(payload.get('tweets'), list):
        return {'status': 'malformed_response'}
    uid = payload.get('userId')
    if not _account(payload.get('userName')) or not _numeric(uid) or (pin and uid != pin):
        return {'status': 'wrong_account'}
    tweets, malformed = [], 0
    for row in payload['tweets']:
        if not isinstance(row, dict):
            malformed += 1
            continue
        author = row.get('author')
        if not isinstance(author, dict) or author.get('id') != uid or not _account(author.get('userName')):
            return {'status': 'wrong_author', 'malformed_posts': malformed + 1}
        tid, text = row.get('id'), row.get('text')
        published = _publication(row.get('createdAt'))
        if not _numeric(tid) or not isinstance(text, str) or not text.strip() or published is None:
            malformed += 1
            continue
        tweets.append({'id': tid, 'text': text, 'published_at': published.isoformat(),
                       'author_id': uid, 'author_name': author['userName'],
                       'source': row.get('source') if isinstance(row.get('source'), str) else None,
                       'indirect': (row.get('quoted_tweet') is not None or row.get('retweeted_tweet') is not None
                                    or any(row.get(key) for key in ('isQuote', 'isRetweet', 'isReply', 'inReplyToId')))})
    return {'status': 'ok', 'account_id': uid, 'account_name': payload['userName'], 'tweets': tweets,
            'malformed_posts': malformed, 'has_more': payload.get('has_more') is True}


def _directory(state):
    root = Path(state)
    directory = root / 'injury-alerts'
    if root.is_symlink() or directory.is_symlink():
        raise ValueError('Injury state directory must not be a symlink')
    return directory


def _stem(directory, tip):
    return directory / tip.isoformat().replace(':', '')


def read_batch(state, tip) -> dict | None:
    """Read a completed attempt without making a provider request."""
    tip = _clock(tip)
    if tip is None:
        return None
    stem = _stem(_directory(state), tip)
    return _read(Path(f'{stem}.json'))


def attempt_count(state) -> int:
    """Count durable shared-tip claims, including failed or interrupted requests."""
    return sum(1 for _ in _directory(state).glob('*.attempt'))


@contextmanager
def _account_lock(directory):
    directory.mkdir(parents=True, exist_ok=True)
    _sync_dir(directory.parent)
    # Serialize account bootstrap so two requests cannot pin different IDs.
    fd = os.open(directory / 'account.lock', os.O_WRONLY | os.O_CREAT | os.O_NOFOLLOW, 0o600)
    with os.fdopen(fd, 'w') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        yield


def _claim(path, started):
    try:
        with path.open('x') as marker:
            marker.write(started.isoformat())
            marker.flush()
            os.fsync(marker.fileno())
    except FileExistsError:
        return False
    _sync_dir(path.parent)
    return True


def _fetch(directory, batch, token, window=None):
    pin_path = directory / 'account.json'
    pinned = _read(pin_path)
    configured = os.environ.get('GETXAPI_NBA_INJURY_USER_ID')
    pin = pinned if pinned is not None else configured
    if ((pin is not None and not _numeric(pin))
            or (pinned is not None and configured is not None and pinned != configured)):
        batch['status'] = 'pin_conflict'
        return
    try:
        with httpx.Client(timeout=10, headers={'Authorization': f'Bearer {token}'}) as client:
            if window is not None and not window[0] <= _now() < window[1]:
                batch['status'] = 'missed_window'
                return
            response = client.get(ENDPOINT, params={'userId': pin} if pin else {'userName': ACCOUNT})
            received = _now()
            batch['received_at'] = received.isoformat()
            batch['http_status'] = response.status_code
            batch['sha256'] = hashlib.sha256(response.content).hexdigest()
            if response.status_code != 200:
                batch['status'] = 'http_error'
            else:
                batch.update(_normalize(response.json(), pin))
    except httpx.HTTPError:
        batch['status'] = 'transport_error'
        return
    except ValueError:
        batch['status'] = 'malformed_response'
        return
    if batch['status'] == 'ok':
        if pinned is None and (configured is not None or batch['tweets']):
            _persist(pin_path, batch['account_id'])
        if window is not None and received >= window[1]:
            batch['status'] = 'late'


def _probe_summary(batch):
    result = {'status': batch['status'], 'posts': len(batch.get('tweets', ())),
              'malformed_posts': batch.get('malformed_posts', 0)}
    if 'http_status' in batch:
        result['http_status'] = batch['http_status']
    return result


def probe(state, now, token) -> dict | None:
    """Make at most one identity probe; its receipt is never a study batch."""
    directory = _directory(state)
    receipt = directory / 'probe.json'
    if (saved := _read(receipt)) is not None:
        return _probe_summary(saved)
    if not token or _clock(now) is None:
        return None
    with _account_lock(directory):
        if (saved := _read(receipt)) is not None:
            return _probe_summary(saved)
        started = _now()
        if not _claim(directory / 'probe.claim', started):
            return _probe_summary({'status': 'attempt_incomplete'})
        batch = {'kind': 'probe', 'started_at': started.isoformat()}
        _fetch(directory, batch, token)
        _persist(receipt, batch)
        return _probe_summary(batch)


def capture(state, tip, cutoff, now, token) -> dict | None:
    """Claim the scheduled tip before spending; a crashed attempt is not retried."""
    tip, cutoff, now = map(_clock, (tip, cutoff, now))
    if tip is None or cutoff is None or cutoff != tip - _T15 or now is None:
        return None
    directory = _directory(state)
    stem = _stem(directory, tip)
    receipt = Path(f'{stem}.json')
    if (saved := _read(receipt)) is not None:
        return saved
    if not token or not tip - _T17 <= now < cutoff or not tip - _T17 <= _now() < cutoff:
        return None
    with _account_lock(directory):
        if (saved := _read(receipt)) is not None:
            return saved
        started = _now()
        if not tip - _T17 <= started < cutoff:
            return None
        if not _claim(Path(f'{stem}.attempt'), started):
            return None
        batch = {'tip_utc': tip.isoformat(), 'cutoff': cutoff.isoformat(), 'started_at': started.isoformat()}
        _fetch(directory, batch, token, (tip - _T17, cutoff))
        _persist(receipt, batch)
        return batch


def _key(value):
    normalized = unicodedata.normalize('NFKD', value.replace('’', "'")).casefold()
    return ' '.join(''.join(c for c in normalized if not unicodedata.combining(c)).split())


_STATUS = {
    'out': 'out', 'ruled out': 'out', 'available': 'available', 'available to play': 'available',
    'cleared to play': 'available', 'will play': 'available', 'doubtful': 'doubtful',
    'questionable': 'questionable', 'probable': 'probable', 'unknown': 'unknown',
    'status unknown': 'unknown', 'status tbd': 'unknown', 'game-time decision': 'questionable',
}
_PHRASES = '|'.join(re.escape(status) for status in sorted(_STATUS, key=len, reverse=True))
_STATUS_IN_REASON = re.compile(rf'\b(?:{_PHRASES})\b')
_STATEMENT = re.compile(
    rf'(?:(?:\[(?P<bracket>[^\[\]]+)\]\s*|(?P<prefix>[^:]+):\s*))?'
    rf'(?P<name>[^:()\[\],;]+?)(?P<details>(?: \([^()]+\))*)'
    rf'(?:\s*[-–—:]\s*| )(?:(?:is|has been) )?(?:(?:listed as|listed|upgraded to|downgraded to) )?'
    rf'(?P<status>{_PHRASES})(?P<conflict>(?:(?:\s*[/,;]\s*| or | and )(?:now )?(?:{_PHRASES}))+)?'
    rf'(?: (?:today|tonight|for (?:today|tonight|(?:today|tonight)\'s game)))?'
    rf'(?: (?:vs\.?|against|at) (?P<opponent>[^;,:!?.]+))?[.!]?'
)
_FEED = re.compile(
    rf'nba injury update: (?P<name>[^()|]+) \((?P<team>[^()|]+)\) '
    rf'(?:status change: (?:{_PHRASES}) → |(?:new addition \| )?status: )(?P<status>{_PHRASES})'
    r'(?: \| reason: (?P<reason>[^#|]+?))?'
    r'(?: #(?P<away>[a-z0-9]+) @ #(?P<home>[a-z0-9]+))?'
    r' \| (?P<month>\d{1,2})/(?P<day>\d{1,2}) (?P<hour>\d{1,2}):(?P<minute>\d{2})'
    r'(?P<period>am|pm) \(et\)(?: #[a-z0-9]+)*'
)
_INJURY = re.compile(
    r'(?:(?:left|right|lower|upper) )?(?:achilles|adductor|ankle|back|calf|elbow|finger|foot|groin|'
    r'hamstring|hand|heel|hip|knee|neck|oblique|quad|quadriceps|rib|shoulder|thumb|toe|wrist)'
    r'(?: (?:injury|sprain|strain|soreness|contusion|tightness|pain|management))?'
    r'|concussion|illness|rest|personal reasons|injury management|not injury related'
)
_CANONICAL = set(_STATUS.values())


def _fresh(published, received, cutoff):
    return published is not None and received is not None and cutoff - _FRESHNESS <= published <= received < cutoff


def _team_labels(game, side):
    name = _key(game.get(f'{side}_name') or '')
    nick = name.rsplit(' ', 1)[-1]
    labels = {name, nick, _key(game.get(f'{side}_abbr') or '')} - {''}
    if name.endswith('trail blazers'):
        labels.add('trail blazers')
    if nick == 'mavericks':
        labels.add('mavs')
    return labels


def _feed_slot(feed, gtip, home, away):
    if not feed:
        return True
    local = gtip.astimezone(_EASTERN)
    return (
        (int(feed['month']), int(feed['day']), int(feed['hour']), int(feed['minute']), feed['period'])
        == (local.month, local.day, local.hour % 12 or 12, local.minute, 'am' if local.hour < 12 else 'pm')
        and (feed['away'] is None or (
            feed['home'] in {name.replace(' ', '') for name in home}
            and feed['away'] in {name.replace(' ', '') for name in away}
        ))
    )


def _latest(values, key, stamp, evidence):
    current = values.get(key)
    if current is None or stamp > current[0]:
        values[key] = (stamp, [evidence])
    elif stamp == current[0]:
        current[1].append(evidence)


def resolve(games, roster, batch, cutoff, official=()) -> tuple[dict, dict]:
    """Link pre-cutoff evidence. Probe receipts are never study input."""
    return _resolve(games, roster, batch, cutoff, official)


def match_probe(games, roster, probe_receipt, cutoff):
    """Audit identity from the saved probe, including late posts, with no eligible outputs."""
    if probe_receipt.get('kind') != 'probe':
        raise ValueError('Expected a provider probe receipt')
    return _resolve(games, roster, probe_receipt, cutoff, (), diagnostic=True)


def _resolve(games, roster, batch, cutoff, official, *, diagnostic=False):
    decisions = {}
    if not isinstance(batch, dict):
        batch = {}
    tweets = batch.get('tweets', [])
    stats = Counter(posts=len(tweets) if isinstance(tweets, list) else 0,
                    malformed_posts=batch.get('malformed_posts', 0), unlinked=0, indirect=0,
                    rejected_clocks=0, unresolved_text=0, official_rejected=0, corroborated=0, conflicts=0)
    cutoff = _clock(cutoff)
    if batch.get('kind') == 'probe' and not diagnostic:
        return decisions, {**stats, 'batch_status': 'probe_ineligible'}
    if cutoff is None or not batch or batch.get('status') != 'ok':
        return decisions, {**stats, 'batch_status': batch.get('status', 'missing')}
    if not isinstance(tweets, list):
        return decisions, {**stats, 'batch_status': 'malformed_response'}
    received = _clock(batch.get('received_at'))
    if received is None or (not diagnostic and (
            received >= cutoff or _clock(batch.get('cutoff')) != cutoff
            or _clock(batch.get('tip_utc')) != cutoff + _T15)):
        stats['rejected_clocks'] += len(tweets)
        return decisions, {**stats, 'batch_status': 'bad_batch_clock'}
    if not _account(batch.get('account_name')) or not _numeric(batch.get('account_id')):
        return decisions, {**stats, 'batch_status': 'wrong_account'}

    tip = cutoff + _T15
    day = tip.astimezone(_EASTERN).date()
    names, teams_by_player = defaultdict(list), defaultdict(set)
    for tid, players in roster.items():
        for pid, name in players.items():
            names[_key(name)].append((str(tid), str(pid)))
            teams_by_player[str(pid)].add(str(tid))
    team_games = defaultdict(list)
    links = set()
    for gid, game in games.items():
        gtip = _clock(game.get('tip_utc'))
        if gtip is None or gtip.astimezone(_EASTERN).date() != day:
            continue
        gid = str(gid)
        home, away = (_team_labels(game, side) for side in ('home', 'away'))
        for side, labels, opponents in (('home', home, away), ('away', away, home)):
            tid = str(game[f'{side}_id'])
            team_games[tid].append((gid, gtip, labels, opponents, home, away))
            if gtip == tip:
                links.add((gid, tid))

    latest = {}
    for tweet in tweets:
        if (not isinstance(tweet, dict) or not _numeric(tweet.get('id')) or not isinstance(tweet.get('text'), str)
                or tweet.get('author_id') != batch['account_id'] or not _account(tweet.get('author_name'))):
            stats['malformed_posts'] += 1
            continue
        if tweet.get('indirect'):
            stats['indirect'] += 1
            continue
        published = _clock(tweet.get('published_at'))
        if published is None or published > received or (not diagnostic and not _fresh(published, received, cutoff)):
            stats['rejected_clocks'] += 1
            continue
        # Only parse an entire direct statement; surrounding text can negate or qualify a claim.
        text = re.sub(r'(?: +https://t\.co/[a-z0-9]+)+$', '', _key(tweet['text']))
        feed = _FEED.fullmatch(text)
        if diagnostic and not feed:
            stats['unresolved_text'] += 1
            continue
        if not feed and published.astimezone(_EASTERN).date() != day:
            stats['rejected_clocks'] += 1
            continue
        match = feed or _STATEMENT.fullmatch(text)
        if not match:
            stats['unresolved_text'] += 1
            continue
        if feed:
            team, opponent, conflicting = [feed['team']], None, False
            if feed['reason'] and _STATUS_IN_REASON.search(feed['reason']):
                stats['unresolved_text'] += 1
                continue
        else:
            team = [label for label in (match['bracket'], match['prefix']) if label]
            team.extend(label for label in re.findall(r'\(([^()]+)\)', match['details'])
                        if not _INJURY.fullmatch(label))
            opponent, conflicting = match['opponent'], bool(match['conflict'])
        players = names.get(_key(match['name']), [])
        if not (team or opponent) and len(players) != 1:
            stats['unlinked'] += 1
            continue
        candidates = {(gid, tid, pid, gtip)
                      for tid, pid in players if len(teams_by_player[pid]) == 1
                      for gid, gtip, labels, opponents, home, away in team_games[tid]
                      if all(label in labels for label in team)
                      and (opponent is None or opponent in opponents) and _feed_slot(feed, gtip, home, away)}
        if len(candidates) != 1:
            stats['unlinked'] += 1
            continue
        gid, tid, pid, gtip = candidates.pop()
        if gtip != tip:
            stats['unlinked'] += 1
            continue
        status = 'unknown' if conflicting else _STATUS[match['status']]
        evidence = {'status': status, 'tweet_id': tweet['id'], 'published_at': published.isoformat(),
                    'received_at': received.isoformat(), 'source': ACCOUNT, 'author_id': tweet['author_id'],
                    'tweet_source': tweet.get('source'), 'url': f"https://x.com/{ACCOUNT}/status/{tweet['id']}"}
        evidence['conflicting_text'] = conflicting
        _latest(latest, (gid, tid, pid), published, evidence)

    official_latest = {}
    for row in official:
        if isinstance(row, dict):
            gid, tid, pid = key = tuple(str(row.get(k)) for k in ('game_id', 'team_id', 'player_id'))
            pub, rec = (_clock(row.get(k)) for k in ('published_at', 'received_at'))
            status, source = row.get('status'), row.get('source')
            if (isinstance(status, str) and status in _CANONICAL and isinstance(source, str) and source.strip()
                    and (gid, tid) in links and teams_by_player.get(pid) == {tid}
                    and (row.get('tip_utc') is None or _clock(row['tip_utc']) == tip)
                    and pub is not None and rec is not None
                    and _fresh(pub, rec, cutoff)):
                _latest(official_latest, key, pub, {'status': status, 'source': source,
                                                   'published_at': pub.isoformat(), 'received_at': rec.isoformat()})
                continue
        stats['official_rejected'] += 1

    for key, (published, evidence) in sorted(latest.items()):
        gid, tid, pid = key
        statuses = {row['status'] for row in evidence}
        official_at, official_evidence = official_latest.get(key, (None, []))
        official_statuses = {row['status'] for row in official_evidence}
        conflict = (len(statuses) > 1 or any(row['conflicting_text'] for row in evidence)
                    or bool(official_at is not None and official_at >= published and official_statuses != statuses))
        status = 'unknown' if conflict else next(iter(statuses))
        corroborated = official_statuses == {status} and not conflict and status != 'unknown'
        stats['conflicts'] += conflict
        stats['corroborated'] += corroborated
        row = min(evidence, key=lambda claim: claim['tweet_id'])
        decisions.setdefault(gid, []).append({**row, 'team_id': tid, 'player_id': pid, 'status': status,
                                              'corroborated': corroborated, 'conflict': conflict,
                                              'official_evidence': official_evidence,
                                              'tweet_ids': sorted({claim['tweet_id'] for claim in evidence})})
    return decisions, {**stats, 'batch_status': 'ok'}
