"""Raw, read-only Kalshi capture. Trades and candles are never synthesized into quotes."""

import gzip

from ..ingestion.storage import encode, sha256
from ..providers import utcnow


class MarketArchive:
    def __init__(self, store, *, cap=4 * 1024**2, records=128):
        self.store, self.cap, self.limit = store, cap, records
        self.records, self.size = [], 0

    def write(self, source, kind, payload, **meta):
        now = utcnow()
        row = dict(
            source=source, kind=kind, received_at=now, payload=payload, meta=meta
        )
        data = encode(row) + b"\n"
        if len(data) > self.cap:
            raise ValueError("capture exceeds bounded chunk size")
        if self.size + len(data) > self.cap:
            self.flush()
        self.records.append((now, data))
        self.size += len(data)
        if len(self.records) >= self.limit:
            self.flush()
        return row

    def flush(self):
        if not self.records:
            return
        first, last = self.records[0][0], self.records[-1][0]
        data = gzip.compress(b"".join(row for _, row in self.records), mtime=0)
        checksum = sha256(data)
        key = f"raw/kalshi/capture/date={first[:10]}/{checksum}.jsonl.gz"
        self.store.put(key, data)
        self.store.d1.query(
            "INSERT OR IGNORE INTO market_captures VALUES (?,?,?,?,?,?)",
            (checksum, key, first, last, len(self.records), len(data)),
        )
        self.records.clear()
        self.size = 0
