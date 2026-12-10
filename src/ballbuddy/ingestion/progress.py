"""Operator feedback; stdout stays available for JSON and shell pipelines."""

from collections import Counter
from datetime import datetime, timezone
from time import monotonic

from rich.console import Console, Group
from rich.live import Live
from rich.progress_bar import ProgressBar
from rich.spinner import Spinner
from rich.text import Text


def _task_counts(run):
    counts = Counter()
    for row in run["tasks"]:
        counts[row["status"]] += row["tasks"]
    return counts


class IngestProgress:
    def __init__(self, message, *, quiet=False):
        self.console = Console(stderr=True, markup=False, highlight=False)
        self.message = message
        self.started = monotonic()
        self.next_log = self.started + 5
        self.spinner = Spinner("dots", Text(message))
        self.live = (
            Live(
                self.spinner,
                console=self.console,
                transient=True,
                redirect_stdout=False,
                redirect_stderr=False,
            )
            if not quiet and self.console.is_terminal
            else None
        )
        self.quiet = quiet

    def __enter__(self):
        self.log(self.message, "cyan")
        if self.live:
            self.live.start()
        return self

    def __exit__(self, *_):
        if self.live:
            self.live.stop()

    def log(self, message, style=None):
        if not self.quiet:
            stamp = datetime.now(timezone.utc).strftime("%H:%M:%SZ")
            self.console.print(
                Text(f"{stamp}  ", style="dim"),
                Text(message, style=style or ""),
                sep="",
            )

    def stage(self, message):
        self.message = message
        now = monotonic()
        if self.live:
            self.spinner.update(text=Text(message))
        elif now >= self.next_log:
            self.log(f"{message} ({now - self.started:.0f}s elapsed)")
            self.next_log = now + 10

    def run(self, snapshot):
        counts = _task_counts(snapshot)
        total = sum(counts.values())
        finished = sum(counts[s] for s in ("complete", "failed", "split"))
        spend = snapshot["spend"]
        errors = Counter()
        for row in snapshot["tasks"]:
            if row["error_code"]:
                errors[row["error_code"]] += row["tasks"]
        counts_line = ", ".join(
            f"{counts[s]:,} {s}"
            for s in ("complete", "running", "queued", "split", "failed", "uncertain")
        )
        if errors:
            counts_line += " · " + ", ".join(
                f"{code}: {count:,}" for code, count in sorted(errors.items())
            )
        budget_line = (
            f"{spend['calls']:,}/{snapshot['max_calls']:,} attempts recorded; "
            f"{spend['used']:,} used + {spend['reserved']:,} reserved / {snapshot['max_credits']:,} credits (owning run)"
        )
        title = f"Run {snapshot['id'][:12]}: {snapshot['status']} · {finished:,}/{total:,} tasks finished"
        if self.live:
            self.live.update(
                Group(
                    Text(title, style="bold"),
                    ProgressBar(total=total or None, completed=finished, width=28),
                    Text("\n" + counts_line),
                    Text(budget_line, style="dim"),
                    self.spinner,
                ),
                refresh=True,
            )
        return f"{title} ({counts_line}); {budget_line}"
