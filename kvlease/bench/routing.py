"""Client-side routing: pick which of several servers handles each turn.

round-robin  every turn goes to the next server, whatever job it is from.
sticky       a job's first turn goes to the server with the fewest active jobs
             (started and not finished, tool pauses included; ties go to the
             first in the list), and all its later turns go to the same one.
"""

from __future__ import annotations

ROUTES = ("round-robin", "sticky")


class Router:
    def __init__(self, urls: list[str], route: str | None = None):
        if not urls or len(set(urls)) != len(urls):
            raise ValueError(f"need one or more different server URLs, got {urls}")
        if route is not None and route not in ROUTES:
            raise ValueError(f"unknown route {route!r}, want one of {', '.join(ROUTES)}")
        if len(urls) > 1 and route is None:
            raise ValueError(f"several servers need --route ({' or '.join(ROUTES)})")
        self.urls, self.route = urls, route
        self._next = 0
        self._home: dict[str, int] = {}  # sticky: active job -> server index

    # Safe without locks: asyncio is single-threaded and nothing here awaits.
    def pick(self, job_id: str) -> int:
        """Server index for this job's next turn."""
        if len(self.urls) == 1:
            return 0
        if self.route == "round-robin":
            i = self._next
            self._next = (i + 1) % len(self.urls)
            return i
        if job_id not in self._home:
            active = list(self._home.values())
            self._home[job_id] = min(range(len(self.urls)), key=active.count)
        return self._home[job_id]

    def job_done(self, job_id: str) -> None:
        """The job finished or failed, so it no longer counts as active."""
        self._home.pop(job_id, None)


def parse_servers(arg: str) -> list[str]:
    """'http://a:8001, http://b:8002/' -> ['http://a:8001', 'http://b:8002']."""
    return [u.strip().rstrip("/") for u in arg.split(",") if u.strip()]


def load_split(records: list, n: int) -> list[dict]:
    """Per server: jobs started there, turns, and turns that came from another server."""
    out = [{"jobs_started": 0, "turns": 0, "turns_moved_in": 0} for _ in range(n)]
    last: dict[str, int] = {}
    for r in sorted(records, key=lambda r: (r.job_id, r.turn)):
        s = out[r.server]
        s["turns"] += 1
        s["jobs_started"] += r.turn == 0
        s["turns_moved_in"] += last.get(r.job_id, r.server) != r.server
        last[r.job_id] = r.server
    total = len(records)
    for s in out:
        s["turn_share"] = s["turns"] / total if total else None
    return out
