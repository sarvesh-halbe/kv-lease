"""N-agent workloads: same jobs for every N, even split, sizes copied from the trace, settings recorded."""

import pytest

from kvlease.bench.make_agents import make_workload, sizes_from_trace
from kvlease.bench.workload import Job, Turn, load_workload, save_workload

TRACE = [
    Job("a", 0.0, [Turn(1000, 40, 1.0), Turn(100, 60, 3.0), Turn(300, 50, 0.0)]),
    Job("b", 1.0, [Turn(1700, 120, 2.0), Turn(380, 45, 0.0)]),
]


def test_sizes_copy_trace_ranges():
    assert sizes_from_trace(TRACE) == {
        "turns_per_job": [2, 3], "first_input_tokens": [1000, 1700],
        "tool_output_tokens": [100, 380], "output_tokens": [40, 120], "tool_seconds_mean": 2.0,
    }


def test_every_n_gets_the_same_jobs_split_evenly(tmp_path):
    sizes = sizes_from_trace(TRACE)
    ws = {n: make_workload(48, n, seed=5, sizes=sizes, like="t.json") for n in (4, 8, 12, 16)}
    for n, w in ws.items():
        assert w.jobs == ws[4].jobs  # identical total work
        assert len(w.agents) == n and all(len(a) == 48 // n for a in w.agents)
        assert sorted(j for a in w.agents for j in a) == sorted(j.job_id for j in w.jobs)
        assert w.agents[1][:2] == ["job-0001", f"job-{1 + n:04d}"]  # round robin
        assert w.meta["arrival"] == {"mode": "closed_loop", "agents": n, "jobs_per_agent": 48 // n,
                                     "start": "all agents start at t=0"}
    for j in ws[4].jobs:
        lo, hi = sizes["turns_per_job"]
        assert lo <= len(j.turns) <= hi and j.arrival_s == 0.0
        assert 1000 <= j.turns[0].new_input_tokens <= 1700
        assert all(100 <= t.new_input_tokens <= 380 for t in j.turns[1:])
        assert all(40 <= t.output_tokens <= 120 for t in j.turns)

    p = tmp_path / "agents-8.json"
    save_workload(ws[8], p)
    back = load_workload(p)
    assert back.agents == ws[8].agents and back.jobs == ws[8].jobs
    assert back.meta["generator"] == {"script": "python -m kvlease.bench.make_agents", "seed": 5,
                                      "total_jobs": 48, "like": "t.json", **sizes}


def test_uneven_split_is_refused():
    with pytest.raises(ValueError, match="evenly"):
        make_workload(10, 4, seed=1, sizes=sizes_from_trace(TRACE), like="t.json")
