"""N-agent workloads: same jobs in the same queue order for every N, sizes copied from the trace."""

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


def test_every_n_gets_the_same_queue(tmp_path):
    sizes = sizes_from_trace(TRACE)
    ws = {n: make_workload(48, n, seed=5, sizes=sizes, like="t.json") for n in (4, 8, 12, 16, 5)}
    for n, w in ws.items():  # 5 does not divide 48, which is fine with a shared queue
        assert w.jobs == ws[4].jobs  # same jobs, same order: identical total work
        assert w.agents == n
        assert w.meta["arrival"] == {"mode": "closed_loop", "agents": n, "queue": "shared, in job order",
                                     "start": "all agents start at t=0"}
    assert [j.job_id for j in ws[4].jobs] == [f"job-{i:04d}" for i in range(48)]
    for j in ws[4].jobs:
        lo, hi = sizes["turns_per_job"]
        assert lo <= len(j.turns) <= hi and j.arrival_s == 0.0
        assert 1000 <= j.turns[0].new_input_tokens <= 1700
        assert all(100 <= t.new_input_tokens <= 380 for t in j.turns[1:])
        assert all(40 <= t.output_tokens <= 120 for t in j.turns)

    p = tmp_path / "agents-8.json"
    save_workload(ws[8], p)
    back = load_workload(p)
    assert back.agents == 8 and back.jobs == ws[8].jobs
    assert back.meta["generator"] == {"script": "python -m kvlease.bench.make_agents", "seed": 5,
                                      "total_jobs": 48, "like": "t.json", **sizes}


def test_pause_seed_redraws_only_pauses():
    sizes = {"turns_per_job": [4, 6], "first_input_tokens": [1041, 1723], "tool_output_tokens": [100, 380],
             "output_tokens": [41, 119], "tool_seconds_mean": 1.467}
    base = make_workload(48, 8, seed=1, sizes=sizes, like="t.json")
    # No pause seed: exactly the workload every earlier run used.
    assert make_workload(48, 8, seed=1, sizes=sizes, like="t.json", pause_seed=None).jobs == base.jobs
    assert "pause_seed" not in base.meta["generator"]

    p1 = make_workload(48, 8, seed=1, sizes=sizes, like="t.json", pause_seed=1)
    p2 = make_workload(48, 8, seed=1, sizes=sizes, like="t.json", pause_seed=2)
    assert p1.meta["generator"] == {**base.meta["generator"], "pause_seed": 1}
    assert make_workload(48, 8, seed=1, sizes=sizes, like="t.json", pause_seed=1).jobs == p1.jobs

    def strip(jobs):  # everything but the pauses
        return [(j.job_id, [(t.new_input_tokens, t.output_tokens) for t in j.turns]) for j in jobs]

    def pauses(jobs):
        return [t.tool_seconds for j in jobs for t in j.turns]

    assert strip(p1.jobs) == strip(p2.jobs) == strip(base.jobs)
    assert pauses(p1.jobs) != pauses(base.jobs) and pauses(p1.jobs) != pauses(p2.jobs)
    for jobs in (p1.jobs, p2.jobs):
        for j in jobs:  # pause only between turns
            assert j.turns[-1].tool_seconds == 0.0 and all(t.tool_seconds > 0 for t in j.turns[:-1])

    many = make_workload(2000, 8, seed=1, sizes=sizes, like="t.json", pause_seed=3)
    xs = [x for x in pauses(many.jobs) if x > 0]
    assert abs(sum(xs) / len(xs) - 1.467) < 0.05


def test_pause_mix_keeps_jobs_and_mean_and_splits_short_from_long():
    sizes = {"turns_per_job": [4, 6], "first_input_tokens": [1041, 1723], "tool_output_tokens": [100, 380],
             "output_tokens": [41, 119], "tool_seconds_mean": 1.467}
    exp1 = make_workload(48, 8, seed=1, sizes=sizes, like="t.json", pause_seed=1)
    # The default is the single exponential, recorded exactly as before.
    assert make_workload(48, 8, seed=1, sizes=sizes, like="t.json", pause_seed=1, pause_dist="exp").jobs == exp1.jobs
    assert "pause_dist" not in exp1.meta["generator"]
    with pytest.raises(ValueError):  # drawn from the pause seed, so it needs one
        make_workload(48, 8, seed=1, sizes=sizes, like="t.json", pause_dist="mix")

    mix1 = make_workload(48, 8, seed=1, sizes=sizes, like="t.json", pause_seed=1, pause_dist="mix")
    g = mix1.meta["generator"]
    assert g["pause_dist"] == "mix" and g["pause_seed"] == 1
    assert g["pause_mix"] == [{"share": 0.7, "mean_s": 0.3}, {"share": 0.3, "mean_s": 4.2}]
    again = make_workload(48, 8, seed=1, sizes=sizes, like="t.json", pause_seed=1, pause_dist="mix")
    assert again.jobs == mix1.jobs  # same pause seed, same pauses

    def shape(jobs):
        return [(j.job_id, [(t.new_input_tokens, t.output_tokens) for t in j.turns]) for j in jobs]

    assert shape(mix1.jobs) == shape(exp1.jobs)
    for j in mix1.jobs:
        assert j.turns[-1].tool_seconds == 0.0 and all(t.tool_seconds > 0 for t in j.turns[:-1])

    many = make_workload(4000, 8, seed=1, sizes=sizes, like="t.json", pause_seed=2, pause_dist="mix")
    xs = [t.tool_seconds for j in many.jobs for t in j.turns[:-1]]
    assert abs(sum(xs) / len(xs) - 1.47) < 0.06
    # More very short and more very long pauses than one exponential with the same mean.
    one = make_workload(4000, 8, seed=1, sizes=sizes, like="t.json", pause_seed=2)
    ys = [t.tool_seconds for j in one.jobs for t in j.turns[:-1]]
    share = lambda v, f: sum(map(f, v)) / len(v)
    assert share(xs, lambda x: x < 0.3) > share(ys, lambda x: x < 0.3) + 0.15
    assert share(xs, lambda x: x > 6) > share(ys, lambda x: x > 6) + 0.03
