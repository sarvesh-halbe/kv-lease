import pytest

from kvlease.bench.make_agents import make_workload, sizes_from_trace
from kvlease.bench.workload import Job, Turn, load_jobs
from kvlease.sim.router_sim import BLOCK, POLICIES, Config, Engine, Req, score, simulate

SIZES = sizes_from_trace(load_jobs("configs/smoke.json"))


def jobs(n, agents=8, seed=100):
    return make_workload(n, agents, seed, SIZES, "", seed).jobs


def pinned(e, job, blocks, expiry):
    e.pins[job] = (blocks, blocks, expiry)
    e.free -= blocks


def test_one_job_has_the_expected_time_and_prefill():
    c = Config(ttl=0)
    r = simulate([Job("a", 0, [Turn(1000, 10, 1.0), Turn(100, 5, 0.0)])], 1, "sticky", c)
    second = 1046 + 10 + 100 + 14
    cached = (1046 + 9) // BLOCK * BLOCK
    assert r.prefill == 1046 - 32 + second - cached
    assert r.jct[0] == pytest.approx(1.0 + 15 * (c.step_s + c.seq_s) + r.prefill * c.prefill_s)


@pytest.mark.parametrize("policy", POLICIES)
@pytest.mark.parametrize("cpu", [0, 2000])
def test_every_policy_finishes_every_job_under_pressure(policy, cpu):
    # simulate() itself asserts that no blocks leak and no engine is stuck
    r = simulate(jobs(48, 32), 32, policy, Config(instances=2, blocks=500, cpu_blocks=cpu))
    assert len(r.jct) == 48 and r.preempted > 0
    assert r.moves == 0 or policy != "sticky"
    assert (r.hit_cpu > 0) == (cpu > 0)


def test_round_robin_moves_every_turn_with_one_agent():
    r = simulate(jobs(4, 1), 1, "round-robin", Config(instances=2))
    assert r.moves == r.turns - 4


def test_policies_agree_on_one_instance():
    got = {tuple(simulate(jobs(24, 12), 12, p, Config()).jct) for p in POLICIES}
    assert len(got) == 1


def test_ttl_score_prefers_the_pin_that_expires_sooner():
    c = Config(blocks=200, ttl=10)
    soon, late = Engine(c), Engine(c)
    for e, expiry in ((soon, 1.0), (late, 9.0)):
        pinned(e, "other", 180, expiry)
        e.running.append(Req("run", 0, 0, 100, 1000, False, held=10))
        e.free -= 10
    r = Req("new", 0, 0, 800, 50, False)
    assert score(soon, r, 0.0, True) > score(late, r, 0.0, True)
    assert score(soon, r, 0.0, False) == score(late, r, 0.0, False)


def test_expired_pin_is_kept_while_its_job_waits():
    e = Engine(Config())
    pinned(e, "a", 10, 1.0)
    pinned(e, "b", 10, 1.0)
    e.waiting.append(Req("a", 0, 0, 200, 5, False))
    e.expire(2.0)
    assert list(e.pins) == ["a"]


def test_eviction_takes_the_oldest_jobs_tail_first():
    e = Engine(Config(blocks=100))
    e.lru.update(old=60, new=40)
    e._take(50)
    assert dict(e.lru) == {"old": 10, "new": 40}


def test_cached_tokens_and_cheap_reload_raise_the_score():
    e = Engine(Config(cpu_blocks=1000))
    r = Req("a", 0, 0, 1600, 50, False)
    none = score(e, r, 0.0, True)
    e.cpu["a"] = 90
    cpu = score(e, r, 0.0, True)
    e.lru["a"] = 90
    assert none < cpu < score(e, r, 0.0, True)
