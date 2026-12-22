"""Simulate a router in front of several vLLM instances with KV pins.

Every engine step is simulated: admission, prefill in chunks, decode, block
growth, preemption, LRU eviction, pins with a TTL, job-aware queue order and
an optional CPU copy of the cache. Only sizes and times are simulated; there
is no model. docs/router-sim.md lists every assumption.

Policies:
    round-robin  each turn goes to the next instance
    sticky       first turn to the instance with the fewest unfinished jobs, then fixed
    ours         highest (prefill time saved by cached tokens - queueing delay),
                 where the delay uses each pin's remaining TTL
    ours-no-ttl  same score, but every existing pin is assumed to have T/2 left
"""

from __future__ import annotations

import heapq
import itertools
from collections import OrderedDict
from dataclasses import dataclass, field

from kvlease.bench.workload import Job

BLOCK = 16                # tokens per KV block
FIRST_EXTRA, TURN_EXTRA = 46, 14  # chat-template tokens, measured on abl-stock-a12-p1
SHARED_TOKENS = 32        # system prompt, cached for everyone (2 blocks)
POLICIES = ("round-robin", "sticky", "ours", "ours-no-ttl")


@dataclass(frozen=True)
class Config:
    instances: int = 1
    blocks: int = 1024          # GPU KV blocks per instance
    cpu_blocks: int = 0         # CPU KV blocks per instance; 0 = no offload
    ttl: float = 2.0            # pin TTL in seconds; 0 = no pins
    reorder: bool = True        # pinned jobs first, then oldest job
    step_s: float = 0.01507     # time of a decode step (8B, fitted)
    seq_s: float = 1.4e-5       # extra per running request in a step
    prefill_s: float = 1.94e-4  # per prefill token (8B, fitted)
    load_s: float = 1.15e-5     # CPU to GPU reload per token (assumed 10 GB/s)
    budget: int = 2048          # tokens per step (vLLM's default)
    mean_out: float = 80.0      # router's guess of a turn's output length
    cap_wait: bool = True       # router assumes pins are dropped once running requests end


@dataclass(eq=False)
class Req:
    job: str
    job_t: float                # when the job started
    t: float                    # when this turn was sent
    prompt: int
    out: int
    last: bool
    gen: int = 0                # tokens generated so far
    todo: int = 0               # prefill tokens left
    held: int = 0               # blocks held
    on_done: tuple = ()

    @property
    def ctx(self) -> int:
        return self.prompt + self.gen


def blocks_for(tokens: int) -> int:
    return -(-tokens // BLOCK)


class Engine:
    def __init__(self, c: Config):
        self.c = c
        self.running: list[Req] = []
        self.loading: list[tuple[float, Req]] = []   # CPU reloads in flight
        self.waiting: list[Req] = []
        self.pins: dict[str, tuple[int, int, float]] = {}  # job: held, cached blocks, expiry
        self.lru: OrderedDict[str, int] = OrderedDict()    # unpinned cached blocks, oldest first
        self.cpu: OrderedDict[str, int] = OrderedDict()
        self.free = c.blocks    # not held by a request or pin; includes the lru blocks
        self.link_free = 0.0
        self.prefill = self.hit_gpu = self.hit_cpu = self.preempted = 0
        self.busy = False

    # -- memory --
    def _take(self, n: int) -> None:
        """Take n free blocks: empty ones first, then evict the oldest job's tail."""
        self.free -= n
        assert self.free >= 0
        over = sum(self.lru.values()) - self.free
        while over > 0:
            job, k = next(iter(self.lru.items()))
            cut = min(k, over)
            over -= cut
            if cut == k:
                del self.lru[job]
            else:
                self.lru[job] = k - cut

    def _to_lru(self, job: str, held: int, cached: int) -> None:
        self.free += held
        self.lru[job] = max(cached, self.lru.pop(job, 0))

    def _store_cpu(self, job: str, cached: int) -> None:
        if not self.c.cpu_blocks:
            return
        self.cpu[job] = max(cached, self.cpu.pop(job, 0))
        total = sum(self.cpu.values())
        while total > self.c.cpu_blocks:
            total -= self.cpu.popitem(last=False)[1]

    def unpin(self, job: str) -> None:
        if job in self.pins:
            held, cached, _ = self.pins.pop(job)
            self._to_lru(job, held, cached)

    def expire(self, now: float) -> None:
        """Release expired pins, except for jobs whose next turn is waiting."""
        if not self.pins:
            return
        due = [j for j, p in self.pins.items() if now >= p[2]]
        if due:
            back = {r.job for r in self.waiting}
            for j in due:
                if j not in back:
                    self.unpin(j)

    def _unpin_for_pressure(self, job: str) -> bool:
        others = [(p[2], j) for j, p in self.pins.items() if j != job]
        if not others:
            return False
        self.unpin(min(others)[1])
        return True

    # -- what a request would find here --
    def gpu_cached(self, job: str) -> int:
        return self.pins[job][1] if job in self.pins else self.lru.get(job, 0)

    def need(self, r: Req) -> int:
        """Free blocks this waiting request takes when admitted."""
        n = blocks_for(r.ctx)
        return n - min(self.pins[r.job][1], n) if r.job in self.pins else n

    def order(self, r: Req) -> tuple:
        if not self.c.reorder:
            return (0, 0.0, 0.0)  # stable sort keeps arrival order
        return (r.job not in self.pins, r.job_t, r.t)

    # -- one step --
    def _preempt(self) -> Req:
        r = self.running.pop()
        cached = (r.ctx - r.todo - (1 if r.todo == 0 else 0)) // BLOCK
        self._to_lru(r.job, r.held, cached)
        self._store_cpu(r.job, cached)
        r.held = r.todo = 0
        self.waiting.insert(0, r)
        self.preempted += 1
        return r

    def _admit(self, r: Req, now: float) -> bool:
        while self.need(r) > self.free:
            if self.running or self.loading or not self._unpin_for_pressure(r.job):
                return False
        most = (r.ctx - 1) // BLOCK  # vLLM always recomputes the last token
        gpu = min(self.gpu_cached(r.job), most)
        self.unpin(r.job)            # hand the pinned blocks to this request
        self.lru.pop(r.job, None)
        r.held = blocks_for(r.ctx)
        self._take(r.held)
        cpu = max(0, min(self.cpu.get(r.job, 0), most) - gpu)
        hit = max((gpu + cpu) * BLOCK, SHARED_TOKENS)
        self.hit_gpu += max(gpu * BLOCK, SHARED_TOKENS)
        self.hit_cpu += cpu * BLOCK
        r.todo = r.ctx - hit
        self.prefill += r.todo
        if cpu:
            self.link_free = max(now, self.link_free) + cpu * BLOCK * self.c.load_s
            self.loading.append((self.link_free, r))
        else:
            self.running.append(r)
        return True

    def step(self, now: float) -> tuple[float, list[Req]] | None:
        """Schedule one step. Returns (duration, requests that produce a token),
        or None if there is nothing to run now."""
        self.expire(now)
        if self.loading:
            self.running += [r for t, r in self.loading if t <= now]
            self.loading = [x for x in self.loading if x[0] > now]
        budget, tokens, made, stopped = self.c.budget, 0, [], False
        i = 0
        while i < len(self.running):
            r = self.running[i]
            if r.todo:
                n = min(r.todo, budget)
                r.todo -= n
                budget -= n
                tokens += n
                if n and not r.todo:
                    made.append(r)
            else:
                gone = False
                while r.prompt + r.gen > r.held * BLOCK:
                    if self.free:
                        self._take(1)
                        r.held += 1
                    elif not self._unpin_for_pressure(r.job):
                        stopped = True
                        victim = self._preempt()
                        if victim in made:
                            made.remove(victim)
                        if victim is r:
                            gone = True
                            break
                if gone:
                    break
                budget -= 1
                made.append(r)
            i += 1
        if not stopped and self.waiting:
            self.waiting.sort(key=self.order)
            while self.waiting and budget > 0 and self._admit(self.waiting[0], now):
                r = self.waiting.pop(0)
                if self.running and self.running[-1] is r:
                    n = min(r.todo, budget)
                    r.todo -= n
                    budget -= n
                    tokens += n
                    if not r.todo:
                        made.append(r)
        if not tokens and not made:
            return None
        return self.c.step_s + self.c.seq_s * len(self.running) + self.c.prefill_s * tokens, made

    def finish_step(self, now: float, made: list[Req]) -> list[Req]:
        done = []
        for r in made:
            r.gen += 1
            if r.gen == r.out:
                self.running.remove(r)
                cached = (r.ctx - 1) // BLOCK
                self._store_cpu(r.job, cached)
                if r.last or self.c.ttl <= 0:
                    self._to_lru(r.job, r.held, cached)
                else:
                    self.pins[r.job] = (r.held, cached, now + self.c.ttl)
                done.append(r)
        return done


def score(e: Engine, r: Req, now: float, use_ttl: bool) -> float:
    """Prefill seconds saved by cached tokens minus expected queueing seconds.
    Read-only: asking must not change the engine."""
    c = e.c
    mine = e.order(r)
    ahead = [w for w in e.waiting if e.order(w) <= mine]
    ahead_need = sum(e.need(w) for w in ahead)
    most = (r.ctx - 1) // BLOCK

    # Saved: pinned blocks are safe; unpinned ones may be evicted by the queue ahead.
    gpu = e.gpu_cached(r.job)
    if gpu and r.job not in e.pins:
        older = sum(k for _, k in itertools.takewhile(lambda x: x[0] != r.job, e.lru.items()))
        empty = e.free - sum(e.lru.values())
        gpu -= min(gpu, max(0, ahead_need - empty - older))
    gpu = min(gpu, most)
    cpu = max(0, min(e.cpu.get(r.job, 0), most) - gpu)
    saved = BLOCK * (c.prefill_s * (gpu + cpu) - c.load_s * cpu)

    # Wait: prefill already queued, plus time until enough blocks are free.
    queued = sum(x.todo for x in e.running)
    for w in ahead:
        hit = min(max(e.gpu_cached(w.job), e.cpu.get(w.job, 0)), (w.ctx - 1) // BLOCK)
        queued += w.ctx - hit * BLOCK
    wait = c.prefill_s * queued
    short = ahead_need + e.need(r) - e.free
    if short > 0:
        tick = c.step_s + c.seq_s * len(e.running)
        frees, idle_at = [], 0.0
        for x in e.running + [x for _, x in e.loading]:
            end = tick * max(c.mean_out - x.gen, 0.25 * c.mean_out) + c.prefill_s * x.todo
            idle_at = max(idle_at, end)
            frees.append((end if x.last else end + c.ttl, x.held))
        back = {w.job for w in e.waiting} | {r.job}
        for job, (held, _, expiry) in e.pins.items():
            if job not in back:
                frees.append((max(0.0, expiry - now) if use_ttl else c.ttl / 2, held))
        for t, held in sorted(frees):
            short -= held
            if short <= 0:
                break
        else:
            t = max([idle_at] + [t for t, _ in frees])
        # Once nothing runs, the engine drops pins itself.
        wait += min(t, idle_at) if c.cap_wait or not e.running else t
    return saved - wait


@dataclass
class Result:
    jct: list[float] = field(default_factory=list)
    span: float = 0.0
    turns: int = 0
    moves: int = 0
    differ: int = 0             # turns where ours and ours-no-ttl disagree on the same state
    short: int = 0              # turns where some instance lacked free blocks
    prefill: int = 0
    prompt: int = 0
    hit_gpu: int = 0
    hit_cpu: int = 0
    preempted: int = 0


def simulate(jobs: list[Job], agents: int, policy: str, c: Config) -> Result:
    if policy not in POLICIES:
        raise ValueError(f"unknown policy {policy!r}")
    engines = [Engine(c) for _ in range(c.instances)]
    active = [0] * c.instances      # unfinished jobs whose last turn went here
    home: dict[str, int] = {}
    res, seq, rr = Result(), itertools.count(), itertools.count()
    events: list[tuple] = []        # (time, seq, kind, payload)
    queue = iter(jobs)

    def push(t, kind, *x):
        heapq.heappush(events, (t, next(seq), kind, x))

    def next_job(now):
        j = next(queue, None)
        if j is not None:
            push(now, "turn", j, 0, 0, now)

    def best(r, now, use_ttl):
        s = [round(score(e, r, now, use_ttl), 3) for e in engines]
        old = home.get(r.job)
        return min(range(len(s)), key=lambda i: (-s[i], i != old, active[i], i))

    def route(r, now):
        old = home.get(r.job)
        if policy == "round-robin":
            return next(rr) % len(engines)
        if policy == "sticky":
            return old if old is not None else min(range(len(engines)), key=lambda i: (active[i], i))
        i = best(r, now, policy == "ours")
        res.differ += i != best(r, now, policy != "ours")
        return i

    def kick(e, now):
        if e.busy:
            return
        s = e.step(now)
        if s:
            e.busy = True
            push(now + s[0], "step", e, s[1])
        elif e.loading:
            push(min(t for t, _ in e.loading), "wake", e)
        else:
            assert not e.waiting and not e.running, "engine is stuck"

    for _ in range(agents):
        next_job(0.0)
    while events:
        now, _, kind, x = heapq.heappop(events)
        if kind == "turn":
            j, k, prev, start = x
            t = j.turns[k]
            r = Req(j.job_id, start, now, prev + t.new_input_tokens + (TURN_EXTRA if k else FIRST_EXTRA),
                    t.output_tokens, k == len(j.turns) - 1, on_done=(j, k, start))
            res.turns += 1
            res.prompt += r.prompt
            res.short += any(e.need(r) > e.free for e in engines)
            i, old = route(r, now), home.get(r.job)
            if old != i:
                if old is not None:
                    res.moves += 1
                    active[old] -= 1
                    engines[old].unpin(r.job)   # the router releases the pin left behind
                active[i] += 1
                home[r.job] = i
            engines[i].waiting.append(r)
            kick(engines[i], now)
        elif kind == "wake":
            kick(x[0], now)
        else:
            e, made = x
            e.busy = False
            for r in e.finish_step(now, made):
                j, k, start = r.on_done
                if r.last:
                    res.jct.append(now - start)
                    active[home[r.job]] -= 1
                    next_job(now)
                else:
                    push(now + j.turns[k].tool_seconds, "turn", j, k + 1, r.ctx, start)
            kick(e, now)
            res.span = now
    for e in engines:
        assert not e.running and not e.waiting and not e.loading
        assert e.free + sum(p[0] for p in e.pins.values()) == c.blocks, "blocks leaked"
        res.prefill += e.prefill
        res.hit_gpu += e.hit_gpu
        res.hit_cpu += e.hit_cpu
        res.preempted += e.preempted
    return res
