from kvlease.bench import plot_results as pr


def test_stats():
    assert pr.stats([1.0, 2.0, 6.0]) == (3.0, 1.0, 6.0)


def test_every_pattern_has_a_pause_seed():
    pats = [f for _, pts in pr.AGENT_LINES + pr.OFFLOAD_LINES for _, f in pts] + [pr.OFFLOAD_STOCK]
    pats += [p.format(A=a, T=t) for _, p in pr.ABLATION_BARS for _, a, t in pr.ABLATION_GROUPS]
    pats += [p.format(A=a) for _, p in pr.QUEUE_BARS for a in pr.QUEUE_AGENTS]
    assert all("{P}" in p for p in pats)


def test_no_run_twice_in_one_plot():
    for lines in (pr.AGENT_LINES, pr.OFFLOAD_LINES):
        pats = [f for _, pts in lines for _, f in pts]
        assert len(set(pats)) == len(pats)


def test_unjoined_names_exist():
    assert pr.UNJOINED <= {n for n, _ in pr.OFFLOAD_LINES}
