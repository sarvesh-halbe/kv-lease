"""In-flight counting: peak, time-weighted mean, and back-to-back jobs not double-counted."""

from kvlease.bench.metrics import in_flight


def test_peak_and_time_weighted_mean():
    # 0-5: 1, 5-10: 2, 10-15: 2 (one ends as one starts), 15-20: 1
    r = in_flight([(0, 10), (5, 15), (10, 20)])
    assert r == {"peak": 2, "mean": 1.5}


def test_back_to_back_jobs_count_once():
    # One closed-loop agent: each job starts exactly when the previous ends.
    assert in_flight([(0, 3), (3, 7), (7, 9)]) == {"peak": 1, "mean": 1.0}


def test_empty():
    assert in_flight([]) is None


def test_fraction_with_all_n_in_flight():
    # Two agents: both busy only from 5 to 15, out of 0 to 20.
    r = in_flight([(0, 10), (5, 15), (10, 20)], n=2)
    assert r["n"] == 2 and r["all_in_flight_fraction"] == 0.5
    # Ramp-down: 3 agents all busy until 6, then one by one they run out of work.
    r = in_flight([(0, 6), (0, 8), (0, 10)], n=3)
    assert r["all_in_flight_fraction"] == 0.6
    assert "all_in_flight_fraction" not in in_flight([(0, 1)])  # open loop: no N
