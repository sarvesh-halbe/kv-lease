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
