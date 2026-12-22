"""Throughput vs offload size: offload runs grouped by label and size, others as a flat line."""

import pytest

from kvlease.bench.plot_offload import load, plot
from tests.test_plots import write_run


def test_groups_by_label_and_size_with_flat_baseline(tmp_path):
    files = [write_run(tmp_path / "s1.jsonl", "stock", 12, 0.1, 1.0, 2.0),
             write_run(tmp_path / "s2.jsonl", "stock", 12, 0.1, 1.0, 4.0),
             write_run(tmp_path / "o2.jsonl", "off2", 12, 0.1, 1.0, 2.0, total=0.5, offload=2),
             write_run(tmp_path / "o4.jsonl", "off4", 12, 0.1, 1.0, 1.0, total=0.6, offload=4),
             write_run(tmp_path / "p2.jsonl", "pin2", 12, 0.1, 1.0, 1.0, total=0.6, offload=2)]
    lines, flat = load(files, {"stock": "Stock", "off2": "Offload", "off4": "Offload", "pin2": "Pin"})
    assert list(lines) == ["Offload", "Pin"]
    assert dict(lines["Offload"]) == {2.0: [0.5], 4.0: [1.0]}
    assert flat == {"Stock": [0.5, 0.25]}
    pytest.importorskip("matplotlib")
    out = tmp_path / "t.png"
    plot(lines, flat, str(out), "t")
    assert out.read_bytes()[:4] == b"\x89PNG"
