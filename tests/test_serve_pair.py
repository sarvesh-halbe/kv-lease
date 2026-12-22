"""Starting two servers on one GPU: who may be on it, and what happens when one fails."""

import subprocess

import pytest

from kvlease.bench import serve_pair
from kvlease.bench.serve import build_command, load_run_config

XML = """<nvidia_smi_log><gpu><processes>
<process_info><pid>10</pid><type>G</type><process_name>/usr/lib/xorg/Xorg</process_name><used_memory>90 MiB</used_memory></process_info>
<process_info><pid>20</pid><type>C</type><process_name>python</process_name><used_memory>{mib}</used_memory></process_info>
</processes></gpu></nvidia_smi_log>"""
OWNERS = {10: 0, 20: 1001}


def _blockers(mib, me):
    return serve_pair.gpu_blockers(serve_pair.parse_gpu_processes(XML.format(mib=mib)), me, OWNERS.get)


def test_only_another_users_big_process_blocks():
    refuse, warn = _blockers("5000 MiB", me=1000)
    assert len(refuse) == 1 and "pid 20" in refuse[0] and "1001" in refuse[0] and not warn
    refuse, warn = _blockers("5000 MiB", me=1001)  # ours
    assert not refuse and warn[0][0] == 20
    assert _blockers("1024 MiB", me=1000) == ([], [])
    assert _blockers("[N/A]", me=1000)[0]          # cannot tell: refuse
    procs = serve_pair.parse_gpu_processes(XML.format(mib="5000 MiB"))
    assert serve_pair.gpu_blockers(procs, 1000, lambda _pid: None)[0]  # unknown owner: refuse


def test_refuses_when_nvidia_smi_fails(monkeypatch):
    def missing(*_a, **_k):
        raise FileNotFoundError("nvidia-smi")
    monkeypatch.setattr(subprocess, "run", missing)
    with pytest.raises(RuntimeError, match="not starting"):
        serve_pair.check_gpu()


CFG = load_run_config("configs/runs/llama3b-awq-1024-x2.json")


def _patch(monkeypatch, blocks=1024, fail_port=None):
    log = []
    monkeypatch.setattr(serve_pair, "check_gpu", lambda ours: log.append("check"))
    monkeypatch.setattr(serve_pair, "stop", lambda port: log.append(f"stop {port}"))

    def launch(cfg):
        log.append(f"start {cfg['port']}")
        if cfg["port"] == fail_port:
            raise RuntimeError("no memory")
        return {"pid": 1, "server": {"port": cfg["port"]}, "kv_cache": {"num_gpu_blocks_reported": blocks}}
    monkeypatch.setattr(serve_pair, "launch", launch)
    return log


def test_starts_in_order_and_checks_the_gpu_each_time(monkeypatch):
    log = _patch(monkeypatch)
    assert len(serve_pair.launch_all(CFG, [8001, 8002])) == 2
    assert log == ["check", "start 8001", "check", "start 8002"]


def test_first_server_is_stopped_if_the_second_fails(monkeypatch):
    log = _patch(monkeypatch, fail_port=8002)
    with pytest.raises(RuntimeError, match="no memory"):
        serve_pair.launch_all(CFG, [8001, 8002])
    assert log[-1] == "stop 8001"


def test_wrong_block_count_stops_the_server(monkeypatch):
    log = _patch(monkeypatch, blocks=900)
    with pytest.raises(RuntimeError, match="900 KV blocks"):
        serve_pair.launch_all(CFG, [8001, 8002])
    assert log == ["check", "start 8001", "stop 8001"]


def test_config_is_two_stock_servers_that_fit():
    cmd = build_command({**CFG, "port": 8002})
    assert cmd[cmd.index("--port") + 1] == "8002" and cmd[cmd.index("--num-gpu-blocks-override") + 1] == "1024"
    assert not any("pin" in c or "offload" in c or "reorder" in c for c in cmd)
    need = 2148 + 1200 + 1792  # MiB, from the memory table in docs/router-check-plan.md
    assert need < CFG["gpu_memory_utilization"] * 12282 < 12282 - need
