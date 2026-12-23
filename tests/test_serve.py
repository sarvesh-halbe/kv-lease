"""Run config -> vLLM command, and reading the KV cache size back."""

import json

import pytest

from kvlease.bench.serve import (build_command, load_run_config, parse_cache_config,
                                 parse_kv_cache_tokens, server_env, server_settings)

CFG = {"name": "t", "model": "m", "port": 8000, "gpu_memory_utilization": 0.5,
       "num_gpu_blocks": None, "max_model_len": None, "workload": "w.json"}


def test_command_passes_memory_and_omits_blocks_when_unset():
    cmd = build_command(CFG)
    assert cmd[1:3] == ["serve", "m"]
    assert cmd[cmd.index("--gpu-memory-utilization") + 1] == "0.5"
    assert cmd[cmd.index("--port") + 1] == "8000"
    assert "--num-gpu-blocks-override" not in cmd
    assert "--max-model-len" not in cmd


def test_command_passes_block_override_and_context_cap():
    cmd = build_command({**CFG, "num_gpu_blocks": 2000, "max_model_len": 8192})
    assert cmd[cmd.index("--num-gpu-blocks-override") + 1] == "2000"
    assert cmd[cmd.index("--max-model-len") + 1] == "8192"


def test_config_requires_keys_and_defaults_blocks(tmp_path):
    p = tmp_path / "c.json"
    p.write_text(json.dumps({k: v for k, v in CFG.items() if k != "num_gpu_blocks"}))
    cfg = load_run_config(p)
    assert cfg["num_gpu_blocks"] is None and cfg["max_model_len"] is None
    p.write_text(json.dumps({"name": "t"}))
    with pytest.raises(ValueError, match="missing"):
        load_run_config(p)


def test_parse_kv_cache_tokens_takes_last_startup():
    log = ("(EngineCore pid=1) INFO [kv_cache_utils.py:2464] GPU KV cache size: 352,016 tokens, "
           "Maximum concurrency for 32,768 tokens per request: 10.74x\n"
           "... restarted ...\n"
           "(EngineCore pid=2) INFO [kv_cache_utils.py:2464] GPU KV cache size: 32,000 tokens, ...\n")
    assert parse_kv_cache_tokens(log) == 32000
    assert parse_kv_cache_tokens("no such line") is None


def test_parse_cache_config_labels():
    text = ('# HELP vllm:cache_config_info x\n'
            'vllm:cache_config_info{block_size="16",engine="0",num_gpu_blocks="22001"} 1.0\n')
    cc = parse_cache_config(text)
    assert cc["block_size"] == "16" and cc["num_gpu_blocks"] == "22001"


def test_command_asks_for_cached_token_counts():
    assert "--enable-prompt-tokens-details" in build_command(CFG)


def test_stock_config_has_no_fork_flags_or_keys():
    cmd = build_command(CFG)
    assert "--kv-pin-ttl" not in cmd and "--kv-reorder" not in cmd
    # Same settings as before fork keys existed, so old state files still match.
    assert set(server_settings(CFG)) == {"model", "port", "gpu_memory_utilization",
                                         "num_gpu_blocks", "max_model_len"}
    assert server_env(CFG) == {"VLLM_SERVER_DEV_MODE": "1"}


def test_fork_config_uses_its_venv_and_pin_flags(tmp_path):
    venv = tmp_path / "ttl-env"
    (venv / "cuda13").mkdir(parents=True)
    cfg = {**CFG, "venv": str(venv), "kv_pin_ttl": 2.0, "kv_reorder": False}
    with pytest.raises(FileNotFoundError):  # no silent fallback to stock vllm
        build_command(cfg)
    (venv / "bin").mkdir()
    (venv / "bin" / "vllm").touch()
    cmd = build_command(cfg)
    assert cmd[0] == str(venv / "bin" / "vllm")
    assert cmd[cmd.index("--kv-pin-ttl") + 1] == "2.0"
    assert "--kv-reorder" not in cmd
    assert "--kv-reorder" in build_command({**cfg, "kv_reorder": True})
    assert "--kv-reorder-max-wait" not in cmd
    r = build_command({**cfg, "kv_reorder": True, "kv_reorder_max_wait": 0.0})
    assert r[r.index("--kv-reorder-max-wait") + 1] == "0.0"
    assert server_settings({**cfg, "kv_reorder_max_wait": 0.0})["kv_reorder_max_wait"] == 0.0
    assert server_settings(cfg)["kv_pin_ttl"] == 2.0 and server_settings(cfg)["venv"] == str(venv)
    env = server_env(cfg)
    assert env["CUDA_HOME"] == str(venv / "cuda13") and env["PATH"].startswith(str(venv / "bin"))
    assert "--kv-pin-policy" not in cmd and "--kv-pin-ttl-max" not in cmd
    ad = build_command({**cfg, "kv_pin_policy": "adaptive", "kv_pin_ttl_max": 4.0})
    assert ad[ad.index("--kv-pin-policy") + 1] == "adaptive"
    assert ad[ad.index("--kv-pin-ttl-max") + 1] == "4.0"
    assert server_settings({**cfg, "kv_pin_policy": "adaptive"})["kv_pin_policy"] == "adaptive"
    assert "--kv-pin-benefit" not in ad and "kv_pin_benefit" not in server_settings(cfg)
    rb = build_command({**cfg, "kv_pin_benefit": "reload"})
    assert rb[rb.index("--kv-pin-benefit") + 1] == "reload"
    assert server_settings({**cfg, "kv_pin_benefit": "auto"})["kv_pin_benefit"] == "auto"
    assert "--kv-pin-queue-term" not in ad and "--kv-pin-queue-cap" not in ad
    assert "--kv-pin-queue-term" not in build_command({**cfg, "kv_pin_queue_term": False})
    q = build_command({**cfg, "kv_pin_queue_term": True, "kv_pin_queue_cap": 0.5})
    assert "--kv-pin-queue-term" in q and q[q.index("--kv-pin-queue-cap") + 1] == "0.5"
    assert server_settings({**cfg, "kv_pin_queue_term": True})["kv_pin_queue_term"] is True
    # T=0 is still passed explicitly, so the fork runs with pinning off.
    assert build_command({**cfg, "kv_pin_ttl": 0})[-2:] == ["--kv-pin-ttl", "0"]
