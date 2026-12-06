import json
import os
import subprocess
import sys
import time
from types import SimpleNamespace

import psutil
import pytest

from cs336_basics import memory_guard
from cs336_basics.memory_guard import MEMORY_GUARD_EXIT_CODE, MemoryGuardConfig, run_guarded

MIB = 1024**2


def _memory(available_mib):
    return SimpleNamespace(total=16 * 1024**3, available=available_mib * MIB)


def test_low_memory_prevents_launch_without_using_previous_run_progress(tmp_path, monkeypatch):
    log = tmp_path / "training.log"
    log.write_text("[train_bpe 90s] previous run\n")
    monkeypatch.setattr(memory_guard.psutil, "virtual_memory", lambda: _memory(499))

    def unexpected_launch(*args, **kwargs):
        raise AssertionError("Training must not launch under the memory reserve")

    monkeypatch.setattr(memory_guard.subprocess, "Popen", unexpected_launch)
    status = tmp_path / "guard.json"
    code = run_guarded([sys.executable, "-c", "pass"], log_path=log, status_path=status)
    result = json.loads(status.read_text())
    assert code == MEMORY_GUARD_EXIT_CODE
    assert result["status"] == "memory_guard_triggered"
    assert result["last_memory"]["threshold_bytes"] == 500 * MIB
    assert result["pid"] is None
    assert result["last_training_progress"] is None


@pytest.mark.parametrize("child_exit", [0, 7])
def test_exactly_500_mib_is_allowed_and_child_status_propagates(tmp_path, monkeypatch, child_exit):
    monkeypatch.setattr(memory_guard.psutil, "virtual_memory", lambda: _memory(500))
    status = tmp_path / "guard.json"
    code = run_guarded(
        [sys.executable, "-c", f"raise SystemExit({child_exit})"],
        log_path=tmp_path / "training.log",
        status_path=status,
        config=MemoryGuardConfig(check_interval_seconds=0.01),
    )
    assert code == child_exit
    result = json.loads(status.read_text())
    assert result["status"] == ("completed" if child_exit == 0 else "failed")


@pytest.mark.skipif(os.name != "posix", reason="Exercises WSL/POSIX process-session cleanup")
def test_runtime_low_memory_stops_workers_and_leaves_unrelated_process(tmp_path, monkeypatch):
    pids_path = tmp_path / "pids.json"
    log = tmp_path / "training.log"
    deadline = time.monotonic() + 10

    def simulated_memory():
        return _memory(499 if pids_path.exists() or time.monotonic() >= deadline else 2000)

    monkeypatch.setattr(memory_guard.psutil, "virtual_memory", simulated_memory)
    # Ignore TERM in the root to exercise the forced-stop fallback as well.
    experiment = (
        "import json, os, signal, subprocess, sys, time\n"
        "from pathlib import Path\n"
        "signal.signal(signal.SIGTERM, signal.SIG_IGN)\n"
        "worker = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(30)'])\n"
        f"with Path({str(log)!r}).open('a') as f: f.write('[train_bpe 3s] test-stage\\n')\n"
        f"Path({str(pids_path)!r}).write_text(json.dumps([os.getpid(), worker.pid]))\n"
        "time.sleep(30)\n"
    )
    unrelated = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"])
    try:
        status = tmp_path / "guard.json"
        code = run_guarded(
            [sys.executable, "-c", experiment],
            log_path=log,
            status_path=status,
            config=MemoryGuardConfig(check_interval_seconds=0.01, terminate_grace_seconds=0.1),
        )
        assert code == MEMORY_GUARD_EXIT_CODE
        assert unrelated.poll() is None
        result = json.loads(status.read_text())
        assert result["status"] == "memory_guard_triggered"
        assert result["cleanup_complete"]
        assert result["last_training_progress"] == "[train_bpe 3s] test-stage"
        assert result["child_returncode"] < 0
        for pid in json.loads(pids_path.read_text()):
            try:
                assert psutil.Process(pid).status() == psutil.STATUS_ZOMBIE
            except psutil.NoSuchProcess:
                pass
    finally:
        unrelated.terminate()
        unrelated.wait(timeout=5)


@pytest.mark.parametrize(
    "settings",
    [{"min_available_mib": -1}, {"min_available_mib": float("nan")}, {"check_interval_seconds": 0}],
)
def test_reject_invalid_guard_settings(settings):
    with pytest.raises(ValueError):
        MemoryGuardConfig(**settings)


def test_compact_runner_enables_500_mib_guard_by_default(tmp_path, monkeypatch):
    from scripts import train_owt_bpe_compact as runner

    corpus = tmp_path / "corpus.txt"
    corpus.write_bytes(b"small corpus")
    monkeypatch.setattr(runner, "ROOT", tmp_path)
    monkeypatch.setattr(runner, "INPUT_PATH", corpus)
    monkeypatch.setattr(runner, "OUTPUT_DIR", tmp_path / "artifacts")
    monkeypatch.setattr(runner, "OUTPUT_STEM", "guarded-smoke")
    monkeypatch.delenv("_CS336_BPE_GUARD_CHILD", raising=False)
    monkeypatch.delenv("BPE_MIN_AVAILABLE_MIB", raising=False)
    monkeypatch.setattr(memory_guard.psutil, "virtual_memory", lambda: _memory(499))

    assert runner.guarded_main() == MEMORY_GUARD_EXIT_CODE
    status = json.loads((tmp_path / "artifacts/guarded-smoke-memory-guard.json").read_text())
    assert status["config"]["min_available_mib"] == 500
    assert status["status"] == "memory_guard_triggered"
    assert status["pid"] is None
