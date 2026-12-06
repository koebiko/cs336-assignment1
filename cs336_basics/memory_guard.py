"""Supervise an experiment in another process and stop it on low system RAM."""

from __future__ import annotations

import json
import math
import os
import signal
import subprocess
import threading
import time
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path

import psutil

MEMORY_GUARD_EXIT_CODE = 75


@dataclass(frozen=True)
class MemoryGuardConfig:
    min_available_mib: float = 500.0
    check_interval_seconds: float = 0.5
    terminate_grace_seconds: float = 2.0

    def __post_init__(self) -> None:
        values = asdict(self)
        if not all(math.isfinite(value) for value in values.values()):
            raise ValueError("Memory guard settings must be finite")
        if self.min_available_mib < 0:
            raise ValueError("Memory reserve must be non-negative")
        if self.check_interval_seconds <= 0 or self.terminate_grace_seconds < 0:
            raise ValueError("Check interval must be positive and termination grace non-negative")


def _memory_snapshot(config: MemoryGuardConfig) -> dict:
    memory = psutil.virtual_memory()
    threshold = int(config.min_available_mib * 1024**2)
    swap = psutil.swap_memory()
    return {
        "available_bytes": memory.available,
        "total_bytes": memory.total,
        "available_percent": 100 * memory.available / memory.total,
        "threshold_bytes": threshold,
        "swap_used_bytes": swap.used,
        "swap_total_bytes": swap.total,
    }


def _last_training_progress(log_path: Path, start_offset: int = 0) -> str | None:
    if not log_path.exists():
        return None
    with log_path.open("rb") as log:
        log.seek(0, os.SEEK_END)
        log.seek(max(start_offset, log.tell() - 8192))
        lines = log.read().decode("utf-8", errors="replace").splitlines()
    for line in reversed(lines):
        if line.startswith(("[train_bpe ", "[phase complete]")):
            return line
    return None


def _stop_process_tree(child: subprocess.Popen, grace_seconds: float) -> None:
    """Stop only the dedicated experiment session/tree, then reap the direct child."""
    try:
        descendants = psutil.Process(child.pid).children(recursive=True)
    except psutil.NoSuchProcess:
        descendants = []

    if os.name == "posix":
        # Popen starts a new session: the group contains this experiment's workers.
        try:
            os.killpg(child.pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
        started = time.monotonic()
        try:
            child.wait(timeout=grace_seconds)
        except subprocess.TimeoutExpired:
            pass
        # The root can exit before workers do; give them the remaining grace.
        psutil.wait_procs(descendants, timeout=max(0, grace_seconds - (time.monotonic() - started)))
        try:
            os.killpg(child.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        psutil.wait_procs(descendants, timeout=1)
    else:
        try:
            processes = descendants + [psutil.Process(child.pid)]
        except psutil.NoSuchProcess:
            processes = descendants
        for process in reversed(processes):
            try:
                process.terminate()
            except psutil.NoSuchProcess:
                pass
        _, alive = psutil.wait_procs(processes, timeout=grace_seconds)
        for process in alive:
            try:
                process.kill()
            except psutil.NoSuchProcess:
                pass
    child.wait()


class _StopRequested(BaseException):
    def __init__(self, signum: int):
        self.signum = signum


def run_guarded(
    command: Sequence[str],
    *,
    log_path: str | Path,
    status_path: str | Path,
    config: MemoryGuardConfig | None = None,
    cwd: str | Path | None = None,
    env: Mapping[str, str] | None = None,
) -> int:
    """Check system available RAM independently of the experiment's Python GIL.

    Return 75 on memory protection, otherwise propagate the child exit status.
    A preflight check prevents launching when memory is already below the reserve.
    """
    config = config or MemoryGuardConfig()
    log_path, status_path = Path(log_path), Path(status_path)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    status_path.parent.mkdir(parents=True, exist_ok=True)
    log_start_offset = log_path.stat().st_size if log_path.exists() else 0
    started = time.monotonic()
    state = {
        "status": "starting",
        "started_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "command": list(command),
        "config": asdict(config),
        "pid": None,
    }
    child: subprocess.Popen | None = None

    def persist() -> None:
        state["elapsed_seconds"] = time.monotonic() - started
        temporary = status_path.with_name(status_path.name + ".tmp")
        temporary.write_text(json.dumps(state, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        temporary.replace(status_path)

    def report(message: str) -> None:
        line = f"[memory_guard] {message}"
        print(line, flush=True)
        with log_path.open("a", encoding="utf-8") as log:
            log.write(line + "\n")

    def check_memory() -> bool:
        snapshot = _memory_snapshot(config)
        state["last_memory"] = snapshot
        state["minimum_available_bytes"] = min(
            state.get("minimum_available_bytes", snapshot["available_bytes"]), snapshot["available_bytes"],
        )
        return snapshot["available_bytes"] < snapshot["threshold_bytes"]

    def abort_for_memory() -> int:
        snapshot = state["last_memory"]
        state["status"] = "memory_guard_triggered"
        state["exit_code"] = MEMORY_GUARD_EXIT_CODE
        state["last_training_progress"] = _last_training_progress(log_path, log_start_offset)
        report(
            f"可用内存 {snapshot['available_bytes'] / 1024**2:.1f} MiB "
            f"< 保留阈值 {snapshot['threshold_bytes'] / 1024**2:.1f} MiB；停止本次实验及 worker"
        )
        persist()
        if child is not None:
            _stop_process_tree(child, config.terminate_grace_seconds)
            state["child_returncode"] = child.returncode
        state["cleanup_complete"] = True
        persist()
        report(f"实验已停止；原因记录：{status_path}")
        return MEMORY_GUARD_EXIT_CODE

    def handle_stop(signum, _frame) -> None:
        raise _StopRequested(signum)

    previous_sigterm = None
    if threading.current_thread() is threading.main_thread():
        previous_sigterm = signal.signal(signal.SIGTERM, handle_stop)
    try:
        if check_memory():
            return abort_for_memory()
        snapshot = state["last_memory"]
        report(
            f"门禁开启：每 {config.check_interval_seconds:g} 秒检查系统 available；"
            f"当前 {snapshot['available_bytes'] / 1024**2:.1f} MiB，"
            f"保留阈值 {snapshot['threshold_bytes'] / 1024**2:.1f} MiB"
        )
        child = subprocess.Popen(command, cwd=cwd, env=env, start_new_session=os.name == "posix")
        state.update(status="running", pid=child.pid)
        persist()
        while True:
            returncode = child.poll()
            if returncode is not None:
                exit_code = returncode if returncode >= 0 else 128 - returncode
                if returncode != 0:
                    _stop_process_tree(child, config.terminate_grace_seconds)
                state.update(status="completed" if returncode == 0 else "failed", exit_code=exit_code)
                persist()
                return exit_code
            if check_memory():
                return abort_for_memory()
            time.sleep(config.check_interval_seconds)
    except (KeyboardInterrupt, _StopRequested) as error:
        signum = error.signum if isinstance(error, _StopRequested) else signal.SIGINT
        state.update(status="interrupted", exit_code=128 + signum)
        if child is not None:
            _stop_process_tree(child, config.terminate_grace_seconds)
        persist()
        report("实验已中断，子进程已清理")
        return 128 + signum
    except BaseException as error:
        if child is not None:
            _stop_process_tree(child, config.terminate_grace_seconds)
        state.update(status="supervisor_failed", error=f"{type(error).__name__}: {error}")
        persist()
        raise
    finally:
        if previous_sigterm is not None:
            signal.signal(signal.SIGTERM, previous_sigterm)
