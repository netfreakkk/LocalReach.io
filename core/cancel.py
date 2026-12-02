import sys
import time
import ctypes
import threading
import subprocess
from contextlib import contextmanager
from typing import Optional


class JobCancelledError(Exception):
    """Raised whenever a queued or running job is cancelled by the user."""
    pass


_CANCEL_LOCK = threading.Lock()
_CANCEL_EVENTS: dict[str, threading.Event] = {}
_ACTIVE_PROCS: dict[str, set[subprocess.Popen]] = {}


def register_job_cancel_token(job_id: str) -> threading.Event:
    with _CANCEL_LOCK:
        ev = threading.Event()
        _CANCEL_EVENTS[job_id] = ev
        _ACTIVE_PROCS.setdefault(job_id, set())
        return ev


def is_job_cancelled(job_id: str) -> bool:
    if not job_id:
        return False
    with _CANCEL_LOCK:
        ev = _CANCEL_EVENTS.get(job_id)
        return bool(ev and ev.is_set())


def check_cancelled(job_id: str = ""):
    if job_id and is_job_cancelled(job_id):
        raise JobCancelledError(f"Job {job_id} was cancelled by user.")


def request_job_cancel(job_id: str) -> bool:
    """Marks job cancelled and immediately terminates any running FFmpeg/child subprocesses."""
    with _CANCEL_LOCK:
        ev = _CANCEL_EVENTS.get(job_id)
        if ev is None:
            ev = threading.Event()
            _CANCEL_EVENTS[job_id] = ev
        ev.set()
        procs = list(_ACTIVE_PROCS.get(job_id, set()))

    for p in procs:
        try:
            if p.poll() is None:
                p.terminate()
        except Exception:
            pass

    # Force-kill stubborn FFmpeg handles after 1s
    deadline = time.time() + 1.0
    for p in procs:
        while p.poll() is None and time.time() < deadline:
            time.sleep(0.05)
        if p.poll() is None:
            try:
                p.kill()
            except Exception:
                pass
    return True


def cleanup_job_cancel_token(job_id: str):
    with _CANCEL_LOCK:
        _CANCEL_EVENTS.pop(job_id, None)
        _ACTIVE_PROCS.pop(job_id, None)


def run_cancellable_cmd(
    cmd: list[str],
    job_id: str = "",
    cwd: Optional[str] = None,
    capture_output: bool = False,
    timeout: Optional[float] = None,
) -> subprocess.CompletedProcess:
    """
    Drop-in replacement for subprocess.run() that checks cancellation every 200ms
    and kills FFmpeg immediately when the user clicks Cancel.
    """
    check_cancelled(job_id)
    stdout_arg = subprocess.PIPE if capture_output else subprocess.DEVNULL
    stderr_arg = subprocess.PIPE if capture_output else subprocess.DEVNULL

    proc = subprocess.Popen(
        cmd,
        cwd=cwd,
        stdout=stdout_arg,
        stderr=stderr_arg,
        text=capture_output,
    )
    if job_id:
        with _CANCEL_LOCK:
            _ACTIVE_PROCS.setdefault(job_id, set()).add(proc)

    start_t = time.time()
    try:
        out, err = None, None
        while True:
            if job_id and is_job_cancelled(job_id):
                proc.terminate()
                try:
                    proc.wait(timeout=1.5)
                except subprocess.TimeoutExpired:
                    proc.kill()
                raise JobCancelledError(f"Cancelled during command: {cmd[0]}")
            if timeout and (time.time() - start_t) > timeout:
                proc.kill()
                raise subprocess.TimeoutExpired(cmd, timeout)

            try:
                out, err = proc.communicate(timeout=0.2)
                break
            except subprocess.TimeoutExpired:
                continue

        if proc.returncode != 0:
            raise subprocess.CalledProcessError(proc.returncode, cmd, output=out, stderr=err)
        return subprocess.CompletedProcess(cmd, proc.returncode, stdout=out, stderr=err)
    finally:
        if job_id:
            with _CANCEL_LOCK:
                if job_id in _ACTIVE_PROCS:
                    _ACTIVE_PROCS[job_id].discard(proc)


@contextmanager
def prevent_windows_system_sleep():
    """
    Keeps Windows CPU/GPU awake while a batch is processing, while STILL allowing
    the monitor/screen to turn off normally (intentionally omits ES_DISPLAY_REQUIRED).
    """
    ES_CONTINUOUS = 0x80000000
    ES_SYSTEM_REQUIRED = 0x00000001
    applied = False
    if sys.platform == "win32":
        try:
            ctypes.windll.kernel32.SetThreadExecutionState(ES_CONTINUOUS | ES_SYSTEM_REQUIRED)
            applied = True
        except Exception:
            pass
    try:
        yield
    finally:
        if applied and sys.platform == "win32":
            try:
                ctypes.windll.kernel32.SetThreadExecutionState(ES_CONTINUOUS)
            except Exception:
                pass
