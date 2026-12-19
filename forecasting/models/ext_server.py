"""
Persistent server process in a separate virtual environment, shared by the
TabPFN-3 and TimesFM-3 wrappers.

Protocol (newline-delimited, as for the TimesFM 2.5 and Kumo servers):
    startup: READY|key=value|key=value...
    stdin:   <in_path>|<out_path>
    stdout:  OK|<out_path>   or   ERROR|<message>
Input and output are numpy files (.npz in, .npy out).
"""
import atexit
import os
import subprocess
import tempfile
import threading
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
FORECASTING = REPO_ROOT / "forecasting"


class ExtServer:
    def __init__(self, label: str, venv: str, script: str, setup_hint: str, args: tuple = ()):
        self.label = label
        self.args = [str(a) for a in args]          # command-line arguments of the server script
        self.python = REPO_ROOT / venv / "bin" / "python"
        self.script = FORECASTING / "servers" / script
        self.setup_hint = setup_hint
        self.proc = None
        self.stderr = None
        self.info = {}              # key=value pairs of the READY line
        self.lock = threading.Lock()
        _servers.append(self)

    def stderr_tail(self, n_lines: int = 30) -> str:
        if self.stderr is None:
            return ""
        try:
            self.stderr.seek(0)
            text = self.stderr.read().decode("utf-8", errors="replace")
        except (OSError, ValueError):
            return ""
        lines = [l for l in text.splitlines() if l.strip()]
        if not lines:
            return ""
        return f"\n{self.label} server stderr (last lines):\n" + "\n".join(lines[-n_lines:])

    def get(self):
        with self.lock:
            if self.proc is None or self.proc.poll() is not None:
                if not self.python.exists():
                    raise RuntimeError(f"{self.python} not found. Create the environment: {self.setup_hint}")
                if self.stderr is not None:
                    self.stderr.close()
                self.stderr = tempfile.TemporaryFile()
                self.proc = subprocess.Popen(
                    [str(self.python), str(self.script), *self.args],
                    stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self.stderr, text=True,
                )
                ready = self.proc.stdout.readline().strip()
                if not ready.startswith("READY|"):
                    raise RuntimeError(f"{self.label} server failed to start: {ready!r}{self.stderr_tail()}")
                self.info = dict(kv.split("=", 1) for kv in ready.split("|")[1:] if "=" in kv)
                print(f"{self.label} server: {ready}", flush=True)
        return self.proc

    def request(self, arrays: dict, expected_len: int) -> np.ndarray:
        """Send the arrays (.npz), return the forecast (.npy) after checking length and finiteness."""
        fd_in, in_path = tempfile.mkstemp(suffix=".npz")
        fd_out, out_path = tempfile.mkstemp(suffix=".npy")
        os.close(fd_in)
        os.close(fd_out)
        try:
            np.savez(in_path, **arrays)
            proc = self.get()
            proc.stdin.write(f"{in_path}|{out_path}\n")
            proc.stdin.flush()
            response = proc.stdout.readline().strip()
            if response != f"OK|{out_path}":
                tail = "" if response.startswith("ERROR|") else self.stderr_tail()
                raise RuntimeError(f"{self.label} server error: {response!r}{tail}")
            y_pred = np.load(out_path)
        finally:
            for p in (in_path, out_path):
                try:
                    os.remove(p)
                except OSError:
                    pass
        if len(y_pred) != expected_len:
            raise RuntimeError(f"{self.label} returned {len(y_pred)} values, expected {expected_len}")
        if not np.all(np.isfinite(y_pred)):
            raise RuntimeError(f"{self.label} returned non-finite values")
        return y_pred


_servers = []


@atexit.register
def _cleanup():
    for s in _servers:
        if s.proc and s.proc.poll() is None:
            s.proc.terminate()
