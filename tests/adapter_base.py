"""What the tests of the adapters share."""

from __future__ import annotations

import os
import sys
import time
import unittest
from pathlib import Path
from unittest import mock

HERE = Path(__file__).parent
sys.path[:0] = [str(HERE), str(HERE.parent / "src")]

from fake_server import KEY, FakeServer  # noqa: E402
from unplanned.adapters import _core, _train  # noqa: E402


class AdapterBase(unittest.TestCase):
    def setUp(self) -> None:
        self.server = FakeServer()
        self.st = self.server.state
        self.st.lifelike = True
        self.addCleanup(self.server.close)
        nap = mock.patch("time.sleep", lambda s, real=time.sleep: real(min(s, 0.01)))
        nap.start()
        self.addCleanup(nap.stop)
        env = mock.patch.dict(os.environ, {"UNPLANNED_API_KEY": KEY, "UNPLANNED_BASE_URL": self.server.url})
        env.start()
        self.addCleanup(env.stop)
        self.hub = _core.hub()
        # Before the server goes: nothing may be open at the end of any test, and this looks for it.
        self.addCleanup(self.nothing_left)

    def nothing_left(self) -> None:
        _core.close_all()

    def no_world_runs(self) -> None:
        """On the server: every run has its verdict or was stopped, every environment is closed."""
        end = time.monotonic() + 5
        while time.monotonic() < end:
            runs = [r["id"] for r in self.st.runs.values() if r["state"] not in ("passed", "failed", "scored", "stopped")]
            envs = [e["view"]["id"] for e in self.st.envs.values() if e["view"]["state"] != "closed"]
            if not runs and not envs:
                return
            time.sleep(0.01)
        self.fail(f"left running: {runs} {envs}")

    def close_pools(self) -> None:
        for p in list(self.hub._pools.values()):
            p.close()

    def count(self, method: str, path: str) -> int:
        return sum(r == (method, path) for r in self.st.requests)


__all__ = ["AdapterBase", "_core", "_train"]
