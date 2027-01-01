"""The OpenEnv adapter behind the real OpenEnv server and its real client, against the fake server.
Skipped where ``openenv`` is not installed."""

from __future__ import annotations

import asyncio
import json
import os
import socket
import subprocess
import sys
import threading
import time
import unittest
import urllib.request

from adapter_base import HERE, AdapterBase, _train
from fake_server import SECRET, real_sleep

try:
    import openenv
except ImportError:
    openenv = None  # type: ignore[assignment]

if openenv:
    import uvicorn
    from openenv import GenericEnvClient
    from unplanned.adapters.openenv import WorldEnvironment, app_of

W = "T-WEB22"


@unittest.skipUnless(openenv, "openenv is not installed")
class OpenEnvTest(AdapterBase):
    def serve(self, *plans) -> str:
        web = uvicorn.Server(uvicorn.Config(app_of(plans), host="127.0.0.1", port=0, log_level="error"))
        t = threading.Thread(target=web.run, daemon=True)
        t.start()
        while not web.started:
            real_sleep(0.01)

        def stop() -> None:
            web.should_exit = True
            t.join(10)

        self.addCleanup(stop)
        return f"http://127.0.0.1:{web.servers[0].sockets[0].getsockname()[1]}"

    def client(self, url: str):
        return GenericEnvClient(base_url=url, message_timeout_s=60)

    def test_an_episode(self) -> None:
        url = self.serve(_train.Plan(W, 2))

        async def go() -> None:
            async with self.client(url) as env:
                for commands, passed in ((["look", "fix", "finish"], True), (["look", "finish"], False)):
                    r = await env.reset(world=W)
                    self.assertTrue(r.observation["text"].startswith("Goal: The shop is down."))
                    self.assertFalse(r.done)
                    total = 0.0
                    for c in commands:
                        self.assertIsNone((await env.state())["passed"])
                        r = await env.step({"command": c})
                        total += r.reward
                        self.assertNotIn(SECRET, json.dumps(r.observation))
                        # Some trainers show the model the whole observation.
                        self.assertLessEqual(set(r.observation), {"text", "turn", "turns_left", "seconds_left", "metadata", "done", "reward"})
                    self.assertTrue(r.done)
                    s = await env.state()
                    self.assertEqual((s["passed"], s["world"], s["step_count"]), (passed, W, len(commands)))
                    self.assertAlmostEqual(s["reward"], total)
                    self.assertTrue(s["variation"]["canonical"])
                    self.assertNotIn(SECRET, json.dumps(s))

        asyncio.run(go())
        self.assertEqual((len(self.st.envs), len(self.st.runs)), (1, 0))
        self.close_pools()
        self.no_world_runs()

    def test_many_sessions_and_one_too_many(self) -> None:
        url = self.serve(_train.Plan(W, 4))

        async def one(wait: asyncio.Event) -> bool:
            async with self.client(url) as env:
                await env.reset()
                await env.step({"command": "fix"})
                r = await env.step({"command": "finish"})
                await wait.wait()
                return r.done and (await env.state())["passed"]

        async def go() -> None:
            wait = asyncio.Event()
            jobs = [asyncio.create_task(one(wait)) for _ in range(4)]
            while len([r for r in self.st.requests if "ops" in r[1]]) == 0 or not all(c.turn for c in next(iter(self.st.envs.values()))["copies"]):
                await asyncio.sleep(0.02)
            with self.assertRaises(Exception):
                async with self.client(url) as env:
                    await env.reset()
            wait.set()
            self.assertEqual(await asyncio.gather(*jobs), [True] * 4)

        asyncio.run(asyncio.wait_for(go(), 30))

    def test_a_client_that_goes_away_gives_its_copy_back(self) -> None:
        url = self.serve(_train.Plan(W, 1))

        async def go() -> None:
            for _ in range(3):
                async with self.client(url) as env:
                    await env.reset()
                    await env.step({"command": "look"})
                for _ in range(200):  # the server notices a little later
                    try:
                        async with self.client(url) as env:
                            await env.reset()
                        break
                    except Exception:
                        await asyncio.sleep(0.02)
                else:
                    self.fail("the copy never came back")

        asyncio.run(go())
        self.assertEqual(len(self.st.envs), 1)
        self.close_pools()
        self.no_world_runs()

    def test_what_is_refused(self) -> None:
        url = self.serve(_train.Plan(W, 2), _train.Plan("always-the-same", 2))

        async def go() -> None:
            for bad in ({}, {"world": "T-NONE2"}, {"index": 2}, {"split": "test", "index": 0}, {"world": W, "colour": "red"}):
                async with self.client(url) as env:
                    with self.subTest(bad), self.assertRaises(Exception):
                        await env.reset(**bad)
            async with self.client(url) as env:
                with self.assertRaises(Exception):
                    await env.step({"command": "look"})

        asyncio.run(go())
        self.assertEqual(self.st.envs, {})

    def test_tasks_and_schema(self) -> None:
        env = WorldEnvironment([_train.Plan(W), _train.Plan("always-the-same")])
        self.assertEqual((env.list_splits(), env.num_tasks("train"), env.get_task("train", 1)), (["train"], 2, {"id": "always-the-same", "index": 1}))
        url = self.serve(_train.Plan(W))
        with urllib.request.urlopen(url + "/schema") as r:
            schema = json.load(r)
        self.assertEqual(schema["action"]["required"], ["command"])  # verifiers and others then send the model's answer as it is
        self.assertEqual(self.st.envs, {})  # looking builds nothing

    def test_a_tool_and_a_seed(self) -> None:
        env = WorldEnvironment([_train.Plan(W, seed=7)])
        self.addCleanup(env.close)
        with self.assertRaisesRegex(ValueError, "seed 7"):
            env.reset(seed=8)
        self.assertEqual(env.reset(seed=7).text[:5], "Goal:")
        self.assertEqual(env.state.variation["seed"], 7)
        from unplanned import Tool
        from unplanned.adapters.openenv import WorldAction

        self.assertEqual(WorldAction(command="", tool="query_metrics", arguments={"query": "up"}).ours(), Tool("query_metrics", {"query": "up"}))
        with self.assertRaises(ValueError):
            WorldAction(command="ls", tool="query_metrics").ours()

    def test_our_error_reaches_the_client(self) -> None:
        self.st.build_error = "no host has room"
        url = self.serve(_train.Plan(W))

        async def go() -> None:
            async with self.client(url) as env:
                with self.assertRaisesRegex(Exception, "no host has room"):
                    await env.reset()

        asyncio.run(go())

    def test_the_command(self) -> None:
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            port = s.getsockname()[1]
        env = {**os.environ, "PYTHONPATH": str(HERE.parent / "src")}
        command = [sys.executable, "-m", "unplanned.adapters.openenv", "--port", str(port), "--copies", "2"]
        bad = subprocess.run([*command, "--world", "T-NONE2"], env=env, capture_output=True, text=True, timeout=60)
        self.assertEqual(bad.returncode, 1, bad.stderr)
        self.assertIn("T-NONE2", bad.stderr)
        p = subprocess.Popen([*command, "--world", W], env=env, stderr=subprocess.DEVNULL)
        try:
            url = f"http://127.0.0.1:{port}"
            end = time.monotonic() + 40
            while True:
                try:
                    urllib.request.urlopen(url + "/health", timeout=2).close()
                    break
                except OSError:
                    self.assertLess(time.monotonic(), end)
                    real_sleep(0.1)
            self.assertEqual(len(self.st.envs), 1)  # built before it listens

            async def go() -> None:
                async with self.client(url) as env:
                    await env.reset()
                    await env.step({"command": "fix"})
                    self.assertTrue((await env.step({"command": "finish"})).done)

            asyncio.run(go())
        finally:
            p.terminate()
            p.wait(30)
        self.no_world_runs()


if __name__ == "__main__":
    unittest.main()
