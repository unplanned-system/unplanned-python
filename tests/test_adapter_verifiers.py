"""The verifiers adapter inside the real ``verifiers``, with a model that a small server plays, against the fake server.
Skipped where ``verifiers`` is not installed."""

from __future__ import annotations

import asyncio
import os
import unittest
from unittest import mock

from adapter_base import AdapterBase
from fake_server import SECRET
from model_double import ModelDouble

try:
    import verifiers.v1 as vf
except ImportError:
    vf = None  # type: ignore[assignment]

if vf:
    from unplanned.adapters.verifiers import WorldsConfig, WorldsEnvConfig
    from verifiers.v1.clients import ModelContext
    from verifiers.v1.configs.client import EvalClientConfig
    from verifiers.v1.configs.sampling import SamplingConfig

W = "T-WEB22"


@unittest.skipUnless(vf, "verifiers is not installed")
class VerifiersTest(AdapterBase):
    def setUp(self) -> None:
        super().setUp()
        self.commands = ["```sh\nlook\n```", "fix", "finish"]
        self.model = ModelDouble(lambda m: self.commands[min(sum(x["role"] == "assistant" for x in m), len(self.commands) - 1)])
        self.addCleanup(self.model.close)
        key = mock.patch.dict(os.environ, {"TEST_KEY": "x"})
        key.start()
        self.addCleanup(key.stop)

    def play(self, n: int = 1, cancel_after: float | None = None, timeout: float | None = None, **taskset):
        config = WorldsEnvConfig(taskset=WorldsConfig(id="unplanned-verifiers", worlds=[W], **taskset))
        if timeout:
            config.timeout.episode = timeout

        async def go():
            env = vf.load_environment(config)
            ctx = ModelContext(model="lab/model", client=EvalClientConfig(base_url=self.model.url, api_key_var="TEST_KEY"), sampling=SamplingConfig())
            async with env.serving():
                task = next(iter(env.taskset))
                jobs = asyncio.gather(*(env.run_slot(s, ctx) for s in env.slots(task, n)))
                if cancel_after:
                    await asyncio.sleep(cancel_after)
                    jobs.cancel()
                return await jobs

        return asyncio.run(go())

    def test_pass_and_fail(self) -> None:
        for commands, want in ((["look", "fix", "finish"], 1.0), (["look", "finish"], 0.0)):
            self.commands = commands
            e = self.play()[0]
            self.assertTrue(e.ok, e.errors)
            t = e.traces[0]
            self.assertEqual(t.reward, want)
            self.assertEqual(t.metrics["unplanned_passed"], want)
            self.assertEqual(self.st.runs[t.info["unplanned"]["run"]]["asked"]["model"], "lab/model")
            self.no_world_runs()
        first = self.model.asked[0]["messages"]
        self.assertIn("Goal: ", first[-1]["content"])
        self.assertNotIn(SECRET, e.model_dump_json())
        self.assertNotIn(SECRET, str(self.model.asked))

    def test_many_at_once(self) -> None:
        self.st.too_many = 5
        es = self.play(12)
        self.assertEqual([e.traces[0].reward for e in es], [1.0] * 12)
        self.no_world_runs()

    def test_training(self) -> None:
        es = self.play(6, mode="training", copies=3)
        for e in es:
            self.assertTrue(e.ok, e.errors)
            self.assertGreater(e.traces[0].reward, 0)
        self.assertEqual((len(self.st.envs), len(self.st.runs)), (1, 0))
        self.close_pools()
        self.no_world_runs()

    def test_not_told_is_dropped(self) -> None:
        self.st.reveal = "totals"
        t = self.play()[0].traces[0]
        self.assertEqual((t.dropped, dict(t.rewards)), ("unplanned_not_told", {}))

    def test_our_error_is_an_error(self) -> None:
        self.st.unjudged = 1
        e = self.play()[0]
        self.assertFalse(e.ok)
        self.assertEqual(e.traces[0].rewards, {})
        self.no_world_runs()

    def test_the_models_error_judges_nobody(self) -> None:
        self.commands = ["look", "BROKEN"]
        e = self.play()[0]
        self.assertFalse(e.ok)
        self.assertEqual(e.traces[0].rewards, {})
        self.assertEqual({r["state"] for r in self.st.runs.values()}, {"stopped"})

    def test_a_limit_of_ours(self) -> None:
        self.commands = ["look"]
        e = self.play()[0]
        self.assertTrue(e.ok, e.errors)
        self.assertEqual((e.traces[0].reward, e.traces[0].info["unplanned"]["ended_by"]), (0.0, "turns"))
        self.no_world_runs()

    def test_cut_off(self) -> None:
        self.st.stuck = True
        e = self.play(timeout=1.0)[0]
        self.assertTrue(e.is_timeout)
        self.assertEqual({r["state"] for r in self.st.runs.values()}, {"stopped"})
        with self.assertRaises(asyncio.CancelledError):
            self.play(3, cancel_after=1.0)
        self.assertEqual({r["state"] for r in self.st.runs.values()}, {"stopped"})

    def test_choices(self) -> None:
        for bad in ({"seed": 3}, {"copies": 2}, {"mode": "training", "copies": 0}):
            with self.subTest(bad), self.assertRaises(ValueError):
                WorldsConfig(id="unplanned-verifiers", **bad)
        found = [t.data.world for t in vf.load_taskset(WorldsConfig(id="unplanned-verifiers"))]
        self.assertEqual(found, ["T-WEB22", "always-the-same", "T-SCORE"])
        found = [t.data.world for t in vf.load_taskset(WorldsConfig(id="unplanned-verifiers", mode="training"))]
        self.assertEqual(found, ["T-WEB22", "always-the-same"])

    def test_a_harness_with_its_own_shell_is_refused(self) -> None:
        from verifiers.v1.utils.loaders import harness_config_type

        config = WorldsEnvConfig(taskset=WorldsConfig(id="unplanned-verifiers"), player=vf.AgentConfig(harness=harness_config_type("bash")(id="bash")))
        with self.assertRaisesRegex(ValueError, "shell of its own"):
            vf.load_environment(config)


if __name__ == "__main__":
    unittest.main()
