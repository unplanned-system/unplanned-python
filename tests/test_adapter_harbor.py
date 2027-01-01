"""The Harbor adapter inside the real Harbor: whole jobs with a small agent of our own, against the fake server.
Skipped where ``harbor`` is not installed. The task folder is the one that Go's test of the exporter compares its own with."""

from __future__ import annotations

import asyncio
import json
import os
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from adapter_base import HERE, AdapterBase
from fake_server import SECRET, TASKS, task
from model_double import ModelDouble

try:
    import harbor
except ImportError:
    harbor = None  # type: ignore[assignment]

CODE = "T-7KQ2M"
FOLDER = HERE / "harbor_task"

if harbor:
    from harbor.agents.base import BaseAgent
    from harbor.job import Job
    from harbor.models.job.config import JobConfig
    from harbor.models.task.task import Task

    class Scripted(BaseAgent):
        """Runs on our side and only sends commands, as Terminus 2 does."""

        seen: list[str] = []

        def __init__(self, *args, commands: list[str], then: str = "", **kwargs) -> None:
            super().__init__(*args, **kwargs)
            self.commands, self.then = commands, then

        @staticmethod
        def name() -> str:
            return "scripted"

        def version(self) -> str | None:
            return "1"

        async def setup(self, environment) -> None:
            pass

        async def run(self, instruction, environment, context) -> None:
            self.seen.append(instruction)
            for c in self.commands:
                r = await environment.exec(c)
                self.seen.append(f"{r.return_code} {r.stdout}{r.stderr}")
            if self.then == "raise":
                raise RuntimeError("the agent broke")
            if self.then == "hang":
                await asyncio.sleep(60)
            if self.then == "root":
                await environment.exec("id", user="root")
            if self.then == "upload":
                await environment.upload_file(__file__, "/tmp/x")


@unittest.skipUnless(harbor, "harbor is not installed")
class HarborTest(AdapterBase):
    def setUp(self) -> None:
        super().setUp()
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = Path(tmp.name)
        quiet = mock.patch.dict(os.environ, {"HARBOR_TELEMETRY": "off"})  # tests tell nobody anything
        quiet.start()
        self.addCleanup(quiet.stop)
        # The world of the folder, as the server would tell it.
        told = json.loads((FOLDER / "environment" / "unplanned.json").read_text())
        for patch in self.as_server_tells(told):
            patch.start()
            self.addCleanup(patch.stop)
        self.task = self.tmp / CODE
        shutil.copytree(FOLDER, self.task)
        self.env: dict[str, str] = {}
        Scripted.seen = []

    def as_server_tells(self, told):
        import fake_server

        same = {"goal": told["goal"], "rules": told["rules"], "alert": told["alert"]}
        return mock.patch.dict(TASKS, {CODE: task(CODE, **same)}), mock.patch.dict(fake_server.TASK, same)

    def job(self, commands: list[str], then: str = "", agent: dict | None = None, tries: int = 1, agent_timeout: float | None = None, build_timeout: float | None = None, **env):
        config = JobConfig.model_validate({
            "job_name": "j", "jobs_dir": str(self.tmp / "jobs"), "n_samples": tries, "n_concurrent_trials": 32, "quiet": True,
            "environment": {"import_path": "unplanned.adapters.harbor:UnplannedEnvironment", "kwargs": env, "env": self.env},
            "verifier": {"import_path": "unplanned.adapters.harbor:UnplannedVerifier"},
            "agents": [agent or {"import_path": f"{__name__}:Scripted", "model_name": "lab/model", "override_timeout_sec": agent_timeout,
                        "kwargs": {"commands": commands, "then": then}}],
            "tasks": [{"path": str(self.task)}],
            **({"environment_build_timeout_multiplier": build_timeout / 7200} if build_timeout else {})})

        async def go():
            return await (await Job.create(config)).run()

        asyncio.run(go())
        results = [json.loads(p.read_text()) for p in sorted((self.tmp / "jobs" / "j").glob("*/result.json"))]
        self.assertEqual(len(results), tries)
        return results

    def reward(self, result):
        return ((result.get("verifier_result") or {}).get("rewards") or {}).get("reward")

    def test_harbor_reads_the_folder(self) -> None:
        t = Task(self.task)
        self.assertTrue(t.instruction.startswith("Goal: "), t.instruction[:80])  # Harbor takes the canary line away
        self.assertNotIn("canary", t.instruction.lower())
        # Nor does an agent read by what we would know this copy again. The file has it.
        ours = json.loads((self.task / "environment" / "unplanned.json").read_text())["canary"]
        for mark in (ours, "reference of this copy", ".example."):
            self.assertIn(mark, (self.task / "instruction.md").read_text())
            self.assertNotIn(mark, t.instruction)
        self.assertEqual(t.config.task.name, "unplanned/t-7kq2m")
        self.assertEqual(t.config.environment.network_mode.value, "no-network")

    def test_pass_and_fail(self) -> None:
        for commands, want in ((["look", "fix"], 1.0), (["look"], 0.0)):
            with self.subTest(commands):
                shutil.rmtree(self.tmp / "jobs", ignore_errors=True)
                r = self.job(commands)[0]
                self.assertIsNone(r["exception_info"], r["exception_info"])
                self.assertEqual(self.reward(r), want)
                self.no_world_runs()
        ours = json.loads(next((self.tmp / "jobs").glob("j/*/verifier/unplanned.json")).read_text())
        self.assertIn(ours["run"], self.st.runs)
        # Only what the agent sent was run, so Harbor's own housekeeping costs no turn and changes nothing.
        self.assertEqual([c for c in self.st.commands if "look" not in c and "fix" not in c], [])
        self.assertEqual(len(self.st.commands), 3)

    def test_nothing_hidden_gets_through(self) -> None:
        self.job(["look", "fix"])
        for p in (self.tmp / "jobs").rglob("*"):
            if p.is_file():
                self.assertNotIn(SECRET, p.read_text(errors="replace"), str(p))
        self.assertNotIn(SECRET, "".join(Scripted.seen))

    def test_many_at_once(self) -> None:
        self.st.too_many = 5
        results = self.job(["look", "fix"], tries=24)
        self.assertEqual([self.reward(r) for r in results], [1.0] * 24)
        self.assertEqual(len(self.st.runs), 24)
        self.no_world_runs()

    def test_not_told_is_no_reward(self) -> None:
        self.st.reveal = "totals"
        r = self.job(["fix"])[0]
        self.assertIsNone(self.reward(r))
        self.assertIn("not told", r["exception_info"]["exception_message"])
        self.no_world_runs()

    def test_our_error_is_no_reward(self) -> None:
        self.st.unjudged = 1
        r = self.job(["fix"])[0]
        self.assertIsNone(self.reward(r))
        self.assertEqual(r["exception_info"]["exception_type"], "InfraError")
        self.no_world_runs()

    def test_an_agent_that_breaks_hangs_or_is_cut_off(self) -> None:
        for then, more in (("raise", {}), ("hang", {"agent_timeout": 1.0})):
            with self.subTest(then):
                shutil.rmtree(self.tmp / "jobs", ignore_errors=True)
                r = self.job(["look"], then, **more)[0]
                self.assertIsNotNone(r["exception_info"])
                self.no_world_runs()

    def test_cancelled_while_it_waits_for_room(self) -> None:
        self.st.stuck = True
        r = self.job(["look"], build_timeout=1.0)[0]
        self.assertIsNotNone(r["exception_info"])
        self.assertIsNone(self.reward(r))
        self.assertEqual([x["state"] for x in self.st.runs.values()], ["stopped"])

    def test_root_and_files_are_refused(self) -> None:
        for then, word in (("root", "no other"), ("upload", "can't be copied")):
            with self.subTest(then):
                shutil.rmtree(self.tmp / "jobs", ignore_errors=True)
                before = len(self.st.commands)
                r = self.job(["look"], then)[0]
                self.assertIn(word, r["exception_info"]["exception_message"])
                self.assertEqual(len(self.st.commands), before + 1)
                self.no_world_runs()

    def test_a_changed_world_is_not_run(self) -> None:
        p = self.task / "environment" / "unplanned.json"
        told = json.loads(p.read_text())
        for mode in ("scored", "training"):
            with self.subTest(mode):
                shutil.rmtree(self.tmp / "jobs", ignore_errors=True)
                p.write_text(json.dumps({**told, "goal": "Another goal."}))
                r = self.job(["fix"], mode=mode)[0]
                self.assertIn("has changed", r["exception_info"]["exception_message"])
                self.assertEqual(self.st.commands, [])
        self.close_pools()
        self.no_world_runs()

    def test_training(self) -> None:
        results = self.job(["look", "fix"], tries=6, mode="training", copies=3)
        for r in results:
            self.assertIsNone(r["exception_info"], r["exception_info"])
        self.assertEqual(len(self.st.envs), 1)
        self.assertEqual(len(self.st.runs), 0)
        self.assertTrue(all(self.reward(r) for r in results))
        self.close_pools()
        self.no_world_runs()

    def test_a_seed_for_a_scored_run_is_refused(self) -> None:
        with self.assertRaises(ExceptionGroup) as e:  # Harbor ends the whole job at a wrong setting
            self.job(["fix"], seed=7)
        self.assertTrue(e.exception.subgroup(lambda x: "seed" in str(x)))
        self.assertEqual(len(self.st.runs), 0)

    def test_harbors_variables_stay_out(self) -> None:
        self.env = {"MODEL_KEY": "s3cret"}
        r = self.job(["look"])[0]
        self.assertIsNone(r["exception_info"])
        self.assertEqual(len(self.st.commands), 1)
        self.assertNotIn("s3cret", "".join(self.st.commands))

    def test_a_model_with_our_agent(self) -> None:
        answers = {"good": ["```sh\nlook\n```", "fix", "finish"], "endless": ["look"]}
        for kind, want in (("good", 1.0), ("endless", 0.0)):
            with self.subTest(kind):
                shutil.rmtree(self.tmp / "jobs", ignore_errors=True)
                model = ModelDouble(lambda m, a=answers[kind]: a[min(sum(x["role"] == "assistant" for x in m), len(a) - 1)])
                self.addCleanup(model.close)
                with mock.patch.dict(os.environ, {"OPENAI_API_KEY": "x"}):
                    r = self.job([], agent={"import_path": "unplanned.adapters.harbor:ShellAgent", "model_name": "openai/test",
                                            "kwargs": {"api_base": model.url}})[0]
                self.assertIsNone(r["exception_info"], r["exception_info"])
                self.assertEqual(self.reward(r), want)
                self.assertGreater(r["agent_result"]["n_input_tokens"], 0)
                self.assertIn("Goal: ", model.asked[0]["messages"][0]["content"])
                self.assertEqual(len(model.asked), 3 if kind == "good" else 5)
                self.no_world_runs()


if __name__ == "__main__":
    unittest.main()
