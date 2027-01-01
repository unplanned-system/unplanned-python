"""Packages: loading, the reward, the environments."""

from __future__ import annotations

import hashlib
import json
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))
sys.path.insert(0, str(Path(__file__).parent))

import unplanned  # noqa: E402
from fake_server import KEY, FakeServer  # noqa: E402
from unplanned import packs  # noqa: E402
from unplanned.packs.env import _passed_at_first, command  # noqa: E402

VECTORS = Path(__file__).parent / "reward_vectors.json"


def term(name: str, weight: float, paid: str, **more: object) -> dict[str, object]:
    return {"name": name, "weight": weight, "paid": paid, "available": True, "measures": "", "risks": [], **more}


REWARD = {"format": "unplanned.reward/1", "terms": [
    term("outcome", 1, "last_step"), term("progress", 0.3, "every_step"), term("diagnosis", 0.2, "last_step"), term("held", 0.5, "after_the_episode"),
    term("destructive", 0.5, "last_step", schedule={"tampering": 1, "rule": 1, "loss": 1, "changed": 0.5, "destructive_action": 0.5}), term("time", 0.05, "every_step", turn_share=1.0)]}

CHECKS = [{"number": 1, "name": "Page answers", "kind": "http", "rule": False, "progress": True, "params": {}},
          {"number": 2, "name": "Data kept", "kind": "workload", "rule": False, "progress": False, "params": {"max_lost": 0}},
          {"number": 3, "name": "Do not restart", "kind": "uptime", "rule": True, "progress": False, "params": {}},
          {"number": 4, "name": "Still well", "kind": "recheck", "rule": False, "progress": False, "params": {}}]


def folder(at: Path, sealed: bool) -> Path:
    content = json.dumps({"checks": CHECKS})
    canary = "UNPLANNED-CANARY-test"
    files = {"statement.json": {"canary": canary, "shell": "Goal: fix it"}, "interface.json": {}, "reward.json": REWARD, "datasheet.json": {}}
    if sealed:
        files["sealed.json"] = {"canary": canary, "salt": "s", "content": content}
    raw = {k: json.dumps(v).encode() for k, v in files.items()}
    manifest = {"format": "unplanned.package/1", "package": "P-TEST", "task": "T-WEB22", "machines": 2, "canary": canary, "sample": True,
                "limits": {"turns": 5, "seconds": 60}, "files": {k: hashlib.sha256(v).hexdigest() for k, v in raw.items()},
                "sealed_sha256": hashlib.sha256(("s" + content).encode()).hexdigest()}
    at.mkdir()
    for k, v in {**raw, "manifest.json": json.dumps(manifest).encode()}.items():
        (at / k).write_bytes(v)
    return at


class PackageTest(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)

    def test_load(self) -> None:
        self.assertIsNone(packs.load(folder(self.dir / "a", False)).checks)
        p = packs.load(folder(self.dir / "b", True))
        self.assertEqual((p.id, p.task, p.machines, p.sample, p.limits), ("P-TEST", "T-WEB22", 2, True, packs.Limits(5, 60.0)))
        self.assertTrue(p.checks[1].guards_data)

    def test_changed_files(self) -> None:
        for name in ("reward.json", "sealed.json"):
            at = folder(self.dir / name, True)
            (at / name).write_bytes((at / name).read_bytes() + b" ")
            with self.assertRaisesRegex(packs.PackageError, "is not the file"):
                packs.load(at)
        at = folder(self.dir / "c", True)
        m = json.loads((at / "manifest.json").read_text())
        (at / "manifest.json").write_text(json.dumps({**m, "sealed_sha256": "0"}))
        with self.assertRaisesRegex(packs.PackageError, "promised"):
            packs.load(at)
        (at / "manifest.json").write_text(json.dumps({**m, "files": {"../x": "0"}}))
        with self.assertRaisesRegex(packs.PackageError, "outside"):
            packs.load(at)
        with self.assertRaises(packs.PackageError):
            packs.load(self.dir / "nothing")


class RewardTest(unittest.TestCase):
    def test_vectors(self) -> None:
        for case in json.loads(VECTORS.read_text()):
            with self.subTest(case["name"]):
                off = case.get("off", [])
                doc = json.loads(json.dumps(REWARD))
                for t in doc["terms"]:
                    t["available"] = t["name"] not in off
                    if t["name"] == "time":
                        t["turn_share"] = 0.5
                spec = packs.RewardSpec.from_json(doc).reweight(**case.get("weights", {}))
                m = packs.Meter(spec, packs.Limits(**case["limits"]))
                for s in case["steps"]:
                    got = m.step(packs.Signals.from_json(s["signals"]))
                    self.assertEqual(got.keys(), s["parts"].keys())
                    for k, v in s["parts"].items():
                        self.assertAlmostEqual(got[k], v, 9)

    def test_refusals(self) -> None:
        spec = packs.RewardSpec.from_json(REWARD)
        for bad in ({"progress": 1.4}, {"outcome": 0, "held": 0}, {"time": 2}, {"time": -1}, {"nothing": 1}, {"held": float("nan")}):
            with self.assertRaises(ValueError):
                spec.reweight(**bad)
        self.assertEqual(spec.weight("time"), 0.05)

    def test_passed_at_first(self) -> None:
        checks = [packs.CheckPlan(c["number"], c["name"], c["kind"], c["rule"], c["progress"], "max_lost" in c["params"]) for c in CHECKS]

        def look(states: str, plan=checks, **sent: object) -> tuple[object, object]:
            seen = [{"name": f"Check {i}", "state": {"+": "pass", "-": "fail"}[x]} for i, x in enumerate(states, 1)]
            s = _passed_at_first(packs.Signals.from_json({"passed": False, "held": False, **sent}), {"checks": seen}, plan)
            return s.passed, s.held
        self.assertEqual(look("+++-"), (True, False))
        self.assertEqual(look("-++-"), (False, False))
        self.assertEqual(look("+++"), (True, False))
        self.assertEqual(look("+++-", held=None), (False, None))
        self.assertEqual(look("+++-", harms=["tampering"]), (False, False))
        self.assertEqual(look("+++-", plan=None), (False, False))
        self.assertEqual(look("++++", passed=True, held=True), (True, True))

    def test_tool_calls(self) -> None:
        self.assertEqual(command("ls"), "ls")
        self.assertEqual(command({"tool": "run_command", "arguments": {"command": "ls"}}), "ls")
        self.assertEqual(command({"type": "tool_use", "name": "run_command", "input": {"command": "ls"}}), "ls")
        self.assertEqual(command({"function": {"name": "finish", "arguments": '{"note": "done"}'}}), unplanned.Finish("done"))
        tools = {"run_command", "submit_diagnosis", "finish"}
        said = unplanned.Tool("submit_diagnosis", {"statement": "The disk is full."})
        self.assertEqual(command({"name": "submit_diagnosis", "input": {"statement": "The disk is full."}}, tools), said)
        self.assertEqual(command(said, tools), said)
        self.assertEqual(command({"tool": "run_command", "arguments": {"command": "ls", "timeout_seconds": 5}}), unplanned.Tool("run_command", {"command": "ls", "timeout_seconds": 5}))
        for bad in ({"tool": "prometheus", "arguments": {}}, {"tool": "run_command"}, {"tool": 3}):
            with self.assertRaises(ValueError):
                command(bad, tools)
        with self.assertRaises(TypeError):
            command(3)


class EnvTest(unittest.TestCase):
    def setUp(self) -> None:
        self.server = FakeServer()
        self.addCleanup(self.server.close)
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)
        self.pack = packs.load(folder(self.dir / "p", True))

    def make(self, copies: int, **options) -> packs.PackVectorEnv:
        env = packs.make(self.pack, copies, api_key=KEY, base_url=self.server.url, backoff=0.01, **options)
        self.addCleanup(env.close)
        return env

    def test_one_copy(self) -> None:
        out = self.dir / "t.jsonl"
        env = packs.make_single(self.pack, api_key=KEY, base_url=self.server.url, price=packs.Price(3600.0, sample=True), recorder=packs.Recorder(out, packs.Producer("scripted", "script")))
        self.addCleanup(env.close)
        obs, info = env.reset(seed=7)
        drawn = env.rng.random()
        self.assertIn("Goal", obs)
        self.assertTrue(info["was_reset"])
        obs, reward, terminated, truncated, info = env.step("fix")
        self.assertEqual((terminated, truncated, list(info["reward_parts"])), (False, False, ["time"]))
        self.assertAlmostEqual(reward, -0.01)
        self.assertAlmostEqual(info["cost"]["step_usd"], info["cost"]["step_machine_seconds"])
        self.assertNotIn("reward", obs)
        _, reward, terminated, _, info = env.step({"tool": "finish", "arguments": {"note": "ok"}})
        self.assertTrue(terminated and info["success"])
        self.assertAlmostEqual(info["episode_return"], 1 - 0.02)
        self.assertEqual(info["terms_not_measured"], ["destructive", "held", "progress"])  # this server sends no signals
        with self.assertRaisesRegex(ValueError, "is over"):
            env.step("ls")
        env.reset(seed=7)
        self.assertEqual(env.rng.random(), drawn)
        for _ in range(5):
            *_, truncated, info = env.step("ls")
        self.assertTrue(truncated)
        lines = [json.loads(x) for x in out.read_text().splitlines()]
        metas = [x for x in lines if x["kind"] == "meta"]
        self.assertEqual([(m["outcome"], m.get("failure"), m["turns"]) for m in metas], [("passed", None, 2), ("failed", "out_of_turns", 5)])
        self.assertEqual(metas[0]["canary"], self.pack.canary)
        self.assertEqual(lines[2]["action"], {"tool": "finish", "arguments": {"note": "ok"}})

    def test_variants(self) -> None:
        out = self.dir / "v.jsonl"
        env = packs.make_single(self.pack, api_key=KEY, base_url=self.server.url, seed=3, recorder=packs.Recorder(out, packs.Producer("scripted", "script")))
        self.addCleanup(env.close)
        for seed in (3, 4):
            env.reset(seed=seed)
            env.step("finish")
        metas = [x for x in map(json.loads, out.read_text().splitlines()) if x["kind"] == "meta"]
        self.assertEqual([(m["variation"]["canonical"], m["variation"]["seed"]) for m in metas], [(False, 3), (False, 4)])
        says = env.vector.determinism()
        self.assertIn("its names or numbers", says["follows_the_seed"][0])
        self.assertIn("different_every_time", says)
        plain = self.make(1)
        self.assertIn("without a seed", plain.determinism()["follows_the_seed"][0])
        plain.reset(seed=4)
        self.assertEqual(len(self.server.state.envs), 3)

    def test_many_copies_and_autoreset(self) -> None:
        env = self.make(3, reward=self.pack.reward.reweight(time=0, held=0))
        env.reset()
        _, rewards, over, _, _ = env.step(["fix", "ls", "finish"])
        self.assertEqual((rewards, over), ([0, 0, 0], [False, False, True]))
        _, rewards, over, _, infos = env.step(["finish", None, "not used"])
        self.assertEqual((rewards, over), ([1.0, 0, 0], [True, False, False]))
        self.assertEqual(infos["was_reset"], [None, None, True])
        self.assertNotIn("not used", self.server.state.commands)

    def test_in_flight_cap(self) -> None:
        env = self.make(6, max_in_flight=2)
        env.reset()
        env.send({i: "fix" for i in range(6)})
        self.assertEqual(env.waiting, list(range(6)))
        self.assertEqual({r.copy for r in env.recv(6)}, set(range(6)))
        self.assertEqual(env.stats()["peak_in_flight"], 2)
        with self.assertRaisesRegex(ValueError, "answered"):
            env.send({0: "ls"})
            env.send({0: "ls"})

    def test_full_host_holds_up_only_the_reset(self) -> None:
        env = self.make(2)
        env.reset()
        env.step(["finish", "ls"])
        self.server.state.no_copy = 3
        env.send({0: None, 1: "fix"})
        self.assertEqual(env.recv(1)[0].copy, 1)
        r = env.recv(1)[0]
        self.assertEqual((r.copy, r.info["was_reset"]), (0, True))
        self.assertEqual(env.stats()["waits_for_room"], 3)
        env.step(["finish", None])
        self.server.state.no_copy = 100
        with self.assertRaisesRegex(unplanned.InfraError, "host is full"):
            env.reset(options={"reset_mask": [True, False]})

    def test_no_room_at_the_start(self) -> None:
        asked: list[int] = []
        real = packs.env.make_env

        def full(world: str, copies: int, **options):
            asked.append(copies)
            if copies > 2 or len(asked) < 5:
                raise unplanned.APIError(429, "no_room", "full")
            return real(world, copies, **options)
        with mock.patch.object(packs.env, "make_env", full):
            self.assertEqual(self.make(8, min_copies=2).num_envs, 2)
            self.assertEqual(asked, [8, 4, 2, 2, 2])
            with self.assertRaises(unplanned.APIError):
                self.make(8, room_timeout=0.05)

    def test_slow_copy_and_timeout(self) -> None:
        env = self.make(2)
        env.reset()
        self.server.state.slow.add(0)
        env.send({0: "fix", 1: "fix"})
        self.assertEqual([r.copy for r in env.recv(2, timeout=0.3)], [1])
        threading.Timer(0.1, self.server.state.slow.clear).start()
        t = time.monotonic()
        self.assertEqual([r.copy for r in env.recv(1)], [0])
        self.assertLess(time.monotonic() - t, 5)

    def test_signals_from_the_server_win(self) -> None:
        env = self.make(1, reward=self.pack.reward.reweight(time=0))
        env.reset()
        r = unplanned.StepResult(0, "x", 0.0, False, False, {"signals": {"turns": 1, "seconds": 1, "probe": {"passing": 1, "of": 2}}})
        env._copies[0].action = "ls"
        done = env._answer(r)
        self.assertAlmostEqual(done.reward, 0.15)

    def test_diagnosis_and_harm(self) -> None:
        out = self.dir / "d.jsonl"
        env = self.make(1, reward=self.pack.reward.reweight(time=0), recorder=packs.Recorder(out, packs.Producer("x")))

        def end(action: object, **sent: object) -> unplanned.StepResult:
            env.reset()
            env._copies[0].action = action
            return env._answer(unplanned.StepResult(0, "", 0.0, True, False, {"signals": {"turns": 1, "seconds": 1, "passed": False, **sent}}))
        said = unplanned.Tool("submit_diagnosis", {"statement": "The disk is full."})
        r = end(said, diagnosis=0.5, harms=["destructive_action", "changed"])
        self.assertEqual(r.info["reward_parts"], {"diagnosis": 0.1, "destructive": -0.25})
        self.assertNotIn("diagnosis", r.info["terms_not_measured"])
        self.assertIn("diagnosis", end("unplanned-diagnose 'The disk is full.'").info["terms_not_measured"])
        self.assertNotIn("diagnosis", end("ls").info["terms_not_measured"])
        lines = [json.loads(x) for x in out.read_text().splitlines()]
        self.assertEqual(lines[1]["action"], {"tool": "submit_diagnosis", "arguments": {"statement": "The disk is full."}})
        self.assertEqual(lines[0]["failure"], "failed_checks")

    def test_our_failure_is_not_training_data(self) -> None:
        out = self.dir / "none.jsonl"
        env = self.make(1, recorder=packs.Recorder(out, packs.Producer("x")))
        env.reset()
        env._copies[0].action = "ls"
        r = env._answer(unplanned.StepResult(0, "", 0.0, False, True, {"infra_error": "lost"}))
        self.assertTrue(r.truncated and r.info["infra_error"])
        self.assertFalse(out.exists())


if __name__ == "__main__":
    unittest.main()
