from __future__ import annotations

import os
import shlex
import sys
import unittest
from pathlib import Path
from unittest import mock

HERE = Path(__file__).parent
sys.path[:0] = [str(HERE), str(HERE.parent / "src")]

import unplanned  # noqa: E402
from fake_server import KEY, FakeServer  # noqa: E402
from unplanned._http import Transport  # noqa: E402
from unplanned.agent import extract_command, output_text  # noqa: E402
from unplanned.client import CommandResult  # noqa: E402


class Base(unittest.TestCase):
    def setUp(self) -> None:
        self.server = FakeServer()
        self.st = self.server.state
        self.addCleanup(self.server.close)
        nap = mock.patch("time.sleep", lambda s, real=__import__("time").sleep: real(min(s, 0.01)))
        nap.start()
        self.addCleanup(nap.stop)
        self.client = unplanned.Client(KEY, self.server.url)

    def make(self, copies: int = 3, **options):
        env = unplanned.make("T-WEB22", copies, api_key=KEY, base_url=self.server.url, **options)
        self.addCleanup(env.close)
        return env


class TransportTest(Base):
    def test_settings(self) -> None:
        with mock.patch.dict(os.environ, {}, clear=True):
            self.assertEqual(Transport("k", None).base_url, "https://api.unplanned.systems")
            for args in [(None, "http://localhost"), ("k", "ftp://x"), ("k", "http://far.example")]:
                with self.assertRaises(ValueError):
                    Transport(*args)
            Transport("k", "http://far.example", insecure=True)
        with mock.patch.dict(os.environ, {"UNPLANNED_API_KEY": "k", "UNPLANNED_BASE_URL": "https://a.example/"}):
            self.assertEqual(Transport(None, None).base_url, "https://a.example")

    def test_errors_and_retries(self) -> None:
        with self.assertRaises(unplanned.APIError) as e:
            unplanned.Client("wrong", self.server.url).worlds()
        self.assertEqual((e.exception.status, e.exception.code), (401, "unauthorized"))
        self.st.requests.clear()
        http = Transport(KEY, self.server.url, retries=2)
        with self.assertRaises(unplanned.APIError) as e:
            http.call("GET", "/v1/busy")
        self.assertEqual((e.exception.status, len(self.st.requests)), (429, 3))
        self.st.requests.clear()
        with self.assertRaises(unplanned.APIError):
            http.call("POST", "/v1/busy", {})  # a POST is not repeated unless it is known to be safe
        self.assertEqual(len(self.st.requests), 1)

    def test_key_does_not_follow_redirects(self) -> None:
        with self.assertRaises(unplanned.APIError) as e:
            Transport(KEY, self.server.url).call("GET", "/v1/redirect")
        self.assertEqual(e.exception.status, 302)
        self.assertNotIn(("GET", "/v1/tasks"), self.st.requests)

    def test_no_server(self) -> None:
        with self.assertRaises(unplanned.APIError) as e:
            Transport(KEY, "http://127.0.0.1:9", retries=1).call("GET", "/v1/tasks")
        self.assertEqual(e.exception.status, 0)


class RunTest(Base):
    def test_worlds(self) -> None:
        self.assertEqual(self.client.worlds(level="real"), [{"id": "T-WEB22", "level": "real"}])
        self.assertEqual(self.client.world("T-WEB22")["id"], "T-WEB22")

    def test_play_run(self) -> None:
        run = self.client.start_run("T-WEB22", model="Model A", attempts=2, turns=5)
        self.assertEqual(self.st.runs[run.id]["asked"]["limits"], {"turns": 5})
        seen: list[str] = []

        def new_agent():
            answers = iter(["look", "fix", "finish"])

            def act(obs: str) -> str:
                seen.append(obs)
                return next(answers)
            return act

        unplanned.play_run(run, new_agent)
        self.assertTrue(run.passed)
        self.assertEqual(sorted(self.st.commands), ["fix", "fix", "look", "look"])
        self.assertIn("Do not restart the database.", seen[0])
        self.assertTrue(any("look\n[turn 1, 4 left]" in s for s in seen))
        with self.assertRaises(unplanned.APIError):
            unplanned.Session(self.client.http.with_key(f"un_sess_{run.id}/1"), {})._http.call("GET", "/v1/session")

    def test_attempts_that_cannot_be_judged_are_played_again(self) -> None:
        self.st.unjudged = 3
        run = self.client.start_run("T-WEB22", model="Model A", attempts=2)

        def new_agent():
            answers = iter(["fix", "finish"])
            return lambda obs: next(answers)

        unplanned.play_run(run, new_agent, parallel=1)
        self.assertEqual(run.state, "passed")
        self.assertEqual([a["state"] for a in run.attempts].count("invalid"), 3)
        self.assertEqual([a["state"] for a in run.attempts].count("passed"), 2)
        self.assertEqual(self.st.commands, ["fix"] * 5)
        with self.assertRaisesRegex(unplanned.InfraError, "ended before"):
            run.attach(1)

    def test_tool_mode(self) -> None:
        run = self.client.start_run("T-WEB22", model="Model A", mode="tool", webhook="https://agent.example/page", webhook_headers={"X-Key": "1"})
        asked = self.st.runs[run.id]["asked"]
        self.assertEqual((asked["mode"], asked["webhook"]), ("tool", {"url": "https://agent.example/page", "headers": {"X-Key": "1"}}))
        self.assertIsNone(run.answer)

    def test_diagnosis(self) -> None:
        run = self.client.start_run("T-WEB22", model="Model A", task_mode="diagnose")
        asked = self.st.runs[run.id]["asked"]
        self.assertEqual(asked["task_mode"], "diagnose")
        session = run.attach(poll=0.01)
        session.diagnose("The disk is full.", machines=["web"], kind="disk-full", confidence=0.0)
        self.assertEqual(self.st.runs[run.id]["attempts"][0]["diagnoses"],
                         [{"statement": "The disk is full.", "machines": ["web"], "kind": "disk-full", "confidence": 0.0}])
        self.st.runs[run.id].update(state="scored", closed=True, scores={"diagnosis": {"score": 1}})
        run.refresh()
        self.assertTrue(run.over and run.closed)
        self.assertEqual(run.reveal, "none")  # a server that does not say is read as telling nothing
        run.data["reveal"] = "scored"
        self.assertEqual(run.reveal, "scored")
        self.assertIsNone(run.passed)
        self.assertEqual(run.scores, {"diagnosis": {"score": 1}})

    def test_requests_that_are_passed_on(self) -> None:
        c = self.client
        run = c.start_run("T-WEB22", model="Model A")
        for got, want in (
            (run.trace("t/1")["asked"], ["GET", "monitoring/traces/t%2F1", {}, {}]),
            (run.diagnosis()["asked"], ["GET", "diagnosis", {}, {}]),
            (run.dispute("no")["asked"], ["POST", "dispute", {}, {"note": "no"}]),
            (run.failure()["asked"], ["GET", "failure", {}, {}]),
            (list(run.traces(service="cart", from_="x"))[0], {"service": "cart", "from": "x"}),
            (c.failure_report("Fixer", previous="1")["asked"], ["GET", "failures", {"agent": "Fixer", "previous": "1"}, {}]),
        ):
            self.assertEqual(got, want)

    def test_every_shift_has_an_agent_of_its_own(self) -> None:
        self.st.shifts = 3
        run = self.client.start_run("T-WEB22", model="Model A")
        first: list[str] = []

        def new_agent():
            answers = iter([f"look {len(first)}", "fix", "finish"])

            def act(obs: str) -> str:
                if len(first) < 9 and "turn 1" not in obs and "turn 2" not in obs:
                    first.append(obs)
                return next(answers)
            return act

        unplanned.play_run(run, new_agent)
        self.assertTrue(run.passed)
        self.assertEqual(self.st.commands, ["look 0", "fix", "look 1", "fix", "look 2", "fix"])
        self.assertEqual(len(first), 3)
        self.assertNotIn("look", "".join(first))  # nothing of the shift before

    def test_an_old_shift_is_over(self) -> None:
        self.st.shifts = 2
        run = self.client.start_run("T-WEB22", model="Model A")
        old = run.attach(poll=0.01)
        old.done()
        self.assertTrue(old.shift_over and old.shift == 1)
        new = run.attach(poll=0.01)
        self.assertEqual((new.shift, new.shift_over, new.ended), (2, False, ""))
        self.assertTrue(old.command("ls").shift_over)
        self.assertEqual(self.st.commands, [])

    def test_a_paused_attempt_makes_the_agent_wait(self) -> None:
        run = self.client.start_run("T-WEB22", model="Model A")
        session = run.attach(poll=0.01)
        session.pause_poll = 0.01
        self.st.paused = 3
        self.assertEqual(session.command("look").stdout, "look")
        self.assertEqual(self.st.commands, ["look"])
        self.assertEqual(run.pause().attempts[0]["state"], "paused")
        with self.assertRaises(unplanned.APIError) as e:
            run.pause()
        self.assertEqual((e.exception.status, e.exception.code), (409, "cant_pause"))
        self.assertEqual(run.resume().attempts[0]["state"], "running")

    def test_working_with_others(self) -> None:
        run = self.client.start_run("T-WEB22", model="Model A", partner="agent")
        asked = self.st.runs[run.id]["asked"]
        self.assertEqual((asked["partner"], asked["attempts"], "task_mode" in asked), ("agent", 1, False))
        self.assertEqual(run.attach_partner(poll=0.01)["task"], {"goal": "Help."})
        session = run.attach(poll=0.01)
        session.ask_approval(["sudo reboot"], what="Restart it's host", why="b", risk="c", alternative="d", machine="db-1")
        session.message("--please help")
        session.inbox("20m")
        session.hand_over(situation="a", done="b", open="c", decision="d", options=["e", "f"])
        self.assertEqual([shlex.split(c) for c in self.st.commands], [
            ["unplanned-ask", "--run", "sudo reboot", "--machine", "db-1", "--what", "Restart it's host", "--why", "b", "--risk", "c", "--alternative", "d"],
            ["unplanned-message", "--", "--please help"],
            ["unplanned-inbox", "--wait", "20m"],
            ["unplanned-handover", "--situation", "a", "--done", "b", "--open", "c", "--decision", "d", "--option", "e", "--option", "f"]])

    def test_tools_in_training(self) -> None:
        env = self.make(1)
        self.assertEqual(env._op(0, unplanned.Tool("query_metrics", {"query": "up"})),
                         {"copy": 0, "seq": env._seq[0] + 1, "kind": "step", "tool": "query_metrics", "arguments": {"query": "up"}})

    def test_batches(self) -> None:
        self.assertTrue(self.client.info()["simulated"])
        batch = self.client.start_batch("T-WEB22", model="Model A", copies=2, policy="remote")
        self.assertEqual((batch.state, batch.over, "target" in batch.data), ("queued", False, False))
        env = unplanned.resume(batch.id, api_key=KEY, base_url=self.server.url)  # waits while it is queued
        self.assertEqual(env.num_envs, 2)
        env.reset()
        self.assertEqual([b.id for b in self.client.batches()], [batch.id])
        self.assertEqual(batch.refresh().state, "running")
        self.assertTrue(batch.stop().over)
        other = self.client.start_batch("T-WEB22", model="Model A", copies=2).stop()
        with self.assertRaisesRegex(unplanned.EnvFailed, "is stopped"):
            unplanned.resume(self.client.batch(other.id).id, api_key=KEY, base_url=self.server.url)

    def test_limits_end_the_attempt(self) -> None:
        run = self.client.start_run("T-WEB22", model="Model A")
        self.assertEqual(unplanned.play(run.attach(), lambda obs: ""), "turns")
        self.assertEqual(len(self.st.commands), 5)
        run = self.client.start_run("T-WEB22", model="Model A")
        self.assertEqual(unplanned.play(run.attach(), lambda obs: unplanned.Reply("look", 0.4)), "cost")

    def test_a_crashing_agent_stops_the_run(self) -> None:
        run = self.client.start_run("T-WEB22", model="Model A", attempts=3)

        def new_agent():
            raise RuntimeError("model is down")

        with self.assertRaisesRegex(RuntimeError, "model is down"):
            unplanned.play_run(run, new_agent)
        self.assertEqual(self.st.runs[run.id]["state"], "stopped")
        self.assertIsNone(run.passed)

    def test_events_survive_a_broken_stream(self) -> None:
        run = self.client.start_run("T-WEB22", model="Model A")
        got = [e for e in run.events() if e.type == "event"]
        self.assertEqual([e.seq for e in got], [1, 2, 3, 4])
        self.assertEqual(got[0].text, "line 1")
        self.assertEqual(run.state, "passed")
        self.assertEqual([e["seq"] for e in run.recording()], [1, 2, 3])

    def test_a_lost_answer_starts_one_run(self) -> None:
        self.st.drop.append("/v1/runs")
        self.assertEqual(self.client.start_run("T-WEB22", model="Model A").id, "r-1")
        self.assertEqual(self.st.requests.count(("POST", "/v1/runs")), 2)
        self.client.start_run("T-WEB22", model="Model A")
        self.assertEqual([r.id for r in self.client.runs()], ["r-1", "r-2"])
        self.st.drop.append("/v1/batches")
        self.client.start_batch("T-WEB22", model="Model A", copies=1)
        self.assertEqual(len(self.st.batches), 1)

    def test_own_idempotency_key(self) -> None:
        one = self.client.start_run("T-WEB22", model="Model A", idempotency_key="nightly-1")
        two = self.client.start_run("T-WEB22", model="Model A", idempotency_key="nightly-1")
        self.assertEqual(one.id, two.id)
        with self.assertRaises(unplanned.APIError) as e:
            self.client.start_run("T-WEB22", model="Model B", idempotency_key="nightly-1")
        self.assertEqual((e.exception.status, e.exception.code), (409, "idempotency_key_used"))


class EnvTest(Base):
    def test_episode(self) -> None:
        with self.make(2) as env:
            obs, infos = env.reset(seed=1)
            self.assertEqual(len(obs), 2)
            self.assertIn("Goal", obs[0])
            self.assertEqual(infos["was_reset"], [True, True])
            env.step(["fix", "look"])
            obs, rewards, terminated, truncated, infos = env.step([unplanned.Finish("done"), "finish"])
            self.assertEqual((rewards, terminated, truncated), ([1.0, 0.0], [True, True], [False, False]))
            self.assertEqual(infos["success"], [True, False])
            obs, rewards, terminated, _, infos = env.step(["ignored", "ignored"])
            self.assertIn("Goal", obs[0])
            self.assertEqual((rewards, terminated, infos["was_reset"]), ([0.0, 0.0], [False, False], [True, True]))
            self.assertNotIn("ignored", self.st.commands)
            self.assertEqual(env.stats()["done"], 2)
        self.assertEqual(self.st.envs[env.id]["view"]["state"], "closed")
        with self.assertRaises(unplanned.EnvClosed):
            env.step(["a", "b"])

    def test_infos_have_gymnasiums_masks(self) -> None:
        env = self.make(3)
        env.reset()
        *_, infos = env.step(["look", "finish", None])
        self.assertEqual((infos["success"], infos["_success"]), ([None, False, None], [False, True, False]))
        self.assertEqual(infos["_turn"], [True, True, False])

    def test_autoreset_modes(self) -> None:
        env = self.make(1, autoreset="same_step")
        env.reset()
        obs, _, terminated, _, infos = env.step(["finish"])
        self.assertTrue(terminated[0] and "Goal" in obs[0] and "finish" in infos["final_obs"][0])
        env = self.make(2, autoreset="disabled")
        env.reset()
        env.step(["finish", "look"])
        with self.assertRaisesRegex(unplanned.UnplannedError, "reset it first"):
            env.step(["look", None])
        obs, infos = env.reset(options={"reset_mask": [True, False]})
        self.assertIn("Goal", obs[0])
        self.assertIn("look", obs[1])  # untouched
        self.assertEqual(infos["_was_reset"], [True, False])

    def test_lost_answers_do_not_run_commands_twice(self) -> None:
        self.st.drop.append("/v1/train/envs")
        env = self.make(2)
        self.assertEqual(len(self.st.envs), 1)
        path = f"/v1/train/envs/{env.id}"
        self.st.drop += [path + "/step"] * 2
        env.reset()
        self.st.drop.append(path + "/step")
        obs, *_ = env.step(["one", "two"])
        self.assertIn("one\n[turn 1", obs[0])
        self.st.drop += [path + "/ops", path + "/results"]
        env.send({0: "three"})
        self.assertIn("three\n[turn 2", env.recv()[0].obs)
        self.assertEqual(sorted(self.st.commands), ["one", "three", "two"])

    def test_send_and_recv(self) -> None:
        env = self.make(3)
        env.send({i: None for i in range(3)})
        self.assertEqual(len(env.recv(3)), 3)
        self.st.slow.add(0)
        env.send({0: "slow", 1: "fast"})
        self.assertEqual([r.copy for r in env.recv()], [1])
        env.step([None, "more", "more"])  # its answers must not turn up in recv
        self.assertEqual((env.waiting, env.recv(timeout=0.05)), ([0], []))
        with self.assertRaisesRegex(ValueError, "not answered"):
            env.send({0: "again"})
        with self.assertRaisesRegex(ValueError, "not answered"):
            env.step(["again", None, None])
        self.st.slow.clear()
        self.assertEqual([(r.copy, "slow" in r.obs) for r in env.recv()], [(0, True)])
        self.assertEqual(env.recv(), [])

    def test_host_out_of_copies(self) -> None:
        env = self.make(2)
        self.st.no_copy = 3
        env.reset()  # tries again
        env.step(["fix", "finish"])
        env.step(["finish", "x"])  # copy 1 resets
        self.st.no_copy = 1
        _, rewards, _, truncated, infos = env.step(["x", "look"])
        self.assertEqual((truncated, infos["infra_error"][0]), ([True, False], "host is full"))
        obs, *_ = env.step(["x", None])
        self.assertIn("Goal", obs[0])
        self.st.no_copy = 99
        with self.assertRaisesRegex(unplanned.InfraError, "host is full"):
            env.reset()

    def test_resume(self) -> None:
        env = self.make(2)
        env.reset()
        env.step(["one", "two"])
        again = unplanned.resume(env.id, api_key=KEY, base_url=self.server.url)
        self.assertIn("two", again.latest()[1].obs)
        obs, *_ = again.step(["three", "four"])
        self.assertIn("three\n[turn 2", obs[0])
        with self.assertRaisesRegex(unplanned.UnplannedError, "refused"):
            env.step(["five", "six"])  # the old trainer has lost its place

    def test_failed_build(self) -> None:
        self.st.build_error = "the world is not healthy"
        with self.assertRaisesRegex(unplanned.EnvFailed, "not healthy"):
            self.make()
        self.assertEqual(self.st.envs["b-1"]["view"]["state"], "closed")

    def test_options_reach_the_server(self) -> None:
        self.make(1, reward=unplanned.Reward(step_cost=0.01), spares=0, full_grade_every=-1, max_turns=9, model="Model A")
        asked = self.st.envs["b-1"]["asked"]
        self.assertEqual(asked["reward"], {"shaped": True, "check_share": 0.0, "step_cost": 0.01, "rule_penalty": 0.0})
        self.assertEqual((asked["spares"], asked["grade"], asked["max_turns"]), (-1, {"full_every": -1}, 9))
        self.make(1)
        self.assertNotIn("reward", self.st.envs["b-2"]["asked"])

    def test_bad_input(self) -> None:
        env = self.make(2)
        for bad in (["one"], "ab"):
            with self.assertRaises(ValueError):
                env.step(bad)
        with self.assertRaises(TypeError):
            env.step([1, 2])  # type: ignore[list-item]
        with self.assertRaises(IndexError):
            env.step_copies({5: "x"})

    def test_single(self) -> None:
        with unplanned.make_single("T-WEB22", api_key=KEY, base_url=self.server.url) as env:
            obs, info = env.reset()
            env.step("fix")
            obs, reward, terminated, truncated, info = env.step("finish")
            self.assertEqual((reward, terminated, truncated, info["success"]), (1.0, True, False, True))

    def test_gymnasium(self) -> None:
        try:
            import gymnasium  # noqa: F401
        except ImportError:
            self.skipTest("gymnasium is not installed")
        import numpy as np
        from gymnasium.wrappers import PassiveEnvChecker
        from gymnasium.wrappers.vector import RecordEpisodeStatistics
        from unplanned.gym import GymEnv, GymVectorEnv

        env = RecordEpisodeStatistics(GymVectorEnv(self.make(2)))
        obs, _ = env.reset()
        self.assertTrue(env.observation_space.contains(obs))
        env.step(("fix", "look"))
        _, rewards, terminated, truncated, infos = env.step(("finish", "look"))
        self.assertEqual((rewards.dtype, rewards.tolist()), (np.float64, [1.0, 0.0]))
        self.assertEqual(np.logical_or(terminated, truncated).tolist(), [True, False])
        self.assertEqual(infos["episode"]["r"].tolist() if isinstance(infos["episode"], dict) else None, [1.0, 0.0])
        env.close()
        # Not check_env: it wants two episodes to give identical infos, and real machines never do.
        single = PassiveEnvChecker(GymEnv(unplanned.make_single("T-WEB22", api_key=KEY, base_url=self.server.url)))
        single.reset(seed=1)
        self.assertEqual(single.step("finish")[1:4], (0.0, True, False))

    def built(self) -> int:
        return self.st.requests.count(("POST", "/v1/train/envs"))

    def test_without_a_seed_nothing_varies(self) -> None:
        env = self.make(2)
        self.assertEqual((env.variation, env.seed), ({"canonical": True}, None))
        _, infos = env.reset(seed=5)  # Gymnasium's users give one as a matter of course
        self.assertEqual(infos["variation"], [{"canonical": True}] * 2)
        self.assertEqual(self.built(), 1)
        self.assertNotIn("seed", self.st.envs[env.id]["asked"])
        self.st.old = True
        self.assertEqual(self.make(1).variation, {"canonical": True})

    def test_a_seed_asks_for_a_variant(self) -> None:
        env = self.make(2, seed=0)
        self.assertEqual((env.seed, env.variation["canonical"], env.variation["layers"]), (0, False, ["params"]))
        first = env.id
        env.reset()
        env.reset(seed=0)
        self.assertEqual((env.id, self.built()), (first, 1))
        _, infos = env.reset(seed=8)
        self.assertNotEqual(env.id, first)
        self.assertEqual((env.seed, self.built(), self.st.envs[first]["view"]["state"]), (8, 2, "closed"))
        self.assertEqual([v["seed"] for v in infos["variation"]], [8, 8])
        for bad in ({"seed": [1, 2]}, {"seed": 9, "options": {"reset_mask": [True, False]}}):
            with self.assertRaises(ValueError):
                env.reset(**bad)
        self.assertEqual(self.built(), 2)
        with self.assertRaisesRegex(unplanned.UnplannedError, "not made here"):
            unplanned.resume(env.id, api_key=KEY, base_url=self.server.url).reset(seed=9)
        single = unplanned.make_single("T-WEB22", api_key=KEY, base_url=self.server.url, seed=1)
        self.addCleanup(single.close)
        self.assertEqual(single.reset(seed=2)[1]["variation"]["seed"], 2)

    def test_no_variant_is_never_passed_over(self) -> None:
        with self.assertRaises(unplanned.APIError) as e:
            unplanned.make("always-the-same", api_key=KEY, base_url=self.server.url, seed=3)
        self.assertEqual(e.exception.status, 422)
        self.st.old = True
        with self.assertRaisesRegex(unplanned.UnplannedError, "did not give the variant"):
            self.make(1, seed=3)
        self.assertEqual([e["view"]["state"] for e in self.st.envs.values()], ["closed"])


class AgentTest(unittest.TestCase):
    def test_extract_command(self) -> None:
        for text, want in {
            "ls -l": "ls -l", "`ls`": "ls", "I will look.\n```bash\nls\n```": "ls", "```\na\nb\n```": "a\nb",
            "```\nfirst\n```\nthen\n```sh\nsecond\n```": "second", " finish ": "finish",
        }.items():
            self.assertEqual(extract_command(text), want)

    def test_chat_agent_keeps_the_task(self) -> None:
        sent: list[list[dict[str, str]]] = []

        def complete(messages):
            sent.append(messages)
            return unplanned.Reply("```\nls\n```", 0.1)

        agent = unplanned.ChatAgent(complete, system="s", keep_chars=200)
        self.assertEqual(agent("the task"), unplanned.Reply("ls", 0.1))
        for _ in range(6):
            agent("x" * 60)
        self.assertEqual([m["content"] for m in sent[-1][:2]], ["s", "the task"])
        self.assertEqual([m["role"] for m in sent[-1][:4]], ["system", "user", "assistant", "user"])
        self.assertLess(len(sent[-1]), 9)

    def test_output_text(self) -> None:
        t = output_text(CommandResult(3, "a" * 50, "err", 2, ""), {"limits": {"turns": 5}}, limit=20)
        self.assertIn("35 characters left out", t)
        self.assertTrue(t.endswith("err\n[exit code 3]\n[turn 2, 3 left]"), t)


if __name__ == "__main__":
    unittest.main()
