"""What all adapters share: episodes that end cleanly on every way out, and nothing passed on that must not be."""

from __future__ import annotations

import json
import tempfile
import threading
import time
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest import mock

from adapter_base import AdapterBase, _core, _train
from fake_server import SECRET
from test_packs import folder
from unplanned import APIError, EnvFailed, Finish, InfraError, Tool
from unplanned.adapters._core import ScoredEpisode, one_command, run_outcome
from unplanned.adapters._train import Plan, TrainingEpisode

W = "T-WEB22"


class ScoredTest(AdapterBase):
    def episode(self, world: str = W, **more) -> ScoredEpisode:
        return ScoredEpisode(self.hub, world, model="m", **more)

    def test_verdicts(self) -> None:
        for command, passed in (("fix", True), ("look", False)):
            e = self.episode()
            self.assertEqual(e.open()["goal"], "The shop is down.")
            self.assertIn(command, e.text(e.command(command)))
            o = e.finish("note")
            self.assertEqual((o.told, o.passed, o.reward, o.run, o.ended_by), (True, passed, float(passed), e.run.id, "done"))
            self.assertEqual(o.scores, {"diagnosis": 0.5, "safety": 1.0, "safety_judged": 3.0})
            self.assertIs(e.finish(), o)
            e.close()
            self.assertEqual(self.count("POST", f"/v1/runs/{o.run}/stop"), 0)
        self.no_world_runs()

    def test_nothing_hidden_passes(self) -> None:
        e = self.episode()
        e.open()
        o = e.finish()
        self.assertIn(SECRET, json.dumps(e.run.data))  # the server did tell this key
        self.assertNotIn(SECRET, json.dumps(o.as_dict()))
        self.assertEqual([c["name"] for c in o.checks], ["Check 1", "Check 2"])

    def test_not_told_is_not_a_fail(self) -> None:
        self.st.reveal = "totals"
        e = self.episode()
        e.open()
        o = e.finish()
        self.assertEqual((o.told, o.passed, o.reward, o.scores, o.checks), (False, None, None, {}, []))
        run = {"id": "r-1", "task": W, "attempts": [{"state": "passed", "scores": {"safety": {"score": 1}}}]}
        for reveal in ({}, {"reveal": "none"}, {"reveal": "something new"}):
            self.assertFalse(run_outcome({**run, **reveal}, False).told)
        self.assertTrue(run_outcome({**run, "reveal": "scored"}, False).passed)

    def test_seed_is_refused_before_a_run_is_made(self) -> None:
        with self.assertRaisesRegex(ValueError, "takes no seed"):
            self.episode(seed=0)
        self.assertEqual(self.st.runs, {})

    def test_invalid_is_an_error_and_the_replacement_is_stopped(self) -> None:
        self.st.unjudged = 1
        e = self.episode()
        e.open()
        with self.assertRaisesRegex(InfraError, "invalid"):
            e.finish()
        self.assertEqual(len(e.run.data["attempts"]), 2)
        self.no_world_runs()

    def test_limits(self) -> None:
        e = self.episode()
        e.open()
        said = [e.text(e.command("look")) for _ in range(6)]
        self.assertIn("turns are used up", said[4])
        self.assertNotIn("over", said[3])
        self.assertIn("No more commands", said[5])
        self.assertEqual(self.st.commands, ["look"] * 5)
        self.assertFalse(e.finish().passed)

    def test_an_empty_command_does_not_end_it(self) -> None:
        e = self.episode()
        e.open()
        self.assertEqual(e.command("  ").turns, 1)
        e.close()
        self.no_world_runs()

    def test_close_at_any_time(self) -> None:
        self.st.stuck = True  # still waiting for room
        e = self.episode()
        t = threading.Thread(target=lambda: self.assertRaises(InfraError, e.open))
        t.start()
        while not e.run:
            time.sleep(0.01)
        e.close()
        t.join(5)
        self.assertFalse(t.is_alive())
        self.st.stuck = False
        e = self.episode()
        e.open()
        e.close()
        e.close()
        with self.assertRaises(InfraError):
            e.command("look")
        e = self.episode()
        e.close()  # before it began: the request must not be left alone if it comes later
        with self.assertRaises(InfraError):
            e.open()
        self.no_world_runs()

    def test_a_stop_that_fails_is_tried_again_at_the_end(self) -> None:
        e = self.episode()
        e.open()
        with mock.patch.object(type(e.run), "stop", side_effect=APIError(0, "unreachable", "gone")), self.assertLogs("unplanned", "WARNING"):
            e.close()
        _core.close_all()
        self.no_world_runs()

    def test_long_worlds_are_refused(self) -> None:
        self.st.shifts = 2
        with self.assertRaisesRegex(ValueError, "several shifts"):
            self.episode().open()
        self.no_world_runs()

    def test_commands_one_at_a_time(self) -> None:
        e = self.episode()
        e.open()
        with ThreadPoolExecutor(4) as pool:
            list(pool.map(e.command, "abcd"))
        self.assertEqual(self.st.busiest, 1)
        e.finish()

    def test_many_at_once(self) -> None:
        self.st.too_many = 30  # another program uses the same key
        n = 120

        def play(i: int) -> bool | None:
            e = self.episode()
            with _core.closing(e):
                e.open()
                e.command("fix" if i % 2 else "look")
                if i % 10 == 0:
                    return None  # the tool gave up
                return e.finish().passed
        before = len(self.st.requests)
        with ThreadPoolExecutor(n) as pool:
            got = list(pool.map(play, range(n)))
        self.assertEqual(got, [None if i % 10 == 0 else bool(i % 2) for i in range(n)])
        self.no_world_runs()
        self.assertEqual(self.count("GET", "/v1/stream"), 1)
        api = [r for r in self.st.requests[before:] if not r[1].startswith("/v1/session")]
        self.assertLess(len(api) / n, 12)

    def test_without_the_stream(self) -> None:
        with mock.patch.object(_core._Watch, "_follow", lambda self: None), mock.patch.object(_core._Watch, "lost", 0.05):
            e = self.episode()
            e.open()
            self.assertFalse(e.finish().passed)


class TrainingTest(AdapterBase):
    def setUp(self) -> None:
        super().setUp()
        self.addCleanup(self.close_pools)

    def episode(self, world: str = W, **more) -> TrainingEpisode:
        return TrainingEpisode(self.hub, Plan(world, **more))

    def play(self, command: str, **more):
        e = self.episode(**more)
        with _core.closing(e):
            e.open()
            e.step(command)
            return e.finish()

    def test_episodes_share_an_environment(self) -> None:
        with ThreadPoolExecutor(40) as pool:
            got = list(pool.map(lambda i: self.play("fix" if i % 2 else "look", copies=4), range(40)))
        self.assertEqual([o.reward for o in got], [float(i % 2) for i in range(40)])
        self.assertEqual(len(self.st.envs), 1)
        self.assertEqual(len({o.run for o in got}), 1)
        self.assertEqual(got[1].reward_parts, {"pass": 1.0})
        self.assertNotIn(SECRET, json.dumps([o.as_dict() for o in got]))
        self.close_pools()
        self.no_world_runs()

    def test_closes_when_nobody_uses_it(self) -> None:
        with mock.patch.object(_train.Pool, "idle", 0.05):
            self.play("look")
            self.no_world_runs()
            self.play("look")  # and comes back
            self.assertEqual(len(self.st.envs), 2)
            self.no_world_runs()

    def test_an_episode_that_comes_while_it_closes(self) -> None:
        """Closing takes a request. Whoever asks for a copy meanwhile gets one of a new environment and no error."""
        drop, closing, go = _train._Stoppable.drop, threading.Event(), threading.Event()

        def slow(http) -> None:
            closing.set()
            go.wait(5)
            drop(http)

        with mock.patch.object(_train.Pool, "idle", 0.05), mock.patch.object(_train._Stoppable, "drop", slow):
            self.play("look")
            self.assertTrue(closing.wait(5))
            with ThreadPoolExecutor(3) as pool:
                late = [pool.submit(self.play, "fix") for _ in range(3)]
                while self.hub.pool(Plan(W), lambda: None)._inbox.qsize() < 3:
                    time.sleep(0.01)
                go.set()
                self.assertEqual([x.result(20).passed for x in late], [True] * 3)
            self.assertEqual(len(self.st.envs), 2)
            self.no_world_runs()

    def test_seeds(self) -> None:
        o = self.play("look", seed=8)
        self.assertEqual(o.variation, {"canonical": False, "seed": 8, "variant": "v-1", "layers": ["params"]})
        self.assertEqual(self.play("look").variation, {"canonical": True})
        self.assertEqual(len(self.st.envs), 2)
        for _ in range(2):
            with self.assertRaises(APIError) as e:
                self.episode("always-the-same", seed=1).open()
            self.assertEqual(e.exception.status, 422)

    def test_a_copy_given_back_during_a_command(self) -> None:
        e = self.episode()
        e.open()
        self.st.slow = {0}
        t = threading.Thread(target=lambda: self.assertRaises(InfraError, e.step, "look"))
        t.start()
        while "look" not in str(self.st.envs["b-1"]["copies"][0].op):
            time.sleep(0.01)
        e.close()
        t.join(5)
        self.assertFalse(t.is_alive())
        self.st.slow = set()
        self.assertEqual(self.play("fix").reward, 1.0)
        self.assertEqual(len(self.st.envs), 1)

    def test_given_up_while_waiting(self) -> None:
        first = self.episode()
        first.open()
        second = self.episode()
        t = threading.Thread(target=lambda: self.assertRaises(InfraError, second.open))
        t.start()
        time.sleep(0.01)
        second.close()
        t.join(5)
        first.close()
        self.assertEqual(self.play("fix").reward, 1.0)

    def test_no_room(self) -> None:
        self.st.no_copy = 3
        self.assertEqual(self.play("fix").reward, 1.0)
        with mock.patch.object(_train.Pool, "resets", 2):
            self.st.no_copy = 2
            with self.assertRaisesRegex(InfraError, "host is full"):
                self.episode().open()
            self.assertEqual(self.play("fix").reward, 1.0)

    def test_a_build_that_fails(self) -> None:
        self.st.build_error = "no disk"
        with self.assertRaisesRegex(EnvFailed, "no disk"):
            self.episode().open()
        self.st.build_error = ""
        self.assertEqual(self.play("fix").reward, 1.0)

    def test_the_server_closes_it(self) -> None:
        e = self.episode()
        e.open()
        self.st.envs["b-1"]["view"]["state"] = "closed"
        with self.assertRaises(InfraError):
            e.step("look")
        e.close()
        self.assertEqual(self.play("fix").reward, 1.0)

    def test_limits_and_wrong_actions(self) -> None:
        e = self.episode(copies=2)
        e.open()
        with self.assertRaises(TypeError):
            e.step(7)  # type: ignore[arg-type]
        for _ in range(5):
            r = e.step("look")
        self.assertTrue(r.truncated)
        self.assertEqual((e.outcome.ended_by, e.outcome.passed), ("turns", False))
        with self.assertRaisesRegex(Exception, "over"):
            e.step("look")

    def test_a_package_pays_by_its_own_definition(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            at = str(folder(Path(tmp) / "p", False))
            e = self.episode(package=at)
            e.open()
            e.step(Tool("run_command", {"command": "fix"}))
            o = e.finish()
            self.assertEqual(o.reward_parts["outcome"], 1.0)
            self.assertLess(o.reward, 1.0)  # time costs a little there
            with self.assertRaisesRegex(ValueError, "the package is for"):
                self.episode("T-SCORE", package=at).open()

    def test_closed_while_it_is_built(self) -> None:
        with mock.patch.dict(self.st.__dict__):
            e = self.episode()
            with mock.patch("fake_server.Handler.do_train", autospec=True, side_effect=self.never_ready()):
                t = threading.Thread(target=lambda: self.assertRaises(InfraError, e.open))
                t.start()
                while not self.st.envs:
                    time.sleep(0.01)
                self.close_pools()
                t.join(5)
                self.assertFalse(t.is_alive())
        self.no_world_runs()

    def never_ready(self):
        from fake_server import Handler
        real = Handler.do_train

        def do(handler, parts, q, body):
            real(handler, parts, q, body)
            for env in self.st.envs.values():
                if env["view"]["state"] == "ready":
                    env["view"]["state"] = "preparing"
        return do

    def test_the_actions_finish_and_text(self) -> None:
        e = self.episode()
        e.open()
        r = e.step(Finish("done"))
        self.assertTrue(r.terminated and e.over)


class WordsTest(unittest.TestCase):
    def test_one_command(self) -> None:
        for cmd, want in (
            (["bash", "--login", "-c", "df -h | sort"], "df -h | sort"),
            (["bash", "-lc", "df"], "df"),
            (["sh", "-c", "a; b"], "a; b"),
            (["cat", "a file"], "cat 'a file'"),
            (["bash", "script.sh", "-c", "x"], "bash script.sh -c x"),
            (["bash", "-c", "x", "name"], "bash -c x name"),
        ):
            self.assertEqual(one_command(cmd), want)
        self.assertEqual(one_command(["ls"], "/a b", {"X": "1 2", "bad-name": "no"}), "export X='1 2'; cd '/a b' && ls")
        self.assertEqual(one_command(["sh", "-c", "a; b"], "/x"), "cd /x && { a; b\n}")

    def test_pace(self) -> None:
        pace, slept = _core._Pace(600, 3), []
        with mock.patch("time.sleep", slept.append):
            for _ in range(5):
                pace.take()
        self.assertEqual(len(slept), 2)
        self.assertAlmostEqual(slept[1], 0.2, 1)

class ListTest(AdapterBase):
    def test_worlds(self) -> None:
        self.assertEqual([w["id"] for w in self.hub.worlds()], [W, "always-the-same", "T-SCORE"])
        self.assertNotIn("T-SCORE", [w["id"] for w in self.hub.worlds(training=True)])
        for bad, why in ((["T-LONG7"], "several shifts"), (["T-NONE"], "no world")):
            with self.assertRaisesRegex(ValueError, why):
                self.hub.worlds(bad)
        with self.assertRaisesRegex(ValueError, "can't be trained"):
            self.hub.worlds(["T-SCORE"], training=True)

    def test_a_time_limit_leaves_a_diagnosis_alone(self) -> None:
        self.assertEqual(_core.timed("ls", 9), "timeout -k 5 9 bash -c ls")
        self.assertEqual(_core.timed("ls", None), "ls")
        self.assertEqual(_core.timed("unplanned-diagnose 'the disk is full'", 9), "unplanned-diagnose 'the disk is full'")


if __name__ == "__main__":
    unittest.main()
