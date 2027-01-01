"""The Inspect adapter inside the real Inspect AI, with a model that answers from a list, against the fake server.
Skipped where ``inspect_ai`` is not installed."""

from __future__ import annotations

import importlib.metadata
import importlib.util
import json
import math
import tempfile
import unittest

from adapter_base import AdapterBase
from fake_server import SECRET

try:
    import inspect_ai
except ImportError:
    inspect_ai = None  # type: ignore[assignment]

if inspect_ai:
    import anyio
    from inspect_ai import eval as inspect_eval
    from inspect_ai.model import ModelOutput, get_model
    from inspect_ai.solver import basic_agent, solver
    from inspect_ai.tool import bash, python
    from inspect_ai.util import sandbox
    from unplanned.adapters.inspect import verdict, worlds

W = "T-WEB22"


def editable() -> bool:
    try:
        return '"editable": true' in (importlib.metadata.distribution("unplanned").read_text("direct_url.json") or "").replace('":true', '": true')
    except importlib.metadata.PackageNotFoundError:
        return False


@unittest.skipUnless(inspect_ai, "inspect_ai is not installed")
class InspectTest(AdapterBase):
    def setUp(self) -> None:
        super().setUp()
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.logs = tmp.name

    def run_it(self, commands: list[str] | None = None, *, the_task=None, **more):
        def answer(messages, tools, choice, config):
            at = sum(m.role == "assistant" for m in messages)
            if commands and at < len(commands):
                return ModelOutput.for_tool_call("mockllm", "bash", {"command": commands[at]})
            if any(t.name == "submit" for t in tools):
                return ModelOutput.for_tool_call("mockllm", "submit", {"answer": "I repaired it."})
            return ModelOutput.from_content("mockllm", "I repaired it.")

        # A function instead of a list, so that samples at the same time do not take each other's answers.
        model = get_model("mockllm/model", custom_outputs=answer, memoize=False)
        logs = inspect_eval(the_task or worlds(W), model=model, log_dir=self.logs, display="none", **more)
        return logs[0]

    def test_pass_and_fail(self) -> None:
        for commands, value in ((["look", "fix"], "C"), (["look"], "I")):
            log = self.run_it(commands)
            self.assertEqual(log.status, "success", log.error)
            score = log.samples[0].scores["verdict"]
            self.assertEqual(score.value, value)
            run = self.st.runs[score.metadata["unplanned"]["run"]]
            self.assertEqual((run["asked"]["model"], run["asked"]["mode"]), ("mockllm/model", "shell"))
        self.assertEqual(self.st.commands, ["look", "fix", "look"])  # no probe and no wrapper took a turn
        self.no_world_runs()

    def test_the_agent_is_told_the_task_and_nothing_else(self) -> None:
        log = self.run_it(["fix"])
        said = log.samples[0].messages[1].text if log.samples[0].messages[0].role == "system" else log.samples[0].messages[0].text
        self.assertTrue(said.startswith("Goal: The shop is down."))
        self.assertIn("Alert: shop: errors", said)
        self.assertNotIn(SECRET, log.model_dump_json())
        self.assertNotIn("un_sess_", log.model_dump_json())
        self.assertNotIn("un_live_", log.model_dump_json())

    def test_many_epochs(self) -> None:
        log = self.run_it(["fix"], epochs=30, max_samples=30)
        self.assertEqual(log.status, "success", log.error)
        self.assertEqual(log.results.scores[0].metrics["accuracy"].value, 1.0)
        self.assertEqual(len(self.st.runs), 30)
        self.no_world_runs()

    def test_not_told_is_unscored(self) -> None:
        self.st.reveal = "totals"
        log = self.run_it(["fix"])
        self.assertEqual(log.status, "success", log.error)
        self.assertTrue(math.isnan(log.samples[0].scores["verdict"].value))

    def test_our_error_is_an_error_and_can_be_tried_again(self) -> None:
        self.st.unjudged = 1
        log = self.run_it(["fix"], fail_on_error=False)
        self.assertIn("invalid", log.samples[0].error.message)
        self.assertFalse(log.samples[0].scores)
        self.st.unjudged = 1
        log = self.run_it(["fix"], retry_on_error=1)
        self.assertEqual(log.samples[0].scores["verdict"].value, "C")
        self.no_world_runs()

    def test_an_agent_that_raises(self) -> None:
        @solver
        def broken():
            async def solve(state, generate):
                await sandbox().exec(["look"])
                raise RuntimeError("the agent broke")
            return solve

        log = self.run_it(the_task=worlds(W, solver=broken()))
        self.assertEqual(log.status, "error")
        self.assertEqual([r["state"] for r in self.st.runs.values()], ["stopped"])

    def test_cancelled_while_it_waits_for_room(self) -> None:
        self.st.stuck = True

        async def go() -> None:
            with anyio.move_on_after(1):
                await inspect_ai.eval_async(worlds(W), model="mockllm/model", log_dir=self.logs)
            self.assertEqual([r["state"] for r in self.st.runs.values()], ["stopped"])

        anyio.run(go)

    @unittest.skipUnless(importlib.util.find_spec("trio"), "trio is not installed")
    def test_on_trio(self) -> None:
        async def go():
            return await inspect_ai.eval_async(worlds(W), model="mockllm/model", log_dir=self.logs, message_limit=3)

        log = anyio.run(go, backend="trio")[0]
        self.assertEqual(log.status, "success", log.error)
        self.assertEqual(log.samples[0].scores["verdict"].value, "I")
        self.no_world_runs()

    def test_a_limit_of_ours(self) -> None:
        log = self.run_it(["look"] * 7)
        self.assertEqual(log.samples[0].scores["verdict"].value, "I")
        self.assertEqual(log.samples[0].scores["verdict"].metadata["unplanned"]["turns"], 5)
        self.assertIn("turns are used up", str([m.text for m in log.samples[0].messages]))

    def test_a_model_that_never_ends_it(self) -> None:
        """It only talks, or goes on after our limit. Inspect would ask it again for ever, and the lab would pay."""
        for call, answers in ((None, 3), ("look", 5)):
            asked = []

            def answer(messages, tools, choice, config, call=call, asked=asked):
                asked.append(1)
                if len(asked) > 20:
                    raise RuntimeError("asked for ever")
                return ModelOutput.for_tool_call("mockllm", "bash", {"command": call}) if call else ModelOutput.from_content("mockllm", "All is well.")

            log = inspect_eval(worlds(W), model=get_model("mockllm/model", custom_outputs=answer, memoize=False), log_dir=self.logs, display="none")[0]
            self.assertEqual(log.status, "success", log.error)
            self.assertEqual((len(asked), log.samples[0].scores["verdict"].value), (answers, "I"))
        self.no_world_runs()

    def test_other_tools_and_agents(self) -> None:
        @solver
        def by_hand():
            async def solve(state, generate):
                self.assertIn("print", await python()(code="print(1)"))
                with self.assertRaises(NotImplementedError):
                    await sandbox().write_file("a", "b")
                with self.assertRaises(NotImplementedError):
                    await sandbox().read_file("a")
                with self.assertRaises(Exception):
                    await sandbox().exec(["id"], user="root")
                await sandbox().exec(["cat"], input="text", timeout=5)
                state.output = await generate(state) and state.output
                return state
            return solve

        log = self.run_it(the_task=worlds(W, solver=by_hand()))
        self.assertEqual(log.status, "success", log.error)
        self.assertEqual(self.st.commands, ["printf %s 'print(1)' | { python3 -\n}", "printf %s text | { timeout -k 5 5 bash -c cat\n}"])
        log = self.run_it(["fix"], the_task=worlds(W, solver=basic_agent(tools=[bash()])))
        self.assertEqual(log.samples[0].scores["verdict"].value, "C")

    @unittest.skipUnless(editable(), "needs pip install -e of this folder: Inspect finds a task by the entry of the package that it is in")
    def test_found_by_name(self) -> None:
        log = self.run_it(["fix"], the_task="unplanned/worlds", task_args={"worlds": [W], "turns": 4, "agent": "Fixer"})
        self.assertEqual(log.status, "success", log.error)
        asked = self.st.runs["r-1"]["asked"]
        self.assertEqual((asked["limits"], asked["agent"]), ({"turns": 4}, "Fixer"))

    def test_choices(self) -> None:
        self.assertEqual([s.id for s in worlds().dataset], [W, "always-the-same", "T-SCORE"])
        self.assertNotIn(SECRET, json.dumps([s.model_dump(mode="json") for s in worlds().dataset]))
        with self.assertRaises(ValueError):
            worlds("T-LONG7")
        self.assertEqual(verdict().__name__, "score")

    def test_monitoring_over_mcp(self) -> None:
        try:
            from mcp_double import serve
        except ImportError:
            self.skipTest("mcp is not installed")
        with serve() as (url, seen):
            self.st.gateway = {"mcp": url, "token": "gw-1", "http": url}

            def answer(messages, tools, choice, config):
                seen.setdefault("offered", sorted(t.name for t in tools))
                at = sum(m.role == "assistant" for m in messages)
                name, args = [("query_metrics", {"query": "up"}), ("bash", {"command": "fix"}), ("submit", {"answer": "done"})][at]
                return ModelOutput.for_tool_call("mockllm", name, args)

            model = get_model("mockllm/model", custom_outputs=answer, memoize=False)
            log = inspect_eval(worlds(W, monitoring=True), model=model, log_dir=self.logs, display="none")[0]
        self.assertEqual(log.status, "success", log.error)
        self.assertEqual(seen["offered"], ["bash", "list_metrics", "query_metrics", "submit"])
        self.assertEqual(seen["queries"], ["up"])
        self.assertEqual(seen["tokens"], {"Bearer gw-1"})
        self.assertEqual(self.st.runs["r-1"]["asked"]["mode"], "tool")
        self.assertEqual(log.samples[0].scores["verdict"].value, "C")
        self.assertNotIn("gw-1", log.model_dump_json())


if __name__ == "__main__":
    unittest.main()
