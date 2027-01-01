"""Scored runs as an Inspect AI task. Needs the extra ``inspect``.

    inspect eval unplanned/worlds --model openai/your-model -T level=skill --epochs 5

A sample is one world. Its sandbox ``unplanned`` is the world itself, on our hosts, and its scorer reports our server's
verdict. Nothing is graded here.
https://github.com/unplanned-system/unplanned-docs/blob/main/guides/adapters.md says what is supported.
"""

from __future__ import annotations

import shlex
from typing import Any, Literal, overload

from inspect_ai import Task, task
from inspect_ai.agent import AgentState, react
from inspect_ai.dataset import Sample
from inspect_ai.model import ChatMessageAssistant, ChatMessageUser, get_model
from inspect_ai.scorer import CORRECT, INCORRECT, Score, Scorer, Target, accuracy, scorer, stderr
from inspect_ai.solver import Generate, Solver, TaskState, solver
from inspect_ai.tool import Tool, ToolSource, bash, mcp_server_http, mcp_tools
from inspect_ai.util import ExecResult, SandboxEnvironment, SandboxEnvironmentSpec, SandboxUserUnsupportedError, sandbox, sandboxenv
from pydantic import BaseModel, ConfigDict

from ._async import begin, blocking, cleanup
from ._core import ScoredEpisode, briefing, ended_text, hub, one_command, timed

LAST_LINE = "Work with your tools. When you have checked that the repair works, say that you are done and what you did."

MONITORING = ["list_metrics", "query_metrics", "list_log_streams", "query_logs", "list_trace_services", "list_trace_operations",
              "search_traces", "get_trace"]
"""Our read-only tools. The others of the same server run commands, which ``bash`` does already, or end the attempt."""


MOST_TALK = 3
"""After so many answers in a row without a tool call the default agent counts as done."""


class World(BaseModel):
    """Which world a sandbox is, and limits below the world's own."""

    model_config = ConfigDict(frozen=True)

    world: str
    monitoring: bool = False
    turns: int | None = None
    hours: float | None = None
    agent: str = ""
    agent_version: str = ""


@sandboxenv(name="unplanned")
class UnplannedSandbox(SandboxEnvironment):
    def __init__(self, episode: ScoredEpisode) -> None:
        super().__init__()
        self.episode = episode

    @classmethod
    def config_deserialize(cls, config: dict[str, Any]) -> BaseModel:
        return World(**config)

    @classmethod
    async def sample_init(cls, task_name: str, config: Any, metadata: dict[str, str]) -> dict[str, SandboxEnvironment]:
        if not isinstance(config, World):
            raise ValueError("the sandbox unplanned needs a World as its configuration; unplanned.adapters.inspect.worlds makes the samples")
        episode = ScoredEpisode(hub(), config.world, model=str(get_model()), agent=config.agent, agent_version=config.agent_version,
                                turns=config.turns, hours=config.hours, monitoring=config.monitoring)
        await begin(episode)
        return {"default": cls(episode)}

    @classmethod
    async def sample_cleanup(cls, task_name: str, config: Any, environments: dict[str, SandboxEnvironment], interrupted: bool) -> None:
        for env in environments.values():
            await cleanup(env.as_type(UnplannedSandbox).episode.close)

    async def exec(self, cmd: list[str], input: str | bytes | None = None, cwd: str | None = None, env: dict[str, str] | None = None,
                   user: str | None = None, timeout: int | None = None, timeout_retry: bool = True, concurrency: bool = True) -> ExecResult[str]:
        if user is not None:  # Inspect tries root before the agent begins. Nothing is sent, so it takes no turn
            raise SandboxUserUnsupportedError("commands in this world run as the user that the task names")
        command = timed(one_command(cmd, cwd, env), timeout)
        if input is not None:
            text = input.decode() if isinstance(input, bytes) else input
            command = f"printf %s {shlex.quote(text)} | {{ {command}\n}}"
        r = await blocking(self.episode.command, command)
        if r.turns < 0:  # it was over before this command
            return ExecResult(False, 1, "", ended_text(r.ended))
        if timeout and r.exit in (124, 137):
            raise TimeoutError(f"the command took longer than {timeout} s")
        return ExecResult(r.exit == 0, r.exit, r.stdout, r.stderr + (f"\n{ended_text(r.ended)}" if r.ended else ""))

    async def write_file(self, file: str, contents: str | bytes, *, user: str | None = None) -> None:
        raise NotImplementedError("files can't be copied into this world; the agent can write them with its shell")

    @overload
    async def read_file(self, file: str, text: Literal[True] = True, *, user: str | None = None) -> str: ...

    @overload
    async def read_file(self, file: str, text: Literal[False], *, user: str | None = None) -> bytes: ...

    async def read_file(self, file: str, text: bool = True, *, user: str | None = None) -> str | bytes:
        raise NotImplementedError("files can't be copied out of this world; the agent can read them with its shell")


def _here() -> ScoredEpisode:
    return sandbox().as_type(UnplannedSandbox).episode


class _Monitoring(ToolSource):
    async def tools(self) -> list[Tool]:
        way = _here().session
        gateway = way.gateway if way else {}
        if not gateway.get("mcp"):
            raise RuntimeError("this server has no MCP address for the world")
        server = mcp_server_http(name="unplanned", url=gateway["mcp"], authorization=gateway["token"], timeout=60)
        return await mcp_tools(server, tools=MONITORING).tools()


def monitoring() -> ToolSource:
    """The world's metrics, logs and traces as tools, for a world started with ``monitoring=True``."""
    return _Monitoring()


@solver
def briefed() -> Solver:
    """Puts the task's text, as our server tells it to an agent, in the place of the sample's input."""

    async def solve(state: TaskState, generate: Generate) -> TaskState:
        text = briefing(_here().task, LAST_LINE)
        for m in state.messages:
            if isinstance(m, ChatMessageUser):
                m.content = text
                return state
        state.messages.append(ChatMessageUser(content=text))
        return state

    return solve


async def _goes_on(state: AgentState) -> bool:
    """Whether the default agent asks the model again. Inspect itself would do so for ever, at the lab's cost: our limit of
    turns counts commands, and a model that only talks sends none."""
    session = _here().session
    if session and session.ended:
        return False
    only_talk = 0
    for m in reversed(state.messages):
        if isinstance(m, ChatMessageAssistant):
            if m.tool_calls:
                break
            only_talk += 1
    return only_talk < MOST_TALK


@scorer(metrics=[accuracy(), stderr()])
def verdict() -> Scorer:
    """Our server's verdict. Where a single run's result is kept back the sample is unscored, which is not a fail. Where
    nobody can say how the agent did, this raises, and the sample is an error that Inspect can try again."""

    async def score(state: TaskState, target: Target) -> Score:
        episode = _here()
        outcome = await blocking(episode.finish, state.output.completion)
        details = {"unplanned": outcome.as_dict()}
        if not outcome.told:
            return Score.unscored(reason="not_told", explanation=f"Run {outcome.run} was judged, and for this world the result of a single run is not told.",
                                  metadata=details)
        return Score(value=CORRECT if outcome.passed else INCORRECT, metadata=details,
                     explanation=f"Run {outcome.run}: {'every check passed' if outcome.passed else 'at least one check failed'}.")

    return score


@task
def worlds(worlds: str | list[str] | None = None, level: str | None = None, domain: str | None = None, task_kind: str | None = None,
           solver: Solver | Any = None, monitoring: bool = False, turns: int | None = None, hours: float | None = None,
           agent: str = "", agent_version: str = "") -> Task:
    """Worlds to repair: those named, or all that the key may use and that fit the other choices.

    solver: an agent of your own. It works with ``bash()`` or any tool that runs plain commands in the sandbox.
    monitoring: also give the default agent the world's metrics, logs and traces. Your own takes them with :func:`monitoring`.
    turns, hours: limits below the world's own.
    agent, agent_version: for a company's own agent; the dashboard shows the run under them.
    """
    only = [worlds] if isinstance(worlds, str) else worlds
    found = hub().worlds(only, level=level, domain=domain, task_kind=task_kind)
    if not found:
        raise ValueError("no world fits")
    tools: list[Any] = [bash(), _Monitoring()] if monitoring else [bash()]
    return Task(
        dataset=[Sample(id=w["id"], input=w["goal"], metadata={k: w.get(k) for k in ("level", "domain", "bracket", "version")},
                        sandbox=SandboxEnvironmentSpec("unplanned", World(world=w["id"], monitoring=monitoring, turns=turns, hours=hours, agent=agent,
                                                                          agent_version=agent_version)))
                 for w in found],
        setup=briefed(),
        solver=solver or react(tools=tools, on_continue=_goes_on),
        scorer=verdict(),
    )
