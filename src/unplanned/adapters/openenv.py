"""Our worlds as an OpenEnv server, for trainers that read OpenEnv. Needs the extra ``openenv``.

    python -m unplanned.adapters.openenv --world T-EXAMPLE --copies 8

It is for training only, runs beside the trainer, holds the key and talks to our server, which judges every episode.
https://github.com/unplanned-system/unplanned-docs/blob/main/guides/adapters.md says what is supported.
"""

from __future__ import annotations

import argparse
import signal
import sys
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from typing import Any

from openenv.core.env_server import create_app
from openenv.core.env_server.interfaces import Environment
from openenv.core.env_server.types import Action, EnvironmentMetadata, Observation, State
from pydantic import Field

from ..env import Action as OurAction
from ..env import Finish, StepResult, Tool
from ..errors import InfraError, UnplannedError
from ._core import Outcome, hub
from ._train import Plan, Pool, TrainingEpisode

NAME = "unplanned"


class WorldAction(Action):
    command: str = Field(description="One shell command, or the single word finish when the work is done")
    tool: str = Field(default="", description="Instead of a command: one of the tools for monitoring, or submit_diagnosis. command is then empty")
    arguments: dict[str, Any] = Field(default_factory=dict, description="The tool's arguments")

    def ours(self) -> OurAction:
        if self.tool:
            if self.command:
                raise ValueError("an action is a command or a tool, not both")
            return Tool(self.tool, self.arguments)
        return Finish() if self.command.strip() == "finish" else self.command


class WorldObservation(Observation):
    """What the agent may see, and no more, since a trainer may show the model all of it. The rest is in the state."""

    text: str = ""
    turn: int = 0
    turns_left: int | None = None
    seconds_left: float | None = None


class WorldState(State):
    world: str = ""
    env: str = Field(default="", description="The training environment's id on our server")
    passed: bool | None = Field(default=None, description="None until the episode has been judged")
    reward: float = Field(default=0.0, description="The sum of the episode's rewards")
    reward_parts: dict[str, float] = Field(default_factory=dict)
    checks: list[dict[str, str]] = Field(default_factory=list)
    ended_by: str = ""
    variation: dict[str, Any] = Field(default_factory=dict)
    simulated: bool = False


class WorldEnvironment(Environment[WorldAction, WorldObservation, WorldState]):
    """One session: one copy of a world at a time. OpenEnv also makes short-lived ones, so making one does nothing."""

    SUPPORTS_CONCURRENT_SESSIONS = True

    def __init__(self, plans: Sequence[Plan]) -> None:
        super().__init__()
        self.plans = list(plans)
        self.episode: TrainingEpisode | None = None
        self._called = ""
        self._steps = 0

    def reset(self, seed: int | None = None, episode_id: str | None = None, world: str | None = None, split: str = "train",
              index: int | None = None, **kwargs: Any) -> WorldObservation:
        """Begin an episode in the world that is named, or the one at ``index`` of the task list, or the only one.

        Which variant it is was settled when this server built the world, and the state says so. Where it is the task as it
        always is, a seed has no effect, as in the rest of this package.
        """
        if kwargs:
            raise ValueError(f"reset takes world, or split and index, and not {', '.join(sorted(kwargs))}")
        plan = self._plan(world, split, index)
        if seed is not None and plan.seed not in (None, seed):
            raise ValueError(f"this server was started with the seed {plan.seed}, and another one needs the worlds to be built again")
        self.close()
        self.episode, self._called, self._steps = TrainingEpisode(hub(), plan), episode_id or "", 0
        self.episode.open()
        assert self.episode.last is not None
        return _seen(self.episode.last, None)

    def _plan(self, world: str | None, split: str, index: int | None) -> Plan:
        if world is not None:
            for p in self.plans:
                if p.world == world:
                    return p
            raise ValueError(f"this server does not have the world {world!r}")
        if index is None and len(self.plans) > 1:
            raise ValueError("say which world: reset(world=...)")
        return self.plans[self._known(split, index or 0)]

    def step(self, action: WorldAction, timeout_s: float | None = None, **kwargs: Any) -> WorldObservation:
        if self.episode is None:
            raise UnplannedError("the episode has not begun; call reset")
        r = self.episode.step(action.ours())  # raises when our side broke, and then the client's step does too
        self._steps += 1
        return _seen(r, r.reward)

    @property
    def state(self) -> WorldState:
        e = self.episode
        if e is None:
            return WorldState()
        o: Outcome | None = e.outcome
        more: dict[str, Any] = {"passed": o.passed, "checks": o.checks, "ended_by": o.ended_by, "variation": o.variation} if o else {"variation": e.pool.variation}
        return WorldState(episode_id=self._called or (o.episode if o else None), step_count=self._steps, world=e.plan.world, env=e.pool.env_id,
                          reward=e.reward, reward_parts=e.parts, simulated=e.hub.simulated, **more)

    def close(self) -> None:
        if self.episode:
            self.episode.close()

    def get_metadata(self) -> EnvironmentMetadata:
        return EnvironmentMetadata(name=NAME, description="Broken infrastructure made of real machines, to be repaired with a shell. Each step is one command.",
                                   version="1")

    # OpenEnv's way to list tasks.

    def list_splits(self) -> list[str]:
        return ["train"]

    def list_tasks(self, split: str) -> list[dict[str, Any]]:
        self._known(split, 0)
        return [self.get_task(split, i) for i in range(len(self.plans))]

    def num_tasks(self, split: str) -> int:
        self._known(split, 0)
        return len(self.plans)

    def get_task(self, split: str, index: int) -> dict[str, Any]:
        return {"id": self.plans[self._known(split, index)].world, "index": index}

    def _known(self, split: str, index: int) -> int:
        if split != "train":
            raise ValueError(f"there is no split {split!r}, only train")
        if not 0 <= index < len(self.plans):
            raise IndexError(f"there is no task {index}, only 0 to {len(self.plans) - 1}")
        return index


def _seen(r: StepResult, reward: float | None) -> WorldObservation:
    left, seconds = r.info.get("turns_left"), r.info.get("seconds_left")
    return WorldObservation(done=r.terminated or r.truncated, reward=reward, text=r.obs, turn=int(r.info.get("turn") or 0),
                            turns_left=None if left is None else int(left), seconds_left=None if seconds is None else float(seconds))


def app_of(plans: Sequence[Plan]) -> Any:
    """The web application, for a server of your own. It allows as many sessions as there are copies."""
    return create_app(lambda: WorldEnvironment(plans), WorldAction, WorldObservation, env_name=NAME, max_concurrent_envs=sum(p.copies for p in plans),
                      state_cls=WorldState)


def _pool(plan: Plan) -> Pool:
    found: Pool = hub().pool(plan, lambda: Pool(hub(), plan))
    return found


def main(argv: Sequence[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="python -m unplanned.adapters.openenv", description="Serve worlds to a trainer that reads OpenEnv.")
    p.add_argument("--world", action="append", required=True, help="a world's code; may be given more than once")
    p.add_argument("--copies", type=int, default=1, help="copies of each world, and so episodes at the same time (default 1)")
    p.add_argument("--seed", type=int, help="the variant to build, where the world has any")
    p.add_argument("--package", help="folder of a training package, whose reward definition is then used; for one world")
    p.add_argument("--max-turns", type=int, help="a limit below the world's own")
    p.add_argument("--host", default="127.0.0.1", help="anybody who can reach the address can use your key's worlds (default 127.0.0.1)")
    p.add_argument("--port", type=int, default=8000)
    a = p.parse_args(argv)
    if a.package and len(a.world) > 1:
        p.error("a package is for one world")
    import uvicorn

    # By itself SIGTERM ends Python on the spot, also after uvicorn has closed down, and the worlds would go on for a while.
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(128 + signal.SIGTERM))
    pools: list[Pool] = []
    try:
        plans = [Plan(w["id"], a.copies, a.seed, a.package, a.max_turns) for w in hub().worlds(list(dict.fromkeys(a.world)), training=True)]
        print("Building the worlds. This takes some minutes.", file=sys.stderr, flush=True)
        pools = [_pool(x) for x in plans]
        with ThreadPoolExecutor(len(pools)) as at_once:
            list(at_once.map(Pool.warm, pools))
        uvicorn.run(app_of(plans), host=a.host, port=a.port, log_level="warning", ws_ping_timeout=None)
    except (InfraError, UnplannedError, ValueError) as e:
        print(f"unplanned: {e}", file=sys.stderr)
        return 1
    finally:
        for x in pools:
            x.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
