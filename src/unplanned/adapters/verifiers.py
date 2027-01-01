"""Our worlds for ``verifiers``, in its v1 form. Needs the extra ``verifiers``.

Each answer of the model is one shell command in the world, and each output is the next turn of the user. The reward is our
server's.
https://github.com/unplanned-system/unplanned-docs/blob/main/guides/adapters.md says what is supported.
"""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any, Literal

import verifiers.v1 as vf
from pydantic import model_validator
from verifiers.v1.harnesses.null.harness import NullHarnessConfig
from verifiers.v1.runtimes import SubprocessConfig

from ..agent import LAST_LINE, PROMPT, extract_command, output_text
from ._async import begin, blocking, cleanup
from ._core import NO_SEED, Outcome, ScoredEpisode, briefing, ended_text, hub
from ._train import Plan, TrainingEpisode

NAME = "unplanned"


class WorldData(vf.TaskData):
    world: str
    mode: Literal["scored", "training"] = "scored"
    copies: int = 1
    seed: int | None = None
    package: str | None = None
    max_turns: int | None = None


class WorldsConfig(vf.TasksetConfig):
    worlds: list[str] | None = None
    """The worlds' codes. None = all that the key may use and that fit the other choices."""
    mode: Literal["scored", "training"] = "scored"
    """``scored`` makes one run an episode, on our hosts and in the world's one canonical form. ``training`` takes copies."""
    copies: int = 1
    """Training: how many copies each world has, and so how many of its episodes go on at once."""
    seed: int | None = None
    """Training: the variant to build. Scored runs have none."""
    package: str | None = None
    """Training: the folder of a training package, whose reward definition is then used."""
    max_turns: int | None = None
    """Training: a limit below the world's own."""
    level: str | None = None
    domain: str | None = None
    task_kind: str | None = None

    @model_validator(mode="after")
    def _fits(self) -> WorldsConfig:
        if self.mode == "scored":
            if self.seed is not None:
                raise ValueError(NO_SEED)
            if self.copies != 1 or self.package or self.max_turns:
                raise ValueError("copies, package and max_turns are for mode = training")
        if self.copies < 1:
            raise ValueError("copies must be at least 1")
        return self


class WorldTask(vf.Task[WorldData]):
    pass


class WorldsTaskset(vf.Taskset[WorldTask, WorldsConfig]):
    def load(self) -> Iterator[WorldTask]:
        c = self.config
        found = hub().worlds(c.worlds, training=c.mode == "training", level=c.level, domain=c.domain, task_kind=c.task_kind)
        if not found:
            raise ValueError("no world fits")
        for w in found:
            yield WorldTask(WorldData(id=w["id"], name=w["id"], prompt=None, system_prompt=PROMPT, world=w["id"], mode=c.mode, copies=c.copies,
                                      seed=c.seed, package=c.package, max_turns=c.max_turns), c.task)


class WorldsEnvConfig(vf.EnvConfig):
    # The model only answers in text, and commands run in our world. So nothing of it needs a box of its own.
    player: vf.AgentConfig = vf.AgentConfig(harness=NullHarnessConfig(id="null"), runtime=SubprocessConfig())


class WorldsEnv(vf.Env[WorldsEnvConfig]):
    def __init__(self, config: WorldsEnvConfig) -> None:
        super().__init__(config)
        if self._harnesses["player"].EXECUTES_CODE:
            raise ValueError("this harness has a shell of its own, which is not the world's. Use the harness null")

    async def run(self, task: Any, agents: Any) -> None:
        data: WorldData = task.data
        model = str(agents.player.config.model or "")
        episode: ScoredEpisode | TrainingEpisode
        if data.mode == "scored":
            episode = ScoredEpisode(hub(), data.world, model=model)
        else:
            episode = TrainingEpisode(hub(), Plan(data.world, data.copies, data.seed, data.package, data.max_turns, model=model))
        told = await begin(episode)
        text = briefing(told, LAST_LINE) if isinstance(episode, ScoredEpisode) else str(told)
        try:
            outcome: Outcome | None = None
            async with agents.player.interaction(task) as interaction:
                trace = interaction.trace
                while outcome is None:
                    segment = await interaction.turn(text)
                    if segment.terminated:
                        break
                    command = extract_command(segment.last_reply)
                    if not command or command == "finish":
                        trace.stop("finished" if command else "empty_answer")
                        break
                    text, over = await self._play(episode, command)
                    if over:
                        trace.stop("unplanned_" + over)
                        break
            if trace.has_error:
                return  # the model's side broke. That says nothing about the agent, so nothing is judged
            outcome = await blocking(episode.finish)
            self._record(trace, outcome)
        finally:
            await cleanup(episode.close)

    async def _play(self, episode: ScoredEpisode | TrainingEpisode, command: str) -> tuple[str, str]:
        """One command: what it showed, and why the episode is over, if it is."""
        if isinstance(episode, TrainingEpisode):
            step = await blocking(episode.step, command)
            return step.obs, episode.outcome.ended_by if episode.outcome else ""
        r = await blocking(episode.command, command)
        return output_text(r, episode.task) + (ended_text(r.ended) if r.ended else ""), r.ended

    def _record(self, trace: Any, outcome: Outcome) -> None:
        trace.info[NAME] = outcome.as_dict()
        if outcome.reward is None:
            trace.drop("unplanned_not_told")
            return
        trace.record_reward(NAME, outcome.reward)
        trace.record_metric("unplanned_passed", float(bool(outcome.passed)))
        trace.record_metrics({f"unplanned_{k}": v for k, v in {**outcome.scores, **outcome.reward_parts}.items()})


__all__ = ["WorldData", "WorldTask", "WorldsConfig", "WorldsEnv", "WorldsEnvConfig", "WorldsTaskset"]
