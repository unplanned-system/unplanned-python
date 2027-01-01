"""Harbor's environment and verifier for our worlds, and an agent that fits them. Needs the extra ``harbor``.

    harbor run -p tasks/T-EXAMPLE -a unplanned.adapters.harbor:ShellAgent -m openai/your-model \\
        --env unplanned.adapters.harbor:UnplannedEnvironment \\
        --verifier unplanned.adapters.harbor:UnplannedVerifier

Unplanned supplies the task folder. It names a world and holds none of it: the world runs on our hosts, and
the reward is our server's verdict.
https://github.com/unplanned-system/unplanned-docs/blob/main/guides/adapters.md says what is supported.
"""

from __future__ import annotations

import json
import re
from pathlib import Path, PurePosixPath
from typing import Any, Literal

from harbor.agents.base import BaseAgent
from harbor.environments.base import BaseEnvironment, ExecResult
from harbor.environments.capabilities import EnvironmentCapabilities
from harbor.llms.chat import Chat
from harbor.llms.lite_llm import LiteLLM
from harbor.models.agent.context import AgentContext
from harbor.models.verifier.result import VerifierResult
from harbor.verifier.base import BaseVerifier

from ..agent import LAST_LINE, PROMPT, extract_command
from ..client import CommandResult
from ..env import StepResult
from ..errors import UnplannedError
from ._async import begin, blocking, cleanup
from ._core import NO_SEED, Outcome, ScoredEpisode, ended_text, hub, one_command, timed
from ._train import Plan, TrainingEpisode

FILE = "unplanned.json"
FORMAT = "unplanned.harbor/1"
NO_FILES = "files can't be copied into or out of this world. Use an agent that runs on your side and only sends commands"


class UnplannedEnvironment(BaseEnvironment):
    """The world that a task folder names, as the place where commands run.

    mode: ``scored`` makes one run with one attempt. ``training`` takes a copy for training, with ``copies``, ``seed`` and
    ``package`` as in :class:`unplanned.adapters._train.Plan`.
    """

    def __init__(self, *args: Any, mode: Literal["scored", "training"] = "scored", model: str = "", agent: str = "", agent_version: str = "",
                 copies: int = 1, seed: int | None = None, package: str | None = None, **kwargs: Any) -> None:
        if mode not in ("scored", "training"):
            raise ValueError(f"mode is scored or training, not {mode!r}")
        if mode == "scored" and seed is not None:
            raise ValueError(NO_SEED)
        self._mode = mode
        self._run: dict[str, Any] = {"model": model, "agent": agent, "agent_version": agent_version}
        self._plan: dict[str, Any] = {"copies": copies, "seed": seed, "package": package, "model": model}
        self.episode: ScoredEpisode | TrainingEpisode | None = None
        super().__init__(*args, **kwargs)

    @staticmethod
    def type() -> str:
        return "unplanned"

    @property
    def capabilities(self) -> EnvironmentCapabilities:
        return EnvironmentCapabilities(disable_internet=True)  # no world has a way out

    def _validate_definition(self) -> None:
        try:
            self._task = json.loads((self.environment_dir / FILE).read_text())
        except FileNotFoundError:
            raise FileNotFoundError(f"{self.environment_dir} has no {FILE}, so this is not a task of Unplanned's") from None
        if self._task.get("format") != FORMAT:
            raise ValueError(f"{FILE} has the format {self._task.get('format')!r}, and this version reads {FORMAT}")

    async def start(self, force_build: bool) -> None:
        world = str(self._task["task"])
        if self._mode == "scored":
            scored = ScoredEpisode(hub(), world, **self._run)
            self.episode = scored
            told = await begin(scored)
            same = all(_plain(told.get(k)) == _plain(self._task.get(k)) for k in ("goal", "rules", "alert"))
        else:
            self.episode = TrainingEpisode(hub(), Plan(world, **self._plan))
            text = _plain(await begin(self.episode))
            same = all(_plain(x) in text for x in (self._task["goal"], *(self._task.get("rules") or []), self._task.get("alert") or ""))
        if not same:
            await cleanup(self.episode.close)
            raise ValueError(f"{world} has changed since this folder was made, so the agent would be judged on a task it was not given. Export it again")

    async def stop(self, delete: bool) -> None:
        if self.episode is not None:
            await cleanup(self.episode.close)

    async def exec(self, command: str, cwd: str | None = None, env: dict[str, str] | None = None, timeout_sec: int | None = None,
                   user: str | int | None = None, **_: Any) -> ExecResult:
        if self.episode is None:
            raise UnplannedError("the environment has not been started")
        if self._resolve_user(user) is not None:
            raise ValueError("commands in this world run as the user that the task names, and no other can be chosen")
        # Only what the call itself sets. Harbor also has variables for a whole trial, and keys of model providers are among
        # them: they must get neither into the world nor into its recording.
        text = timed(one_command(["bash", "-c", command], cwd, env), timeout_sec)
        r: CommandResult | StepResult
        if isinstance(self.episode, ScoredEpisode):
            r = await blocking(self.episode.command, text)
            if r.turns < 0:
                return ExecResult(stdout="", stderr=ended_text(r.ended), return_code=1)
            return ExecResult(stdout=r.stdout, stderr=r.stderr + (f"\n{ended_text(r.ended)}" if r.ended else ""), return_code=r.exit)
        if self.episode.outcome:
            return ExecResult(stdout="", stderr=ended_text(self.episode.outcome.ended_by), return_code=1)
        r = await blocking(self.episode.step, text)
        return ExecResult(stdout=r.obs, stderr="", return_code=_exit(r.obs))

    @property
    def over(self) -> bool:
        """A limit of the world was reached, so no more commands run."""
        e = self.episode
        return e is not None and (e.over if isinstance(e, TrainingEpisode) else bool(e.session and e.session.ended))

    async def outcome(self) -> Outcome:
        if self.episode is None:
            raise UnplannedError("the environment has not been started")
        return await blocking(self.episode.finish)

    # Harbor keeps logs in folders of its own inside an environment. Ours has none, and making them would take turns and
    # change the world that is judged. So these do nothing, and everything else about files is refused.

    def _bookkeeping(self, path: str) -> bool:
        return PurePosixPath(path).parts[:2] == ("/", "logs")

    async def reset_dirs(self, *a: Any, **k: Any) -> ExecResult:
        return ExecResult(stdout="", stderr="", return_code=0)

    async def ensure_dirs(self, *a: Any, **k: Any) -> ExecResult:
        return ExecResult(stdout="", stderr="", return_code=0)

    async def empty_dirs(self, *a: Any, **k: Any) -> ExecResult:
        return ExecResult(stdout="", stderr="", return_code=0)

    async def is_dir(self, path: str, user: str | int | None = None) -> bool:
        if self._bookkeeping(path):
            return False
        raise NotImplementedError(NO_FILES)

    async def is_file(self, path: str, user: str | int | None = None) -> bool:
        if self._bookkeeping(path):
            return False
        raise NotImplementedError(NO_FILES)

    async def upload_file(self, source_path: Path | str, target_path: str) -> None:
        if not self._bookkeeping(target_path):
            raise NotImplementedError(NO_FILES)

    async def upload_dir(self, source_dir: Path | str, target_dir: str) -> None:
        if not self._bookkeeping(target_dir):
            raise NotImplementedError(NO_FILES)

    async def download_file(self, source_path: str, target_path: Path | str) -> None:
        raise NotImplementedError(NO_FILES)

    async def download_dir(self, source_dir: str, target_dir: Path | str) -> None:
        if not self._bookkeeping(source_dir):
            raise NotImplementedError(NO_FILES)


def _plain(x: Any) -> str:
    """A text or a list of texts, without regard to spaces and to whether nothing is "" or None."""
    return " ".join(("\n".join(x) if isinstance(x, list) else str(x or "")).split())


def _exit(obs: str) -> int:
    """A training step tells the exit code in its text only, as the agent sees it."""
    found = re.findall(r"^\[exit code (\d+)\]$", obs, re.M)
    return int(found[-1]) if found else 0


class ShellAgent(BaseAgent):
    """A plain agent for a model: each answer is one command, as in our own loop. Of Harbor's agents, those that it installs
    in the environment and Terminus 2, which drives a terminal inside it, don't fit a world where every command is a turn.

    api_base, temperature and whatever else Harbor's ``LiteLLM`` takes are agent kwargs.
    """

    def __init__(self, logs_dir: Path, model_name: str | None = None, *args: Any, **kwargs: Any) -> None:
        ours = {k: kwargs.pop(k) for k in ("api_base", "temperature", "reasoning_effort", "max_thinking_tokens", "collect_rollout_details", "model_info")
                if k in kwargs}
        super().__init__(logs_dir, model_name, *args, **kwargs)
        if not model_name:
            raise ValueError("this agent needs a model, as in -m openai/your-model")
        self._llm = LiteLLM(model_name, **ours)

    @staticmethod
    def name() -> str:
        return "unplanned-shell"

    def version(self) -> str | None:
        return None

    async def setup(self, environment: BaseEnvironment) -> None:
        pass

    async def run(self, instruction: str, environment: BaseEnvironment, context: AgentContext) -> None:
        if not isinstance(environment, UnplannedEnvironment):
            raise TypeError("this agent needs the environment unplanned.adapters.harbor:UnplannedEnvironment")
        chat = Chat(self._llm)
        text = f"{PROMPT}\n\n{instruction}\n\n{LAST_LINE}"
        try:
            while not environment.over:
                command = extract_command((await chat.chat(text)).content or "")
                if not command or command == "finish":
                    return
                r = await environment.exec(command)
                text = "\n".join(x for x in (r.stdout, r.stderr, f"[exit code {r.return_code}]" if r.return_code else "") if x) or "[no output]"
        finally:
            context.n_input_tokens, context.n_output_tokens = chat.total_input_tokens, chat.total_output_tokens
            context.n_cache_tokens, context.cost_usd = chat.total_cache_tokens, chat.total_cost or None
            context.rollout_details = chat.rollout_details


class UnplannedVerifier(BaseVerifier):
    """Hands on our server's verdict. It runs no test, and the folder's own ``tests/test.sh`` is not used."""

    async def verify(self) -> VerifierResult:
        if not isinstance(self.environment, UnplannedEnvironment):
            raise TypeError("this verifier needs the environment unplanned.adapters.harbor:UnplannedEnvironment")
        outcome = await self.environment.outcome()
        at = Path(self.trial_paths.verifier_dir)
        at.mkdir(parents=True, exist_ok=True)
        (at / FILE).write_text(json.dumps(outcome.as_dict(), indent=2) + "\n")
        if outcome.reward is None:
            raise UnplannedError(f"run {outcome.run} was judged, and for this world the result of a single run is not told. That is not a fail")
        return VerifierResult(rewards={"reward": outcome.reward})
