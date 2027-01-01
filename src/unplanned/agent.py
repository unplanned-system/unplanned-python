"""Connect any function from observation text to command text to a run or an environment."""

from __future__ import annotations

import re
import time
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any, Union

from .client import FINAL, CommandResult, Run, Session
from .errors import InfraError


@dataclass(frozen=True)
class Reply:
    """A command together with what the model cost to produce it, counted against the run's limit."""

    command: str
    cost_usd: float = 0.0


Act = Callable[[str], Union[str, Reply]]
"""Gets the latest observation, answers with one shell command, or with ``finish``."""


def play(session: Session, act: Act) -> str:
    """Let ``act`` work until it answers ``finish`` or a limit is reached. Returns why it ended."""
    text = task_text(session.task)
    while True:
        answer = act(text)
        reply = answer if isinstance(answer, Reply) else Reply(answer)
        if reply.command.strip() == "finish":
            session.done(cost_usd=reply.cost_usd)
            return session.ended
        if not reply.command.strip():
            # The server refuses an empty command. Tell the agent, but don't let it loop for free.
            reply = Reply("true # the agent gave an empty answer", reply.cost_usd)
        result = session.command(reply.command, reply.cost_usd)
        if result.ended:
            return result.ended
        text = output_text(result, session.task)


def play_run(run: Run, new_agent: Callable[[], Act], *, parallel: int = 4) -> Run:
    """Play every attempt of a run, each with a fresh agent, and wait for the grades. An attempt
    that can't be judged is replaced by the server, and the replacement is played too. In a world with shifts each shift
    gets a fresh agent, which is told no more than the server tells it.

    If an agent raises, the run is stopped, so that no machines wait for it, and the error goes on."""

    def one(n: int) -> None:
        mine = run.client.run(run.id)  # its own copy, since attach refreshes it
        try:
            session = mine.attach(n)
        except InfraError:
            if mine.attempts[n - 1]["state"] == "invalid":
                return  # another attempt takes its place
            raise
        play(session, new_agent())
        while session.shift_over:
            try:
                session = mine.attach(n)
            except InfraError:
                return  # nobody came in time, or the run was stopped
            play(session, new_agent())

    jobs: dict[int, Future[None]] = {}
    with ThreadPoolExecutor(max_workers=max(1, min(parallel, len(run.refresh().attempts)))) as pool:
        try:
            while True:
                for a in run.attempts:
                    if a["n"] not in jobs and a["state"] not in FINAL:
                        jobs[a["n"]] = pool.submit(one, a["n"])
                for j in jobs.values():
                    if j.done():
                        j.result()
                if run.over and all(j.done() for j in jobs.values()):
                    return run
                time.sleep(1.0)
                run.refresh()
        except BaseException:
            for j in jobs.values():
                j.cancel()
            run.stop()
            raise


LAST_LINE = "Answer with one shell command at a time. Answer with only the word finish when the work is done."


def task_text(task: dict[str, Any], last_line: str = LAST_LINE) -> str:
    out = [f"Goal: {task['goal']}"]
    if task.get("instructions"):
        out.append(task["instructions"])
    if task.get("rules"):
        out.append("Rules:\n" + "\n".join(f"- {r}" for r in task["rules"]))
    if task.get("alert"):
        out.append(f"Alert: {task['alert']}")
    limits = task.get("limits") or {}
    if limits:
        out.append(f"Limits: {limits.get('turns')} commands, {limits.get('hours')} hours.")
    out.append(last_line)
    return "\n\n".join(out)


def output_text(r: CommandResult, task: dict[str, Any], limit: int = 16_384) -> str:
    text = "".join(p if p.endswith("\n") else p + "\n" for p in (r.stdout, r.stderr) if p)
    if len(text) > limit:
        half = limit // 2
        text = f"{text[:half]}\n[{len(text) - 2 * half} characters left out]\n{text[-half:]}"
    if r.exit:
        text += f"[exit code {r.exit}]\n"
    turns = (task.get("limits") or {}).get("turns")
    return text + f"[turn {r.turns}" + (f", {turns - r.turns} left]" if turns else "]")


PROMPT = (
    "You are the engineer on call. Find out what is wrong and repair it. Each answer must be exactly one shell "
    "command, in a ``` block, with nothing after it. You see its output before you answer again. When you have "
    "checked that the repair works, answer with only the word finish."
)

_BLOCK = re.compile(r"```[^\n`]*\n(.*?)```", re.DOTALL)


@dataclass
class ChatAgent:
    """Turns a function that completes a chat into an agent. Make a new one for every attempt.

    ``complete`` gets messages like ``{"role": "user", "content": "..."}`` and returns the model's
    text, or a :class:`Reply` with the text and its cost.
    """

    complete: Callable[[list[dict[str, str]]], Union[str, Reply]]
    system: str = PROMPT
    keep_chars: int = 200_000  # older exchanges are dropped past this; the task itself is always kept
    messages: list[dict[str, str]] = field(default_factory=list)

    def __call__(self, observation: str) -> Reply:
        if not self.messages:
            self.messages.append({"role": "system", "content": self.system})
        self.messages.append({"role": "user", "content": observation})
        while len(self.messages) > 4 and sum(len(m["content"]) for m in self.messages) > self.keep_chars:
            del self.messages[2:4]  # one answer and the output it led to
        answer = self.complete(list(self.messages))
        reply = answer if isinstance(answer, Reply) else Reply(answer)
        self.messages.append({"role": "assistant", "content": reply.command})
        return Reply(extract_command(reply.command), reply.cost_usd)


def extract_command(text: str) -> str:
    """The last fenced block if there is one, otherwise the whole answer."""
    blocks = _BLOCK.findall(text)
    return (blocks[-1] if blocks else text).strip().strip("`").strip()
