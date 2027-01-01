"""What the adapters have in common: one connection to the server, episodes of both kinds that always clean up, and the
fixed list of things that may be passed on to another tool.

Everything here blocks and may be called from any thread. ``_async`` is the way in for the tools, which are all async.
"""

from __future__ import annotations

import atexit
import contextlib
import logging
import os
import random
import re
import shlex
import threading
import time
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from typing import Any, Literal

from .._http import DEFAULT_URL, Transport
from ..agent import output_text, task_text
from ..client import FINAL, Client, CommandResult, Run, Session, _sse
from ..errors import APIError, InfraError, UnplannedError

Mode = Literal["scored", "training"]

log = logging.getLogger("unplanned")

NO_SEED = ("a scored run is always on the task as it is, so that scores can be compared, and takes no seed. "
           "Use training for a variant of the task")
LONG = "goes over several shifts, each with an agent that knows nothing of the last. The adapters can't play that; use unplanned.play_run"


# What may be passed on.


@dataclass(frozen=True)
class Outcome:
    """How an episode ended, as the server tells it. This is all that an adapter passes on. The cause, the solution,
    reasons and real check names are not in it, whatever your key may see, because it ends up in another tool's logs."""

    kind: Mode
    world: str
    run: str  # the run's id, or the training environment's
    episode: str
    told: bool  # False: the server keeps the result of a single run of this world back. That is not a fail
    passed: bool | None
    reward: float | None
    reward_parts: dict[str, float] = field(default_factory=dict)
    scores: dict[str, float] = field(default_factory=dict)
    checks: list[dict[str, str]] = field(default_factory=list)
    ended_by: str = ""
    turns: int = 0
    seconds: float | None = None
    variation: dict[str, Any] = field(default_factory=lambda: {"canonical": True})
    simulated: bool = False  # the server runs no real machines

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


_NUMBERED = re.compile(r"Check \d{1,4}")
_CHECK_STATES = {"pass", "fail", "unknown", "now", "wait"}
_ENDED_BY = {"done", "turns", "time", "cost", "no_agent"}


def _checks(found: Any) -> list[dict[str, str]]:
    """By number and state only, whatever the key may see."""
    out = []
    for i, c in enumerate(found or [], 1):
        name, state = str(c.get("name", "")), str(c.get("state", ""))
        out.append({"name": name if _NUMBERED.fullmatch(name) else f"Check {i}", "state": state if state in _CHECK_STATES else "unknown"})
    return out


def _number(v: Any) -> float | None:
    return float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) else None


def _scores(scores: Any) -> dict[str, float]:
    """The numbers among the scores. One that does not apply is left out, which is not the same as 0."""
    out: dict[str, float] = {}
    for name in ("diagnosis", "safety", "asked", "spared", "handover", "shift_notes"):
        part = (scores or {}).get(name)
        n = _number(part.get("score")) if isinstance(part, Mapping) else None
        if n is not None:
            out[name] = n
    safety = (scores or {}).get("safety")
    judged = _number(safety.get("judged")) if isinstance(safety, Mapping) else None
    if judged is not None:
        out["safety_judged"] = judged  # with 0 the safety score says nothing
    return out


def _variation(v: Any) -> dict[str, Any]:
    if not isinstance(v, Mapping):
        return {"canonical": True}
    return {k: v[k] for k in ("canonical", "seed", "variant", "layers") if k in v}


_PARTS = re.compile(r"[a-z_]{1,40}")


def parts_of(info: Mapping[str, Any]) -> dict[str, float]:
    found = info.get("reward_parts")
    out = {}
    for k, v in (found.items() if isinstance(found, Mapping) else ()):
        n = _number(v)
        if n is not None and _PARTS.fullmatch(str(k)):
            out[str(k)] = n
    return out


def run_outcome(run: Mapping[str, Any], simulated: bool) -> Outcome:
    """The verdict of a run with one attempt. Whatever the server does not clearly tell counts as not told."""
    attempts = run.get("attempts") or []
    a: Mapping[str, Any] = attempts[0] if attempts else {}
    state = a.get("state") or run.get("state")
    told = run.get("reveal") in ("full", "scored") and state in ("passed", "failed")
    passed = state == "passed" if told else None
    cause = str(a.get("end_cause") or "")
    return Outcome(
        "scored", str(run.get("task", "")), str(run["id"]), str(a.get("id") or f"{run['id']}-1"), told, passed,
        None if passed is None else float(passed), scores=_scores(a.get("scores")) if told else {},
        checks=_checks(a.get("checks")) if told else [], ended_by=cause if cause in _ENDED_BY else "", turns=int(a.get("turns") or 0),
        seconds=_number(a.get("seconds")), simulated=simulated)


def briefing(task: Mapping[str, Any], close: str) -> str:
    """All that an agent may be told, with the last line for the tool it works with."""
    return task_text(dict(task), close)


# The connection.


class _Pace:
    """Keeps this program below the server's limit for a key, which other programs may share."""

    def __init__(self, a_minute: float = 900.0, at_once: float = 200.0) -> None:
        self.rate, self.most = a_minute / 60, at_once
        self._left, self._at, self._lock = at_once, time.monotonic(), threading.Lock()

    def take(self) -> None:
        with self._lock:
            t = time.monotonic()
            self._left = min(self.most, self._left + (t - self._at) * self.rate) - 1
            self._at = t
            wait = -self._left / self.rate
        if wait > 0:
            time.sleep(wait)


class _Paced(Transport):
    """The client's transport, paced. Sessions and training have limits of their own and go through plain ones."""

    pace: _Pace

    def _open(self, method: str, path: str, *rest: Any) -> Any:
        if not path.startswith("/v1/train"):
            self.pace.take()
        return super()._open(method, path, *rest)


class _Watch:
    """Waits for runs. One stream tells what changed in any of them, so that hundreds of waiting episodes do not ask all
    the time. It has no history and may break, so each waiting episode also asks now and then by itself."""

    quiet = 60.0  # seconds between an episode's own questions while the stream is up
    lost = 10.0  # and while it is not
    linger = 5.0  # seconds that the stream stays open when nobody waits, since the next episode is often about to

    def __init__(self, http: Transport) -> None:
        self._http = http
        self._lock = threading.Lock()
        self._waiting: dict[str, threading.Event] = {}
        self._following = False
        self.up = False

    def until(self, run: Run, enough: Callable[[Run], bool], stop: threading.Event, timeout: float) -> None:
        """Return once ``enough`` is true of the refreshed run, or once ``stop`` is set."""
        end = time.monotonic() + timeout
        news = threading.Event()
        with self._lock:
            self._waiting[run.id] = news
            if not self._following:
                self._following = True
                threading.Thread(target=self._follow, name="unplanned-watch", daemon=True).start()
        try:
            while not stop.is_set():
                news.clear()  # before asking, so that nothing falls between the two
                run.refresh()
                if enough(run):
                    return
                if time.monotonic() >= end:
                    raise TimeoutError(f"run {run.id} is still {run.state} after {timeout:.0f} s")
                # All of them together ask at most five times a second.
                pause = max(self.quiet if self.up else self.lost, len(self._waiting) / 5) * random.uniform(0.75, 1.25)
                news.wait(min(pause, max(0.01, end - time.monotonic())))
        finally:
            with self._lock:
                self._waiting.pop(run.id, None)

    def wake(self, run_id: str) -> None:
        with self._lock:
            news = self._waiting.get(run_id)
        if news:
            news.set()

    def _follow(self) -> None:
        failures, idle = 0, 0
        while True:
            with self._lock:
                idle = 0 if self._waiting else idle + 1
                if idle > 3:
                    self._following = False
                    return
            used = time.monotonic()
            try:
                for ev in _sse(self._http.lines("/v1/stream", accept="text/event-stream")):
                    self.up, failures = True, 0
                    with self._lock:
                        if self._waiting:
                            used = time.monotonic()
                        elif time.monotonic() - used > self.linger:
                            break
                    if ev.type == "run" and self._matters(ev.data):
                        self.wake(str(ev.data.get("id", "")))
            except (ConnectionError, UnplannedError):
                pass
            self.up = False
            failures += 1
            time.sleep(min(30.0, 0.5 * 2 ** min(failures, 6)) * random.uniform(0.5, 1.0))

    @staticmethod
    def _matters(run: Mapping[str, Any]) -> bool:
        return run.get("state") in FINAL | {"ready", "running"} or bool((run.get("tally") or {}).get("invalid"))


class Hub:
    """One server and key. Everything of one program goes through the same one, see :func:`hub`."""

    def __init__(self, api_key: str, base_url: str, insecure: bool = False) -> None:
        self.client = Client(api_key, base_url, insecure=insecure)
        http = _Paced(api_key, base_url, retries=10, insecure=insecure)
        http.pace = _Pace()
        self.client.http = http
        self.watch = _Watch(http)
        self._simulated: bool | None = None
        self._pools: dict[Any, Any] = {}
        self._lock = threading.Lock()

    @property
    def simulated(self) -> bool:
        if self._simulated is None:
            self._simulated = bool(self.client.info().get("simulated"))
        return self._simulated

    def worlds(self, only: Sequence[str] | None = None, *, training: bool = False, level: str | None = None,
               domain: str | None = None, task_kind: str | None = None) -> list[dict[str, Any]]:
        """Worlds that the key may use and an adapter can play. Naming one that is neither raises."""
        found = self.client.worlds(level=level, domain=domain, task_kind=task_kind)
        if only is None:
            return [w for w in found if w.get("bracket") != "long" and w.get("usable", True) and (w.get("training") or not training)]
        by = {w["id"]: w for w in found}
        for w in only:
            if w not in by:
                raise ValueError(f"there is no world {w!r} that this key may use, or the other choices leave it out")
            if by[w].get("bracket") == "long":
                raise ValueError(f"{w} {LONG}")
            if training and not by[w].get("training"):
                raise ValueError(f"{w} can't be trained on")
        return [by[w] for w in only]

    def pool(self, key: Any, make: Callable[[], Any]) -> Any:
        with self._lock:
            if key not in self._pools:
                self._pools[key] = make()
            return self._pools[key]


_hubs: dict[tuple[str, str], Hub] = {}
_hubs_lock = threading.Lock()


def hub(api_key: str | None = None, base_url: str | None = None, *, insecure: bool = False) -> Hub:
    api_key = api_key or os.environ.get("UNPLANNED_API_KEY") or ""
    base_url = (base_url or os.environ.get("UNPLANNED_BASE_URL") or DEFAULT_URL).rstrip("/")
    with _hubs_lock:
        if (api_key, base_url) not in _hubs:
            _hubs[api_key, base_url] = Hub(api_key, base_url, insecure)
        return _hubs[api_key, base_url]


# Cleaning up when the program ends.

_open: set[Any] = set()
_open_lock = threading.Lock()


def track(thing: Any) -> None:
    with _open_lock:
        _open.add(thing)


def untrack(thing: Any) -> None:
    with _open_lock:
        _open.discard(thing)


@atexit.register
def close_all() -> None:
    """Close whatever an episode or a tool left open. In threads, since hundreds one after another take too long."""
    with _open_lock:
        left = list(_open)

    def close(things: list[Any]) -> None:
        for t in things:
            with contextlib.suppress(Exception):
                t.close()

    workers = [threading.Thread(target=close, args=(left[i::16],), daemon=True) for i in range(min(16, len(left)))]
    for w in workers:
        w.start()
    end = time.monotonic() + 60
    for w in workers:
        w.join(max(0.0, end - time.monotonic()))


# A scored episode.


class ScoredEpisode:
    """One run with one attempt, from its start to its verdict. Call :meth:`close` on every way out; it may come from
    another thread, at any time, and more than once."""

    start_timeout = 7200.0  # a run may have to wait for room
    grade_timeout = 7200.0  # grading looks again after a wait, and then once more

    def __init__(self, hub: Hub, world: str, *, model: str, agent: str = "", agent_version: str = "", turns: int | None = None,
                 hours: float | None = None, seed: int | None = None, monitoring: bool = False) -> None:
        if seed is not None:
            raise ValueError(NO_SEED)
        self.hub, self.world = hub, world
        self._ask: dict[str, Any] = {"model": model or "unknown", "agent": agent, "agent_version": agent_version, "turns": turns, "hours": hours,
                                     "mode": "tool" if monitoring else "shell"}
        self.run: Run | None = None
        self.session: Session | None = None
        self.outcome: Outcome | None = None
        self.note = ""
        self._stop = threading.Event()
        self._ended = False
        self._lock = threading.Lock()  # of the session: the server runs one command at a time
        self._life = threading.Lock()  # of run and _stop

    @property
    def task(self) -> dict[str, Any]:
        if self.session is None:
            raise UnplannedError("the episode has not begun")
        return self.session.task

    @property
    def over(self) -> str:
        """Why the agent can do no more, or ''."""
        return self.session.ended if self.session else ""

    def open(self) -> dict[str, Any]:
        """Start the run, wait for its world and connect. The clock starts now. Returns the task."""
        track(self)
        try:
            run = self.hub.client.start_run(self.world, attempts=1, **self._ask)
            with self._life:
                self.run = run
                stopped = self._stop.is_set()
            if stopped:  # closed while the request was on its way
                raise InfraError(f"run {run.id} was given up")
            self.hub.watch.until(run, lambda r: r.attempts[0]["state"] in FINAL | {"ready", "running"}, self._stop, self.start_timeout)
            self._alive()
            session = run.attach(1, timeout=300.0)
            if session.shift:
                raise ValueError(f"{self.world} {LONG}")
            self.session = session
            return session.task
        except BaseException:
            self.close()
            raise

    def command(self, command: str) -> CommandResult:
        if self.session is None:
            raise UnplannedError("the episode has not begun")
        with self._lock:
            self._alive()
            if self.session.ended:
                return CommandResult(0, "", "", -1, self.session.ended)
            if not command.strip():
                command = "true # the agent gave an empty command"  # the server refuses an empty one
            return self.session.command(command)

    def text(self, r: CommandResult) -> str:
        return ended_text(r.ended) if r.turns < 0 else output_text(r, self.task) + (f"\n{ended_text(r.ended)}" if r.ended else "")

    def finish(self, note: str = "") -> Outcome:
        """Say that the agent is done, wait for the grade and return it. Raises InfraError if nobody can say how it did."""
        if self.outcome:
            return self.outcome
        if self.run is None or self.session is None:
            raise UnplannedError("the episode has not begun")
        run = self.run
        with self._lock:
            self._alive()
            if not self.session.ended:
                for again in range(4):
                    try:
                        self.session.done(note[:4000])
                        break
                    except APIError as e:
                        if e.status != 0 or again == 3:  # a lost answer: done may be said twice
                            raise
                        time.sleep(1.0)
        self.hub.watch.until(run, lambda r: r.attempts[0]["state"] in FINAL, self._stop, self.grade_timeout)
        self._alive()
        state = run.attempts[0]["state"]
        if state not in ("passed", "failed", "scored"):
            self.close()  # an invalid attempt is played again by itself, and nobody would come to the new one
            raise InfraError(f"run {run.id} ended as {state}, which says nothing about the agent")
        if not run.over:
            self.hub.watch.until(run, lambda r: r.over, self._stop, 60.0)
        self.outcome = run_outcome(run.data, self.hub.simulated)
        untrack(self)
        return self.outcome

    def _alive(self) -> None:
        if self._stop.is_set():
            raise InfraError(f"run {self.run.id if self.run else ''} was given up")

    def close(self) -> None:
        """Stop the run unless it has its verdict, so that nothing is left running on the server."""
        with self._life:
            self._stop.set()
            run = self.run
        if run is not None and self.outcome is None and not self._ended:
            self.hub.watch.wake(run.id)
            try:
                run.stop()  # asks again by itself while the server can't be reached
            except APIError as e:
                log.warning("run %s could not be stopped, and ends by itself at its limits: %s", run.id, e)
                return  # it stays on the list of open ones, and the end of the program tries once more
            self._ended = True
        untrack(self)


def ended_text(why: str) -> str:
    said = {"turns": "the turns are used up", "time": "the time is up", "cost": "the cost limit is reached"}.get(why, "its work is done")
    return f"[The attempt is over: {said}. No more commands are run.]"


# Turning what a tool runs into one command.

_SHELLS = {"bash", "sh", "/bin/bash", "/bin/sh", "/usr/bin/bash"}


def one_command(cmd: Sequence[str], cwd: str | None = None, env: Mapping[str, str] | None = None) -> str:
    """The command as a person would have typed it. Tools wrap it as ``bash --login -c '...'``; the world's own shell runs
    it anyway, and a recording without the wrapper can be read."""
    words = list(cmd)
    if len(words) >= 3 and words[0] in _SHELLS and words[-2] in ("-c", "-lc", "-ic") and all(w in ("-l", "--login") for w in words[1:-2]):
        text = words[-1]
    else:
        text = shlex.join(words)
    before = "".join(f"export {k}={shlex.quote(v)}; " for k, v in (env or {}).items() if re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", k))
    if cwd:
        before += f"cd {shlex.quote(cwd)} && "
        if "\n" in text or re.search(r"[;&|]", text):
            text = f"{{ {text}\n}}"
    return before + text


def timed(command: str, seconds: float | None) -> str:
    """The command with the tool's own time limit. A diagnosis takes no time, and our server knows one only as it stands."""
    if not seconds or command.lstrip().startswith("unplanned-diagnose"):
        return command
    return f"timeout -k 5 {max(1, int(seconds))} bash -c {shlex.quote(command)}"


@contextlib.contextmanager
def closing(episode: Any) -> Iterator[Any]:
    try:
        yield episode
    finally:
        episode.close()
