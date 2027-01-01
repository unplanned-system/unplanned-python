"""Training episodes for the adapters: many episodes that come and go as they like, over the copies of one environment.

An environment takes minutes to build and its copies seconds to reset, so all episodes of the same world share one.
The environment classes are for one thread; here that is a thread of the pool's own, and the episodes talk to it.
"""

from __future__ import annotations

import queue
import threading
import time
from collections import deque
from concurrent.futures import Future
from concurrent.futures import TimeoutError as NotYet  # its own class before Python 3.11
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .. import packs
from .._http import Transport
from ..env import Finish, StepResult, Tool
from ..env import make as make_env
from ..errors import APIError, EnvClosed, InfraError, UnplannedError
from ._core import Hub, Outcome, _checks, _number, _variation, log, parts_of, track, untrack

Action = str | Finish | Tool


@dataclass(frozen=True)
class Plan:
    """What an environment is made of. Episodes with the same plan share it."""

    world: str
    copies: int = 1
    seed: int | None = None
    package: str | None = None  # folder of a training package, whose reward definition is then used
    max_turns: int | None = None
    held: bool = False  # wait for the checks that look again later, in every episode
    model: str = ""

    def __post_init__(self) -> None:
        if self.copies < 1:
            raise ValueError("copies must be at least 1")


class _Stoppable(Transport):
    """Lets go of an environment that is still being built when nobody wants it any more."""

    def __init__(self, like: Transport) -> None:
        self.__dict__.update(like.__dict__)
        self.stop, self.made = threading.Event(), ""

    def call(self, method: str, path: str, *a: Any, **k: Any) -> Any:
        if self.stop.is_set() and method != "DELETE":
            raise EnvClosed("this environment was closed")
        out = super().call(method, path, *a, **k)
        if method == "POST" and path == "/v1/train/envs":
            self.made = str(out["id"])
        return out

    def drop(self) -> None:
        """From any thread. Safe to call again."""
        self.stop.set()
        if self.made:
            try:
                super().call("DELETE", f"/v1/train/envs/{self.made}", retry=True)
            except APIError as e:
                if e.status not in (404, 410):
                    raise


class _Idle(EnvClosed):
    """Closed because nobody used it, which is no reason to refuse whoever comes next."""


@dataclass(eq=False)
class _Lease:
    """One episode's hold on a copy."""

    began: Future[StepResult] = field(default_factory=Future)
    copy: int = -1
    given_up: bool = False
    tries: int = 0
    not_before: float = 0.0


class Pool:
    """The copies of one environment, lent to episodes in the order in which they ask."""

    idle = 60.0  # seconds without an episode after which the environment is closed
    look = 0.25  # seconds that a question for answers may wait, while other episodes may have something to send
    alive = 240.0  # seconds after which an environment in use is asked for, so that it does not close during long thoughts
    resets = 8  # how often a reset may find no room

    def __init__(self, hub: Hub, plan: Plan) -> None:
        self.hub, self.plan = hub, plan
        self.keep = False  # do not close when idle
        self.env_id, self.variation = "", {"canonical": True}  # type: str, dict[str, Any]
        self._inbox: queue.Queue[tuple[str, Any]] = queue.Queue()
        self._lock = threading.Lock()
        self._thread: threading.Thread | None = None
        self._http: _Stoppable | None = None
        self._refused: APIError | None = None

    # Called by episodes.

    def lease(self) -> _Lease:
        mine = _Lease()
        self._put("lease", mine)
        return mine

    def step(self, lease: _Lease, action: Action) -> Future[StepResult]:
        done: Future[StepResult] = Future()
        self._put("step", (lease, action, done))
        return done

    def release(self, lease: _Lease) -> None:
        lease.given_up = True
        self._put("release", lease, start=False)

    def warm(self) -> None:
        """Build the environment now and keep it until :meth:`close`."""
        self.keep = True
        lease = self.lease()
        try:
            lease.began.result()
        finally:
            self.release(lease)

    def close(self) -> None:
        with self._lock:
            http, thread = self._http, self._thread
            if thread:
                self._inbox.put(("close", None))
        if http:
            http.drop()
        if thread and thread is not threading.current_thread():
            thread.join(30.0)

    def _put(self, what: str, x: Any, start: bool = True) -> None:
        with self._lock:
            if start and self._thread is None:
                if self._refused:  # the server will not think otherwise
                    raise self._refused
                self._start()
            self._inbox.put((what, x))

    def _start(self) -> None:
        """Under the lock."""
        self._http = _Stoppable(self.hub.client.http.with_key(self.hub.client.http._key))
        self._http.retries = 10
        self._thread = threading.Thread(target=self._work, args=(self._http,), name=f"unplanned-pool-{self.plan.world}", daemon=True)
        track(self)
        self._thread.start()

    # The pool's own thread.

    def _make(self, http: Transport) -> Any:
        p = self.plan
        if p.package is not None:
            pack = packs.load(Path(p.package))
            if pack.task != p.world:
                raise ValueError(f"the package is for {pack.task}, not {p.world}")
            return packs.make(pack, p.copies, http=http, held=p.held, max_turns=p.max_turns, seed=p.seed)
        return make_env(p.world, p.copies, http=http, autoreset="disabled", full_grade=p.held, max_turns=p.max_turns,
                        seed=p.seed, all_checks=True, model=p.model)

    def _work(self, http: _Stoppable) -> None:
        waiting: deque[_Lease] = deque()
        lent: dict[int, _Lease] = {}
        asked: dict[int, Future[StepResult]] = {}
        env: Any = None
        why: BaseException = EnvClosed("the training environment was closed")
        try:
            env = self._make(http)
            inner = getattr(env, "env", env)
            self.env_id, self.variation = inner.id, _variation(inner.variation)
            self._serve(env, waiting, lent, asked)
        except BaseException as e:  # whatever it is, the episodes have to hear of it
            why = e
        finally:
            try:
                http.drop()
            except APIError as e:
                log.warning("training environment %s could not be closed, and closes by itself after standing idle: %s", self.env_id, e)
            with self._lock:
                if isinstance(why, APIError) and why.status in (400, 403, 404, 422) and env is None:
                    self._refused = why
                self._thread = self._http = None
                untrack(self)
                closed = False
                while True:  # under the lock, so that nothing is put in between
                    try:
                        what, x = self._inbox.get_nowait()
                    except queue.Empty:
                        break
                    if what == "lease":
                        waiting.append(x)
                    elif what == "step":
                        _fail(x[2], why)
                    elif what == "close":
                        closed = True
                if isinstance(why, _Idle) and waiting and not closed:  # they came while it was being closed
                    self._start()
                    for lease in waiting:
                        self._inbox.put(("lease", lease))
                    waiting.clear()
            for lease in [*waiting, *lent.values()]:
                _fail(lease.began, why)
            for f in asked.values():
                _fail(f, why)

    def _serve(self, env: Any, waiting: deque[_Lease], lent: dict[int, _Lease], asked: dict[int, Future[StepResult]]) -> None:
        free = deque(range(env.num_envs))
        last_lease = last_word = time.monotonic()
        while True:
            # What the episodes want. Wait for it only when no answer is due.
            sends: dict[int, Action | None] = {}
            due = min((x.not_before for x in waiting), default=None) if free else None
            block = 0.0 if env.waiting else 1.0 if due is None else max(0.0, min(1.0, due - time.monotonic()))
            while True:
                try:
                    got: tuple[str, Any] = self._inbox.get(timeout=block) if block else self._inbox.get_nowait()
                except queue.Empty:
                    break
                what, x = got
                block = 0.0
                if what == "close":
                    raise EnvClosed("the training environment was closed")
                if what == "lease":
                    waiting.append(x)
                elif what == "release":
                    back = int(x.copy)
                    if lent.get(back) is x and back not in env.waiting and back not in sends:
                        del lent[back]
                        free.append(back)
                elif what == "step":
                    holder, action, done = x
                    copy = int(holder.copy)
                    if copy in asked or lent.get(copy) is not holder:
                        _fail(done, UnplannedError("the episode is over, or its last command has not ended"))
                    else:
                        sends[copy], asked[copy] = action, done
            t = time.monotonic()
            for lease in [x for x in waiting if x.given_up]:
                waiting.remove(lease)
            for lease in [x for x in waiting if x.not_before <= t]:
                if not free:
                    break
                waiting.remove(lease)
                lease.copy = free.popleft()
                lent[lease.copy] = lease
                sends[lease.copy] = None
            if sends:
                try:
                    env.send(sends)
                except (ValueError, TypeError) as e:  # an action of the wrong shape, looked at before any is sent
                    self._one_by_one(env, sends, asked, e)
                last_word = t
            if env.waiting:
                for r in env.recv(1, timeout=self.look):
                    self._answer(r, waiting, lent, asked, free)
                last_word = time.monotonic()
            if waiting or lent:
                last_lease = time.monotonic()
                if last_lease - last_word > self.alive:
                    env.stats()
                    last_word = last_lease
            elif self.keep:
                if time.monotonic() - last_word > self.alive:
                    env.stats()
                    last_word = time.monotonic()
            elif time.monotonic() - last_lease > self.idle:
                with self._lock:
                    if self._inbox.empty():
                        raise _Idle("nobody uses it")

    @staticmethod
    def _one_by_one(env: Any, sends: dict[int, Action | None], asked: dict[int, Future[StepResult]], why: Exception) -> None:
        for copy, action in sends.items():
            try:
                env.send({copy: action})
            except (ValueError, TypeError) as e:
                if copy not in asked:
                    raise why from e
                _fail(asked.pop(copy), e)

    def _answer(self, r: StepResult, waiting: deque[_Lease], lent: dict[int, _Lease], asked: dict[int, Future[StepResult]], free: deque[int]) -> None:
        lease, done = lent[r.copy], asked.pop(r.copy, None)
        broken = r.info.get("infra_error")
        if done is not None:
            _give(done, r)
        elif broken:  # a reset that found no room
            del lent[r.copy]
            free.append(r.copy)
            lease.copy, lease.tries = -1, lease.tries + 1
            if lease.given_up:
                return
            if lease.tries >= (1 if self.plan.package else self.resets):
                _fail(lease.began, InfraError(f"no copy could be had: {broken}"))
                return
            lease.not_before = time.monotonic() + min(30.0, 0.5 * 2.0 ** (lease.tries - 1))
            waiting.appendleft(lease)
            return
        else:
            _give(lease.began, r)
        if lease.given_up:
            del lent[r.copy]
            free.append(r.copy)


def _give(f: Future[StepResult], r: StepResult) -> None:
    if not f.done():
        f.set_result(r)


def _fail(f: Future[StepResult], e: BaseException) -> None:
    if not f.done():
        # One error object for hundreds of threads would collect all their tracebacks.
        new: BaseException = InfraError(str(e)) if isinstance(e, EnvClosed) else e
        if isinstance(e, APIError):
            new = APIError(e.status, e.code, e.message)
        f.set_exception(new)


class TrainingEpisode:
    """One episode in a copy. Call :meth:`close` on every way out."""

    def __init__(self, hub: Hub, plan: Plan) -> None:
        self.hub, self.plan = hub, plan
        self.pool: Pool = hub.pool(plan, lambda: Pool(hub, plan))
        self.outcome: Outcome | None = None
        self.reward = 0.0
        self.parts: dict[str, float] = {}
        self.last: StepResult | None = None
        self._lease: _Lease | None = None
        self._closed = threading.Event()
        self._lock = threading.Lock()
        self._life = threading.Lock()

    def open(self) -> str:
        """Wait for a copy and return the first observation."""
        with self._life:
            if self._closed.is_set():
                raise InfraError("the episode was given up")
            self._lease = self.pool.lease()
        try:
            self.last = self._wait(self._lease.began)
        except BaseException:
            self.close()
            raise
        return self.last.obs

    @property
    def over(self) -> bool:
        return self.outcome is not None

    def step(self, action: Action) -> StepResult:
        """Raises InfraError when our side broke: leave the episode out of training."""
        with self._lock:
            if self.outcome:
                raise UnplannedError("the episode is over")
            if self._closed.is_set():
                raise InfraError("the episode was given up")
            if self._lease is None or self.last is None:
                raise UnplannedError("the episode has not begun")
            r = self._wait(self.pool.step(self._lease, action))
            if "infra_error" in r.info:
                self.close()
                raise InfraError(f"the copy broke, so the episode counts for nothing: {r.info['infra_error']}")
            self.last = r
            self.reward += r.reward
            for k, v in parts_of(r.info).items():
                self.parts[k] = self.parts.get(k, 0.0) + v
            if r.terminated or r.truncated:
                self.outcome = self._outcome(r)
                self.close()
            return r

    def finish(self, note: str = "") -> Outcome:
        if self.outcome is None:
            self.step(Finish(note[:4000]))
        assert self.outcome is not None
        return self.outcome

    def _wait(self, f: Future[StepResult]) -> StepResult:
        while True:
            try:
                return f.result(timeout=0.5)
            except NotYet:
                if f.done():  # the error is the answer's own
                    raise
                if self._closed.is_set():
                    raise InfraError("the episode was given up") from None

    def _outcome(self, r: StepResult) -> Outcome:
        ended = "done" if r.terminated else "turns" if r.info.get("turns_left") == 0 else "time"
        return Outcome(
            "training", self.plan.world, self.pool.env_id, str(r.info.get("episode_id", "")), True, bool(r.info.get("success")), self.reward,
            reward_parts=dict(self.parts), checks=_checks(r.info.get("checks")), ended_by=ended, turns=int(r.info.get("turn") or 0),
            seconds=_number(r.info.get("episode_seconds")), variation=_variation(r.info.get("variation") or self.pool.variation),
            simulated=self.hub.simulated)

    def close(self) -> None:
        """Give the copy back, whatever it is doing."""
        with self._life:
            self._closed.set()
            lease, self._lease = self._lease, None
        if lease is not None:
            self.pool.release(lease)

