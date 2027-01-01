"""Training environments: many copies of one broken world, reset after every episode.

The network rule behind this file: every copy numbers its operations, and the server runs each number
once. So any request can be sent again after a lost connection without running a command twice.
"""

from __future__ import annotations

import time
import uuid
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field
from operator import index
from typing import Any, Literal, Union
from urllib.parse import quote

from ._http import Transport
from .errors import APIError, EnvClosed, EnvFailed, InfraError, UnplannedError

Autoreset = Literal["next_step", "same_step", "disabled"]


@dataclass(frozen=True)
class Finish:
    """The action that ends an episode. The plain text ``finish`` does the same."""

    note: str = ""


@dataclass(frozen=True)
class Tool:
    """The action of an agent that works with tools instead of a shell, by the names and arguments that
    the server offers over MCP, such as ``Tool("query_metrics", {"query": "up"})``."""

    name: str
    arguments: Mapping[str, Any] = field(default_factory=dict)


Action = Union[str, Finish, Tool]


@dataclass(frozen=True)
class Reward:
    """How episodes pay. The default is 1 for a pass and 0 otherwise. Setting any field shapes the
    reward, and every info then says so."""

    check_share: float = 0.0
    step_cost: float = 0.0
    rule_penalty: float = 0.0

    def body(self) -> dict[str, Any]:
        terms = asdict(self)
        return {"shaped": True, **terms} if any(terms.values()) else {}


@dataclass(frozen=True)
class StepResult:
    copy: int
    obs: str
    reward: float
    terminated: bool
    truncated: bool
    info: dict[str, Any]


def _result(r: dict[str, Any]) -> StepResult:
    info = dict(r["info"])
    obs = r["obs"]
    if "final_obs" in info:
        info["final_obs"] = info["final_obs"]["text"]
    info["episode_id"] = r["episode"]  # not "episode": Gymnasium's RecordEpisodeStatistics uses that name
    info["turn"], info["turns_left"], info["seconds_left"] = obs["turn"], obs["turns_left"], obs["seconds_left"]
    return StepResult(r["copy"], obs["text"], float(r["reward"]), r["terminated"], r["truncated"], info)


def _lost(copy: int, why: str) -> StepResult:
    # Not an exception: that would throw away the answers of all the other copies.
    return StepResult(copy, "", 0.0, False, True, {"infra_error": why})


class VectorEnv:
    """Many copies stepped together, in the shape of Gymnasium's vector environments but with plain
    Python lists. For the real Gymnasium class see :mod:`unplanned.gym`. Use from one thread.

    ``step`` waits for the slowest copy. ``send`` and ``recv`` do not.
    """

    def __init__(self, http: Transport, view: dict[str, Any], seqs: Sequence[int] | None = None) -> None:
        self._http = http
        self.id: str = view["id"]
        self.world: str = view["world"]
        self.num_envs: int = view["copies"]
        self.autoreset: str = view["autoreset"]
        self.metadata: dict[str, Any] = {"autoreset_mode": self.autoreset}
        self.closed = False
        self._seq = list(seqs) if seqs is not None else [0] * self.num_envs
        self._obs = [""] * self.num_envs
        self._sent: dict[int, int] = {}  # copies handed to send that recv has still to return
        self._cursor = 0
        self._again: tuple[dict[str, Any], float] | None = None  # the request that made it, and how long to wait
        self._take_variation(view)

    def _take_variation(self, view: dict[str, Any]) -> None:
        self.variation: dict[str, Any] = view.get("variation") or {"canonical": True}
        self.seed: int | None = self.variation.get("seed")

    @property
    def _path(self) -> str:
        return f"/v1/train/envs/{quote(self.id, safe='')}"

    # Gymnasium's shape.

    def reset(self, *, seed: int | Sequence[int | None] | None = None,
              options: Mapping[str, Any] | None = None) -> tuple[list[str], dict[str, Any]]:
        """Begin a new episode in every copy, or where ``options["reset_mask"]`` is true.

        An environment made without a seed has the task as it is, and ``seed`` then has no effect: every
        copy starts from the same saved machines. One made with a seed has a variant of the task, the same
        in every copy. Another ``seed`` here builds that other variant, which takes minutes, like
        :func:`make`. ``info["variation"]`` always says what an episode was on."""
        mask = (options or {}).get("reset_mask")
        if mask is not None and len(mask) != self.num_envs:
            raise ValueError(f"reset_mask has {len(mask)} entries for {self.num_envs} copies")
        if seed is not None and self.seed is not None:
            try:
                seed = index(seed)  # type: ignore[arg-type]
            except TypeError:
                raise ValueError("all copies of one environment are the same variant, so give one seed") from None
            if seed != self.seed:
                if mask is not None and not all(mask):
                    raise ValueError("another seed is another variant in every copy, so it can't go with a reset_mask")
                self.reseed(seed)
        copies = [i for i in range(self.num_envs) if mask is None or mask[i]]
        out = self.reset_copies(copies)
        return list(self._obs), self._infos(out)

    def reseed(self, seed: int) -> None:
        """Close the copies and build those of another variant. ``id`` changes. Takes minutes."""
        if self._again is None:
            raise UnplannedError("this environment was not made here, so it can't be built again; use make with the new seed")
        body, timeout = self._again
        self.close()
        new = _start(self._http, {**body, "seed": seed}, timeout)
        self.__dict__.update(new.__dict__)

    def step(self, actions: Sequence[Action | None]) -> tuple[list[str], list[float], list[bool], list[bool], dict[str, Any]]:
        """Run one command in every copy and wait for all of them. ``None`` leaves a copy alone."""
        if isinstance(actions, str) or len(actions) != self.num_envs:
            raise ValueError(f"step needs one action for each of the {self.num_envs} copies")
        out = self.step_copies({i: a for i, a in enumerate(actions) if a is not None})
        rewards, terminated, truncated = [0.0] * self.num_envs, [False] * self.num_envs, [False] * self.num_envs
        for i, r in out.items():
            rewards[i], terminated[i], truncated[i] = r.reward, r.terminated, r.truncated
        return list(self._obs), rewards, terminated, truncated, self._infos(out)

    def _infos(self, results: Mapping[int, StepResult]) -> dict[str, Any]:
        # Gymnasium's layout: a list for each key, and under "_key" which copies have it.
        out: dict[str, Any] = {}
        for i, r in results.items():
            for k, v in r.info.items():
                if k not in out:
                    out[k], out["_" + k] = [None] * self.num_envs, [False] * self.num_envs
                out[k][i], out["_" + k][i] = v, True
        return out

    # Some copies at a time.

    def reset_copies(self, copies: Sequence[int]) -> dict[int, StepResult]:
        out: dict[int, StepResult] = {}
        left = list(copies)
        for attempt in range(4):
            got, failed = self._roundtrip([self._op(i, None) for i in left])
            out.update(got)
            # A copy can be missing for a while when the host is full or one had to be replaced.
            if not failed:
                return {i: out[i] for i in copies}
            left = list(failed)
            if attempt < 3:
                time.sleep(2.0**attempt * 0.1)
        raise InfraError(f"{len(left)} copies could not be reset, the first because: {failed[left[0]]}")

    def step_copies(self, actions: Mapping[int, Action]) -> dict[int, StepResult]:
        out, failed = self._roundtrip([self._op(i, a) for i, a in actions.items()])
        return {i: out[i] if i in out else _lost(i, failed[i]) for i in actions}

    # Without waiting for the slowest.

    def send(self, actions: Mapping[int, Action | None]) -> None:
        """Hand actions to copies and return at once. ``None`` resets that copy. Each copy must have
        answered its last one."""
        busy = [i for i in actions if i in self._sent]
        if busy:
            raise ValueError(f"copy {busy[0]} has not answered yet; call recv first")
        ops = [self._op(i, a) for i, a in actions.items()]
        if not ops:
            return
        for st in self._call("POST", "/ops", {"ops": ops})["ops"]:
            if st["state"] == "rejected":
                raise UnplannedError(f"copy {st['copy']} refused the action: {st['why']}")
            self._sent[st["copy"]] = st["seq"]

    def recv(self, min_results: int = 1, timeout: float | None = None) -> list[StepResult]:
        """Answers to earlier ``send`` calls, as soon as at least ``min_results`` are in. On timeout
        it returns what there is, maybe nothing."""
        want = min(min_results, len(self._sent))
        end = None if timeout is None else time.monotonic() + timeout
        out: list[StepResult] = []
        while len(out) < want:
            wait = 25.0 if end is None else min(25.0, end - time.monotonic())
            if wait <= 0:
                break
            page = self._call("GET", "/results", query={"after": self._cursor, "min": min(want - len(out), self.num_envs),
                                                        "wait": f"{wait:.3f}s"}, wait=wait)
            for r in page["results"]:
                self._cursor = max(self._cursor, r["n"])
                if self._sent.get(r["copy"]) != r["seq"]:
                    continue  # an answer step() has already returned
                del self._sent[r["copy"]]
                res = _lost(r["copy"], r["error"]["message"]) if "error" in r else _result(r)
                self._obs[res.copy] = res.obs
                out.append(res)
        return out

    @property
    def waiting(self) -> list[int]:
        """Copies that were sent an action and have not answered."""
        return sorted(self._sent)

    # Underneath.

    def _op(self, i: int, action: Action | None) -> dict[str, Any]:
        if not 0 <= i < self.num_envs:
            raise IndexError(f"there is no copy {i}, only 0 to {self.num_envs - 1}")
        op: dict[str, Any] = {"copy": i, "seq": self._seq[i] + 1}
        if action is None:
            op["kind"] = "reset"
        elif isinstance(action, Finish):
            op.update(kind="step", finish=True, note=action.note)
        elif isinstance(action, str):
            op.update(kind="step", command=action)
        elif isinstance(action, Tool):
            op.update(kind="step", tool=action.name, arguments=dict(action.arguments))
        else:
            raise TypeError(f"an action is a command, Tool() or Finish(), not {type(action).__name__}")
        return op

    def _roundtrip(self, ops: list[dict[str, Any]]) -> tuple[dict[int, StepResult], dict[int, str]]:
        done: dict[int, StepResult] = {}
        failed: dict[int, str] = {}
        busy = [op["copy"] for op in ops if op["copy"] in self._sent]
        if busy:
            raise ValueError(f"copy {busy[0]} has not answered yet; call recv first")
        left = {op["copy"]: op for op in ops}
        while left:
            page = self._call("POST", "/step", {"ops": list(left.values())}, query={"wait": "25s"}, wait=25.0)
            for st in page["rejected"]:
                raise UnplannedError(f"copy {st['copy']} refused the action: {st['why']}. "
                                     "Is something else using this environment? resume() picks up the current state.")
            for r in page["results"]:
                i = r["copy"]
                del left[i]
                self._seq[i] = r["seq"]
                if "error" in r:
                    if r["error"]["code"] == "closed":
                        raise EnvClosed(r["error"]["message"])
                    if r["error"]["code"] == "needs_reset":
                        raise UnplannedError(f"the episode of copy {i} is over; reset it first")
                    failed[i] = r["error"]["message"]
                    continue
                done[i] = _result(r)
                self._obs[i] = done[i].obs
        return done, failed

    def _call(self, method: str, rest: str, body: Any = None, *, query: Mapping[str, Any] | None = None, wait: float = 0.0) -> Any:
        if self.closed:
            raise EnvClosed("this environment was closed")
        try:
            out = self._http.call(method, self._path + rest, body, query=query, retry=True, wait=wait)
        except APIError as e:
            if e.status == 410:
                self.closed = True
                raise EnvClosed(e.message) from None
            raise
        if rest == "/ops":
            for st in out["ops"]:
                if st["state"] != "rejected":
                    self._seq[st["copy"]] = st["seq"]
        return out

    def latest(self) -> dict[int, StepResult]:
        """The last answer of every copy, as the server remembers it. For after :func:`resume`."""
        page = self._call("GET", "/results", query={"after": 0, "min": 0})
        out = {r["copy"]: _result(r) for r in page["results"] if "error" not in r}
        for i, r in out.items():
            self._obs[i] = r.obs
        return out

    def stats(self) -> dict[str, Any]:
        """Mean reward, pass rate, episodes a minute, reset times, and how often the short grade
        was wrong (``drift``)."""
        out: dict[str, Any] = self._http.call("GET", self._path)["batch"]
        return out

    def close(self) -> None:
        """Delete every copy. Safe to call twice. An environment nobody uses closes by itself after
        a while, but until then its machines keep running."""
        if self.closed:
            return
        self.closed = True
        try:
            self._http.call("DELETE", self._path, retry=True)
        except APIError as e:
            if e.status != 404:
                raise

    def __enter__(self) -> VectorEnv:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def __repr__(self) -> str:
        return f"VectorEnv({self.world!r}, copies={self.num_envs}, id={self.id!r})"


class Env:
    """One copy, in the shape of Gymnasium's single environment."""

    def __init__(self, vector: VectorEnv) -> None:
        self.vector = vector
        self.metadata: dict[str, Any] = {}

    def reset(self, *, seed: int | None = None, options: Mapping[str, Any] | None = None) -> tuple[str, dict[str, Any]]:
        if seed is not None and self.vector.seed not in (None, seed):  # see VectorEnv.reset
            self.vector.reseed(seed)
        r = self.vector.reset_copies([0])[0]
        return r.obs, r.info

    def step(self, action: Action) -> tuple[str, float, bool, bool, dict[str, Any]]:
        r = self.vector.step_copies({0: action})[0]
        return r.obs, r.reward, r.terminated, r.truncated, r.info

    def close(self) -> None:
        self.vector.close()

    def __enter__(self) -> Env:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()


def make(world: str, copies: int = 1, *, api_key: str | None = None, base_url: str | None = None, insecure: bool = False,
         http: Transport | None = None, spares: int | None = None, autoreset: Autoreset = "next_step", reward: Reward = Reward(),
         max_turns: int | None = None, max_seconds: float | None = None, full_grade: bool = False,
         max_recheck_wait: float | None = None, full_grade_every: int | None = None, all_checks: bool = False,
         trace_every: int | None = None, model: str = "", target: int = 0, start_timeout: float = 3600.0,
         seed: int | None = None) -> VectorEnv:
    """Build a world, break it, save it and start ``copies`` copies. This takes minutes; use the
    environment for many episodes and close it.

    spares: clean copies kept waiting so that a reset is quick. Default a tenth of ``copies``.
    full_grade: wait for every recheck on every episode. By default long ones are skipped, and one
        episode in ``full_grade_every`` (default 50, negative for never) is graded in full in the
        background; see ``stats()["drift"]``.
    max_recheck_wait: keep rechecks that wait at most this many seconds.
    all_checks: run every check even after one has failed, so infos hold them all. Slower.
    model, target: labels for the dashboard.
    seed: ask for a variant of the task, with other names, numbers or times. The same seed gives the same
        variant of the same version of a task. Refused (APIError, status 422) where there are no
        variants; without a seed you get the task as it always is. ``variation`` says which it is.
    """
    http = http or Transport(api_key, base_url, insecure=insecure)
    grade = {"full": full_grade or None, "max_wait_seconds": max_recheck_wait, "full_every": full_grade_every, "all_checks": all_checks or None}
    body: dict[str, Any] = {
        "world": world, "copies": copies, "spares": spares if spares != 0 else -1, "autoreset": autoreset, "reward": reward.body(),
        "grade": {k: v for k, v in grade.items() if v is not None}, "max_turns": max_turns, "max_seconds": max_seconds,
        "trace_every": trace_every, "model": model, "target": target, "seed": seed,
    }
    body = {k: v for k, v in body.items() if v not in (None, {}, "")}
    return _start(http, body, start_timeout)


def _start(http: Transport, body: dict[str, Any], start_timeout: float) -> VectorEnv:
    view = http.call("POST", "/v1/train/envs", {**body, "request_id": uuid.uuid4().hex}, retry=True)
    env = VectorEnv(http, view)
    env._again = (body, start_timeout)
    if env.seed != body.get("seed"):  # never take the wrong task
        env.close()
        raise UnplannedError("the server did not give the variant that was asked for")
    try:
        _until_ready(http, view["id"], start_timeout)
    except BaseException:  # Ctrl-C too: a build nobody waits for would go on costing money
        env.close()
        raise
    return env


def make_single(world: str, **options: Any) -> Env:
    """Like :func:`make` for one copy. The caller resets after each episode."""
    return Env(make(world, 1, autoreset="disabled", **options))


def resume(env_id: str, *, api_key: str | None = None, base_url: str | None = None, insecure: bool = False,
           http: Transport | None = None, timeout: float = 3600.0) -> VectorEnv:
    """Connect to a batch that :meth:`unplanned.Client.start_batch` started with policy "remote", or
    take over an environment after the trainer that made it has died. ``latest()`` then gives each
    copy's last answer. Waits for commands that are still running."""
    http = http or Transport(api_key, base_url, insecure=insecure)
    view = _until_ready(http, env_id, timeout)
    end = time.monotonic() + timeout
    while True:
        copies = http.call("GET", f"/v1/train/envs/{quote(env_id, safe='')}/copies")["copies"]
        if all(c["done"] for c in copies):
            return VectorEnv(http, view, [c["seq"] for c in copies])
        if time.monotonic() >= end:
            raise TimeoutError("some copies are still running a command")
        time.sleep(0.5)


def _until_ready(http: Transport, env_id: str, timeout: float) -> dict[str, Any]:
    end = time.monotonic() + timeout
    while True:
        try:
            view: dict[str, Any] = http.call("GET", f"/v1/train/envs/{quote(env_id, safe='')}", query={"wait": "25s"}, wait=25.0)
        except APIError as e:
            if e.code != "no_env":
                raise
            # A batch started with start_batch has no environment while it waits for room.
            batch = http.call("GET", f"/v1/batches/{quote(env_id, safe='')}")
            if batch["state"] not in ("queued", "running"):
                raise EnvFailed(f"batch {env_id} is {batch['state']}: {batch.get('error') or 'no reason given'}") from None
            if time.monotonic() >= end:
                raise TimeoutError(f"batch {env_id} was still waiting for room after {timeout} s") from None
            time.sleep(1.0)
            continue
        if view["state"] == "ready":
            return view
        if view["state"] != "preparing":
            raise EnvFailed(f"environment {env_id} is {view['state']}: {view.get('error') or 'no reason given'}")
        if time.monotonic() >= end:
            raise TimeoutError(f"environment {env_id} was not ready after {timeout} s")
