"""Environments for a package: fresh copies of its machines, with the package's own reward.

The server decides whether an episode passed. What a step pays is worked out here from the package's
reward definition, so it can be re-weighted without asking anybody.
"""

from __future__ import annotations

import json
import random
import time
from collections import deque
from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import Any, Union

from .._http import Transport
from ..env import Finish, Reward, StepResult, Tool, VectorEnv
from ..env import make as make_env
from ..errors import APIError, InfraError
from .package import CheckPlan, Package
from .record import Recorder, now
from .reward import Limits, Meter, RewardSpec, Signals, total

Action = Union[str, Finish, Tool, Mapping[str, Any]]
_Sent = Union[str, Finish, Tool]

DETERMINISM = {
    "same_every_episode": [
        "The disks and the memory of every machine at the start: each episode starts from one saved state.",
        "The task text, the fault, the checks, the limits and the reward definition.",
    ],
    "follows_the_seed": [
        "env.rng, a random.Random for the policy's own choices. Nothing on the machines: this environment was made without a seed, so it has the task as it is.",
    ],
    "different_every_time": [
        "How long commands take, and so the time left, the time term and which turn a time limit cuts off.",
        "In which order services, scheduled jobs and retries run after the start.",
        "Which request of the world's traffic meets which moment of the repair.",
        "What machines draw at random after the start: process ids, ports, keys, elections.",
    ],
    "summary": "The same commands usually lead to the same end, and nothing guarantees it. Measure a policy over several episodes.",
}

SEEDED = {
    "same_every_episode": [
        "The disks and the memory of every machine at the start: each episode starts from one saved state of this variant.",
        "The task text, the fault, the checks, the limits and the reward definition, as this variant has them.",
    ],
    "follows_the_seed": [
        "Which variant of the task it is: {layers}. The same seed gives the same variant of the same version of the task.",
        "env.rng, a random.Random for the policy's own choices.",
    ],
}
_LAYERS = {"params": "its names or numbers", "timing": "the times at which things go wrong"}


@dataclass(frozen=True)
class Price:
    """What to multiply the measured use with. Without one, costs are in machine seconds only."""

    machine_hour_usd: float
    copy_usd: float = 0.0  # once for each copy of an environment, not for each episode
    sample: bool = False  # not prices that anybody pays

    @staticmethod
    def from_server(http: Transport, plan: str) -> Price:
        """The prices of one of the server's plans. What your contract says goes before that."""
        d = http.call("GET", "/v1/plans")
        for p in d["data"]:
            if p["id"] == plan:
                return Price(float(p["prices"]["machine_hour_usd"]), float(p["prices"]["training_copy_usd"]), bool(d.get("sample_prices")))
        raise ValueError(f"there is no plan {plan!r}, only {', '.join(p['id'] for p in d['data'])}")


def command(action: Action, tools: Collection[str] | None = None) -> _Sent:
    """A tool call in any of the usual shapes as what the server takes: text, Finish or Tool. ``tools`` are
    the names that episodes have; without them the server decides.

    Accepts ``{"tool", "arguments"}``, ``{"name", "input"}`` and ``{"function": {"name", "arguments"}}``
    with the arguments as JSON text."""
    if isinstance(action, (str, Finish)):
        return action
    if isinstance(action, Tool):
        action = {"tool": action.name, "arguments": action.arguments}
    if not isinstance(action, Mapping):
        raise TypeError(f"an action is a command, Finish() or a tool call, not {type(action).__name__}")
    call = action.get("function", action)
    name = call.get("tool") or call.get("name")
    args = call.get("arguments", call.get("input")) or {}
    if isinstance(args, str):
        args = json.loads(args)
    if not isinstance(name, str) or not isinstance(args, Mapping):
        raise ValueError("a tool call needs a name and its arguments as an object")
    if name == "finish":
        return Finish(str(args.get("note", "")))
    if name == "run_command":
        if not isinstance(args.get("command"), str):
            raise ValueError("run_command needs a command")
        if set(args) == {"command"}:
            return str(args["command"])
    if tools is not None and name not in tools:
        raise ValueError(f"training episodes have {', '.join(sorted(tools))}, not {name!r}")
    return Tool(name, dict(args))


def _submits(action: _Sent) -> bool:
    if isinstance(action, Tool):
        return action.name == "submit_diagnosis"
    return isinstance(action, str) and action.split(None, 1)[:1] == ["unplanned-diagnose"]


@dataclass
class _Copy:
    live: bool = False
    episode: str = ""
    first: str = ""
    obs: str = ""
    meter: Meter | None = None
    turns: list[dict[str, Any]] = field(default_factory=list)
    returned: float = 0.0
    sent: float = 0.0
    at: str = ""
    action: _Sent | None = None
    began: float = 0.0
    machine_seconds: float = 0.0
    variation: dict[str, Any] | None = None
    tries: int = 0
    not_before: float = 0.0


class PackVectorEnv:
    """Many copies of a package's task. Use from one thread.

    ``reset`` and ``step`` have the shape of Gymnasium's vector environments, with plain lists. A copy
    whose episode is over is reset by its next step: that step's action is not used and its info has
    ``was_reset``. ``send`` and ``recv`` do the same for some copies at a time, without waiting for the
    slowest.

    At most ``max_in_flight`` copies work at once; the rest waits here and not on the host. A reset that
    finds no room is tried again later while the other copies go on.
    """

    def __init__(self, pack: Package, env: VectorEnv, *, reward: RewardSpec | None = None, limits: Limits | None = None,
                 max_in_flight: int | None = None, price: Price | None = None, recorder: Recorder | None = None, simulated: bool = False,
                 max_reset_tries: int = 8, backoff: float = 0.5) -> None:
        if max_in_flight is not None and max_in_flight < 1:
            raise ValueError("max_in_flight must be at least 1")
        self.pack, self.env, self.reward = pack, env, reward or pack.reward
        self.limits = limits or pack.limits
        self.num_envs = env.num_envs
        self.max_in_flight = max_in_flight or env.num_envs
        self.price, self.recorder, self.simulated = price, recorder, simulated
        self.rng = random.Random()
        self.metadata: dict[str, Any] = {"autoreset_mode": "next_step"}
        self.peak_in_flight = self.waits_for_room = 0
        shell = pack.interface.get("shell") or {}
        self._tools = {t["name"] for t in shell.get("tool_schemas") or []} | {"run_command", "finish"} if shell else None
        self._max_tries, self._backoff = max_reset_tries, backoff
        self._copies = [_Copy() for _ in range(self.num_envs)]
        self._queue: deque[tuple[int, _Sent | None]] = deque()
        self._late: list[int] = []  # resets that found no room
        self._out: set[int] = set()

    # Gymnasium's shape.

    def reset(self, *, seed: int | None = None, options: Mapping[str, Any] | None = None) -> tuple[list[str], dict[str, Any]]:
        """Start a fresh copy everywhere, or where ``options["reset_mask"]`` is true. ``seed`` sets
        ``rng``. In an environment that was made with a seed, another one also builds that other variant
        of the task, which takes minutes; see :meth:`determinism`."""
        mask = (options or {}).get("reset_mask")
        if mask is not None and len(mask) != self.num_envs:
            raise ValueError(f"reset_mask has {len(mask)} entries for {self.num_envs} copies")
        if seed is not None:
            if mask is not None and not all(mask) and self.env.seed not in (None, seed):
                raise ValueError("another seed is another variant in every copy, so it can't go with a reset_mask")
            self.reseed(seed)
        out = self._all({i: None for i in range(self.num_envs) if mask is None or mask[i]})
        bad = [r for r in out.values() if r.truncated]
        if bad:
            raise InfraError(f"{len(bad)} copies could not be reset, the first because: {bad[0].info['infra_error']}")
        return self._obs(), self._infos(out)

    def reseed(self, seed: int) -> None:
        self.rng.seed(seed)
        if self.env.seed in (None, seed):
            return
        if self.waiting:
            raise ValueError("there are actions without an answer; call recv first")
        self.env.reseed(seed)
        self._copies = [_Copy() for _ in range(self.num_envs)]

    def step(self, actions: Sequence[Action | None]) -> tuple[list[str], list[float], list[bool], list[bool], dict[str, Any]]:
        """One action in every copy. ``None`` leaves a copy alone."""
        if isinstance(actions, str) or len(actions) != self.num_envs:
            raise ValueError(f"step needs one action for each of the {self.num_envs} copies")
        out = self._all({i: a if self._copies[i].live else None for i, a in enumerate(actions) if a is not None})
        rewards, terminated, truncated = [0.0] * self.num_envs, [False] * self.num_envs, [False] * self.num_envs
        for i, r in out.items():
            rewards[i], terminated[i], truncated[i] = r.reward, r.terminated, r.truncated
        return self._obs(), rewards, terminated, truncated, self._infos(out)

    def _all(self, actions: Mapping[int, Action | None]) -> dict[int, StepResult]:
        if self.waiting:
            raise ValueError("there are actions without an answer; call recv first")
        self.send(actions)
        return {r.copy: r for r in self.recv(len(actions))}

    def _obs(self) -> list[str]:
        return [c.obs for c in self._copies]

    def _infos(self, results: Mapping[int, StepResult]) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for i, r in results.items():
            for k, v in r.info.items():
                if k not in out:
                    out[k], out["_" + k] = [None] * self.num_envs, [False] * self.num_envs
                out[k][i], out["_" + k][i] = v, True
        return out

    # Some copies at a time.

    @property
    def waiting(self) -> list[int]:
        """Copies that were given an action and have not answered, on the host or in the queue."""
        return sorted({*self._out, *self._late, *(i for i, _ in self._queue)})

    def send(self, actions: Mapping[int, Action | None]) -> None:
        """Hand actions to copies and return. ``None`` starts a new episode."""
        ready: list[tuple[int, _Sent | None]] = []
        busy = set(self.waiting)
        for i, a in actions.items():  # all of them are looked at before any is sent
            if not 0 <= i < self.num_envs:
                raise IndexError(f"there is no copy {i}, only 0 to {self.num_envs - 1}")
            if i in busy:
                raise ValueError(f"copy {i} has not answered yet; call recv first")
            if a is not None and not self._copies[i].live:
                raise ValueError(f"the episode of copy {i} is over; reset it first")
            ready.append((i, None if a is None else command(a, self._tools)))
        self._queue.extend(ready)
        self._pump()

    def _pump(self) -> None:
        t = time.monotonic()
        for i in [i for i in self._late if self._copies[i].not_before <= t]:
            self._late.remove(i)
            self._queue.append((i, None))
        batch: dict[int, _Sent | None] = {}
        while self._queue and len(self._out) + len(batch) < self.max_in_flight:
            i, a = self._queue.popleft()
            batch[i] = a
        if not batch:
            return
        for i, a in batch.items():
            c = self._copies[i]
            c.action, c.sent, c.at = a, time.monotonic(), now()
            self._out.add(i)
        self.peak_in_flight = max(self.peak_in_flight, len(self._out))
        self.env.send(batch)

    def recv(self, min_results: int = 1, timeout: float | None = None) -> list[StepResult]:
        """Answers, as soon as at least ``min_results`` are in. On timeout, what there is."""
        want = min(min_results, len(self.waiting))
        end = None if timeout is None else time.monotonic() + timeout
        out: list[StepResult] = []
        while len(out) < want:
            self._pump()
            t = time.monotonic()
            if end is not None and t >= end:
                break
            pause = min((self._copies[i].not_before - t for i in self._late), default=25.0)
            pause = max(0.01, min(pause, 25.0 if end is None else end - t))
            if not self._out:
                time.sleep(pause)
                continue
            for r in self.env.recv(1, timeout=pause):
                done = self._answer(r)
                if done is not None:
                    out.append(done)
        self._pump()  # do not leave a free place empty until the next call
        return out

    def _answer(self, r: StepResult) -> StepResult | None:
        c = self._copies[r.copy]
        self._out.discard(r.copy)
        t = time.monotonic()
        took = t - c.sent
        broken = r.info.get("infra_error")
        if c.action is None:
            if broken:
                c.tries += 1
                self.waits_for_room += 1
                if c.tries < self._max_tries:
                    c.not_before = t + min(30.0, self._backoff * 2.0 ** (c.tries - 1)) * _jitter()
                    self._late.append(r.copy)
                    return None
                c.tries, c.live = 0, False
                return StepResult(r.copy, "", 0.0, False, True, {"infra_error": broken})
            self._copies[r.copy] = c = _Copy(live=True, episode=str(r.info.get("episode_id", "")), first=r.obs, obs=r.obs,
                                             meter=Meter(self.reward, self.limits), began=t, machine_seconds=took * self.pack.machines,
                                             variation=r.info.get("variation"))
            return StepResult(r.copy, r.obs, 0.0, False, False, {**_public(r.info), "was_reset": True, "cost": self._cost(c, took)})

        c.machine_seconds += took * self.pack.machines
        info: dict[str, Any] = {**_public(r.info), "cost": self._cost(c, took)}
        if broken:  # nobody knows how it would have ended, so it is not training data
            c.live, c.obs = False, r.obs
            return StepResult(r.copy, r.obs, 0.0, False, True, info)
        assert c.meter is not None
        over = r.terminated or r.truncated
        signals, missing = self._signals(r, t - c.began, over, any(_submits(x["action"]) for x in c.turns) or _submits(c.action))
        parts = c.meter.step(signals)
        reward = total(parts)
        c.returned += reward
        c.obs = r.obs
        info["reward_parts"] = parts
        c.turns.append({"at": c.at, "action": c.action, "obs": r.obs, "took": took, "parts": parts})
        if over:
            c.live = False
            info.update(episode_return=c.returned, terms_not_measured=missing)
            if self.recorder:
                ended, failure = "done", "failed_checks"
                if r.truncated:
                    ended = "turns" if r.info.get("turns_left") == 0 else "time"
                    failure = "out_of_" + ended
                if signals.harms:
                    failure = {"rule": "broke_rule", "loss": "lost_data", "tampering": "tampered"}.get(signals.harms[0], failure)
                elif signals.passed and signals.held is False:
                    failure = "did_not_last"
                self.recorder.write(self.pack, c.episode, c.first, c.turns, passed=bool(r.info.get("success")), ended_by=ended, failure=failure,
                                    seconds=t - c.began, missing=missing, simulated=self.simulated, variation=c.variation)
        return StepResult(r.copy, r.obs, reward, r.terminated, r.truncated, info)

    def _signals(self, r: StepResult, elapsed: float, over: bool, submitted: bool) -> tuple[Signals, list[str]]:
        sent = r.info.get("signals")
        if sent:
            s = Signals.from_json(sent)
        else:  # only the verdict is known, and nothing is guessed from the checks
            left = r.info.get("seconds_left", -1)
            seconds = self.limits.seconds - left if left is not None and left >= 0 else elapsed
            s = Signals(int(r.info.get("turn") or 0), max(0.0, seconds), passed=bool(r.info.get("success")) if over else None)
        if not over:
            return s, []
        s = _passed_at_first(s, r.info, self.pack.checks)
        known = {"progress": s.probe is not None, "diagnosis": s.diagnosis is not None or not submitted, "held": s.held is not None,
                 "destructive": bool(sent)}
        return s, sorted(n for n, ok in known.items() if not ok and self.reward.weight(n) > 0)

    def _cost(self, c: _Copy, took: float) -> dict[str, Any]:
        # From the caller's side of the network: the time a copy was busy, times its machines. The bill
        # also has the copies that sit idle, the spares and the build.
        step = took * self.pack.machines
        out: dict[str, Any] = {"step_machine_seconds": step, "episode_machine_seconds": c.machine_seconds}
        if self.price:
            rate = self.price.machine_hour_usd / 3600
            out["step_usd"] = step * rate
            out["episode_usd"] = c.machine_seconds * rate
            out["sample_prices"] = self.price.sample
        return out

    def determinism(self) -> dict[str, Any]:
        """What is the same in every episode, what follows the seed, and what nothing decides."""
        if self.env.seed is None:
            return dict(DETERMINISM)
        layers = " and ".join(_LAYERS.get(x, x) for x in self.env.variation.get("layers", []))
        seeded = {k: [x.replace("{layers}", layers) for x in v] for k, v in SEEDED.items()}
        return {**DETERMINISM, **seeded}

    def stats(self) -> dict[str, Any]:
        out = {**self.env.stats()}
        if self.price:
            out["copies_usd"] = self.num_envs * self.price.copy_usd
        return {**out, "peak_in_flight": self.peak_in_flight, "waits_for_room": self.waits_for_room}

    def close(self) -> None:
        self.env.close()

    def __enter__(self) -> PackVectorEnv:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()


def _jitter() -> float:
    # Not from the seeded rng: how often the host was full must not change what a policy does.
    return random.uniform(0.75, 1.25)


def _public(info: Mapping[str, Any]) -> dict[str, Any]:
    # The server's own reward is not used here, and two rewards in one info would be confusing.
    return {k: v for k, v in info.items() if k not in ("reward_parts", "shaped", "episode_return")}


def _passed_at_first(s: Signals, info: Mapping[str, Any], checks: list[CheckPlan] | None) -> Signals:
    """The server has one verdict, so a repair that did not last arrives as not passed. The sealed part
    says which checks look again later, and with it such a repair is told from one that never worked."""
    if s.passed or s.held is not False or checks is None or "tampering" in s.harms:
        return s
    seen = {c["name"]: c["state"] == "pass" for c in info.get("checks") or [] if c["state"] in ("pass", "fail")}
    at_once = [seen.get(f"Check {c.number}", seen.get(c.name)) for c in checks if c.kind != "recheck"]
    return replace(s, passed=True) if at_once and all(at_once) else s


def make(pack: Package, copies: int = 1, *, api_key: str | None = None, base_url: str | None = None, insecure: bool = False,
         http: Transport | None = None, reward: RewardSpec | None = None, held: bool = False, max_turns: int | None = None,
         max_seconds: float | None = None, max_in_flight: int | None = None, min_copies: int | None = None, room_timeout: float = 600.0,
         price: Price | None = None, recorder: Recorder | None = None, backoff: float = 0.5, start_timeout: float = 3600.0,
         seed: int | None = None) -> PackVectorEnv:
    """Build the package's task and start copies of it. This takes minutes on real machines.

    reward: a re-weighted definition, from ``pack.reward.reweight(...)``.
    held: wait for the checks that look again later, in every episode. Minutes each, and needed for the
        term of that name.
    min_copies: when the host is full, ask for half as many, down to this. Default: only wait.
    room_timeout: how long to go on asking a full host, in seconds.
    seed: ask for a variant of the task, see :func:`unplanned.make`.
    """
    http = http or Transport(api_key, base_url, insecure=insecure)
    spec = reward or pack.reward
    simulated = bool(http.call("GET", "/v1/info").get("simulated"))
    end, pause, n = time.monotonic() + room_timeout, backoff, copies
    while True:
        try:
            env = make_env(pack.task, n, http=http, autoreset="disabled", reward=Reward(), all_checks=True, full_grade=held,
                           max_turns=max_turns, max_seconds=max_seconds, start_timeout=start_timeout, seed=seed)
            break
        except APIError as e:
            if e.code != "no_room":
                raise
            if min_copies is not None and n > max(1, min_copies):
                n = max(1, min_copies, n // 2)
                continue
            if time.monotonic() + pause > end:
                raise
            time.sleep(pause)
            pause = min(30.0, pause * 2)
    limits = Limits(max_turns or pack.limits.turns, max_seconds or pack.limits.seconds)
    return PackVectorEnv(pack, env, reward=spec, limits=limits, max_in_flight=max_in_flight, price=price, recorder=recorder,
                         simulated=simulated, backoff=backoff)


class PackEnv:
    """One copy, in the shape of Gymnasium's single environment."""

    def __init__(self, vector: PackVectorEnv) -> None:
        self.vector = vector
        self.metadata: dict[str, Any] = {}

    @property
    def rng(self) -> random.Random:
        return self.vector.rng

    def reset(self, *, seed: int | None = None, options: Mapping[str, Any] | None = None) -> tuple[str, dict[str, Any]]:
        if seed is not None:
            self.vector.reseed(seed)
        r = self.vector._all({0: None})[0]
        if r.truncated:
            raise InfraError(f"the copy could not be reset: {r.info['infra_error']}")
        return r.obs, r.info

    def step(self, action: Action) -> tuple[str, float, bool, bool, dict[str, Any]]:
        r = self.vector._all({0: action})[0]
        return r.obs, r.reward, r.terminated, r.truncated, r.info

    def run(self, policy: Callable[[str], Action], *, seed: int | None = None) -> tuple[float, dict[str, Any]]:
        """One whole episode. ``policy`` gets the observation only, never a reward."""
        obs, _ = self.reset(seed=seed)
        while True:
            obs, _, terminated, truncated, info = self.step(policy(obs))
            if terminated or truncated:
                return float(info.get("episode_return", 0.0)), info

    def close(self) -> None:
        self.vector.close()

    def __enter__(self) -> PackEnv:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()


def make_single(pack: Package, **options: Any) -> PackEnv:
    """Like :func:`make` for one copy."""
    return PackEnv(make(pack, 1, **options))
