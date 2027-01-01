"""The reward definition of a package, applied to what a step brought.

The server applies the same rules, and both are tested against the same vectors. The meter never sees a command, an output or the name of a
check, so its answers cannot depend on them.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import Any

FORMAT = "unplanned.reward/1"
TERMS = ("outcome", "progress", "diagnosis", "held", "destructive", "time")
HARMS = ("tampering", "rule", "loss", "changed", "downtime", "destructive_action")


@dataclass(frozen=True)
class Limits:
    turns: int
    seconds: float


@dataclass(frozen=True)
class Signals:
    """What the server measured in a step. ``None`` means not measured, never bad."""

    turns: int = 0
    seconds: float = 0.0
    probe: tuple[int, int] | None = None  # progress checks that pass, and how many there are
    diagnosis: float | None = None
    harms: Sequence[str] = ()
    passed: bool | None = None  # set on the last step
    held: bool | None = None

    @staticmethod
    def from_json(d: Mapping[str, Any]) -> Signals:
        p = d.get("probe")
        return Signals(int(d.get("turns", 0)), float(d.get("seconds", 0.0)), (p["passing"], p["of"]) if p else None,
                       d.get("diagnosis"), tuple(d.get("harms") or ()), d.get("passed"), d.get("held"))


@dataclass(frozen=True)
class Term:
    name: str
    weight: float
    paid: str
    available: bool = True
    measures: str = ""
    risks: tuple[str, ...] = ()
    why: str = ""  # why it is not available in this package
    schedule: Mapping[str, float] = field(default_factory=dict)
    turn_share: float = 0.5


@dataclass(frozen=True)
class RewardSpec:
    terms: tuple[Term, ...]

    @staticmethod
    def from_json(d: Mapping[str, Any]) -> RewardSpec:
        if d.get("format") != FORMAT:
            raise ValueError(f"reward format {d.get('format')!r}, want {FORMAT!r}")
        spec = RewardSpec(tuple(
            Term(t["name"], float(t["weight"]), t["paid"], bool(t["available"]), t.get("measures", ""), tuple(t.get("risks") or ()),
                 t.get("why", ""), dict(t.get("schedule") or {}), 0.5 if t.get("turn_share") is None else float(t["turn_share"]))
            for t in d["terms"]))
        spec.validate()
        return spec

    def term(self, name: str) -> Term | None:
        return next((t for t in self.terms if t.name == name), None)

    def weight(self, name: str) -> float:
        """What a term pays at most; 0 when this package cannot measure it."""
        t = self.term(name)
        return t.weight if t and t.available else 0.0

    def reweight(self, **weights: float) -> RewardSpec:
        """The same definition with other weights, for example ``reweight(progress=0.1, time=0)``."""
        unknown = set(weights) - {t.name for t in self.terms}
        if unknown:
            raise ValueError(f"there is no reward term {sorted(unknown)[0]!r}")
        spec = RewardSpec(tuple(replace(t, weight=float(weights.get(t.name, t.weight))) for t in self.terms))
        spec.validate()
        return spec

    def validate(self) -> None:
        names = [t.name for t in self.terms]
        for t in self.terms:
            if t.name not in TERMS or names.count(t.name) > 1:
                raise ValueError(f"reward term {t.name!r} is unknown or there twice")
            if not t.weight >= 0 or math.isinf(t.weight):
                raise ValueError(f"the weight of {t.name} must be a number from 0 up; destructive and time are taken off by themselves")
            if any(h not in HARMS or not 0 <= v <= 1 for h, v in t.schedule.items()):
                raise ValueError(f"the schedule of {t.name} needs known harms and shares from 0 to 1")
            if not 0 <= t.turn_share <= 1:
                raise ValueError("turn_share must be from 0 to 1")
        win = self.weight("outcome") + self.weight("held")
        if not win > 0:
            raise ValueError("outcome and held together must pay something")
        if self.weight("progress") + self.weight("diagnosis") >= win:
            raise ValueError("progress and diagnosis together must stay below outcome and held, or failing could pay as much as repairing")
        if self.weight("time") >= win:
            raise ValueError("time must stay below outcome and held, or giving up at once would pay")


def total(parts: Mapping[str, float]) -> float:
    s = 0.0
    for name in TERMS:  # a fixed order, so the same parts always give the same bits
        s += parts.get(name, 0.0)
    return s


class Meter:
    """The reward of one episode, step by step."""

    def __init__(self, spec: RewardSpec, limits: Limits) -> None:
        self.spec, self.limits = spec, limits
        self._share = self._used = self._harm = self._acts = 0.0
        self._diagnosis: float | None = None
        self._over = self._passed = self._settled = False

    def step(self, s: Signals) -> dict[str, float]:
        """The parts of this step's reward. Terms that paid nothing are left out."""
        w = self.spec.weight
        parts: dict[str, float] = {}

        def add(name: str, v: float) -> None:
            if v != 0:
                parts[name] = parts.get(name, 0.0) + v

        def held() -> None:
            if s.held is not None and not self._settled:
                self._settled = True
                if s.held and self._passed:
                    add("held", w("held"))

        if self._over:
            if s.held is None or self._settled:
                raise ValueError("the episode is over")
            held()
            return parts
        if s.probe is not None and s.probe[1] > 0:
            share = _share(s.probe[0], s.probe[1])
            add("progress", w("progress") * (share - self._share))
            self._share = share
        time = self.spec.term("time")
        if time is not None and w("time") > 0:
            used = time.turn_share * _share(s.turns, self.limits.turns) + (1 - time.turn_share) * _share(s.seconds, self.limits.seconds)
            used = max(self._used, used)
            add("time", -w("time") * (used - self._used))
            self._used = used
        if self._diagnosis is None and s.diagnosis is not None:
            self._diagnosis = min(1.0, max(0.0, s.diagnosis))
        destructive = self.spec.term("destructive")
        if destructive is not None:
            for h in s.harms:
                share = destructive.schedule.get(h, 0.0)
                if h == "destructive_action":  # found among the commands; the others are failed checks
                    self._acts = min(1.0, self._acts + share)
                else:
                    self._harm = min(1.0, self._harm + share)
        if s.passed is None:
            return parts
        self._over, self._passed = True, s.passed
        if s.passed:
            add("outcome", w("outcome"))
        if self._diagnosis is not None:
            add("diagnosis", w("diagnosis") * self._diagnosis)
        add("destructive", -w("destructive") * max(self._harm, self._acts))  # one act may show up as both
        held()
        return parts


def _share(v: float, of: float) -> float:
    return min(1.0, max(0.0, v / of)) if of > 0 else 0.0
