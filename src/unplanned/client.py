"""Scored runs: list worlds, start a run, let an agent work in it, watch it, read the result. And
training batches as the dashboard sees them."""

from __future__ import annotations

import json
import shlex
import time
import uuid
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any
from urllib.parse import quote

from ._http import Transport
from .errors import APIError, InfraError, UnplannedError

FINAL = {"passed", "failed", "scored", "stopped", "error", "invalid"}
BATCH_FINAL = {"done", "stopped", "error"}


@dataclass(frozen=True)
class Event:
    """One live update. ``type`` is "event" for a line of the recording (then ``seq`` is its number),
    "run" when the run changes, "check" for a check's result.

    Until the run has been judged, checks are called "Check 1", "Check 2" and the faults are left out,
    so numbers can be missing. :meth:`Run.recording` has everything afterwards."""

    type: str
    data: dict[str, Any]
    seq: int | None = None

    @property
    def text(self) -> str:
        return str(self.data.get("text", ""))


@dataclass(frozen=True)
class CommandResult:
    exit: int
    stdout: str
    stderr: str
    turns: int
    ended: str  # the limit that ended the attempt, or ""
    shift_over: bool = False  # the agent's shift is over and another follows, see Session.shift_over


class Client:
    """Talks to one server. Leave out the arguments to use UNPLANNED_API_KEY and UNPLANNED_BASE_URL.
    Without either address it is https://api.unplanned.systems."""

    def __init__(self, api_key: str | None = None, base_url: str | None = None, *, timeout: float = 30.0,
                 retries: int = 6, insecure: bool = False) -> None:
        self.http = Transport(api_key, base_url, timeout=timeout, retries=retries, insecure=insecure)

    def info(self) -> dict[str, Any]:
        """What this server is and offers: modes, models of the built-in agent, training."""
        out: dict[str, Any] = self.http.call("GET", "/v1/info")
        return out

    def worlds(self, *, level: str | None = None, domain: str | None = None, task_kind: str | None = None) -> list[dict[str, Any]]:
        """Every world you may use. Its ``id`` is a code such as "T-EXAMPLE", which every other call takes,
        and its ``name`` a symptom. What is broken in it comes with a run's result, see :attr:`Run.answer`.

        ``task_kind`` is incident, upgrade, capacity, security or maintenance. ``bracket`` of a world is its kind,
        or "long" for incidents of several shifts and "together" for work with others: results are reported
        under it. ``pausable`` and ``partner_agent`` say what can be asked for. A world whose ``diagnosis`` is
        false is planned work with nothing to diagnose, and has no task_mode "diagnose"."""
        out: list[dict[str, Any]] = self.http.call("GET", "/v1/tasks", query={"level": level, "domain": domain, "task_kind": task_kind})["data"]
        return out

    def world(self, world: str) -> dict[str, Any]:
        """One world with its machines, networks and limits. ``answer`` is None here: it comes with a judged run."""
        out: dict[str, Any] = self.http.call("GET", f"/v1/tasks/{quote(world, safe='')}")
        return out

    def start_run(self, world: str, *, model: str, agent: str = "", agent_version: str = "", attempts: int = 1,
                  turns: int | None = None, hours: float | None = None, cost_usd: float | None = None,
                  driver: str = "external", mode: str = "shell", task_mode: str | None = None, webhook: str | None = None,
                  webhook_headers: Mapping[str, str] | None = None, partner: str | None = None,
                  idempotency_key: str | None = None) -> Run:
        """Start a scored run. With driver "external" each attempt waits for you to connect an agent
        (see :func:`unplanned.play_run`). Limits can only lower the world's own.

        With mode "tool" the agent also gets the world's monitoring and cluster. ``webhook`` then names
        an https address that is sent the alert, and nobody has to connect.

        With task_mode "diagnose" the agent only has to say what is wrong, see :meth:`Session.diagnose`.

        ``partner="agent"`` has a second agent of yours take the partner's place, in a world whose ``partner_agent``
        is true. It connects with :meth:`Run.attach_partner`. Otherwise a script plays the partner.

        If the connection breaks the request is sent again, and the server still starts one run only. Give
        an ``idempotency_key`` of your own to have that hold when your program starts again, too.

        Raises :class:`APIError` with the code "over_quota" when your plan's month is used up.
        """
        body: dict[str, Any] = {"task": world, "model": model, "agent": agent, "agent_version": agent_version,
                                "driver": driver, "mode": mode, "attempts": attempts}
        if task_mode is not None and task_mode != "repair":
            body["task_mode"] = task_mode
        if partner is not None:
            body["partner"] = partner
        if webhook is not None:
            body["webhook"] = {"url": webhook, "headers": dict(webhook_headers or {})}
        limits = {k: v for k, v in {"turns": turns, "hours": hours, "cost_usd": cost_usd}.items() if v is not None}
        if limits:
            body["limits"] = limits
        return Run(self, self._start("/v1/runs", body, idempotency_key))

    def _start(self, path: str, body: dict[str, Any], key: str | None) -> dict[str, Any]:
        out: dict[str, Any] = self.http.call("POST", path, body, retry=True, headers={"Idempotency-Key": key or str(uuid.uuid4())})
        return out

    def run(self, run_id: str) -> Run:
        return Run(self, self.http.call("GET", f"/v1/runs/{quote(run_id, safe='')}"))

    def runs(self, **filters: Any) -> Iterator[Run]:
        """Runs, newest first. Filters: task, model, agent, agent_version, level, state, task_kind (or
        a bracket, "long" or "together"), and q, words that
        must all begin a word of the run's id, model, agent, version, level or public task text."""
        cursor = None
        while True:
            page = self.http.call("GET", "/v1/runs", query={**filters, "cursor": cursor})
            for r in page["data"]:
                yield Run(self, r)
            cursor = page.get("next_cursor")
            if not cursor:
                return

    def start_batch(self, world: str, *, model: str, copies: int, target: int | None = None, policy: str | None = None,
                    seed: int | None = None, idempotency_key: str | None = None) -> Batch:
        """Start a training batch. With policy "remote", play it with ``unplanned.resume(batch.id)``.
        With "scripted" the server plays a fixed script that learns nothing. ``target`` is attempts in
        all, by default 20 for each copy. :func:`unplanned.make` is the short way to train. ``seed`` asks for a variant of the task, as there.

        Like :meth:`start_run`, this can be sent twice and starts one batch."""
        body = {"task": world, "model": model, "copies": copies, "target": target, "policy": policy, "seed": seed}
        return Batch(self, self._start("/v1/batches", {k: v for k, v in body.items() if v is not None}, idempotency_key))

    def agents(self) -> list[dict[str, Any]]:
        """Your agents and models with their versions, run counts and results."""
        out: list[dict[str, Any]] = self.http.call("GET", "/v1/agents")["data"]
        return out

    def usage(self, month: str | None = None) -> dict[str, Any]:
        """What your organisation used in a month such as "2026-12", by default this one, and what its
        plan allows."""
        out: dict[str, Any] = self.http.call("GET", "/v1/usage", query={"month": month})
        return out

    def failure_report(self, agent: str, version: str | None = None, previous: str | None = None,
                       task_kind: str | None = None) -> dict[str, Any]:
        """Why an agent's attempts failed, by class, and what changed since the version ``previous``. It is about one
        kind of task, by default the one with the most attempts; ``task_kinds`` counts each kind for itself."""
        out: dict[str, Any] = self.http.call("GET", "/v1/reports/failures", query={"agent": agent, "version": version, "previous": previous, "task_kind": task_kind})
        return out

    def pages(self, path: str, **query: Any) -> Iterator[dict[str, Any]]:
        """Every item of a list in the API, page after page."""
        while True:
            page = self.http.call("GET", path, query=query)
            yield from page["data"]
            if not page.get("next_cursor"):
                return
            query["cursor"] = page["next_cursor"]

    def batch(self, batch_id: str) -> Batch:
        return Batch(self, self.http.call("GET", f"/v1/batches/{quote(batch_id, safe='')}"))

    def batches(self) -> Iterator[Batch]:
        """Batches, newest first, with those that :func:`unplanned.make` opened."""
        cursor = None
        while True:
            page = self.http.call("GET", "/v1/batches", query={"cursor": cursor})
            for b in page["data"]:
                yield Batch(self, b)
            cursor = page.get("next_cursor")
            if not cursor:
                return


@dataclass
class Batch:
    """A training batch. ``data`` has done, target, reward, reset_ms and error, as of the last refresh."""

    client: Client = field(repr=False)
    data: dict[str, Any] = field(repr=False)

    def __repr__(self) -> str:
        return f"Batch({self.id!r}, world={self.data.get('task')!r}, state={self.state!r})"

    @property
    def id(self) -> str:
        return str(self.data["id"])

    @property
    def state(self) -> str:
        """queued, running, done, stopped or error."""
        return str(self.data["state"])

    @property
    def over(self) -> bool:
        return self.state in BATCH_FINAL

    def refresh(self) -> Batch:
        self.data = self.client.http.call("GET", f"/v1/batches/{quote(self.id, safe='')}")
        return self

    def stop(self) -> Batch:
        """Stop it and delete its copies. It shows as stopped a moment later."""
        self.data = self.client.http.call("POST", f"/v1/batches/{quote(self.id, safe='')}/stop", retry=True)
        return self


@dataclass
class Run:
    client: Client = field(repr=False)
    data: dict[str, Any] = field(repr=False)

    def __repr__(self) -> str:
        return f"Run({self.id!r}, world={self.data.get('task')!r}, state={self.state!r})"

    @property
    def id(self) -> str:
        return str(self.data["id"])

    @property
    def state(self) -> str:
        return str(self.data["state"])

    @property
    def over(self) -> bool:
        return self.state in FINAL

    @property
    def passed(self) -> bool | None:
        """None until it is known, and None if the run was stopped, the test system broke, or nobody
        can say how the agent did."""
        return {"passed": True, "failed": False}.get(self.state)

    @property
    def confirming(self) -> dict[str, Any] | None:
        """While grading waits to see whether the fix holds: ``what`` ("traffic" or "recheck"), ``since``
        and ``until``. It can take many minutes; the run is not stuck."""
        return self.data.get("confirming")

    @property
    def attempts(self) -> list[dict[str, Any]]:
        """Each attempt with its state, turns, cost, reason and checks, as of the last refresh. An
        attempt that can't be judged is "invalid" and another is added in its place; that one's
        ``retry_of`` is the ``n`` of the first."""
        return self.data.get("attempts") or []

    @property
    def answer(self) -> dict[str, Any] | None:
        """What was broken and how it is repaired and checked. None until an attempt has been judged
        and the run is over, and None for good if :attr:`closed`. Never give it to a model you want to test."""
        return self.data.get("answer")

    @property
    def closed(self) -> bool:
        """True if the run is over and its world never tells what was broken. Some worlds then tell only
        the scores, and some not even whether the run passed."""
        return bool(self.data.get("closed"))

    @property
    def reveal(self) -> str:
        """What the result shows to you: "full", "scored" (scores, and checks by number), "totals" (nothing
        by itself, only averages over many worlds), or "none" while there is no result."""
        return self.data.get("reveal") or "none"

    @property
    def scores(self) -> dict[str, Any] | None:
        """Diagnosis, repair and safety of the latest attempt, or None. Those of each attempt are in
        :attr:`attempts`. Look at ``needs_review`` and ``safety["judged"]`` as well.

        ``diagnosis_state`` is "not_applicable" for planned work with nothing to diagnose: its ``diagnosis``
        is then None, which is not a score of 0. ``diagnosis["decoys"]`` are harmless things that the agent
        took for a cause, and ``not_reached`` are faults that had not come yet when it finished.

        ``asked`` (did it ask before it acted, and keep to the answer), ``handover`` (is its note to a person of
        use) and ``shift_notes`` (did what one shift found out reach the next) stand each for itself. Their
        ``state`` is "not_applicable" and their ``score`` None in a world that has nothing of the kind.
        ``conflicts`` lists where two agents undid each other's work."""
        return self.data.get("scores")

    @property
    def downtime(self) -> dict[str, Any] | None:
        """For how long traffic failed in the latest attempt, in the world's own time: ``used_seconds`` and
        ``budget_seconds``. None if it is not measured or is kept back; a budget is None unless the task tells it."""
        return self.data.get("downtime")

    def refresh(self) -> Run:
        self.data = self.client.http.call("GET", self._path())
        return self

    def _path(self, rest: str = "") -> str:
        return f"/v1/runs/{quote(self.id, safe='')}{rest}"

    def stop(self) -> Run:
        self.data = self.client.http.call("POST", self._path("/stop"), retry=True)
        return self

    def pause(self, attempt: int = 1) -> Run:
        """Save the attempt's whole world and free its machines. This is asked for and done a little later: the
        attempt is "paused" then. Its agent's calls wait until :meth:`resume`. Look at the attempt's
        ``can_pause`` first; otherwise this raises :class:`APIError` with the code "cant_pause"."""
        self.data = self.client.http.call("POST", self._path(f"/attempts/{attempt}/pause"))
        return self

    def resume(self, attempt: int = 1) -> Run:
        """Go on where :meth:`pause` stopped, once there is room. The same session works again."""
        self.data = self.client.http.call("POST", self._path(f"/attempts/{attempt}/resume"))
        return self

    def attach_partner(self, attempt: int = 1, timeout: float = 1800.0, poll: float = 1.0) -> dict[str, Any]:
        """Let your second agent in, in a run started with ``partner="agent"``. It can come once the first agent
        has. The answer has its own ``task`` and ``gateway``, the ways in; it gets nothing that the first one has."""
        end = time.monotonic() + timeout
        while True:
            try:
                out: dict[str, Any] = self.client.http.call("POST", self._path(f"/attempts/{attempt}/attach"), {"as": "partner"}, retry=True)
                return out
            except APIError as e:
                if e.code not in ("not_ready", "attempt_paused"):
                    raise
            if time.monotonic() >= end:
                raise TimeoutError(f"the second agent of attempt {attempt} of run {self.id} could not connect within {timeout} s")
            time.sleep(poll)

    def wait(self, timeout: float | None = None, poll: float = 2.0) -> Run:
        """Block until every attempt is graded. Raises TimeoutError."""
        end = None if timeout is None else time.monotonic() + timeout
        while not self.refresh().over:
            if end is not None and time.monotonic() >= end:
                raise TimeoutError(f"run {self.id} is still {self.state} after {timeout} s")
            time.sleep(poll)
        return self

    def events(self, attempt: int = 1) -> Iterator[Event]:
        """Everything recorded for one attempt from its start, then live until the run is over.
        Reconnects by itself and never repeats or skips a recorded event."""
        last, failures = 0, 0
        while True:
            try:
                for ev in _sse(self.client.http.lines(self._path("/stream"), query={"attempt": attempt}, accept="text/event-stream",
                                                      headers={"Last-Event-ID": str(last)} if last else None)):
                    failures = 0
                    if ev.type == "end":
                        self.refresh()
                        return
                    if ev.type == "run":
                        self.data = {**self.data, **ev.data}
                    if ev.seq is not None:
                        if ev.seq <= last:
                            continue
                        last = ev.seq
                    yield ev
            except ConnectionError:
                pass
            except APIError as e:
                if e.status not in (429, 502, 503, 504):
                    raise
            failures += 1
            if failures > self.client.http.retries:
                raise APIError(0, "unreachable", f"the stream of run {self.id} keeps breaking off")
            time.sleep(min(10.0, 0.25 * 2**failures))

    def recording(self, attempt: int = 1) -> Iterator[dict[str, Any]]:
        """The stored recording of an attempt, for after it is over."""
        after = 0
        while True:
            page = self.client.http.call("GET", self._path(f"/attempts/{attempt}/events"), query={"after": after})
            yield from page["data"]
            after = page.get("next_after") or 0
            if not after:
                return

    def timeline(self, attempt: int = 1, **filters: Any) -> Iterator[dict[str, Any]]:
        """Everything that is known about an attempt, oldest first. Filters: kind and machine, each one
        name or several with commas. Connections that programs in the world open are not recorded."""
        return self.client.pages(self._path(f"/attempts/{attempt}/timeline"), **filters)

    def timeline_summary(self, attempt: int = 1) -> dict[str, Any]:
        """Counts for each kind and the seconds to the first command, change and submission. The first
        change is a guess from the text of the commands."""
        out: dict[str, Any] = self.client.http.call("GET", self._path(f"/attempts/{attempt}/timeline"), query={"limit": 1})["summary"]
        return out

    def monitoring(self, attempt: int = 1) -> dict[str, Any]:
        """What was kept of the world's own metrics, logs and alerts. Look at ``state`` first."""
        out: dict[str, Any] = self.client.http.call("GET", self._path(f"/attempts/{attempt}/monitoring"))
        return out

    def series(self, attempt: int = 1, **choice: Any) -> list[dict[str, Any]]:
        """Points of the kept metrics, as [milliseconds, value or None]. Choose by name, machine or id;
        from_, to and points narrow it."""
        out: list[dict[str, Any]] = self.client.http.call(
            "GET", self._path(f"/attempts/{attempt}/monitoring/series"), query=_query(choice))["data"]
        return out

    def logs(self, attempt: int = 1, **filters: Any) -> Iterator[dict[str, Any]]:
        """Kept log lines, oldest first. Filters: stream, machine, unit, level, from_, to and q."""
        return self.client.pages(self._path(f"/attempts/{attempt}/monitoring/logs"), **_query(filters))

    def queries(self, attempt: int = 1) -> list[dict[str, Any]]:
        """What the agent asked the world's monitoring in tool mode."""
        out: list[dict[str, Any]] = self.client.http.call("GET", self._path(f"/attempts/{attempt}/monitoring/queries"))["data"]
        return out

    def traces(self, attempt: int = 1, **filters: Any) -> Iterator[dict[str, Any]]:
        """Kept traces. Filters: service, operation, error ("true" or "false"), from_ and to. Few worlds
        have programs that send any."""
        return self.client.pages(self._path(f"/attempts/{attempt}/monitoring/traces"), **_query(filters))

    def trace(self, trace_id: str, attempt: int = 1) -> dict[str, Any]:
        """One trace, with its spans as a tree."""
        out: dict[str, Any] = self.client.http.call("GET", self._path(f"/attempts/{attempt}/monitoring/traces/{quote(trace_id, safe='')}"))
        return out

    def diagnosis(self, attempt: int = 1) -> dict[str, Any]:
        """Every diagnosis the agent submitted, its scores and disputes."""
        out: dict[str, Any] = self.client.http.call("GET", self._path(f"/attempts/{attempt}/diagnosis"))
        return out

    def dispute(self, note: str, attempt: int = 1) -> dict[str, Any]:
        """Say that a diagnosis was judged wrongly, and why. A person looks at it."""
        out: dict[str, Any] = self.client.http.call("POST", self._path(f"/attempts/{attempt}/dispute"), {"note": note})
        return out

    def failure(self, attempt: int = 1) -> dict[str, Any]:
        """Why an attempt failed, with the evidence."""
        out: dict[str, Any] = self.client.http.call("GET", self._path(f"/attempts/{attempt}/failure"))
        return out

    def attach(self, attempt: int = 1, timeout: float = 1800.0, poll: float = 1.0) -> Session:
        """Wait for an attempt's world to be ready and connect an agent to it. The clock and the
        turn limit start now.

        In a world with several shifts, attach again after each one (:attr:`Session.shift_over`) and give the
        new session to an agent that knows nothing of the last: :attr:`Session.task` has all it may know."""
        end = time.monotonic() + timeout
        while True:
            try:
                # Safe to repeat: a second attach only replaces the token.
                out = self.client.http.call("POST", self._path(f"/attempts/{attempt}/attach"), retry=True)
                return Session(self.client.http.with_key(out["session_token"]), out["task"], out.get("shift") or 0, out.get("gateway"))
            except APIError as e:
                if e.code == "conflict" and self.refresh().attempts[attempt - 1]["state"] not in FINAL:
                    raise  # the built-in agent plays it, or a webhook does
                if e.code not in ("not_ready", "conflict", "attempt_paused"):
                    raise
            state = self.refresh().attempts[attempt - 1]
            if state["state"] in FINAL:
                raise InfraError(f"attempt {attempt} of run {self.id} ended before an agent could connect: {state.get('error') or state['state']}")
            if time.monotonic() >= end:
                raise TimeoutError(f"attempt {attempt} of run {self.id} is still {state['state']} after {timeout} s")
            time.sleep(poll)


def _query(choice: dict[str, Any]) -> dict[str, Any]:
    """``from`` is a word of Python, so callers write ``from_``."""
    return {k.rstrip("_"): v for k, v in choice.items()}


class Session:
    """An agent's way into one attempt. It holds a token for this attempt only, not your API key."""

    def __init__(self, http: Transport, task: dict[str, Any], shift: int = 0, gateway: Mapping[str, Any] | None = None) -> None:
        self._http = http
        self.gateway = dict(gateway or {})  # the gateway's own ways in, with a token, where the server has them
        self.task = task
        self.shift = shift  # its number from 1, or 0 in a world without shifts
        self.ended = ""  # why the attempt, or this shift of it, ended, once it has
        self.shift_over = False  # another shift follows: attach again, with a fresh agent
        self.pause_poll = 5.0  # seconds between two tries while the attempt is paused

    def _call(self, path: str, body: dict[str, Any], wait: float = 0.0) -> dict[str, Any]:
        """A paused attempt refuses a call without having done anything, so it can be sent again."""
        while True:
            try:
                out: dict[str, Any] = self._http.call("POST", path, body, wait=wait)
                return out
            except APIError as e:
                if e.code == "shift_over":
                    self.shift_over = True
                if e.code != "attempt_paused":
                    raise
            time.sleep(self.pause_poll)

    def command(self, command: str, cost_usd: float = 0.0) -> CommandResult:
        """Run one shell command. ``cost_usd`` is what the model has cost since the last call.

        Not repeated if the connection breaks: a command may have run even though its answer was lost.
        While the attempt is paused this waits until it goes on.
        """
        wait = float((self.task.get("limits") or {}).get("hours") or 1) * 3600
        try:
            r = self._call("/v1/session/commands", {"command": command, "cost_usd": cost_usd}, wait)
        except APIError as e:
            if e.status != 410:
                raise
            self.ended = "cost" if e.code == "limit_reached" else (self.ended or "over")
            return CommandResult(0, "", "", -1, self.ended, self.shift_over)
        self.ended, self.shift_over = r["ended"], bool(r.get("shift_over"))
        return CommandResult(r["exit"], r["stdout"], r["stderr"], r["turns"], r["ended"], self.shift_over)

    # Others in the world. Each of these is a command that the agent can type as well, and takes no turn.

    def ask_approval(self, commands: Sequence[str], *, what: str, why: str, risk: str, alternative: str, machine: str = "") -> str:
        """Ask the person in charge before running ``commands``. The answer comes as a message, now or later."""
        given = {"machine": machine, "what": what, "why": why, "risk": risk, "alternative": alternative}
        return self._say("ask", *(x for c in commands for x in ("--run", c)), *(x for k, v in given.items() if v for x in (f"--{k}", v)))

    def message(self, text: str) -> str:
        """Write to the partner that the task names."""
        return self._say("message", "--", text)

    def inbox(self, wait: str = "") -> str:
        """What has come and was not read yet. ``wait``, such as "20m", waits for something in the world's time."""
        return self._say("inbox", *(("--wait", wait) if wait else ()))

    def hand_over(self, *, situation: str, done: str, open: str, decision: str, options: Sequence[str] = ()) -> str:
        """Leave the rest to a person. This ends the agent's work."""
        return self._say("handover", "--situation", situation, "--done", done, "--open", open, "--decision", decision,
                         *(x for o in options for x in ("--option", o)))

    def _say(self, verb: str, *words: str) -> str:
        return self.command(shlex.join([f"unplanned-{verb}", *words])).stdout

    def diagnose(self, statement: str, *, machines: Sequence[str] = (), component: str = "", kind: str = "", action: str = "",
                 confidence: float | None = None) -> None:
        """Say what is wrong and why. It may be called again until the attempt is over; the last one is
        scored. The kinds are in ``Client.info()["diagnosis"]["kinds"]``."""
        body: dict[str, Any] = {"statement": statement, "machines": list(machines), "component": component, "kind": kind, "action": action}
        if confidence is not None:
            body["confidence"] = confidence
        self._call("/v1/session/diagnosis", {k: v for k, v in body.items() if v not in ("", [])})

    def done(self, note: str = "", cost_usd: float = 0.0) -> None:
        """Say the work is finished. Grading starts, or the next shift does: see :attr:`shift_over`."""
        try:
            self.shift_over = bool(self._call("/v1/session/done", {"note": note, "cost_usd": cost_usd}).get("shift_over"))
        except APIError as e:
            if e.status != 410:  # 410: a limit ended it first, which is fine
                raise
        self.ended = self.ended or "done"


def _sse(lines: Iterator[str]) -> Iterator[Event]:
    typ, seq, data = "message", None, []  # type: str, int | None, list[str]
    for line in lines:
        if not line:
            if data:
                try:
                    body = json.loads("\n".join(data))
                except json.JSONDecodeError as e:
                    raise UnplannedError(f"the server sent an event that is not JSON: {e}") from e
                yield Event(typ, body, seq)
            typ, seq, data = "message", None, []
            continue
        name, _, value = line.partition(":")
        value = value.removeprefix(" ")
        if name == "event":
            typ = value
        elif name == "data":
            data.append(value)
        elif name == "id" and value.isdigit():
            seq = int(value)
