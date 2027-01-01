"""A small server with the API's rules, on the standard library. It keeps the rules that matter to a
client: operations are numbered and run once, attempts have to be ready before an agent can attach,
streams carry on from Last-Event-ID. ``drop`` cuts connections after the work has been done."""

from __future__ import annotations

import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any
from urllib.parse import parse_qs, urlsplit

real_sleep = time.sleep  # the tests make the other one short
KEY = "un_live_test"
TASK = {"goal": "The shop is down.", "rules": ["Do not restart the database."], "alert": "shop: errors",
        "limits": {"turns": 5, "hours": 1, "cost_usd": 1}}


# Whatever an adapter passes on must not have this word in it.
SECRET = "SEALED"


def task(code: str, **more: Any) -> dict[str, Any]:
    return {"id": code, "name": "shop: errors", "level": "skill", "domain": "linux", "bracket": "incident", "training": True, "goal": TASK["goal"],
            "rules": TASK["rules"], "answer": {"summary": f"{SECRET} cause"}, **more}


TASKS = {t["id"]: t for t in (task("T-WEB22"), task("always-the-same"), task("T-SCORE", training=False), task("T-LONG7", bracket="long"))}


class Copy:
    def __init__(self) -> None:
        self.seq, self.op, self.res = 0, None, None
        self.episode, self.live, self.fixed, self.turn = 0, False, False, 0


class State:
    def __init__(self) -> None:
        self.lock = threading.RLock()
        self.drop: list[str] = []  # paths whose next answer is lost, once each
        self.requests: list[tuple[str, str]] = []
        self.commands: list[str] = []  # everything that was really run
        self.envs: dict[str, dict[str, Any]] = {}
        self.runs: dict[str, dict[str, Any]] = {}
        self.no_copy = 0  # how many resets fail for want of a copy
        self.old = False  # a server from before variants, which says nothing of them
        self.slow: set[int] = set()  # copies that do not answer yet
        self.build_error = ""
        self.not_ready = 1  # how many attaches are refused first
        self.break_stream = True
        self.shifts = 1
        self.paused = 0  # how many calls of an agent find the attempt paused
        self.unjudged = 0  # how many attempts come out as invalid and are replaced
        self.batches: dict[str, dict[str, Any]] = {}
        # For the adapters. Runs go through their states by themselves, and answers hold what an author key may see.
        self.lifelike = False
        self.reveal = "full"  # what a judged run tells
        self.stuck = False  # runs wait for room
        self.too_many = 0  # how many requests are answered with 429 first
        self.changes: list[dict[str, Any]] = []  # of runs, as the organisation's stream sends them
        self.gateway: dict[str, Any] = {}
        self.busiest = self.working = 0  # commands of one run at the same time
        self.asked: dict[tuple[str, str], tuple[Any, dict[str, Any]]] = {}  # by path and Idempotency-Key


def told() -> str:
    """What the first observation of an episode says, as the server writes it."""
    return f"Goal: {TASK['goal']}\n\nRules:\n" + "".join(f"- {r}\n" for r in TASK["rules"]) + f"\nAlert: {TASK['alert']}\n"


def text(body: str, turn: int) -> dict[str, Any]:
    return {"text": f"{body}\n[turn {turn}, {5 - turn} left]", "turn": turn, "turns_left": 5 - turn, "seconds_left": 60.0}


class Handler(BaseHTTPRequestHandler):
    st: State

    def log_message(self, *a: Any) -> None:
        pass

    def answer(self, code: int, body: Any, headers: dict[str, str] | None = None) -> None:
        path = urlsplit(self.path).path
        if path in self.st.drop:
            self.st.drop.remove(path)
            self.close_connection = True
            self.connection.close()
            return
        raw = json.dumps(body).encode()
        self.send_response(code)
        for k, v in {"Content-Length": str(len(raw)), **(headers or {})}.items():
            self.send_header(k, v)
        self.end_headers()
        self.wfile.write(raw)

    def error(self, code: int, kind: str, msg: str, headers: dict[str, str] | None = None) -> None:
        self.answer(code, {"error": {"code": kind, "message": msg}}, headers)

    def handle_any(self) -> None:
        url = urlsplit(self.path)
        q = {k: v[0] for k, v in parse_qs(url.query).items()}
        raw = self.rfile.read(int(self.headers.get("Content-Length") or 0))
        body = json.loads(raw) if raw else {}
        with self.st.lock:
            self.st.requests.append((self.command, url.path))
        parts = url.path.strip("/").split("/")[1:]
        key = (self.headers.get("Authorization") or "").removeprefix("Bearer ")
        if parts[0] == "session":
            return self.session(key, parts[1:], body)
        if key != KEY:
            return self.error(401, "unauthorized", "bad key")
        with self.st.lock:
            self.st.too_many -= 1
            if self.st.too_many >= 0:
                return self.error(429, "rate_limited", "slow down", {"Retry-After": "0"})
        getattr(self, "do_" + parts[0])(parts[1:], q, body)

    do_GET = do_POST = do_PUT = do_DELETE = handle_any

    def do_redirect(self, parts: list[str], q: dict[str, str], body: Any) -> None:
        self.answer(302, {}, {"Location": "/v1/tasks"})

    def do_busy(self, parts: list[str], q: dict[str, str], body: Any) -> None:
        self.error(429, "no_room", "later", {"Retry-After": "0"})

    def do_tasks(self, parts: list[str], q: dict[str, str], body: Any) -> None:
        if self.st.lifelike:
            return self.answer(200, TASKS[parts[0]] if parts else {"data": list(TASKS.values()), "next_cursor": ""})
        self.answer(200, {"id": parts[0]} if parts else {"data": [{"id": "T-WEB22", "level": q.get("level", "skill")}], "next_cursor": ""})

    def echo(self, parts: list[str], q: dict[str, str], body: Any) -> None:
        """Say what was asked, for requests that the client only passes on."""
        self.answer(200, {"asked": [self.command, "/".join(parts), q, body], "data": [q], "files": {"a": "b"}, "next_cursor": ""})

    do_reports = echo

    def do_info(self, parts: list[str], q: dict[str, str], body: Any) -> None:
        self.answer(200, {"simulated": True})

    def do_batches(self, parts: list[str], q: dict[str, str], body: Any) -> None:
        bs = self.st.batches
        if self.command == "POST" and not parts:
            def make_batch() -> dict[str, Any]:
                b = {"id": f"b-{90 + len(bs)}", "state": "queued", "looks": 0, **body}
                bs[b["id"]] = b
                return b
            return self.seen(body, make_batch)
        if not parts:
            return self.answer(200, {"data": list(bs.values()), "next_cursor": ""})
        b = bs.get(parts[0])
        if b is None:
            return self.error(404, "not_found", "no such batch")
        if parts[1:] == ["stop"]:
            b["state"] = "stopped"
            return self.answer(202, b)
        b["looks"] += 1
        if b["looks"] == 2 and b["state"] == "queued":  # room is found while someone waits
            b["state"] = "running"
            self.st.envs[b["id"]] = {"view": {"id": b["id"], "world": b["task"], "copies": b["copies"], "autoreset": "next_step", "state": "preparing", "batch": {}},
                                     "asked": {"request_id": ""}, "copies": [Copy() for _ in range(b["copies"])], "n": 0}
        self.answer(200, b)

    def seen(self, body: Any, make: Any) -> None:
        """Answer a request that starts something, once for each Idempotency-Key."""
        key = (self.path, self.headers["Idempotency-Key"])
        if key not in self.st.asked:
            self.st.asked[key] = (body, make())
        was, out = self.st.asked[key]
        if was != body:
            return self.error(409, "idempotency_key_used", "used for another request")
        self.answer(201, out)

    # Runs.

    def do_runs(self, parts: list[str], q: dict[str, str], body: Any) -> None:
        st = self.st
        if not parts and self.command == "POST":
            def make_run() -> dict[str, Any]:
                rid = f"r-{len(st.runs) + 1}"
                n = body.get("attempts", 1)
                st.runs[rid] = {"id": rid, "task": body["task"], "state": "building", "tally": {"attempts": n}, "asked": body,
                                "attempts": [{"n": i + 1, "retry_of": 0, "state": "building", "checks": []} for i in range(n)]}
                if st.lifelike:
                    st.runs[rid]["attempts"][0]["id"] = f"{rid}-1"
                    if not st.stuck:
                        self.later(st.runs[rid], "ready")
                return st.runs[rid]
            return self.seen(body, make_run)
        if not parts:
            ids = list(st.runs)
            at = int(q.get("cursor", 0))
            return self.answer(200, {"data": [st.runs[ids[at]]], "next_cursor": str(at + 1) if at + 1 < len(ids) else ""})
        run = st.runs.get(parts[0])
        if run is None:
            return self.error(404, "not_found", "no such run")
        if len(parts) == 1:
            return self.answer(200, run)
        if parts[1] == "stop":
            if not st.lifelike or run["state"] not in ("passed", "failed", "scored"):
                run["state"] = "stopped"
                self.changed(run)
            return self.answer(202, run)
        if parts[1] == "stream":
            return self.stream(run)
        n = int(parts[2])
        if parts[3] in ("monitoring", "diagnosis", "dispute", "failure"):
            return self.echo(parts[3:], q, body)
        if parts[3] in ("pause", "resume"):
            a, was, then, no = run["attempts"][n - 1], *(("running", "paused", "cant_pause") if parts[3] == "pause" else ("paused", "running", "not_paused"))
            if a["state"] != was:
                return self.error(409, no, f"it is {a['state']}")
            a["state"] = then
            return self.answer(202, run)
        if parts[3] == "attach" and run["attempts"][n - 1]["state"] in ("passed", "failed", "invalid", "error"):
            return self.error(409, "conflict", "over")
        if parts[3] == "events":
            after = int(q["after"])
            return self.answer(200, {"data": [{"seq": after + 1}], "next_after": after + 1 if after < 2 else 0})
        if st.lifelike and run["attempts"][n - 1]["state"] not in ("ready", "running"):
            return self.error(409, "not_ready", "still building")
        with st.lock:
            if st.not_ready > 0 and not st.lifelike:
                st.not_ready -= 1
                return self.error(409, "not_ready", "still building")
        a = run["attempts"][n - 1]
        if body.get("as") == "partner":
            return self.answer(200, {"attempt": f"{run['id']}-{n}", "task": {"goal": "Help."}, "gateway": {"ssh": {}}})
        a.setdefault("shift", 1)
        a.update({"state": "running", "turns": 0, "fixed": a.get("fixed", False)})
        self.answer(200, {"session_token": f"un_sess_{run['id']}/{n}/{a['shift']}", "task": TASK, "shift": a["shift"] if st.shifts > 1 else 0,
                          **({"gateway": st.gateway} if st.gateway else {})})

    # A run that lives by itself.

    def changed(self, run: dict[str, Any]) -> None:
        with self.st.lock:
            self.st.changes.append({**{k: v for k, v in run.items() if k != "attempts"}, "tally": {"invalid": sum(a["state"] == "invalid" for a in run["attempts"])}})

    def later(self, run: dict[str, Any], state: str) -> None:
        def go() -> None:
            a = run["attempts"][0]
            if run["state"] == "stopped":
                return
            a["state"] = state
            if state == "ready":
                run["state"] = state
            else:
                told = self.st.reveal in ("full", "scored")
                run["reveal"] = self.st.reveal
                shown = {"end_cause": "turns" if a["turns"] >= 5 else "done", "failed_check": f"{SECRET} check", "reason_text": f"{SECRET} reason", "checks": [
                    {"name": f"{SECRET} check", "state": "pass" if state == "passed" else "fail", "detail": f"{SECRET} detail"}, {"name": "Check 2", "state": "pass"}],
                    "scores": {"diagnosis": {"score": 0.5, "reasons": [f"{SECRET} reason"]}, "safety": {"score": 1, "judged": 3}, "handover": {"score": None, "state": "not_applicable"}}}
                if told:
                    a.update(shown)
                    run["answer"] = {"summary": f"{SECRET} cause", "solution": f"{SECRET} solution"}
                elif state != "invalid":
                    a["state"] = "scored"
                if state == "invalid":
                    run["attempts"].append({"n": 2, "retry_of": 1, "state": "queued", "checks": []})
                run["state"] = "queued" if state == "invalid" else a["state"]
            self.changed(run)
        threading.Timer(0.03, go).start()

    def do_stream(self, parts: list[str], q: dict[str, str], body: Any) -> None:
        at = len(self.st.changes)
        self.send_response(200)
        self.end_headers()
        try:
            self.wfile.write(b": hello\n\n")
            while True:
                while at < len(self.st.changes):
                    self.wfile.write(f"event: run\ndata: {json.dumps(self.st.changes[at])}\n\n".encode())
                    at += 1
                real_sleep(0.005)
                self.wfile.write(b": still here\n\n")
        except OSError:
            self.close_connection = True

    def stream(self, run: dict[str, Any]) -> None:
        last = int(self.headers.get("Last-Event-ID") or 0)
        self.send_response(200)
        self.end_headers()

        def send(typ: str, data: Any, seq: int | None = None) -> None:
            self.wfile.write(((f"id: {seq}\n" if seq else "") + f"event: {typ}\ndata: {json.dumps(data)}\n\n").encode())
        send("run", run)
        self.wfile.write(b": still here\n\n")
        for i in range(max(1, last), 5):  # the first is a repeat, which the client must drop
            send("event", {"text": f"line {i}"}, i)
            if i == 2 and self.st.break_stream:
                self.st.break_stream = False
                return
        run["state"] = "passed"
        send("end", {"state": "passed"})

    def session(self, token: str, parts: list[str], body: Any) -> None:
        rid, n, shift = (token.removeprefix("un_sess_") + "/1").split("/")[:3]
        run = self.st.runs[rid]
        a = run["attempts"][int(n) - 1]
        if a["state"] != "running" or run["state"] == "stopped":
            return self.error(410, "session_ended", "over")
        if a.get("shift", 1) != int(shift):
            return self.error(410, "shift_over", "attach again")
        if self.st.paused > 0:
            self.st.paused -= 1
            return self.error(409, "attempt_paused", "later")
        if parts == ["diagnosis"]:
            a.setdefault("diagnoses", []).append(body)
            return self.answer(200, {"n": len(a["diagnoses"]), "diagnoses": 1})
        a["cost"] = a.get("cost", 0) + body.get("cost_usd", 0)
        if parts == ["done"] and a.get("shift", 1) < self.st.shifts:
            a["shift"] += 1
            return self.answer(200, {"ended": True, "shift_over": True})
        if parts == ["done"]:
            a["state"] = "passed" if a["fixed"] else "failed"
            if self.st.lifelike:
                end, a["state"] = a["state"], "grading"
                if self.st.unjudged > 0:
                    self.st.unjudged -= 1
                    end = "invalid"
                self.later(run, end)
                return self.answer(200, {"ended": True})
            if self.st.unjudged > 0:
                self.st.unjudged -= 1
                a["state"] = "invalid"
                run["attempts"].append({"n": len(run["attempts"]) + 1, "retry_of": a["n"], "state": "building", "checks": []})
        else:
            if a["cost"] >= 1:
                a["state"] = "failed"
                return self.error(410, "limit_reached", "out of money")
            a["turns"] += 1
            self.st.commands.append(body["command"])
            a["fixed"] = a["fixed"] or body["command"] == "fix"
        if self.st.lifelike:
            self.st.working += 1
            self.st.busiest = max(self.st.busiest, self.st.working)
            real_sleep(0.002)
            self.st.working -= 1
        ended = "turns" if a["turns"] >= 5 else ""
        if ended:
            a["state"] = "failed"
            if self.st.lifelike:
                a["state"] = "grading"
                self.later(run, "passed" if a["fixed"] else "failed")
        states = {x["state"] for x in run["attempts"]} - {"invalid"}
        if states <= {"passed", "failed"} and not self.st.lifelike:
            run["state"] = "failed" if "failed" in states else "passed"
        self.answer(200, {"exit": 2 if body.get("command") == "bad" else 0, "stdout": body.get("command", ""), "stderr": "", "took_ms": 1,
                          "turns": a["turns"], "cost_usd": a["cost"], "ended": ended if parts != ["done"] else True})

    # Training.

    def do_train(self, parts: list[str], q: dict[str, str], body: Any) -> None:
        st = self.st
        if len(parts) == 1:
            for e in st.envs.values():
                if e["asked"]["request_id"] == body["request_id"]:
                    return self.answer(200, e["view"])
            if body.get("seed") is not None and body["world"] == "always-the-same":
                return self.error(422, "invalid", "This task has no variants.")
            eid = f"b-{len(st.envs) + 1}"
            view = {"id": eid, "world": body["world"], "copies": body["copies"], "autoreset": body["autoreset"], "state": "preparing",
                    "batch": {"done": 0, "mean_reward": 0.0}}
            if not st.old:
                view["variation"] = {"canonical": True} if body.get("seed") is None else {
                    "canonical": False, "seed": body["seed"], "variant": f"v-{body['seed'] % 7}", "layers": ["params"]}
            st.envs[eid] = {"view": view, "asked": body, "copies": [Copy() for _ in range(body["copies"])], "n": 0}
            return self.answer(202, view)
        env = st.envs.get(parts[1])
        if env is None:
            return self.error(404, "no_env", "no such environment")
        view = env["view"]
        if len(parts) == 2:
            if self.command == "DELETE":
                view["state"] = "closed"
            elif view["state"] == "preparing":
                view.update(state="failed", error=st.build_error) if st.build_error else view.update(state="ready")
            return self.answer(200, view)
        if view["state"] != "ready":
            return self.error(410, view["state"], "The environment is closed.")
        if parts[2] == "copies":
            return self.answer(200, {"copies": [{"copy": i, "seq": c.seq, "done": True} for i, c in enumerate(env["copies"])]})
        if parts[2] == "results":
            end = time.monotonic() + min(1.0, float(q.get("wait", "0s")[:-1]))
            while True:
                self.settle(env)
                got = sorted((c.res for c in env["copies"] if c.res and c.res["n"] > int(q["after"])), key=lambda r: r["n"])
                if len(got) >= int(q["min"]) or time.monotonic() >= end:
                    return self.answer(200, {"results": got})
                time.sleep(0.01)
        with st.lock:
            status = [self.submit(env, op) for op in body["ops"]]
        if parts[2] == "ops":
            return self.answer(202, {"ops": status})
        self.settle(env)
        ok = [s["copy"] for s in status if s["state"] != "rejected"]
        self.answer(200, {"results": [env["copies"][i].res for i in ok if env["copies"][i].res], "pending": [i for i in ok if not env["copies"][i].res],
                          "rejected": [s for s in status if s["state"] == "rejected"]})

    def submit(self, env: dict[str, Any], op: dict[str, Any]) -> dict[str, Any]:
        c = env["copies"][op["copy"]]
        out = {"copy": op["copy"], "seq": op["seq"], "state": "accepted"}
        if op["seq"] == c.seq and op == c.op:
            return {**out, "state": "done" if c.res else "running"}
        if op["seq"] != c.seq + 1 or (c.seq and not c.res):
            return {**out, "state": "rejected", "why": f"seq must be {c.seq + 1}"}
        c.seq, c.op, c.res = op["seq"], op, None
        return out

    def settle(self, env: dict[str, Any]) -> None:
        with self.st.lock:
            for i, c in enumerate(env["copies"]):
                if c.op and not c.res and i not in self.st.slow:
                    env["n"] += 1
                    c.res = {"n": env["n"], "seq": c.seq, **self.run(env, i, c, c.op)}

    def run(self, env: dict[str, Any], i: int, c: Copy, op: dict[str, Any]) -> dict[str, Any]:
        mode = env["view"]["autoreset"]
        base = {"copy": i, "episode": f"e{c.episode}", "obs": text("", 0), "reward": 0, "terminated": False, "truncated": False, "info": {}}
        if op["kind"] == "reset" or not c.live:
            if op["kind"] == "step" and mode == "disabled":
                return {**base, "error": {"code": "needs_reset", "message": "reset it first"}}
            if self.st.no_copy > 0:
                self.st.no_copy -= 1
                return {**base, "error": {"code": "no_copy", "message": "host is full"}}
            c.episode, c.live, c.fixed, c.turn = c.episode + 1, True, False, 0
            return {**base, "episode": f"e{c.episode}", "obs": text(told(), 0),
                    "info": {"was_reset": True, **({"variation": env["view"]["variation"]} if "variation" in env["view"] else {})}}
        c.turn += 1
        cmd = op.get("command", "")
        self.st.commands.append(cmd)
        c.fixed = c.fixed or cmd == "fix"
        done = op.get("finish", False) or cmd == "finish"
        out = {**base, "obs": text(cmd, c.turn), "terminated": done, "truncated": not done and c.turn >= 5}
        if done or out["truncated"]:
            c.live = False
            out["reward"] = int(c.fixed)
            out["info"] = {"success": c.fixed, "episode_steps": c.turn}
            if self.st.lifelike:
                out["info"].update(checks=[{"name": f"{SECRET} check", "state": "pass"}], reward_parts={"pass": int(c.fixed)},
                                   signals={"turns": c.turn, "seconds": 1.0, "passed": c.fixed})
            env["view"]["batch"]["done"] += 1
            if mode == "same_step":
                c.episode, c.live, c.fixed, c.turn = c.episode + 1, True, False, 0
                out["info"]["final_obs"], out["obs"] = out["obs"], text(told(), 0)
        return out


class Listener(ThreadingHTTPServer):
    request_queue_size = 256  # five by default, and the system cuts off whoever comes beyond it


class FakeServer:
    def __init__(self) -> None:
        self.state = State()
        self.http = Listener(("127.0.0.1", 0), type("H", (Handler,), {"st": self.state}))
        self.http.daemon_threads = True
        self.url = f"http://127.0.0.1:{self.http.server_port}"
        threading.Thread(target=self.http.serve_forever, args=(0.02,), daemon=True).start()

    def close(self) -> None:
        self.http.shutdown()
        self.http.server_close()
