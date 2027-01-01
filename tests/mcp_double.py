"""A double of the gateway's MCP address, made with the official MCP package. It offers two of the read-only tools, and
two that an adapter must leave out."""

from __future__ import annotations

import contextlib
import threading
import time
from collections.abc import Iterator
from typing import Any

import uvicorn
from mcp.server.mcpserver import MCPServer

_sleep = time.sleep


@contextlib.contextmanager
def serve() -> Iterator[tuple[str, dict[str, Any]]]:
    seen: dict[str, Any] = {"queries": [], "tokens": set()}
    server = MCPServer("unplanned")

    @server.tool()
    def list_metrics() -> str:
        """Names of the metrics."""
        return "up"

    @server.tool()
    def query_metrics(query: str) -> str:
        """Ask the metrics."""
        seen["queries"].append(query)
        return "up 0"

    @server.tool()
    def run_command(command: str) -> str:
        """Run a command."""
        return ""

    @server.tool()
    def finish(note: str) -> str:
        """End the attempt."""
        return ""

    app = server.streamable_http_app()

    async def guarded(scope: Any, receive: Any, send: Any) -> None:
        if scope["type"] == "http":
            seen["tokens"].add(dict(scope["headers"]).get(b"authorization", b"").decode())
        await app(scope, receive, send)

    web = uvicorn.Server(uvicorn.Config(guarded, host="127.0.0.1", port=0, log_level="error"))
    t = threading.Thread(target=web.run, daemon=True)
    t.start()
    while not web.started:
        _sleep(0.01)
    try:
        yield f"http://127.0.0.1:{web.servers[0].sockets[0].getsockname()[1]}/mcp", seen
    finally:
        web.should_exit = True
        t.join(10)
