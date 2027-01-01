"""From the async tools into the blocking core, on asyncio and on trio. Every tool we adapt to brings ``anyio``."""

from __future__ import annotations

import threading
from collections.abc import Callable
from typing import Any, TypeVar

import anyio
import anyio.to_thread

T = TypeVar("T")
_limits = threading.local()

AT_ONCE = 2048  # a waiting episode holds a thread, and waiting is most of what it does


def _limit(name: str, size: int) -> Any:
    # A limiter belongs to one event loop, and the usual one of 40 threads would hold up all but 40 episodes.
    from anyio.lowlevel import current_token

    found = getattr(_limits, name, None)
    token = current_token()
    if found is None or found[0] != token:
        found = (token, anyio.CapacityLimiter(size))
        setattr(_limits, name, found)
    return found[1]


async def blocking(fn: Callable[..., T], *args: Any) -> T:
    """Run ``fn`` in a thread. When the caller is cancelled it returns at once; the episode's ``close`` then ends the thread."""
    return await anyio.to_thread.run_sync(lambda: fn(*args), abandon_on_cancel=True, limiter=_limit("work", AT_ONCE))


async def cleanup(fn: Callable[[], None]) -> None:
    """Run ``fn`` to its end even if the caller is being cancelled, with threads of its own so that it never waits for the others."""
    with anyio.CancelScope(shield=True):
        await anyio.to_thread.run_sync(fn, limiter=_limit("cleanup", 64))


async def begin(episode: Any) -> Any:
    """Open an episode, and close it if that fails or is cancelled."""
    try:
        return await blocking(episode.open)
    except BaseException:
        await cleanup(episode.close)
        raise
