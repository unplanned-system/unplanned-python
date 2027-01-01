"""A small JSON client on the standard library, so that installing the package installs nothing else."""

from __future__ import annotations

import http.client
import json
import os
import random
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Iterator, Mapping
from typing import Any

from .errors import APIError

DEFAULT_URL = "https://api.unplanned.systems"
RETRY_STATUS = {429, 502, 503, 504}
_NETWORK = (urllib.error.URLError, http.client.HTTPException, ConnectionError, TimeoutError)


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    """urllib would send the key along to wherever a redirect points."""

    def redirect_request(self, *args: Any, **kwargs: Any) -> None:
        return None


class Transport:
    def __init__(self, api_key: str | None, base_url: str | None, *, timeout: float = 30.0, retries: int = 6,
                 insecure: bool = False) -> None:
        api_key = api_key or os.environ.get("UNPLANNED_API_KEY")
        base_url = base_url or os.environ.get("UNPLANNED_BASE_URL") or DEFAULT_URL
        if not api_key:
            raise ValueError("no API key: pass api_key or set UNPLANNED_API_KEY")
        url = urllib.parse.urlsplit(base_url)
        if url.scheme not in ("http", "https") or not url.hostname:
            raise ValueError(f"base_url must start with http:// or https://, got {base_url!r}")
        if url.scheme == "http" and not insecure and url.hostname not in ("localhost", "127.0.0.1", "::1"):
            raise ValueError("base_url is not https, so the API key could be read on the way; pass insecure=True to allow it")
        self._key = api_key
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self.retries = retries
        self._opener = urllib.request.build_opener(_NoRedirect)

    def with_key(self, key: str) -> Transport:
        """The same server with another key, such as a session token."""
        return Transport(key, self.base_url, timeout=self.timeout, retries=self.retries, insecure=True)

    def _open(self, method: str, path: str, body: Any, query: Mapping[str, Any] | None,
              headers: Mapping[str, str] | None, timeout: float) -> Any:
        params = {k: v for k, v in (query or {}).items() if v is not None}
        url = self.base_url + path + ("?" + urllib.parse.urlencode(params) if params else "")
        data = None if body is None else json.dumps(body).encode()
        req = urllib.request.Request(url, data=data, method=method, headers={
            "Authorization": f"Bearer {self._key}", "Accept": "application/json", **(headers or {})})
        if data is not None:
            req.add_header("Content-Type", "application/json")
        try:
            return self._opener.open(req, timeout=timeout)
        except urllib.error.HTTPError as e:
            with e:
                raise _api_error(e) from None

    def call(self, method: str, path: str, body: Any = None, *, query: Mapping[str, Any] | None = None,
             retry: bool | None = None, wait: float = 0.0, headers: Mapping[str, str] | None = None) -> Any:
        """Send one request and return its JSON.

        ``retry`` must only be true if sending the request twice does no harm; the default is GET only.
        ``wait`` is how long the server may take on purpose, on top of the normal timeout.
        """
        retry = method == "GET" if retry is None else retry
        attempt = 0
        while True:
            pause = min(10.0, 0.25 * 2**attempt) * random.uniform(0.5, 1.0)
            try:
                with self._open(method, path, body, query, headers, self.timeout + wait) as res:
                    return json.loads(res.read())
            except APIError as e:
                if not retry or e.status not in RETRY_STATUS or attempt >= self.retries:
                    raise
                pause = max(pause, getattr(e, "retry_after", 0.0))
            except (*_NETWORK, json.JSONDecodeError) as e:
                # A cut-off body counts too: the request may have been carried out.
                if not retry or attempt >= self.retries:
                    raise APIError(0, "unreachable", f"{method} {path}: no answer from {self.base_url}: {e}") from e
            attempt += 1
            time.sleep(pause)

    def lines(self, path: str, *, query: Mapping[str, Any] | None = None, headers: Mapping[str, str] | None = None,
              accept: str, quiet: float = 45.0) -> Iterator[str]:
        """Yield the lines of a stream until it ends. Raises ConnectionError if it breaks off or
        falls silent for ``quiet`` seconds; the server sends something every 15."""
        try:
            with self._open("GET", path, None, query, {**(headers or {}), "Accept": accept}, quiet) as res:
                for raw in res:
                    yield raw.decode("utf-8", "replace").rstrip("\r\n")
        except _NETWORK as e:
            raise ConnectionError(str(e)) from e


def _api_error(e: urllib.error.HTTPError) -> APIError:
    try:
        body = json.loads(e.read())
    except Exception:
        body = {}
    err = body.get("error") if isinstance(body, dict) else None
    if not isinstance(err, dict):
        err = {"message": str(err or e.reason)}
    out = APIError(e.code, str(err.get("code", "http_error")), str(err.get("message", e.reason)))
    try:
        out.retry_after = min(60.0, float(e.headers.get("Retry-After", 0)))  # type: ignore[attr-defined]
    except ValueError:
        pass
    return out
