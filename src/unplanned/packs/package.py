"""Reading a package from its folder, with every hash checked."""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ..errors import UnplannedError
from .reward import Limits, RewardSpec

FORMAT = "unplanned.package/1"


class PackageError(UnplannedError):
    """The folder is not a package this version can read, or a file was changed."""


@dataclass(frozen=True)
class CheckPlan:
    """What the sealed part says about one check, as far as the reward needs it."""

    number: int
    name: str
    kind: str
    rule: bool
    progress: bool
    guards_data: bool


@dataclass(frozen=True)
class Package:
    path: Path
    manifest: dict[str, Any]
    statement: dict[str, Any]
    interface: dict[str, Any]
    reward: RewardSpec
    datasheet: dict[str, Any]
    sealed: dict[str, Any] | None  # None in a preview

    @property
    def id(self) -> str:
        return str(self.manifest["package"])

    @property
    def task(self) -> str:
        return str(self.manifest["task"])

    @property
    def canary(self) -> str:
        return str(self.manifest["canary"])

    @property
    def machines(self) -> int:
        return int(self.manifest["machines"])

    @property
    def sample(self) -> bool:
        """It shows the format, and is not for training."""
        return bool(self.manifest.get("sample"))

    @property
    def limits(self) -> Limits:
        lim = self.manifest["limits"]
        return Limits(int(lim["turns"]), float(lim["seconds"]))

    @property
    def checks(self) -> list[CheckPlan] | None:
        """Never show these to the agent: their names describe the repair."""
        if self.sealed is None:
            return None
        return [CheckPlan(c["number"], c["name"], c["kind"], c["rule"], c["progress"],
                          any(c["params"].get(k) is not None for k in ("max_lost", "max_duplicates"))) for c in self.sealed["checks"] or []]


def load(folder: str | os.PathLike[str]) -> Package:
    """Read a preview or a delivery. Raises :class:`PackageError` when a file does not match the
    manifest, or the sealed part is not the one the preview promised."""
    path = Path(folder)
    docs: dict[str, Any] = {}
    try:
        manifest = json.loads((path / "manifest.json").read_bytes())
        if manifest.get("format") != FORMAT:
            raise PackageError(f"{path} has the format {manifest.get('format')!r}; this version reads {FORMAT!r}")
        for name, want in manifest["files"].items():
            if Path(name).name != name:
                raise PackageError(f"the manifest names a file outside the folder: {name}")
            raw = (path / name).read_bytes()
            if hashlib.sha256(raw).hexdigest() != want:
                raise PackageError(f"{path / name} is not the file the manifest was made for")
            if name.endswith(".json"):
                docs[name] = json.loads(raw)
        sealed = None
        if "sealed.json" in docs:
            s = docs["sealed.json"]
            if hashlib.sha256((s["salt"] + s["content"]).encode()).hexdigest() != manifest["sealed_sha256"]:
                raise PackageError("the sealed part is not the one the preview promised")
            sealed = json.loads(s["content"])
        return Package(path, manifest, docs["statement.json"], docs["interface.json"], RewardSpec.from_json(docs["reward.json"]), docs["datasheet.json"], sealed)
    except (OSError, KeyError, TypeError, AttributeError, ValueError) as e:
        raise PackageError(f"{path} is not a complete package: {type(e).__name__}: {e}") from e
