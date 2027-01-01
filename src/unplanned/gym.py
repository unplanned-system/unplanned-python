"""The same environments as real Gymnasium classes. Needs the extra ``gymnasium``."""

from __future__ import annotations

from typing import Any

import gymnasium
import numpy as np
from gymnasium.vector import AutoresetMode
from gymnasium.vector.utils import batch_space

from .env import Env, VectorEnv, make, make_single


class AnyText(gymnasium.spaces.Text):
    """Text of any characters. Gymnasium's own Text only allows a fixed alphabet, and command output
    has none. Sampling gives letters and digits, which are not useful commands."""

    def __init__(self, max_length: int) -> None:
        super().__init__(max_length=max_length)

    def contains(self, x: Any) -> bool:
        return isinstance(x, str) and len(x) <= self.max_length

    def __eq__(self, other: object) -> bool:
        return isinstance(other, AnyText) and other.max_length == self.max_length


OBSERVATION = AnyText(1 << 20)
ACTION = AnyText(1 << 18)


class GymVectorEnv(gymnasium.vector.VectorEnv):
    def __init__(self, env: VectorEnv) -> None:
        self.env = env
        self.num_envs = env.num_envs
        self.metadata = {"autoreset_mode": AutoresetMode({"next_step": "NextStep", "same_step": "SameStep", "disabled": "Disabled"}[env.autoreset])}
        self.single_observation_space, self.single_action_space = OBSERVATION, ACTION
        self.observation_space = batch_space(OBSERVATION, self.num_envs)
        self.action_space = batch_space(ACTION, self.num_envs)

    def reset(self, *, seed: Any = None, options: dict[str, Any] | None = None) -> tuple[Any, dict[str, Any]]:
        obs, infos = self.env.reset(seed=seed, options=options)
        return tuple(obs), _arrays(infos)

    def step(self, actions: Any) -> tuple[Any, Any, Any, Any, dict[str, Any]]:
        obs, reward, terminated, truncated, infos = self.env.step(list(actions))
        return tuple(obs), np.array(reward, np.float64), np.array(terminated, np.bool_), np.array(truncated, np.bool_), _arrays(infos)

    def close_extras(self, **kwargs: Any) -> None:
        self.env.close()


class GymEnv(gymnasium.Env):
    observation_space = OBSERVATION
    action_space = ACTION

    def __init__(self, env: Env) -> None:
        self.env = env

    def reset(self, *, seed: int | None = None, options: dict[str, Any] | None = None) -> tuple[str, dict[str, Any]]:
        super().reset(seed=seed)
        return self.env.reset(seed=seed, options=options)

    def step(self, action: str) -> tuple[str, float, bool, bool, dict[str, Any]]:
        return self.env.step(action)

    def close(self) -> None:
        self.env.close()


def _arrays(infos: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in infos.items():
        if k.startswith("_"):
            out[k] = np.array(v, np.bool_)
        else:
            out[k] = np.empty(len(v), dtype=object)
            out[k][:] = v
    return out


def make_vec(world: str, copies: int = 1, **options: Any) -> GymVectorEnv:
    return GymVectorEnv(make(world, copies, **options))


def make_env(world: str, **options: Any) -> GymEnv:
    return GymEnv(make_single(world, **options))
