"""Package environments as real Gymnasium classes. Needs the extra ``gymnasium``."""

from __future__ import annotations

from typing import Any

import gymnasium
import numpy as np
from gymnasium.vector import AutoresetMode
from gymnasium.vector.utils import batch_space

from ..gym import ACTION, OBSERVATION, _arrays
from .env import PackEnv, PackVectorEnv, make, make_single
from .package import Package


class GymPackEnv(gymnasium.Env):
    observation_space = OBSERVATION
    action_space = ACTION

    def __init__(self, env: PackEnv) -> None:
        self.env = env

    def reset(self, *, seed: int | None = None, options: dict[str, Any] | None = None) -> tuple[str, dict[str, Any]]:
        super().reset(seed=seed)
        return self.env.reset(seed=seed, options=options)

    def step(self, action: Any) -> tuple[str, float, bool, bool, dict[str, Any]]:
        return self.env.step(action)

    def close(self) -> None:
        self.env.close()


class GymPackVectorEnv(gymnasium.vector.VectorEnv):
    def __init__(self, env: PackVectorEnv) -> None:
        self.env = env
        self.num_envs = env.num_envs
        self.metadata = {"autoreset_mode": AutoresetMode.NEXT_STEP}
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


def make_env(pack: Package, **options: Any) -> GymPackEnv:
    return GymPackEnv(make_single(pack, **options))


def make_vec(pack: Package, copies: int = 1, **options: Any) -> GymPackVectorEnv:
    return GymPackVectorEnv(make(pack, copies, **options))
