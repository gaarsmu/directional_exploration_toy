from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch


class GridworldVectorEnv:
    """Small synchronous vector adapter for tabular gym_gridworlds environments."""

    def __init__(
        self,
        env_id: str,
        n_envs: int = 16,
        device: str | torch.device = "cpu",
        seed: int | None = None,
        gym_gridworlds_path: str | Path | None = "/scratch/work/mustafa3/gym_gridworlds",
        max_episode_steps: int | None = None,
        observation_type: str = "one_hot",
        env_kwargs: dict[str, Any] | None = None,
    ) -> None:
        if n_envs <= 0:
            raise ValueError("n_envs must be positive.")
        if gym_gridworlds_path is not None:
            candidate = Path(gym_gridworlds_path)
            if candidate.exists():
                sys.path.insert(0, str(candidate))

        import gym_gridworlds  # noqa: F401  # registers environments
        import gymnasium as gym
        from gymnasium.spaces import Discrete

        self.env_id = env_id
        self.n_envs = n_envs
        self.device = torch.device(device)
        if observation_type not in ("one_hot", "bev", "state", "coord"):
            raise ValueError("observation_type must be 'one_hot', 'bev', 'state', or 'coord'.")
        self.observation_type = observation_type
        self.env_kwargs = dict(env_kwargs or {})
        if max_episode_steps is not None:
            self.env_kwargs["max_episode_steps"] = max_episode_steps
        if observation_type == "bev":
            self.env_kwargs["observation_type"] = "bev"
        else:
            self.env_kwargs["observation_type"] = "state"

        self.envs = [gym.make(env_id, **self.env_kwargs) for _ in range(n_envs)]
        if not isinstance(self.envs[0].action_space, Discrete):
            raise ValueError("GridworldVectorEnv expects Discrete actions.")

        self.n_states = int(np.prod(self.envs[0].unwrapped.grid.shape))
        self.num_actions = int(self.envs[0].action_space.n)
        self.grid_shape = tuple(self.envs[0].unwrapped.grid.shape)
        if observation_type == "one_hot":
            self.observation_shape = (self.n_states,)
        elif observation_type == "coord":
            self.observation_shape = (2,)
        elif observation_type == "state":
            self.observation_shape = (1,)
        else:
            self.observation_shape = tuple(self.envs[0].observation_space.shape)
        self.observation_dim = int(np.prod(self.observation_shape))
        self.reachable_mask = torch.as_tensor(
            self.envs[0].unwrapped.grid_reachable.reshape(-1),
            dtype=torch.bool,
            device=self.device,
        )
        self.states = torch.zeros(n_envs, dtype=torch.long, device=self.device)
        self.observations: torch.Tensor | None = None
        self.episode_steps = torch.zeros(n_envs, dtype=torch.long, device=self.device)
        self._seed = seed

    def reset(self) -> torch.Tensor:
        observations = []
        states = []
        for env_index, env in enumerate(self.envs):
            reset_seed = None if self._seed is None else self._seed + env_index
            obs, info = env.reset(seed=reset_seed)
            states.append(int(info["state"]))
            observations.append(obs)
        self.states = torch.tensor(states, dtype=torch.long, device=self.device)
        self.observations = self._format_observations(observations, self.states)
        self.episode_steps.zero_()
        return self.observations

    def step(
        self,
        actions: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
        actions_cpu = actions.detach().to("cpu", dtype=torch.long).numpy()
        next_states: list[int] = []
        reset_states: list[int] = []
        transition_observations: list[Any] = []
        reset_observations: list[Any] = []
        rewards: list[float] = []
        terminated: list[bool] = []
        truncated: list[bool] = []

        for env_index, (env, action) in enumerate(zip(self.envs, actions_cpu)):
            obs, reward, term, trunc, info = env.step(int(action))
            transition_state = int(info["state"])
            next_states.append(transition_state)
            transition_observations.append(obs)
            rewards.append(float(reward))
            terminated.append(bool(term))
            truncated.append(bool(trunc))
            if term or trunc:
                reset_obs, reset_info = env.reset()
                reset_states.append(int(reset_info["state"]))
                reset_observations.append(reset_obs)
                self.episode_steps[env_index] = 0
            else:
                reset_states.append(transition_state)
                reset_observations.append(obs)
                self.episode_steps[env_index] += 1

        transition_states = torch.tensor(next_states, dtype=torch.long, device=self.device)
        self.states = torch.tensor(reset_states, dtype=torch.long, device=self.device)
        self.observations = self._format_observations(reset_observations, self.states)
        rewards_tensor = torch.tensor(rewards, dtype=torch.float32, device=self.device)
        terminated_tensor = torch.tensor(terminated, dtype=torch.bool, device=self.device)
        truncated_tensor = torch.tensor(truncated, dtype=torch.bool, device=self.device)
        info = {
            "states": transition_states,
            "reset_states": self.states.clone(),
            "steps": self.episode_steps.clone(),
        }
        return (
            self._format_observations(transition_observations, transition_states),
            rewards_tensor,
            terminated_tensor,
            truncated_tensor,
            info,
        )

    def observe(self) -> torch.Tensor:
        if self.observations is None:
            return self.observations_for_states(self.states)
        return self.observations

    def _format_observations(
        self,
        observations: list[Any],
        states: torch.Tensor,
    ) -> torch.Tensor:
        if self.observation_type == "one_hot":
            return self._one_hot(states)
        if self.observation_type == "coord":
            return self._coords(states)
        if self.observation_type == "state":
            return states.float().reshape(-1, 1)
        return torch.as_tensor(np.stack(observations), dtype=torch.float32, device=self.device)

    def _one_hot(self, states: torch.Tensor) -> torch.Tensor:
        return torch.nn.functional.one_hot(states, num_classes=self.n_states).float()

    def _coords(self, states: torch.Tensor) -> torch.Tensor:
        states = states.to(self.device, dtype=torch.long).reshape(-1)
        rows = torch.div(states, self.grid_shape[1], rounding_mode="floor").float()
        cols = torch.remainder(states, self.grid_shape[1]).float()
        height, width = self.grid_shape
        x = (cols + 0.5) / float(width)
        y = (rows + 0.5) / float(height)
        return torch.stack((x, y), dim=-1)

    def observations_for_states(self, states: torch.Tensor) -> torch.Tensor:
        states = states.to(self.device, dtype=torch.long).reshape(-1)
        if self.observation_type == "one_hot":
            return self._one_hot(states)
        if self.observation_type == "coord":
            return self._coords(states)
        if self.observation_type == "state":
            return states.float().reshape(-1, 1)

        env = self.envs[0].unwrapped
        original_pos = env.agent_pos
        observations = []
        for state in states.detach().cpu().tolist():
            env.set_state(int(state))
            observations.append(env.get_observation())
        env.agent_pos = original_pos
        return torch.as_tensor(np.stack(observations), dtype=torch.float32, device=self.device)

    def close(self) -> None:
        for env in self.envs:
            env.close()


def state_grid_shape(mask: torch.Tensor, shape: tuple[int, int]) -> np.ndarray:
    return mask.detach().cpu().numpy().reshape(shape)
