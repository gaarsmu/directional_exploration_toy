from __future__ import annotations

from typing import Literal

import torch


ObservationMode = Literal["integer", "one_hot"]


class LineEnvironment:
    """A vectorized torch environment with states arranged on a line."""

    def __init__(
        self,
        n: int = 128,
        n_envs: int = 1,
        observation_mode: ObservationMode = "integer",
        max_steps: int | None = None,
        device: str | torch.device = "cpu",
    ) -> None:
        if n <= 0:
            raise ValueError("n must be positive.")
        if n_envs <= 0:
            raise ValueError("n_envs must be positive.")
        if observation_mode not in ("integer", "one_hot"):
            raise ValueError("observation_mode must be 'integer' or 'one_hot'.")
        if max_steps is not None and max_steps <= 0:
            raise ValueError("max_steps must be positive or None.")

        self.n = n
        self.n_envs = n_envs
        self.observation_mode = observation_mode
        self.max_steps = max_steps
        self.device = torch.device(device)

        self.states = torch.zeros(self.n_envs, dtype=torch.long, device=self.device)
        self.steps = torch.zeros(self.n_envs, dtype=torch.long, device=self.device)

    @property
    def num_actions(self) -> int:
        return 3

    @property
    def observation_shape(self) -> tuple[int, ...]:
        if self.observation_mode == "integer":
            return ()
        return (self.n,)

    def reset(
        self,
        states: int | torch.Tensor | None = None,
        env_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Reset all environments, or the masked subset, and return observations."""
        if env_mask is None:
            target = torch.ones(self.n_envs, dtype=torch.bool, device=self.device)
        else:
            target = env_mask.to(device=self.device, dtype=torch.bool)
            if target.shape != (self.n_envs,):
                raise ValueError(f"env_mask must have shape ({self.n_envs},).")

        if states is None:
            midpoint = self.n // 2
            new_states = torch.full(
                (self.n_envs,),
                midpoint,
                dtype=torch.long,
                device=self.device,
            )
        else:
            new_states = torch.as_tensor(states, dtype=torch.long, device=self.device)
            if new_states.ndim == 0:
                new_states = new_states.expand(self.n_envs)
            if new_states.shape != (self.n_envs,):
                raise ValueError(f"states must be scalar or have shape ({self.n_envs},).")
            if torch.any((new_states < 0) | (new_states >= self.n)):
                raise ValueError(f"states must be in [0, {self.n - 1}].")

        self.states[target] = new_states[target]
        self.steps[target] = 0
        return self._observe()

    def step(
        self, actions: int | torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
        """Apply actions and return obs, reward, terminated, truncated, info."""
        actions = torch.as_tensor(actions, dtype=torch.long, device=self.device)
        if actions.ndim == 0:
            actions = actions.expand(self.n_envs)
        if actions.shape != (self.n_envs,):
            raise ValueError(f"actions must be scalar or have shape ({self.n_envs},).")
        if torch.any((actions < 0) | (actions > 2)):
            raise ValueError("actions must be 0 (previous), 1 (stay), or 2 (next).")

        deltas = actions - 1
        self.states = torch.clamp(self.states + deltas, min=0, max=self.n - 1)
        self.steps += 1

        obs = self._observe()
        reward = torch.zeros(self.n_envs, dtype=torch.float32, device=self.device)
        terminated = torch.zeros(self.n_envs, dtype=torch.bool, device=self.device)
        if self.max_steps is None:
            truncated = torch.zeros(self.n_envs, dtype=torch.bool, device=self.device)
        else:
            truncated = self.steps >= self.max_steps

        info = {
            "states": self.states.clone(),
            "steps": self.steps.clone(),
        }
        return obs, reward, terminated, truncated, info

    def to(self, device: str | torch.device) -> "LineEnvironment":
        """Move environment state to a new torch device."""
        self.device = torch.device(device)
        self.states = self.states.to(self.device)
        self.steps = self.steps.to(self.device)
        return self

    def _observe(self) -> torch.Tensor:
        if self.observation_mode == "integer":
            return self.states.clone()
        return torch.nn.functional.one_hot(self.states, num_classes=self.n).float()
