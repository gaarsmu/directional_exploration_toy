from __future__ import annotations

from typing import Any

import torch

from mrn_direction_agent import MRNDirectionAgent


class SUNMRNAgent(MRNDirectionAgent):
    """SUN-style goal explorer using MRN step-distance estimates and true counts."""

    def __init__(
        self,
        n_states: int,
        observation_dim: int,
        num_actions: int,
        n_envs: int,
        beta_bar: float = 0.0,
        batch_size_goal: int = 256,
        epsilon: float = 0.0,
        eps_goal: float = 0.0,
        **kwargs: Any,
    ) -> None:
        super().__init__(
            observation_dim=observation_dim,
            num_actions=num_actions,
            n_envs=n_envs,
            **kwargs,
        )
        if n_states <= 0:
            raise ValueError("n_states must be positive.")
        if beta_bar < 0:
            raise ValueError("beta_bar must be non-negative.")
        if batch_size_goal <= 0:
            raise ValueError("batch_size_goal must be positive.")
        if not 0 <= epsilon <= 1:
            raise ValueError("epsilon must be in [0, 1].")
        if not 0 <= eps_goal <= 1:
            raise ValueError("eps_goal must be in [0, 1].")

        self.n_states = n_states
        self.beta_bar = beta_bar
        self.batch_size_goal = batch_size_goal
        self.epsilon = epsilon
        self.eps_goal = eps_goal
        self.t = 1
        self.beta = float("inf")
        self.goal_states = torch.full((n_envs,), -1, dtype=torch.long, device=self.device)
        self.goal_actions = torch.zeros(n_envs, dtype=torch.long, device=self.device)
        self.true_counts = torch.zeros(n_states, num_actions, dtype=torch.long, device=self.device)
        self.goal_selected = 0
        self.goal_reached = 0

    @classmethod
    def load_from_checkpoint(
        cls,
        path: str,
        device: str | torch.device = "cpu",
    ) -> "SUNMRNAgent":
        checkpoint = torch.load(path, map_location=device)
        agent = cls(**checkpoint["agent_init"], device=device)
        agent.load_state_dict(checkpoint["agent_state_dict"])
        if "optimizer_state_dict" in checkpoint:
            agent.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        if "true_counts" in checkpoint:
            agent.true_counts = checkpoint["true_counts"].to(agent.device)
        if "goal_states" in checkpoint:
            agent.goal_states = checkpoint["goal_states"].to(agent.device)
        if "goal_actions" in checkpoint:
            agent.goal_actions = checkpoint["goal_actions"].to(agent.device)
        return agent

    def to(self, device: str | torch.device) -> "SUNMRNAgent":
        super().to(device)
        if hasattr(self, "goal_states"):
            self.goal_states = self.goal_states.to(self.device)
        if hasattr(self, "goal_actions"):
            self.goal_actions = self.goal_actions.to(self.device)
        if hasattr(self, "true_counts"):
            self.true_counts = self.true_counts.to(self.device)
        return self

    def update_true_counts(self, states: torch.Tensor, actions: torch.Tensor) -> None:
        states = states.to(self.device, dtype=torch.long).reshape(-1)
        actions = actions.to(self.device, dtype=torch.long).reshape(-1)
        flat_indices = states * self.num_actions + actions
        increments = torch.bincount(
            flat_indices,
            minlength=self.n_states * self.num_actions,
        ).reshape(self.n_states, self.num_actions)
        self.true_counts += increments.to(self.true_counts.dtype)

    def act(self, observations: torch.Tensor) -> torch.Tensor:
        return self.act_sun(observations)

    def act_sun(self, observations: torch.Tensor) -> torch.Tensor:
        """Choose actions with SUN: reachable low-count goals are preferred."""
        with torch.no_grad():
            self.t += 1
            observations = self._as_observation_batch(observations)
            random_mask = torch.rand(self.n_envs, device=self.device) < self.epsilon
            actions = self.random_actions()

            policy_mask = ~random_mask
            if not torch.any(policy_mask):
                return actions

            min_count = torch.clamp(self.true_counts.float(), min=1e-3).min()
            self.beta = float((torch.log(torch.tensor(float(self.t), device=self.device)) / min_count).item())
            if self.beta <= self.beta_bar:
                return actions

            candidate_states = self._sample_candidate_goal_states()
            candidate_observations = torch.eye(self.n_states, device=self.device)[candidate_states]
            candidate_counts = torch.clamp(
                self.true_counts[candidate_states].float(),
                min=1e-3,
            )

            active_observations = observations[policy_mask]
            active_count = active_observations.shape[0]
            repeated_observations = active_observations.repeat_interleave(
                candidate_states.numel(),
                dim=0,
            )
            repeated_goals = candidate_observations.repeat(active_count, 1)
            q_values = self.q_values(repeated_observations, repeated_goals).reshape(
                active_count,
                candidate_states.numel(),
                self.num_actions,
            )

            reachability = torch.clamp(1.0 - q_values / self._q_max(), min=0.0, max=1.0)
            best_reachability = reachability.max(dim=-1).values
            scores = best_reachability[:, :, None] / candidate_counts[None, :, :]

            goal_random_mask = torch.rand(active_count, device=self.device) < self.eps_goal
            best_flat = torch.argmax(scores.reshape(active_count, -1), dim=-1)
            if torch.any(goal_random_mask):
                best_flat[goal_random_mask] = torch.randint(
                    scores.shape[1] * scores.shape[2],
                    (int(goal_random_mask.sum().item()),),
                    device=self.device,
                )
            selected_candidate_indices = best_flat // self.num_actions
            selected_goal_actions = best_flat % self.num_actions
            selected_goal_states = candidate_states[selected_candidate_indices]

            selected_q_values = q_values[
                torch.arange(active_count, device=self.device),
                selected_candidate_indices,
            ]
            selected_actions = torch.argmin(selected_q_values, dim=-1)
            actions[policy_mask] = selected_actions

            active_env_indices = torch.nonzero(policy_mask, as_tuple=False).squeeze(-1)
            self.goal_states[active_env_indices] = selected_goal_states
            self.goal_actions[active_env_indices] = selected_goal_actions
            self.goal_selected += int(active_count)

            current_states = self._state_numbers(active_observations)
            reached = (current_states == selected_goal_states) & (
                selected_actions == selected_goal_actions
            )
            self.goal_reached += int(reached.sum().item())
            return actions

    def sun_info(self) -> dict[str, float]:
        return {
            "sun_beta": float(self.beta),
            "sun_goal_success": self.goal_reached / max(1, self.goal_selected),
            "sun_goal_selected": float(self.goal_selected),
            "sun_goal_reached": float(self.goal_reached),
        }

    def _sample_candidate_goal_states(self) -> torch.Tensor:
        visited_states = torch.nonzero(
            self.true_counts.sum(dim=-1) > 0,
            as_tuple=False,
        ).squeeze(-1)
        if visited_states.numel() == 0:
            visited_states = torch.arange(self.n_states, device=self.device)

        sample_indices = torch.randint(
            visited_states.numel(),
            (self.batch_size_goal,),
            device=self.device,
        )
        candidates = visited_states[sample_indices]
        active_goals = self.goal_states[self.goal_states >= 0]
        if active_goals.numel() > 0:
            candidates = torch.cat([candidates, active_goals.unique()])
        return candidates.unique()
