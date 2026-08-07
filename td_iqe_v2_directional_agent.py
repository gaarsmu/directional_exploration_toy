from __future__ import annotations

import copy
from typing import Any

import torch
import torch.nn.functional as F

from qrl_directional_agent import _softplus_inverse
from wang_iqe_directional_agent import WangIQEDirectionalAgent


class TDIQEV2DirectionalAgent(WangIQEDirectionalAgent):
    """Single-goal TD-IQE with QRL-style local smoothness and target networks."""

    def __init__(
        self,
        *args: Any,
        td_smooth_l1_beta: float = 0.1,
        local_cost: float = 1.0,
        local_epsilon: float = 0.05,
        lagrange_init: float = 0.01,
        target_tau: float = 0.005,
        **kwargs: Any,
    ) -> None:
        super().__init__(*args, iqe_loss_mode="single_goal", **kwargs)
        if td_smooth_l1_beta <= 0:
            raise ValueError("td_smooth_l1_beta must be positive.")
        if local_cost <= 0 or local_epsilon <= 0 or lagrange_init <= 0:
            raise ValueError("local_cost, local_epsilon, and lagrange_init must be positive.")
        if not 0.0 < target_tau <= 1.0:
            raise ValueError("target_tau must be in (0, 1].")

        self.td_smooth_l1_beta = td_smooth_l1_beta
        self.local_cost = local_cost
        self.local_epsilon = local_epsilon
        self.target_tau = target_tau
        self.raw_lagrange = torch.nn.Parameter(
            torch.tensor(_softplus_inverse(lagrange_init), dtype=torch.float32)
        )

        self.target_encoder = copy.deepcopy(self.encoder)
        self.target_value_head = copy.deepcopy(self.value_head)
        for parameter in self.target_encoder.parameters():
            parameter.requires_grad_(False)
        for parameter in self.target_value_head.parameters():
            parameter.requires_grad_(False)
        self.target_encoder.eval()
        self.target_value_head.eval()
        self.to(self.device)

        self.optimizer = torch.optim.Adam(
            [parameter for parameter in self.parameters() if parameter.requires_grad],
            lr=kwargs.get("learning_rate", 1e-3),
        )

    @property
    def lagrange_multiplier(self) -> torch.Tensor:
        return F.softplus(self.raw_lagrange)

    @classmethod
    def load_from_checkpoint(
        cls,
        path: str,
        device: str | torch.device = "cpu",
    ) -> "TDIQEV2DirectionalAgent":
        checkpoint = torch.load(path, map_location=device)
        agent = cls(**checkpoint["agent_init"], device=device)
        agent.load_state_dict(checkpoint["agent_state_dict"])
        if "optimizer_state_dict" in checkpoint:
            agent.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        return agent

    def update(self, batch: dict[str, torch.Tensor]) -> dict[str, Any]:
        result = super().update(batch)
        if result:
            self._soft_update_target_networks()
        return result

    def compute_losses(
        self,
        batch: dict[str, torch.Tensor],
    ) -> dict[str, torch.Tensor]:
        return self._compute_td_iqe_v2_losses(batch)

    def _compute_td_iqe_v2_losses(
        self,
        batch: dict[str, torch.Tensor],
    ) -> dict[str, torch.Tensor]:
        observations = self._as_observation_batch(batch["observations"])
        next_observations = self._as_observation_batch(batch["next_observations"])
        goal_observations = self._as_observation_batch(batch["goal_observations"])
        actions = batch["actions"].to(self.device, dtype=torch.long).reshape(-1)
        goal_actions = batch["goal_actions"].to(self.device, dtype=torch.long).reshape(-1)
        batch_indices = torch.arange(observations.shape[0], device=self.device)

        state_action_encodings = self.encode_state_actions(observations)
        next_state_action_encodings = self.encode_state_actions(next_observations)
        goal_state_action_encodings = self.encode_state_actions(goal_observations)
        current_encodings = state_action_encodings[batch_indices, actions]
        goal_encodings = goal_state_action_encodings[batch_indices, goal_actions]
        distances = self.value_head(current_encodings, goal_encodings)

        with torch.no_grad():
            target_next_state_action_encodings = self._target_encode_state_actions(next_observations)
            target_goal_state_action_encodings = self._target_encode_state_actions(goal_observations)
            target_goal_encodings = target_goal_state_action_encodings[batch_indices, goal_actions]
            target_next_distances = self.target_value_head(
                target_next_state_action_encodings,
                target_goal_encodings[:, None, :],
            )
            targets = 1.0 + target_next_distances.min(dim=-1).values
            same_state_action = (
                self._batch_state_numbers(batch, "states", observations)
                == self._batch_state_numbers(batch, "goal_states", goal_observations)
            ) & (actions == goal_actions)
            targets[same_state_action] = 0.0
            targets = torch.clamp(targets, min=0.0, max=self._q_max())

        # TD-IQE loss: single sampled goal per transition, with the bootstrap term
        # computed by the target network to reduce moving-target instability.
        iqe_td_loss = F.smooth_l1_loss(
            distances,
            targets,
            beta=self.td_smooth_l1_beta,
        )

        # Local QRL-style smoothness: the chosen state-action embedding should be
        # within one step of every action embedding at the observed next state.
        local_distances = self.value_head(current_encodings[:, None, :], next_state_action_encodings)
        local_sq_deviation = F.relu(local_distances - self.local_cost).square().mean()
        local_violation = local_sq_deviation - self.local_epsilon**2
        lagrange = self.lagrange_multiplier
        local_constraint_loss = lagrange.detach() * local_sq_deviation

        # Lagrange loss: gradient descent on this term increases the multiplier
        # when local smoothness is violated and decreases it when satisfied.
        lagrange_loss = -lagrange * local_violation.detach()

        # Direction loss keeps the exploration model aligned with the current
        # representation, but does not push gradients into the representation.
        aux_losses = self._compute_auxiliary_losses(
            batch,
            observations,
            next_observations,
            state_action_encodings,
            next_state_action_encodings,
            distances,
        )

        loss = (
            iqe_td_loss
            + local_constraint_loss
            + lagrange_loss
            + aux_losses["direction_loss"]
        )
        return {
            "loss": loss,
            "iqe_td_loss": iqe_td_loss,
            "local_constraint_loss": local_constraint_loss,
            "lagrange_loss": lagrange_loss,
            "local_sq_deviation": local_sq_deviation,
            "local_violation": local_violation,
            "local_distance_mean": local_distances.mean(),
            "lagrange": lagrange,
            "direction_loss": aux_losses["direction_loss"],
            "one_step_state_loss": aux_losses["one_step_state_loss"],
            "one_step_state_distance_mean": aux_losses["one_step_state_distance_mean"],
            "one_step_state_target_mean": aux_losses["one_step_state_target_mean"],
            "future_goal_fraction": batch["future_goal_mask"].float().mean(),
            "iqe_matrix_goal_count": distances.new_zeros(()),
        }

    def _target_encode_state_actions(self, observations: torch.Tensor) -> torch.Tensor:
        observations = self._as_observation_batch(observations)
        return self.target_encoder(observations).reshape(
            observations.shape[0],
            self.num_actions,
            self.encoding_dim,
        )

    def _soft_update_target_networks(self) -> None:
        with torch.no_grad():
            for target, source in zip(self.target_encoder.parameters(), self.encoder.parameters()):
                target.mul_(1.0 - self.target_tau).add_(source, alpha=self.target_tau)
            for target, source in zip(self.target_value_head.parameters(), self.value_head.parameters()):
                target.mul_(1.0 - self.target_tau).add_(source, alpha=self.target_tau)
