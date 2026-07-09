from __future__ import annotations

from typing import Any

import math

import torch
import torch.nn.functional as F

from base_agent import BaseAgent


class DirectionExplorer(BaseAgent):
    """Agent with optional separate state and goal encoders."""

    def __init__(
        self,
        observation_dim: int,
        num_actions: int,
        n_envs: int,
        hidden_dim: int = 128,
        encoding_dim: int = 8,
        buffer_size: int = 100_000,
        train_batch_size: int = 256,
        gamma: float = 0.95,
        learning_rate: float = 1e-3,
        goal_encoder_perturbation: float = 1e-3,
        max_grad_norm: float | None = 1.0,
        normalize_encodings: bool = True,
        use_goal_enc: bool = True,
        device: str | torch.device = "cpu",
    ) -> None:
        super().__init__(
            num_actions=num_actions,
            n_envs=n_envs,
            buffer_size=buffer_size,
            device=device,
        )
        if observation_dim <= 0:
            raise ValueError("observation_dim must be positive.")
        if hidden_dim <= 0:
            raise ValueError("hidden_dim must be positive.")
        if encoding_dim <= 0:
            raise ValueError("encoding_dim must be positive.")
        if train_batch_size <= 0:
            raise ValueError("train_batch_size must be positive.")
        if not 0.0 <= gamma <= 1.0:
            raise ValueError("gamma must be in [0, 1].")
        if learning_rate <= 0:
            raise ValueError("learning_rate must be positive.")
        if goal_encoder_perturbation < 0:
            raise ValueError("goal_encoder_perturbation must be non-negative.")
        if max_grad_norm is not None and max_grad_norm <= 0:
            raise ValueError("max_grad_norm must be positive or None.")

        self.observation_dim = observation_dim
        self.hidden_dim = hidden_dim
        self.encoding_dim = encoding_dim
        self.train_batch_size = train_batch_size
        self.gamma = gamma
        self.goal_encoder_perturbation = goal_encoder_perturbation
        self.max_grad_norm = max_grad_norm
        self.normalize_encodings = normalize_encodings
        self.use_goal_enc = use_goal_enc
        self.has_printed_first_batch_losses = False

        self.xi = self._build_encoder(observation_dim, hidden_dim, encoding_dim)
        if self.use_goal_enc:
            self.psi = self._build_encoder(observation_dim, hidden_dim, encoding_dim)
            self._initialize_goal_encoder()
        else:
            self.psi = None
        self.advantage = self._build_advantage_network(observation_dim, num_actions, hidden_dim)
        self.to(device)
        self.optimizer = torch.optim.Adam(self.parameters(), lr=learning_rate)

    def encode_state(self, observations: torch.Tensor) -> torch.Tensor:
        encoding = self.xi(observations.float())
        if self.normalize_encodings:
            encoding = F.normalize(encoding, p=2, dim=-1)
        return encoding

    def encode_goal(self, goal_observations: torch.Tensor) -> torch.Tensor:
        if self.psi is None:
            return self.encode_state(goal_observations)

        encoding = self.psi(goal_observations.float())
        if self.normalize_encodings:
            encoding = F.normalize(encoding, p=2, dim=-1)
        return encoding

    def forward(self, observations: torch.Tensor, goal_observations: torch.Tensor) -> torch.Tensor:
        state_encoding = self.encode_state(observations)
        goal_encoding = self.encode_goal(goal_observations)
        return torch.sum(state_encoding * goal_encoding, dim=-1)

    def compute_advantage(
        self,
        observations: torch.Tensor,
        actions: torch.Tensor,
        goal_observations: torch.Tensor,
    ) -> torch.Tensor:
        actions = actions.to(self.device, dtype=torch.long).reshape(-1)
        action_features = F.one_hot(actions, num_classes=self.num_actions).float()
        inputs = torch.cat(
            [
                observations.float().reshape(-1, self.observation_dim),
                action_features,
                goal_observations.float().reshape(-1, self.observation_dim),
            ],
            dim=-1,
        )
        return self.advantage(inputs).squeeze(-1)

    def act(self, observations: torch.Tensor) -> torch.Tensor:
        del observations
        return self.random_actions()

    def update(self, batch: dict[str, torch.Tensor]) -> dict[str, Any]:
        super().update(batch)
        if len(self.data_buffer) < 3:
            return {}

        train_batch_size = min(self.train_batch_size, len(self.data_buffer))
        train_batch = self.data_buffer.sample(train_batch_size)
        losses = self.compute_losses(train_batch)
        if not self.has_printed_first_batch_losses:
            first_losses = {key: float(value.detach().cpu()) for key, value in losses.items()}
            print(f"first training batch losses: {first_losses}")
            self.has_printed_first_batch_losses = True

        self.optimizer.zero_grad(set_to_none=True)
        losses["loss"].backward()
        if self.max_grad_norm is not None:
            torch.nn.utils.clip_grad_norm_(self.parameters(), self.max_grad_norm)
        self.optimizer.step()

        return {key: float(value.detach().cpu()) for key, value in losses.items()}

    def compute_losses(self, batch: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        observations = self._as_observation_batch(batch["observations"])
        next_observations = self._as_observation_batch(batch["next_observations"])
        actions = batch["actions"].to(self.device, dtype=torch.long).reshape(-1)
        if observations.shape[0] < 4:
            raise ValueError("compute_losses needs at least 4 samples for TD goals and triangle loss.")

        all_state_encodings = self.encode_state(observations)
        all_goal_encodings = self.encode_goal(observations)
        next_state_encodings = self.encode_state(next_observations)
        next_goal_encodings = self.encode_goal(next_observations)

        # Self-consistency loss: every state should have zero distance to itself,
        # using the same -log(mu) distance scale as TD and triangle losses.
        mu_self = self._inner_product(all_state_encodings, all_goal_encodings)
        mu_next_self = self._inner_product(next_state_encodings, next_goal_encodings)
        self_distances = self._negative_log_mu(mu_self)
        next_self_distances = self._negative_log_mu(mu_next_self)
        if self.use_goal_enc:
            identity_loss = 0.5 * (
                F.mse_loss(self_distances, torch.zeros_like(self_distances))
                + F.mse_loss(next_self_distances, torch.zeros_like(next_self_distances))
            )
        else:
            identity_loss = torch.zeros((), device=self.device)

        # TD loss with advantages: for g equal to the state from the next sampled
        # transition in the batch, compare both sides in distance space:
        # -log(mu(s, g)) + max(A(s, a, g), 0) = -log(gamma * mu(s', g)).
        td_state_encodings = all_state_encodings[:-1]
        td_next_state_encodings = next_state_encodings[:-1]
        td_goal_observations = observations[1:]
        td_goal_encodings = all_goal_encodings[1:]
        td_actions = actions[:-1]

        mu_to_goal = self._inner_product(td_state_encodings, td_goal_encodings)
        advantages = self.compute_advantage(observations[:-1], td_actions, td_goal_observations)
        clipped_advantages = torch.maximum(advantages, torch.zeros_like(advantages))
        td_prediction = self._negative_log_mu(mu_to_goal) + clipped_advantages
        with torch.no_grad():
            td_target_mu = self.gamma * self._inner_product(td_next_state_encodings, td_goal_encodings)
            td_target = self._negative_log_mu(td_target_mu)
        td_loss = F.mse_loss(td_prediction, td_target)*10

        # Advantage consistency loss: advantages should not be negative.
        advantage_consistency_loss = torch.mean(F.relu(-advantages).square())

        # Triangle inequality loss: apply the inequality in distance space,
        # where distance is -log(mu), matching the evaluation plots.
        s0 = all_state_encodings[:3]
        g0 = all_goal_encodings[:3]
        d_01 = self._negative_log_mu(self._inner_product(s0[0:1], g0[1:2]))
        d_12 = self._negative_log_mu(self._inner_product(s0[1:2], g0[2:3]))
        d_02 = self._negative_log_mu(self._inner_product(s0[0:1], g0[2:3]))
        triangle_violation = F.relu(d_02 - d_01 - d_12)
        triangle_loss = torch.mean(triangle_violation.square())

        # Contrastive loss: build the full in-batch mu matrix, where entry (i, j)
        # is <xi(s_i), xi(s_j)>. Cross entropy with diagonal labels pushes each
        # state to select itself as the matching goal among all batch states.
        # This is commented out while we test the advantage-based objective.
        # mu_matrix = state_encodings @ goal_encodings.T
        # identity_targets = torch.arange(mu_matrix.shape[0], device=self.device)
        # contrastive_loss = F.cross_entropy(mu_matrix, identity_targets)

        loss = identity_loss + td_loss + advantage_consistency_loss + triangle_loss
        return {
            "loss": loss,
            "identity_loss": identity_loss,
            "td_loss": td_loss,
            "advantage_consistency_loss": advantage_consistency_loss,
            "triangle_loss": triangle_loss,
            # "contrastive_loss": contrastive_loss,
        }

    def compute_debug_rows(self, batch: dict[str, torch.Tensor]) -> list[dict[str, float]]:
        observations = self._as_observation_batch(batch["observations"])
        next_observations = self._as_observation_batch(batch["next_observations"])
        actions = batch["actions"].to(self.device, dtype=torch.long).reshape(-1)
        if observations.shape[0] < 4:
            raise ValueError("compute_debug_rows needs at least 4 samples.")

        with torch.no_grad():
            all_state_encodings = self.encode_state(observations)
            all_goal_encodings = self.encode_goal(observations)
            next_state_encodings = self.encode_state(next_observations)
            next_goal_encodings = self.encode_goal(next_observations)

            mu_self = self._inner_product(all_state_encodings, all_goal_encodings)
            mu_next_self = self._inner_product(next_state_encodings, next_goal_encodings)
            identity_loss_elements = 0.5 * (
                self._negative_log_mu(mu_self).square()
                + self._negative_log_mu(mu_next_self).square()
            )

            td_state_encodings = all_state_encodings[:-1]
            td_next_state_encodings = next_state_encodings[:-1]
            td_goal_observations = observations[1:]
            td_goal_encodings = all_goal_encodings[1:]
            td_actions = actions[:-1]

            mu_to_goal = self._inner_product(td_state_encodings, td_goal_encodings)
            advantages = self.compute_advantage(observations[:-1], td_actions, td_goal_observations)
            clipped_advantages = torch.maximum(advantages, torch.zeros_like(advantages))
            td_prediction = self._negative_log_mu(mu_to_goal) + clipped_advantages
            td_target_mu = self.gamma * self._inner_product(td_next_state_encodings, td_goal_encodings)
            td_target = self._negative_log_mu(td_target_mu)
            td_errors = td_prediction - td_target
            td_loss_elements = td_errors.square()
            advantage_consistency_loss_elements = F.relu(-advantages).square()

            s0 = all_state_encodings[:3]
            g0 = all_goal_encodings[:3]
            d_01 = self._negative_log_mu(self._inner_product(s0[0:1], g0[1:2]))
            d_12 = self._negative_log_mu(self._inner_product(s0[1:2], g0[2:3]))
            d_02 = self._negative_log_mu(self._inner_product(s0[0:1], g0[2:3]))
            triangle_loss = F.relu(d_02 - d_01 - d_12).square().squeeze()

            state_numbers = self._state_numbers(observations)
            next_state_numbers = self._state_numbers(next_observations)
            goal_numbers = self._state_numbers(td_goal_observations)

        rows = []
        for index in range(td_errors.shape[0]):
            rows.append(
                {
                    "index": float(index),
                    "state": float(state_numbers[index].cpu()),
                    "next_state": float(next_state_numbers[index].cpu()),
                    "goal_state": float(goal_numbers[index].cpu()),
                    "action": float(td_actions[index].cpu()),
                    "estimated_advantage": float(advantages[index].cpu()),
                    "clipped_advantage": float(clipped_advantages[index].cpu()),
                    "td_prediction": float(td_prediction[index].cpu()),
                    "td_target": float(td_target[index].cpu()),
                    "td_error": float(td_errors[index].cpu()),
                    "identity_loss": float(identity_loss_elements[index].cpu()),
                    "td_loss": float(td_loss_elements[index].cpu()),
                    "advantage_consistency_loss": float(
                        advantage_consistency_loss_elements[index].cpu()
                    ),
                    "triangle_loss": float(triangle_loss.cpu()) if index == 0 else 0.0,
                }
            )
        return rows

    def _build_encoder(
        self,
        observation_dim: int,
        hidden_dim: int,
        encoding_dim: int,
    ) -> torch.nn.Sequential:
        return torch.nn.Sequential(
            torch.nn.Linear(observation_dim, hidden_dim),
            torch.nn.LayerNorm(hidden_dim),
            torch.nn.ReLU(),
            torch.nn.Linear(hidden_dim, encoding_dim),
        )

    def _build_advantage_network(
        self,
        observation_dim: int,
        num_actions: int,
        hidden_dim: int,
    ) -> torch.nn.Sequential:
        return torch.nn.Sequential(
            torch.nn.Linear(2 * observation_dim + num_actions, hidden_dim),
            torch.nn.LayerNorm(hidden_dim),
            torch.nn.ReLU(),
            torch.nn.Linear(hidden_dim, 1),
        )

    def _initialize_goal_encoder(self) -> None:
        if self.psi is None:
            return
        self.psi.load_state_dict(self.xi.state_dict())
        if self.goal_encoder_perturbation == 0:
            return
        with torch.no_grad():
            for parameter in self.psi.parameters():
                parameter.add_(self.goal_encoder_perturbation * torch.randn_like(parameter))

    def _as_observation_batch(self, observations: torch.Tensor) -> torch.Tensor:
        observations = observations.to(self.device)
        if observations.shape[-1] != self.observation_dim:
            raise ValueError(
                f"Expected one-hot observations with last dimension {self.observation_dim}."
            )
        return observations.reshape(-1, self.observation_dim)

    def _inner_product(self, state_encodings: torch.Tensor, goal_encodings: torch.Tensor) -> torch.Tensor:
        return torch.sum(state_encodings * goal_encodings, dim=-1)

    def _negative_log_mu(self, mu: torch.Tensor) -> torch.Tensor:
        return -torch.log(torch.clamp(mu, min=1e-3))

    def _state_numbers(self, observations: torch.Tensor) -> torch.Tensor:
        return torch.argmax(observations, dim=-1)
