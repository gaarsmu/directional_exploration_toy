from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F

from base_agent import BaseAgent
from mrn_direction_agent import IQEValueHead
from wang_iqe_directional_agent import BEVConvEncoder


def _softplus_inverse(value: float) -> float:
    tensor = torch.tensor(float(value))
    return float(torch.log(torch.expm1(tensor)))


class QRLDirectionalAgent(BaseAgent):
    """QRL value geometry with latent-dynamics directional exploration."""

    def __init__(
        self,
        observation_dim: int,
        num_actions: int,
        n_envs: int,
        observation_shape: tuple[int, ...] | None = None,
        encoder_architecture: str = "mlp",
        hidden_dim: int = 128,
        encoding_dim: int = 8,
        iqe_dim_per_component: int = 4,
        iqe_reduction: str = "maxmean",
        buffer_size: int = 100_000,
        train_batch_size: int = 256,
        learning_rate: float = 1e-3,
        max_grad_norm: float | None = 1.0,
        encoding_layer_norm: bool = True,
        qrl_local_cost: float = 1.0,
        qrl_epsilon: float = 0.05,
        qrl_lagrange_init: float = 0.01,
        qrl_lagrange_parameterization: str = "softplus",
        qrl_global_push_offset: float = 15.0,
        qrl_global_push_beta: float = 0.1,
        qrl_dynamics_weight: float = 0.1,
        qrl_direction_mode: str = "learned",
        qrl_direction_weight: float = 1.0,
        verbose: bool = True,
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
        if encoder_architecture not in ("mlp", "conv"):
            raise ValueError("encoder_architecture must be 'mlp' or 'conv'.")
        if encoder_architecture == "conv" and observation_shape is None:
            raise ValueError("observation_shape is required for conv encoder_architecture.")
        if hidden_dim <= 0 or encoding_dim <= 0:
            raise ValueError("hidden_dim and encoding_dim must be positive.")
        if encoding_dim % iqe_dim_per_component != 0:
            raise ValueError("encoding_dim must be divisible by iqe_dim_per_component.")
        if train_batch_size <= 0:
            raise ValueError("train_batch_size must be positive.")
        if learning_rate <= 0:
            raise ValueError("learning_rate must be positive.")
        if max_grad_norm is not None and max_grad_norm <= 0:
            raise ValueError("max_grad_norm must be positive or None.")
        if qrl_local_cost <= 0 or qrl_epsilon <= 0 or qrl_lagrange_init <= 0:
            raise ValueError("QRL local cost, epsilon, and lagrange init must be positive.")
        if qrl_lagrange_parameterization not in ("softplus", "exp"):
            raise ValueError("qrl_lagrange_parameterization must be 'softplus' or 'exp'.")
        if qrl_global_push_beta <= 0 or qrl_dynamics_weight < 0:
            raise ValueError("QRL global push beta must be positive and dynamics weight nonnegative.")
        if qrl_direction_mode not in ("learned", "dynamics"):
            raise ValueError("qrl_direction_mode must be 'learned' or 'dynamics'.")
        if qrl_direction_weight < 0:
            raise ValueError("qrl_direction_weight must be nonnegative.")

        self.observation_dim = observation_dim
        self.observation_shape = tuple(observation_shape or (observation_dim,))
        self.encoder_architecture = encoder_architecture
        self.hidden_dim = hidden_dim
        self.encoding_dim = encoding_dim
        self.iqe_dim_per_component = iqe_dim_per_component
        self.iqe_reduction = iqe_reduction
        self.train_batch_size = train_batch_size
        self.max_grad_norm = max_grad_norm
        self.encoding_layer_norm = encoding_layer_norm
        self.qrl_local_cost = qrl_local_cost
        self.qrl_epsilon = qrl_epsilon
        self.qrl_lagrange_parameterization = qrl_lagrange_parameterization
        self.qrl_global_push_offset = qrl_global_push_offset
        self.qrl_global_push_beta = qrl_global_push_beta
        self.qrl_dynamics_weight = qrl_dynamics_weight
        self.qrl_direction_mode = qrl_direction_mode
        self.qrl_direction_weight = qrl_direction_weight
        self.verbose = verbose
        self.has_printed_first_batch_losses = False

        self.encoder = self._build_encoder()
        self.value_head = IQEValueHead(
            encoding_dim=encoding_dim,
            dim_per_component=iqe_dim_per_component,
            reduction=iqe_reduction,
        )
        self.dynamics = torch.nn.Sequential(
            torch.nn.Linear(encoding_dim + num_actions, hidden_dim),
            torch.nn.LayerNorm(hidden_dim),
            torch.nn.LeakyReLU(),
            torch.nn.Linear(hidden_dim, hidden_dim),
            torch.nn.LayerNorm(hidden_dim),
            torch.nn.LeakyReLU(),
            torch.nn.Linear(hidden_dim, encoding_dim),
        )
        self.direction = torch.nn.Sequential(
            torch.nn.Linear(encoding_dim + num_actions, hidden_dim),
            torch.nn.LayerNorm(hidden_dim),
            torch.nn.LeakyReLU(),
            torch.nn.Linear(hidden_dim, hidden_dim),
            torch.nn.LayerNorm(hidden_dim),
            torch.nn.LeakyReLU(),
            torch.nn.Linear(hidden_dim, encoding_dim),
        )
        raw_lagrange_init = (
            _softplus_inverse(qrl_lagrange_init)
            if qrl_lagrange_parameterization == "softplus"
            else float(torch.log(torch.tensor(qrl_lagrange_init)))
        )
        self.raw_lagrange = torch.nn.Parameter(torch.tensor(raw_lagrange_init, dtype=torch.float32))
        self.to(device)
        self.optimizer = torch.optim.Adam(self.parameters(), lr=learning_rate)

    @classmethod
    def load_from_checkpoint(
        cls,
        path: str,
        device: str | torch.device = "cpu",
    ) -> "QRLDirectionalAgent":
        checkpoint = torch.load(path, map_location=device)
        agent = cls(**checkpoint["agent_init"], device=device)
        agent.load_state_dict(checkpoint["agent_state_dict"])
        if "optimizer_state_dict" in checkpoint:
            agent.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        return agent

    @property
    def lagrange_multiplier(self) -> torch.Tensor:
        if self.qrl_lagrange_parameterization == "exp":
            return torch.exp(self.raw_lagrange)
        return F.softplus(self.raw_lagrange)

    def encode_state(self, observations: torch.Tensor) -> torch.Tensor:
        observations = self._as_observation_batch(observations)
        return self.encoder(observations)

    def encode_goal(self, observations: torch.Tensor) -> torch.Tensor:
        return self.encode_state(observations)

    def values(
        self,
        observations: torch.Tensor,
        goal_observations: torch.Tensor,
    ) -> torch.Tensor:
        return self.value_head(self.encode_state(observations), self.encode_goal(goal_observations))

    def predict_delta(
        self,
        state_encodings: torch.Tensor,
        actions: torch.Tensor,
    ) -> torch.Tensor:
        actions = actions.to(self.device, dtype=torch.long).reshape(-1)
        action_features = F.one_hot(actions, num_classes=self.num_actions).float()
        return self.dynamics(torch.cat([state_encodings, action_features], dim=-1))

    def predict_direction(
        self,
        state_encodings: torch.Tensor,
        actions: torch.Tensor,
    ) -> torch.Tensor:
        actions = actions.to(self.device, dtype=torch.long).reshape(-1)
        action_features = F.one_hot(actions, num_classes=self.num_actions).float()
        return self.direction(torch.cat([state_encodings, action_features], dim=-1))

    def act(self, observations: torch.Tensor) -> torch.Tensor:
        del observations
        return self.random_actions()

    def act_toward_directions(
        self,
        observations: torch.Tensor,
        directions: torch.Tensor,
        action_temperature: float = 0.0,
        direction_noise: float = 0.0,
    ) -> torch.Tensor:
        with torch.no_grad():
            observations = self._as_observation_batch(observations)
            directions = directions.to(self.device).reshape(-1, self.encoding_dim)
            if direction_noise > 0:
                directions = directions + direction_noise * torch.randn_like(directions)
            state_encodings = self.encode_state(observations)
            actions = torch.arange(self.num_actions, device=self.device)
            predictor = (
                self.predict_direction
                if self.qrl_direction_mode == "learned"
                else self.predict_delta
            )
            predicted_deltas = predictor(
                state_encodings.repeat_interleave(self.num_actions, dim=0),
                actions.repeat(observations.shape[0]),
            ).reshape(observations.shape[0], self.num_actions, self.encoding_dim)
            similarities = torch.sum(
                F.normalize(predicted_deltas, p=2, dim=-1)
                * F.normalize(directions, p=2, dim=-1)[:, None, :],
                dim=-1,
            )
            if action_temperature > 0:
                probabilities = torch.softmax(similarities / action_temperature, dim=-1)
                return torch.multinomial(probabilities, 1).squeeze(-1)
            return torch.argmax(similarities, dim=-1)

    def update(self, batch: dict[str, torch.Tensor]) -> dict[str, Any]:
        self.observe(batch)
        if len(self.data_buffer) < 4:
            return {}

        sampled = self._sample_training_batch(min(self.train_batch_size, len(self.data_buffer)))
        losses = self.compute_losses(sampled)
        if self.verbose and not self.has_printed_first_batch_losses:
            printable = {key: float(value.detach().cpu()) for key, value in losses.items()}
            print(f"first QRL training batch losses: {printable}")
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
        goal_observations = self._as_observation_batch(batch["goal_observations"])
        actions = batch["actions"].to(self.device, dtype=torch.long).reshape(-1)

        state_encodings = self.encode_state(observations)
        next_state_encodings = self.encode_state(next_observations)
        goal_encodings = self.encode_goal(goal_observations)

        # Global push: maximize distances between random state-goal pairs, with
        # softplus shaping so already-large distances stop dominating updates.
        negative_distances = self.value_head(state_encodings, goal_encodings)
        global_push_loss = F.softplus(
            self.qrl_global_push_offset - negative_distances,
            beta=self.qrl_global_push_beta,
        ).mean()

        # Local constraint: observed one-step transitions should not exceed the
        # known one-step cost. It is intentionally one-sided.
        local_distances = self.value_head(state_encodings, next_state_encodings)
        local_sq_deviation = F.relu(local_distances - self.qrl_local_cost).square().mean()
        local_violation = local_sq_deviation - self.qrl_epsilon ** 2
        lagrange = self.lagrange_multiplier
        local_constraint_loss = lagrange.detach() * local_sq_deviation

        # Lagrange loss: minimize this term to ascend the multiplier when the
        # constraint is violated, and descend it when the constraint is satisfied.
        lagrange_loss = -lagrange * local_violation.detach()

        # Latent dynamics: predict the next latent and make it close to the true
        # next latent in both quasimetric directions.
        predicted_next_encodings = state_encodings + self.predict_delta(state_encodings, actions)
        forward_dyn = self.value_head(predicted_next_encodings, next_state_encodings)
        backward_dyn = self.value_head(next_state_encodings, predicted_next_encodings)
        dynamics_loss = 0.5 * (forward_dyn.square() + backward_dyn.square()).mean()

        # Learned direction model: predict the local representation displacement
        # with no gradient into the representation encoder.
        with torch.no_grad():
            direction_targets = next_state_encodings.detach() - state_encodings.detach()
        predicted_directions = self.predict_direction(state_encodings.detach(), actions)
        direction_loss = F.mse_loss(predicted_directions, direction_targets)

        loss = (
            global_push_loss
            + local_constraint_loss
            + lagrange_loss
            + self.qrl_dynamics_weight * dynamics_loss
            + self.qrl_direction_weight * direction_loss
        )
        return {
            "loss": loss,
            "global_push_loss": global_push_loss,
            "local_constraint_loss": local_constraint_loss,
            "lagrange_loss": lagrange_loss,
            "local_sq_deviation": local_sq_deviation,
            "local_violation": local_violation,
            "dynamics_loss": dynamics_loss,
            "direction_loss": direction_loss,
            "negative_distance_mean": negative_distances.mean(),
            "local_distance_mean": local_distances.mean(),
            "lagrange": lagrange,
            "qrl_direction_mode_learned": torch.as_tensor(
                float(self.qrl_direction_mode == "learned"),
                device=self.device,
            ),
        }

    def compute_debug_rows(
        self,
        batch: dict[str, torch.Tensor],
    ) -> list[dict[str, float | str]]:
        sampled = self._sample_training_batch_from_batch(batch)
        with torch.no_grad():
            observations = self._as_observation_batch(sampled["observations"])
            next_observations = self._as_observation_batch(sampled["next_observations"])
            goals = self._as_observation_batch(sampled["goal_observations"])
            actions = sampled["actions"].long().reshape(-1)
            state_encodings = self.encode_state(observations)
            next_state_encodings = self.encode_state(next_observations)
            goal_encodings = self.encode_goal(goals)
            d_neg = self.value_head(state_encodings, goal_encodings)
            d_pos = self.value_head(state_encodings, next_state_encodings)
            predicted_next = state_encodings + self.predict_delta(state_encodings, actions)
            predicted_direction = self.predict_direction(state_encodings, actions)
            direction_target = next_state_encodings - state_encodings
            dyn_forward = self.value_head(predicted_next, next_state_encodings)
            dyn_backward = self.value_head(next_state_encodings, predicted_next)
            direction_error = (predicted_direction - direction_target).norm(dim=-1)

        state_numbers = self._batch_state_numbers(sampled, "states", observations)
        next_state_numbers = self._batch_state_numbers(sampled, "next_states", next_observations)
        goal_numbers = self._batch_state_numbers(sampled, "goal_states", goals)
        rows: list[dict[str, float | str]] = []
        for index in range(observations.shape[0]):
            rows.append(
                {
                    "index": f"{index:3d}",
                    "state": f"{int(state_numbers[index]):3d}",
                    "next_state": f"{int(next_state_numbers[index]):3d}",
                    "goal_state": f"{int(goal_numbers[index]):3d}",
                    "action": f"{int(actions[index]):3d}",
                    "d_neg": f"{float(d_neg[index]):8.4f}",
                    "d_local": f"{float(d_pos[index]):8.4f}",
                    "dyn_forward": f"{float(dyn_forward[index]):8.4f}",
                    "dyn_backward": f"{float(dyn_backward[index]):8.4f}",
                    "direction_error": f"{float(direction_error[index]):8.4f}",
                }
            )
        return rows

    def _sample_training_batch(self, batch_size: int) -> dict[str, torch.Tensor]:
        indices = torch.randint(len(self.data_buffer), (batch_size,), device=self.device)
        anchor_batch = {
            key: value[indices]
            for key, value in self.data_buffer.storage.items()
        }
        return self._sample_training_batch_from_batch(anchor_batch)

    def _sample_training_batch_from_batch(
        self,
        anchor_batch: dict[str, torch.Tensor],
    ) -> dict[str, torch.Tensor]:
        batch_size = anchor_batch["actions"].reshape(-1).shape[0]
        goal_indices = torch.randint(len(self.data_buffer), (batch_size,), device=self.device)
        storage = self.data_buffer.storage
        result = dict(anchor_batch)
        result["goal_observations"] = storage["observations"][goal_indices]
        if "states" in storage:
            result["goal_states"] = storage["states"][goal_indices]
        return result

    def _build_encoder(self) -> torch.nn.Sequential:
        if self.encoder_architecture == "conv":
            layers: list[torch.nn.Module] = [
                BEVConvEncoder(
                    observation_shape=self.observation_shape,  # type: ignore[arg-type]
                    hidden_dim=self.hidden_dim,
                    output_dim=self.encoding_dim,
                )
            ]
            if self.encoding_layer_norm:
                layers.append(torch.nn.LayerNorm(self.encoding_dim))
            return torch.nn.Sequential(*layers)

        layers = [
            torch.nn.Linear(self.observation_dim, self.hidden_dim),
            torch.nn.LayerNorm(self.hidden_dim),
            torch.nn.LeakyReLU(),
            torch.nn.Linear(self.hidden_dim, self.hidden_dim),
            torch.nn.LayerNorm(self.hidden_dim),
            torch.nn.LeakyReLU(),
            torch.nn.Linear(self.hidden_dim, self.encoding_dim),
        ]
        if self.encoding_layer_norm:
            layers.append(torch.nn.LayerNorm(self.encoding_dim))
        return torch.nn.Sequential(*layers)

    def _as_observation_batch(self, observations: torch.Tensor) -> torch.Tensor:
        observations = observations.to(self.device)
        if self.encoder_architecture == "conv":
            if tuple(observations.shape[-len(self.observation_shape):]) != self.observation_shape:
                raise ValueError(
                    f"Expected BEV observations with trailing shape {self.observation_shape}, "
                    f"got {tuple(observations.shape)}."
                )
            return observations.reshape(-1, *self.observation_shape)
        if observations.shape[-1] != self.observation_dim:
            raise ValueError(
                f"Expected one-hot observations with last dimension {self.observation_dim}."
            )
        return observations.reshape(-1, self.observation_dim)

    def _state_numbers(self, observations: torch.Tensor) -> torch.Tensor:
        if self.encoder_architecture == "conv":
            raise ValueError("State numbers are not recoverable from BEV observations; pass states in the batch.")
        return torch.argmax(observations, dim=-1)

    def _batch_state_numbers(
        self,
        batch: dict[str, torch.Tensor],
        key: str,
        observations: torch.Tensor,
    ) -> torch.Tensor:
        if key in batch:
            return batch[key].to(self.device, dtype=torch.long).reshape(-1)
        return self._state_numbers(observations)
