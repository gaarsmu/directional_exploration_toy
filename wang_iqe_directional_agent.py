from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F

from base_agent import BaseAgent
from mrn_direction_agent import IQEValueHead


class BEVConvEncoder(torch.nn.Module):
    """Two-conv/two-FC encoder for full-grid BEV observations."""

    def __init__(
        self,
        observation_shape: tuple[int, int, int],
        hidden_dim: int,
        output_dim: int,
        conv_channels: tuple[int, int] = (32, 64),
    ) -> None:
        super().__init__()
        if len(observation_shape) != 3:
            raise ValueError("BEV observation_shape must be (height, width, channels).")
        height, width, channels = observation_shape
        self.observation_shape = observation_shape
        self.conv = torch.nn.Sequential(
            torch.nn.Conv2d(channels, conv_channels[0], kernel_size=3, padding=1),
            torch.nn.LeakyReLU(),
            torch.nn.Conv2d(conv_channels[0], conv_channels[1], kernel_size=3, padding=1),
            torch.nn.LeakyReLU(),
            torch.nn.Flatten(),
        )
        conv_out_dim = conv_channels[1] * height * width
        self.head = torch.nn.Sequential(
            torch.nn.Linear(conv_out_dim, hidden_dim),
            torch.nn.LayerNorm(hidden_dim),
            torch.nn.LeakyReLU(),
            torch.nn.Linear(hidden_dim, hidden_dim),
            torch.nn.LayerNorm(hidden_dim),
            torch.nn.LeakyReLU(),
            torch.nn.Linear(hidden_dim, output_dim),
        )

    def forward(self, observations: torch.Tensor) -> torch.Tensor:
        observations = observations.float()
        if observations.shape[-3:] != self.observation_shape:
            raise ValueError(
                f"Expected BEV observations with trailing shape {self.observation_shape}, "
                f"got {tuple(observations.shape)}."
            )
        flat_batch = observations.reshape(-1, *self.observation_shape)
        nchw = flat_batch.permute(0, 3, 1, 2).contiguous()
        return self.head(self.conv(nchw))


class WangIQEDirectionalAgent(BaseAgent):
    """State-action IQE with Wang-Isola goal sampling and directional exploration."""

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
        train_batch_size: int = 128,
        learning_rate: float = 1e-3,
        max_grad_norm: float | None = 1.0,
        max_q_value: float | None = None,
        encoding_layer_norm: bool = True,
        future_goal_fraction: float = 0.5,
        iqe_loss_mode: str = "single_goal",
        iqe_future_goals_per_transition: int = 2,
        one_step_state_loss_weight: float = 1.0,
        direction_mode: str = "learned",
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
        if max_q_value is not None and max_q_value <= 0:
            raise ValueError("max_q_value must be positive or None.")
        if not 0.0 <= future_goal_fraction <= 1.0:
            raise ValueError("future_goal_fraction must be in [0, 1].")
        if iqe_loss_mode not in ("single_goal", "matrix_future"):
            raise ValueError("iqe_loss_mode must be 'single_goal' or 'matrix_future'.")
        if iqe_future_goals_per_transition <= 0:
            raise ValueError("iqe_future_goals_per_transition must be positive.")
        if one_step_state_loss_weight < 0:
            raise ValueError("one_step_state_loss_weight must be nonnegative.")
        if direction_mode not in ("learned", "natural"):
            raise ValueError("direction_mode must be 'learned' or 'natural'.")

        self.observation_dim = observation_dim
        self.observation_shape = tuple(observation_shape or (observation_dim,))
        self.encoder_architecture = encoder_architecture
        self.hidden_dim = hidden_dim
        self.encoding_dim = encoding_dim
        self.iqe_dim_per_component = iqe_dim_per_component
        self.iqe_reduction = iqe_reduction
        self.train_batch_size = train_batch_size
        self.max_grad_norm = max_grad_norm
        self.max_q_value = max_q_value
        self.encoding_layer_norm = encoding_layer_norm
        self.future_goal_fraction = future_goal_fraction
        self.iqe_loss_mode = iqe_loss_mode
        self.iqe_future_goals_per_transition = iqe_future_goals_per_transition
        self.one_step_state_loss_weight = one_step_state_loss_weight
        self.direction_mode = direction_mode
        self.verbose = verbose
        self.has_printed_first_batch_losses = False

        self.encoder = self._build_encoder()
        self.value_head = IQEValueHead(
            encoding_dim=encoding_dim,
            dim_per_component=iqe_dim_per_component,
            reduction=iqe_reduction,
        )
        self.direction = torch.nn.Sequential(
            torch.nn.Linear(encoding_dim + num_actions, hidden_dim),
            torch.nn.LayerNorm(hidden_dim),
            torch.nn.LeakyReLU(),
            torch.nn.Linear(hidden_dim, encoding_dim),
        )
        self.to(device)
        self.optimizer = torch.optim.Adam(self.parameters(), lr=learning_rate)

    @classmethod
    def load_from_checkpoint(
        cls,
        path: str,
        device: str | torch.device = "cpu",
    ) -> "WangIQEDirectionalAgent":
        checkpoint = torch.load(path, map_location=device)
        agent = cls(**checkpoint["agent_init"], device=device)
        agent.load_state_dict(checkpoint["agent_state_dict"])
        if "optimizer_state_dict" in checkpoint:
            agent.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        return agent

    def encode_state_actions(self, observations: torch.Tensor) -> torch.Tensor:
        observations = self._as_observation_batch(observations)
        return self.encoder(observations).reshape(
            observations.shape[0],
            self.num_actions,
            self.encoding_dim,
        )

    def encode_state(self, observations: torch.Tensor) -> torch.Tensor:
        """Directional state representation: mean over action embeddings."""
        return self.encode_state_actions(observations).mean(dim=1)

    def encode_goal(self, observations: torch.Tensor) -> torch.Tensor:
        return self.encode_state(observations)

    def q_values(
        self,
        observations: torch.Tensor,
        goal_observations: torch.Tensor,
    ) -> torch.Tensor:
        """Undiscounted action costs to state goals, averaging goal actions."""
        state_action_encodings = self.encode_state_actions(observations)
        goal_action_encodings = self.encode_state_actions(goal_observations)
        pair_distances = self.value_head(
            state_action_encodings[:, :, None, :],
            goal_action_encodings[:, None, :, :],
        )
        return torch.clamp(pair_distances.mean(dim=-1) - 1.0, min=0.0)

    def values(
        self,
        observations: torch.Tensor,
        goal_observations: torch.Tensor,
    ) -> torch.Tensor:
        return self.q_values(observations, goal_observations).min(dim=-1).values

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
            state_action_encodings = self.encode_state_actions(observations)
            state_encodings = state_action_encodings.mean(dim=1)
            actions = torch.arange(self.num_actions, device=self.device)
            if self.direction_mode == "natural":
                predicted = state_action_encodings - state_encodings[:, None, :]
            else:
                predicted = self.predict_direction(
                    state_encodings.repeat_interleave(self.num_actions, dim=0),
                    actions.repeat(observations.shape[0]),
                ).reshape(observations.shape[0], self.num_actions, self.encoding_dim)
            similarities = torch.sum(
                F.normalize(predicted, p=2, dim=-1)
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

        sampled = self._sample_training_batch(
            min(self.train_batch_size, len(self.data_buffer))
        )
        losses = self.compute_losses(sampled)
        if self.verbose and not self.has_printed_first_batch_losses:
            printable = {
                key: float(value.detach().cpu())
                for key, value in losses.items()
            }
            print(f"first Wang IQE training batch losses: {printable}")
            self.has_printed_first_batch_losses = True

        self.optimizer.zero_grad(set_to_none=True)
        losses["loss"].backward()
        if self.max_grad_norm is not None:
            torch.nn.utils.clip_grad_norm_(self.parameters(), self.max_grad_norm)
        self.optimizer.step()
        return {
            key: float(value.detach().cpu())
            for key, value in losses.items()
        }

    def compute_losses(
        self,
        batch: dict[str, torch.Tensor],
    ) -> dict[str, torch.Tensor]:
        if self.iqe_loss_mode == "matrix_future":
            return self._compute_matrix_future_losses(batch)
        return self._compute_single_goal_losses(batch)

    def _compute_single_goal_losses(
        self,
        batch: dict[str, torch.Tensor],
    ) -> dict[str, torch.Tensor]:
        observations = self._as_observation_batch(batch["observations"])
        next_observations = self._as_observation_batch(batch["next_observations"])
        goal_observations = self._as_observation_batch(batch["goal_observations"])
        actions = batch["actions"].to(self.device, dtype=torch.long).reshape(-1)
        goal_actions = batch["goal_actions"].to(
            self.device,
            dtype=torch.long,
        ).reshape(-1)

        state_action_encodings = self.encode_state_actions(observations)
        next_state_action_encodings = self.encode_state_actions(next_observations)
        goal_state_action_encodings = self.encode_state_actions(goal_observations)
        batch_indices = torch.arange(observations.shape[0], device=self.device)
        current_encodings = state_action_encodings[batch_indices, actions]
        goal_encodings = goal_state_action_encodings[batch_indices, goal_actions]
        distances = self.value_head(current_encodings, goal_encodings)

        with torch.no_grad():
            next_distances = self.value_head(
                next_state_action_encodings,
                goal_encodings[:, None, :],
            )
            targets = 1.0 + next_distances.min(dim=-1).values
            same_state_action = (
                self._batch_state_numbers(batch, "states", observations)
                == self._batch_state_numbers(batch, "goal_states", goal_observations)
            ) & (actions == goal_actions)
            targets[same_state_action] = 0.0
            targets = torch.clamp(targets, min=0.0, max=self._q_max())

        # IQE Bellman loss over sampled state-action and goal-action pairs.
        iqe_td_loss = F.smooth_l1_loss(distances, targets, beta=0.1)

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
            + self.one_step_state_loss_weight * aux_losses["one_step_state_loss"]
            + aux_losses["direction_loss"]
        )
        return {
            "loss": loss,
            "iqe_td_loss": iqe_td_loss,
            "one_step_state_loss": aux_losses["one_step_state_loss"],
            "one_step_state_distance_mean": aux_losses["one_step_state_distance_mean"],
            "one_step_state_target_mean": aux_losses["one_step_state_target_mean"],
            "direction_loss": aux_losses["direction_loss"],
            "future_goal_fraction": batch["future_goal_mask"].float().mean(),
            "iqe_matrix_goal_count": distances.new_zeros(()),
        }

    def _compute_matrix_future_losses(
        self,
        batch: dict[str, torch.Tensor],
    ) -> dict[str, torch.Tensor]:
        observations = self._as_observation_batch(batch["observations"])
        next_observations = self._as_observation_batch(batch["next_observations"])
        actions = batch["actions"].to(self.device, dtype=torch.long).reshape(-1)
        batch_size = actions.shape[0]
        n_goals_per_transition = self.iqe_future_goals_per_transition

        state_action_encodings = self.encode_state_actions(observations)
        next_state_action_encodings = self.encode_state_actions(next_observations)
        batch_indices = torch.arange(batch_size, device=self.device)
        current_encodings = state_action_encodings[batch_indices, actions]

        storage = self.data_buffer.storage
        buffer_size = len(self.data_buffer)
        candidate_episode = storage["episode_ids"][:buffer_size]
        candidate_env = storage["env_ids"][:buffer_size]
        candidate_step = storage["episode_steps"][:buffer_size]
        future_candidates = (
            (batch["episode_ids"].reshape(-1, 1) == candidate_episode[None, :])
            & (batch["env_ids"].reshape(-1, 1) == candidate_env[None, :])
            & (candidate_step[None, :] > batch["episode_steps"].reshape(-1, 1))
        )
        future_weights = future_candidates.float()
        has_future = future_candidates.any(dim=-1)
        if torch.any(~has_future):
            future_weights[~has_future] = 1.0
        future_goal_indices = torch.multinomial(
            future_weights,
            n_goals_per_transition,
            replacement=True,
        ).reshape(-1)
        goal_observations = storage["observations"][future_goal_indices]
        goal_state_numbers = (
            storage["states"][future_goal_indices]
            if "states" in storage
            else torch.full_like(future_goal_indices, -1)
        )
        goal_actions = torch.randint(
            self.num_actions,
            (future_goal_indices.shape[0],),
            device=self.device,
        )
        goal_state_action_encodings = self.encode_state_actions(goal_observations)
        goal_indices = torch.arange(future_goal_indices.shape[0], device=self.device)
        goal_encodings = goal_state_action_encodings[goal_indices, goal_actions]

        # Matrix IQE Bellman loss: every sampled transition is trained against
        # every future goal sampled from the batch, producing B x (B * G) pairs.
        distances = self.value_head(current_encodings[:, None, :], goal_encodings[None, :, :])
        with torch.no_grad():
            next_distances = self.value_head(
                next_state_action_encodings[:, :, None, :],
                goal_encodings[None, None, :, :],
            )
            targets = 1.0 + next_distances.min(dim=1).values
            state_numbers = self._batch_state_numbers(batch, "states", observations)
            same_state_action = (
                state_numbers[:, None] == goal_state_numbers[None, :]
            ) & (actions[:, None] == goal_actions[None, :])
            targets[same_state_action] = 0.0
            targets = torch.clamp(targets, min=0.0, max=self._q_max())
        iqe_td_loss = F.smooth_l1_loss(distances, targets, beta=0.1)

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
            + self.one_step_state_loss_weight * aux_losses["one_step_state_loss"]
            + aux_losses["direction_loss"]
        )
        return {
            "loss": loss,
            "iqe_td_loss": iqe_td_loss,
            "one_step_state_loss": aux_losses["one_step_state_loss"],
            "one_step_state_distance_mean": aux_losses["one_step_state_distance_mean"],
            "one_step_state_target_mean": aux_losses["one_step_state_target_mean"],
            "direction_loss": aux_losses["direction_loss"],
            "future_goal_fraction": has_future.float().mean(),
            "iqe_matrix_goal_count": distances.new_tensor(float(future_goal_indices.shape[0])),
        }

    def _compute_auxiliary_losses(
        self,
        batch: dict[str, torch.Tensor],
        observations: torch.Tensor,
        next_observations: torch.Tensor,
        state_action_encodings: torch.Tensor,
        next_state_action_encodings: torch.Tensor,
        reference: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        actions = batch["actions"].to(self.device, dtype=torch.long).reshape(-1)
        state_numbers = self._batch_state_numbers(batch, "states", observations)
        next_state_numbers = self._batch_state_numbers(batch, "next_states", next_observations)
        state_encodings_for_scale = state_action_encodings.mean(dim=1)
        next_state_encodings_for_scale = next_state_action_encodings.mean(dim=1)
        one_step_state_distances = self.value_head(
            state_encodings_for_scale,
            next_state_encodings_for_scale,
        )
        one_step_state_targets = (state_numbers != next_state_numbers).float()
        # One-step state scaling loss: moving to a different next state should
        # have distance 1, while self-transitions should stay at IQE distance 0.
        one_step_state_loss = F.smooth_l1_loss(
            one_step_state_distances,
            one_step_state_targets,
            beta=0.1,
        )

        # Direction loss uses the mean action embedding and stops representation
        # gradients, matching the directional exploration state geometry.
        with torch.no_grad():
            state_encodings = state_encodings_for_scale.detach()
            next_state_encodings = next_state_encodings_for_scale.detach()
            direction_targets = next_state_encodings - state_encodings
        if self.direction_mode == "natural":
            del direction_targets
            direction_loss = reference.new_zeros(())
        else:
            predicted_directions = self.predict_direction(state_encodings, actions)
            direction_loss = F.mse_loss(predicted_directions, direction_targets)
        return {
            "one_step_state_loss": one_step_state_loss,
            "one_step_state_distance_mean": one_step_state_distances.mean(),
            "one_step_state_target_mean": one_step_state_targets.mean(),
            "direction_loss": direction_loss,
        }

    def compute_debug_rows(
        self,
        batch: dict[str, torch.Tensor],
    ) -> list[dict[str, float | str]]:
        sampled = self._sample_training_batch_from_batch(batch)
        with torch.no_grad():
            observations = self._as_observation_batch(sampled["observations"])
            next_observations = self._as_observation_batch(
                sampled["next_observations"]
            )
            goals = self._as_observation_batch(sampled["goal_observations"])
            actions = sampled["actions"].long().reshape(-1)
            goal_actions = sampled["goal_actions"].long().reshape(-1)
            state_action_encodings = self.encode_state_actions(observations)
            next_encodings = self.encode_state_actions(next_observations)
            goal_encodings = self.encode_state_actions(goals)
            indices = torch.arange(observations.shape[0], device=self.device)
            distances = self.value_head(
                state_action_encodings[indices, actions],
                goal_encodings[indices, goal_actions],
            )
            next_distances = self.value_head(
                next_encodings,
                goal_encodings[indices, goal_actions][:, None, :],
            )
            targets = 1.0 + next_distances.min(dim=-1).values
            same = (
                self._batch_state_numbers(sampled, "states", observations)
                == self._batch_state_numbers(sampled, "goal_states", goals)
            ) & (actions == goal_actions)
            targets[same] = 0.0
            targets = torch.clamp(targets, min=0.0, max=self._q_max())

        rows: list[dict[str, float | str]] = []
        for index in range(observations.shape[0]):
            rows.append(
                {
                    "index": f"{index:3d}",
                    "state": f"{int(self._batch_state_numbers(sampled, 'states', observations)[index]):3d}",
                    "next_state": f"{int(self._batch_state_numbers(sampled, 'next_states', next_observations)[index]):3d}",
                    "goal_state": f"{int(self._batch_state_numbers(sampled, 'goal_states', goals)[index]):3d}",
                    "action": f"{int(actions[index]):3d}",
                    "goal_action": f"{int(goal_actions[index]):3d}",
                    "future_goal": f"{int(sampled['future_goal_mask'][index]):3d}",
                    "distance": f"{float(distances[index]):8.4f}",
                    "target": f"{float(targets[index]):8.4f}",
                    "td_error": f"{float(distances[index] - targets[index]):8.4f}",
                }
            )
        return rows

    def _sample_training_batch(self, batch_size: int) -> dict[str, torch.Tensor]:
        indices = torch.randint(
            len(self.data_buffer),
            (batch_size,),
            device=self.device,
        )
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
        random_goal_indices = torch.randint(
            len(self.data_buffer),
            (batch_size,),
            device=self.device,
        )
        future_requested = (
            torch.rand(batch_size, device=self.device) < self.future_goal_fraction
        )

        storage = self.data_buffer.storage
        candidate_episode = storage["episode_ids"][: len(self.data_buffer)]
        candidate_env = storage["env_ids"][: len(self.data_buffer)]
        candidate_step = storage["episode_steps"][: len(self.data_buffer)]
        future_candidates = (
            (anchor_batch["episode_ids"].reshape(-1, 1) == candidate_episode[None, :])
            & (anchor_batch["env_ids"].reshape(-1, 1) == candidate_env[None, :])
            & (candidate_step[None, :] > anchor_batch["episode_steps"].reshape(-1, 1))
        )
        has_future = future_candidates.any(dim=-1)
        random_scores = torch.rand(
            batch_size,
            len(self.data_buffer),
            device=self.device,
        )
        random_scores.masked_fill_(~future_candidates, -1.0)
        future_indices = torch.argmax(random_scores, dim=-1)
        use_future = future_requested & has_future
        goal_indices = torch.where(
            use_future,
            future_indices,
            random_goal_indices,
        )

        result = dict(anchor_batch)
        result["goal_observations"] = storage["observations"][goal_indices]
        if "states" in storage:
            result["goal_states"] = storage["states"][goal_indices]
        result["goal_actions"] = torch.randint(
            self.num_actions,
            (batch_size,),
            device=self.device,
        )
        result["future_goal_mask"] = use_future
        return result

    def _build_encoder(self) -> torch.nn.Sequential:
        output_dim = self.num_actions * self.encoding_dim
        if self.encoder_architecture == "conv":
            layers: list[torch.nn.Module] = [
                BEVConvEncoder(
                    observation_shape=self.observation_shape,  # type: ignore[arg-type]
                    hidden_dim=self.hidden_dim,
                    output_dim=output_dim,
                )
            ]
            if self.encoding_layer_norm:
                layers.append(torch.nn.Unflatten(-1, (self.num_actions, self.encoding_dim)))
                layers.append(torch.nn.LayerNorm(self.encoding_dim))
                layers.append(torch.nn.Flatten(start_dim=-2))
            return torch.nn.Sequential(*layers)

        layers: list[torch.nn.Module] = [
            torch.nn.Linear(self.observation_dim, self.hidden_dim),
            torch.nn.LayerNorm(self.hidden_dim),
            torch.nn.LeakyReLU(),
            torch.nn.Linear(self.hidden_dim, self.hidden_dim),
            torch.nn.LayerNorm(self.hidden_dim),
            torch.nn.LeakyReLU(),
            torch.nn.Linear(
                self.hidden_dim,
                output_dim,
            ),
        ]
        if self.encoding_layer_norm:
            layers.append(
                torch.nn.Unflatten(
                    -1,
                    (self.num_actions, self.encoding_dim),
                )
            )
            layers.append(torch.nn.LayerNorm(self.encoding_dim))
            layers.append(torch.nn.Flatten(start_dim=-2))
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
                f"Expected one-hot observations with last dimension "
                f"{self.observation_dim}."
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

    def _q_max(self) -> float:
        if self.max_q_value is None:
            return float("inf")
        return float(self.max_q_value)
