from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F

from base_agent import BaseAgent


class IQEValueHead(torch.nn.Module):
    """Local Interval Quasimetric Embedding head."""

    def __init__(
        self,
        encoding_dim: int,
        dim_per_component: int = 4,
        reduction: str = "maxmean",
    ) -> None:
        super().__init__()
        if dim_per_component <= 0:
            raise ValueError("dim_per_component must be positive.")
        if encoding_dim % dim_per_component != 0:
            raise ValueError("encoding_dim must be divisible by dim_per_component.")
        if reduction not in ("sum", "maxmean"):
            raise ValueError("IQE reduction must be 'sum' or 'maxmean'.")
        self.encoding_dim = encoding_dim
        self.dim_per_component = dim_per_component
        self.num_components = encoding_dim // dim_per_component
        self.reduction = reduction
        if reduction == "maxmean":
            self.alpha_logit = torch.nn.Parameter(torch.zeros(()))
        else:
            self.register_parameter("alpha_logit", None)

    def forward(
        self,
        state_encodings: torch.Tensor,
        goal_encodings: torch.Tensor,
    ) -> torch.Tensor:
        state_shape = (
            *state_encodings.shape[:-1],
            self.num_components,
            self.dim_per_component,
        )
        goal_shape = (
            *goal_encodings.shape[:-1],
            self.num_components,
            self.dim_per_component,
        )
        starts = state_encodings.reshape(state_shape)
        goals = goal_encodings.reshape(goal_shape)
        starts, goals = torch.broadcast_tensors(starts, goals)
        ends = torch.maximum(starts, goals)
        sorted_starts, indices = torch.sort(starts, dim=-1)
        sorted_ends = torch.gather(ends, dim=-1, index=indices)
        previous_max_ends = torch.cummax(sorted_ends, dim=-1).values
        previous_max_ends = F.pad(previous_max_ends[..., :-1], (1, 0), value=float("-inf"))
        uncovered_starts = torch.maximum(sorted_starts, previous_max_ends)
        components = F.relu(sorted_ends - uncovered_starts).sum(dim=-1)
        if self.reduction == "sum":
            return components.sum(dim=-1)
        alpha = torch.sigmoid(self.alpha_logit)
        return alpha * components.max(dim=-1).values + (1.0 - alpha) * components.mean(dim=-1)

    def cdist(
        self,
        state_encodings: torch.Tensor,
        goal_encodings: torch.Tensor,
    ) -> torch.Tensor:
        """Return all directed distances d(state_i, goal_j) in parallel."""
        return self(
            state_encodings[:, None, :],
            goal_encodings[None, :, :],
        )


class MRNDirectionAgent(BaseAgent):
    """Q-learning agent with a Metric Residual Network comparator."""

    def __init__(
        self,
        observation_dim: int,
        num_actions: int,
        n_envs: int,
        hidden_dim: int = 128,
        encoding_dim: int = 8,
        mrn_hidden_dim: int = 128,
        value_architecture: str = "mrn",
        iqe_dim_per_component: int = 4,
        iqe_reduction: str = "maxmean",
        iqe_batch_training: bool = False,
        buffer_size: int = 100_000,
        train_batch_size: int = 256,
        learning_rate: float = 1e-3,
        goal_encoder_perturbation: float = 1e-3,
        max_grad_norm: float | None = 1.0,
        max_q_value: float | None = None,
        representation_l2_weight: float = 1e-4,
        encoding_layer_norm: bool = False,
        use_goal_enc: bool = False,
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
        if hidden_dim <= 0:
            raise ValueError("hidden_dim must be positive.")
        if encoding_dim <= 0:
            raise ValueError("encoding_dim must be positive.")
        if value_architecture not in ("mrn", "iqe"):
            raise ValueError("value_architecture must be 'mrn' or 'iqe'.")
        if value_architecture == "mrn" and encoding_dim % 2 != 0:
            raise ValueError("encoding_dim must be even for MRN splitting.")
        if iqe_dim_per_component <= 0:
            raise ValueError("iqe_dim_per_component must be positive.")
        if value_architecture == "iqe" and encoding_dim % iqe_dim_per_component != 0:
            raise ValueError("encoding_dim must be divisible by iqe_dim_per_component for IQE.")
        if mrn_hidden_dim <= 0:
            raise ValueError("mrn_hidden_dim must be positive.")
        if train_batch_size <= 0:
            raise ValueError("train_batch_size must be positive.")
        if learning_rate <= 0:
            raise ValueError("learning_rate must be positive.")
        if goal_encoder_perturbation < 0:
            raise ValueError("goal_encoder_perturbation must be non-negative.")
        if max_grad_norm is not None and max_grad_norm <= 0:
            raise ValueError("max_grad_norm must be positive or None.")
        if max_q_value is not None and max_q_value <= 0:
            raise ValueError("max_q_value must be positive or None.")
        if representation_l2_weight < 0:
            raise ValueError("representation_l2_weight must be non-negative.")

        self.observation_dim = observation_dim
        self.hidden_dim = hidden_dim
        self.encoding_dim = encoding_dim
        self.mrn_hidden_dim = mrn_hidden_dim
        self.value_architecture = value_architecture
        self.iqe_dim_per_component = iqe_dim_per_component
        self.iqe_reduction = iqe_reduction
        self.iqe_batch_training = iqe_batch_training
        self.train_batch_size = train_batch_size
        self.goal_encoder_perturbation = goal_encoder_perturbation
        self.max_grad_norm = max_grad_norm
        self.max_q_value = max_q_value
        self.representation_l2_weight = representation_l2_weight
        self.encoding_layer_norm = encoding_layer_norm
        self.use_goal_enc = use_goal_enc
        self.verbose = verbose
        self.has_printed_first_batch_losses = False

        self.xi = self._build_encoder(observation_dim, hidden_dim, encoding_dim)
        if self.use_goal_enc:
            self.psi = self._build_encoder(observation_dim, hidden_dim, encoding_dim)
            self._initialize_goal_encoder()
        else:
            self.psi = None

        if self.value_architecture == "mrn":
            self.value_head = self._build_mrn_head(encoding_dim, mrn_hidden_dim)
        else:
            self.value_head = IQEValueHead(
                encoding_dim=encoding_dim,
                dim_per_component=iqe_dim_per_component,
                reduction=iqe_reduction,
            )
        self.advantage = self._build_advantage_network(observation_dim, num_actions, hidden_dim)
        self.direction = self._build_direction_network(encoding_dim, num_actions, hidden_dim)
        self.to(device)
        self.optimizer = torch.optim.Adam(self.parameters(), lr=learning_rate)

    @classmethod
    def load_from_checkpoint(
        cls,
        path: str,
        device: str | torch.device = "cpu",
    ) -> "MRNDirectionAgent":
        checkpoint = torch.load(path, map_location=device)
        agent = cls(**checkpoint["agent_init"], device=device)
        agent.load_state_dict(checkpoint["agent_state_dict"])
        if "optimizer_state_dict" in checkpoint:
            agent.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        return agent

    def encode_state(self, observations: torch.Tensor) -> torch.Tensor:
        return self.xi(observations.float())

    def encode_goal(self, goal_observations: torch.Tensor) -> torch.Tensor:
        if self.psi is None:
            return self.encode_state(goal_observations)
        return self.psi(goal_observations.float())

    def values(self, observations: torch.Tensor, goal_observations: torch.Tensor) -> torch.Tensor:
        state_encodings = self.encode_state(observations)
        goal_encodings = self.encode_goal(goal_observations)
        if self.value_architecture == "iqe":
            return self.value_head(state_encodings, goal_encodings)
        features = self._mrn_features(state_encodings, goal_encodings)
        return self.value_head(features).squeeze(-1)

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

    def q_values(self, observations: torch.Tensor, goal_observations: torch.Tensor) -> torch.Tensor:
        value = self.values(observations, goal_observations)
        actions = torch.arange(self.num_actions, device=self.device)
        repeated_observations = observations.repeat_interleave(self.num_actions, dim=0)
        repeated_goals = goal_observations.repeat_interleave(self.num_actions, dim=0)
        repeated_actions = actions.repeat(observations.shape[0])
        advantages = self.compute_advantage(
            repeated_observations,
            repeated_actions,
            repeated_goals,
        ).reshape(observations.shape[0], self.num_actions)
        return value[:, None] + self._normalize_advantages(advantages)

    def predict_direction(
        self,
        state_encodings: torch.Tensor,
        actions: torch.Tensor,
    ) -> torch.Tensor:
        actions = actions.to(self.device, dtype=torch.long).reshape(-1)
        action_features = F.one_hot(actions, num_classes=self.num_actions).float()
        inputs = torch.cat([state_encodings, action_features], dim=-1)
        return self.direction(inputs)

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
            state_encodings = self.encode_state(observations).detach()
            actions = torch.arange(self.num_actions, device=self.device)
            repeated_encodings = state_encodings.repeat_interleave(self.num_actions, dim=0)
            repeated_actions = actions.repeat(observations.shape[0])
            predicted_directions = self.predict_direction(
                repeated_encodings,
                repeated_actions,
            ).reshape(observations.shape[0], self.num_actions, self.encoding_dim)
            normalized_predictions = F.normalize(predicted_directions, p=2, dim=-1)
            normalized_directions = F.normalize(directions, p=2, dim=-1)
            similarities = torch.sum(
                normalized_predictions * normalized_directions[:, None, :],
                dim=-1,
            )
            if action_temperature > 0:
                probabilities = torch.softmax(similarities / action_temperature, dim=-1)
                return torch.multinomial(probabilities, num_samples=1).squeeze(-1)
            return torch.argmax(similarities, dim=-1)

    def update(self, batch: dict[str, torch.Tensor]) -> dict[str, Any]:
        super().update(batch)
        if len(self.data_buffer) < 4:
            return {}

        train_batch_size = min(self.train_batch_size, len(self.data_buffer))
        train_batch = self.data_buffer.sample(train_batch_size)
        losses = self.compute_losses(train_batch)
        if self.verbose and not self.has_printed_first_batch_losses:
            first_losses = {key: float(value.detach().cpu()) for key, value in losses.items()}
            print(f"first MRN training batch losses: {first_losses}")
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
            raise ValueError("compute_losses needs at least 4 samples.")
        if self.value_architecture == "iqe" and self.iqe_batch_training:
            return self._compute_iqe_matrix_losses(
                observations,
                actions,
                next_observations,
            )

        goal_observations = observations[1:]
        values = self.values(observations[:-1], goal_observations)
        advantages = self.compute_advantage(observations[:-1], actions[:-1], goal_observations)
        all_advantages = self.compute_all_advantages(observations[:-1], goal_observations)
        min_advantages = all_advantages.min(dim=-1).values
        normalized_advantages = advantages - min_advantages.detach()
        chosen_q = values + normalized_advantages

        with torch.no_grad():
            next_values = self.values(next_observations[:-1], goal_observations)
            state_is_goal = torch.argmax(observations[:-1], dim=-1) == torch.argmax(
                goal_observations,
                dim=-1,
            )
            raw_next_state_is_goal = torch.argmax(next_observations[:-1], dim=-1) == torch.argmax(
                goal_observations,
                dim=-1,
            )
            next_state_is_goal = torch.logical_and(~state_is_goal, raw_next_state_is_goal)
            targets = self._make_td_targets(
                next_values,
                state_is_goal,
                next_state_is_goal,
            )

        # Value TD loss: train V(s,g) toward the Bellman target after subtracting
        # the chosen action's normalized advantage. The target is detached so this
        # term only updates the current value estimate.
        with torch.no_grad():
            value_targets = torch.clamp(
                targets - normalized_advantages.detach(),
                min=0.0,
                max=self._q_max(),
            )
        value_td_loss = F.smooth_l1_loss(values, value_targets, beta=0.1)

        # Advantage TD loss: train the raw chosen A(s,a,g) toward the extra action
        # cost needed to explain the Bellman target relative to V(s,g). The
        # separate normalization loss keeps the minimum raw advantage near zero.
        with torch.no_grad():
            advantage_targets = torch.clamp(
                targets - values.detach(),
                min=0.0,
                max=self._q_max(),
            )
        advantage_td_loss = F.smooth_l1_loss(advantages, advantage_targets, beta=0.1)

        # Combined Q TD loss: logged/debuggable scalar for Q(s,a,g)=V(s,g)+A_norm(s,a,g).
        td_loss = F.smooth_l1_loss(chosen_q, targets, beta=0.1)

        # Same-state loss: MRN and two-encoder IQE need an explicit V(s,s)=0
        # constraint. Shared-encoder IQE satisfies identity by construction.
        iqe_constraints_are_structural = (
            self.value_architecture == "iqe" and not self.use_goal_enc
        )
        if iqe_constraints_are_structural:
            same_state_loss = values.new_zeros(())
        else:
            same_values = self.values(observations, observations)
            same_state_loss = F.smooth_l1_loss(
                same_values,
                torch.zeros_like(same_values),
                beta=0.1,
            )

        # Next-state loss: when the observed next state is used as the goal,
        # V(s,s') should be 1 unless the transition stayed in the same state.
        next_goal_values = self.values(observations, next_observations)
        state_numbers = torch.argmax(observations, dim=-1)
        next_state_numbers = torch.argmax(next_observations, dim=-1)
        next_goal_targets = torch.where(
            state_numbers == next_state_numbers,
            torch.zeros_like(next_goal_values),
            torch.ones_like(next_goal_values),
        )
        next_state_loss = F.smooth_l1_loss(next_goal_values, next_goal_targets, beta=0.1)

        # Triangle inequality loss: shared-encoder IQE satisfies it by construction.
        # Other architectures explicitly penalize violations over consecutive triples.
        if iqe_constraints_are_structural:
            triangle_loss = values.new_zeros(())
        else:
            d_01 = self.values(observations[:-2], observations[1:-1])
            d_12 = self.values(observations[1:-1], observations[2:])
            d_02 = self.values(observations[:-2], observations[2:])
            triangle_loss = torch.mean(F.relu(d_02 - d_01 - d_12).square())

        # Value nonnegativity loss: distances should never be negative.
        value_nonnegative_loss = torch.mean(F.relu(-values).square())

        # Advantage nonnegativity loss: normalized advantages should be nonnegative.
        all_normalized_advantages = self._normalize_advantages(all_advantages)
        advantage_nonnegative_loss = torch.mean(F.relu(-all_normalized_advantages).square())

        # Advantage normalization loss: raw advantages are anchored so their minimum
        # per (s,g) pair stays near zero instead of drifting to large negative values.
        min_advantage_zero_loss = torch.mean(min_advantages.square())

        # Representation L2 loss: softly controls xi norms so the geometry cannot
        # solve the task by exploding representation magnitudes.
        state_representations = self.encode_state(observations)
        next_state_representations = self.encode_state(next_observations)
        representation_l2_loss = self.representation_l2_weight * 0.5 * (
            torch.mean(state_representations.square())
            + torch.mean(next_state_representations.square())
        )

        # Direction loss: predict xi(s') - xi(s) from detached xi(s) and action, so
        # the direction model does not update the state representation.
        with torch.no_grad():
            state_encodings = state_representations.detach()
            next_state_encodings = next_state_representations.detach()
            direction_targets = next_state_encodings - state_encodings
        predicted_directions = self.predict_direction(state_encodings, actions)
        direction_loss = F.mse_loss(predicted_directions, direction_targets)
        loss = (
            value_td_loss
            + advantage_td_loss
            + same_state_loss
            + next_state_loss
            + triangle_loss
            + value_nonnegative_loss
            + advantage_nonnegative_loss
            + min_advantage_zero_loss
            + representation_l2_loss
            + direction_loss
        )
        return {
            "loss": loss,
            "td_loss": td_loss,
            "value_td_loss": value_td_loss,
            "advantage_td_loss": advantage_td_loss,
            "same_state_loss": same_state_loss,
            "next_state_loss": next_state_loss,
            "triangle_loss": triangle_loss,
            "value_nonnegative_loss": value_nonnegative_loss,
            "advantage_nonnegative_loss": advantage_nonnegative_loss,
            "min_advantage_zero_loss": min_advantage_zero_loss,
            "representation_l2_loss": representation_l2_loss,
            "direction_loss": direction_loss,
        }

    def _compute_iqe_matrix_losses(
        self,
        observations: torch.Tensor,
        actions: torch.Tensor,
        next_observations: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        batch_size = observations.shape[0]

        # Encode each current and next state once. Every next state is then used
        # as a goal for every transition in the batch.
        state_representations = self.encode_state(observations)
        next_state_representations = self.encode_state(next_observations)
        if self.psi is None:
            goal_representations = next_state_representations
        else:
            goal_representations = self.encode_goal(next_observations)

        # Pairwise IQE values: values[i,j] = V(s_i, g_j), where g_j=s'_j.
        values = self.value_head.cdist(
            state_representations,
            goal_representations,
        )

        # Pairwise advantages: evaluate every A(s_i,a,g_j) for all actions in
        # one broadcasted network call, then select each transition's action.
        all_advantages = self.compute_pairwise_advantages(
            observations,
            next_observations,
        )
        action_indices = actions[:, None, None].expand(batch_size, batch_size, 1)
        advantages = torch.gather(all_advantages, dim=-1, index=action_indices).squeeze(-1)
        min_advantages = all_advantages.min(dim=-1).values
        normalized_advantages = advantages - min_advantages.detach()
        chosen_q = values + normalized_advantages

        with torch.no_grad():
            # Bootstrap matrix: next_values[i,j] = V(s'_i,g_j).
            next_values = self.value_head.cdist(
                next_state_representations,
                goal_representations,
            )

            # Build all zero/one/TD targets with parallel BxB masks. The zero
            # mask has precedence, so a stay transition targeting itself is 0.
            state_numbers = self._state_numbers(observations)
            next_state_numbers = self._state_numbers(next_observations)
            goal_numbers = next_state_numbers
            state_is_goal = state_numbers[:, None] == goal_numbers[None, :]
            next_state_is_goal = next_state_numbers[:, None] == goal_numbers[None, :]
            next_state_is_goal = torch.logical_and(~state_is_goal, next_state_is_goal)
            targets = 1.0 + next_values
            targets = targets.clone()
            targets[next_state_is_goal] = 1.0
            targets[state_is_goal] = 0.0
            targets = torch.clamp(targets, min=0.0, max=self._q_max())

        # Value TD loss: fit every V(s_i,g_j) after subtracting the detached
        # normalized advantage of transition i's selected action.
        with torch.no_grad():
            value_targets = torch.clamp(
                targets - normalized_advantages.detach(),
                min=0.0,
                max=self._q_max(),
            )
        value_td_loss = F.smooth_l1_loss(values, value_targets, beta=0.1)

        # Advantage TD loss: fit every raw selected A(s_i,a_i,g_j) to the
        # Bellman residual relative to the detached pairwise value matrix.
        with torch.no_grad():
            advantage_targets = torch.clamp(
                targets - values.detach(),
                min=0.0,
                max=self._q_max(),
            )
        advantage_td_loss = F.smooth_l1_loss(
            advantages,
            advantage_targets,
            beta=0.1,
        )

        # Combined Q TD loss: report the full pairwise Q Bellman error.
        td_loss = F.smooth_l1_loss(chosen_q, targets, beta=0.1)

        # Same-state loss: shared-encoder IQE satisfies d(s,s)=0 exactly.
        # Separate state/goal encoders do not share that structural guarantee.
        if self.psi is None:
            same_state_loss = values.new_zeros(())
        else:
            same_values = self.values(observations, observations)
            same_state_loss = F.smooth_l1_loss(
                same_values,
                torch.zeros_like(same_values),
                beta=0.1,
            )

        # Next-state loss: all V(s_i,s'_i) targets already occur on the matrix
        # diagonal, including zero targets for stay transitions.
        next_state_loss = values.new_zeros(())

        # Triangle loss: shared-encoder IQE satisfies the triangle inequality
        # exactly. Keep the constraint only for optional two-encoder IQE.
        if self.psi is None:
            triangle_loss = values.new_zeros(())
        else:
            d_01 = self.values(observations[:-2], observations[1:-1])
            d_12 = self.values(observations[1:-1], observations[2:])
            d_02 = self.values(observations[:-2], observations[2:])
            triangle_loss = torch.mean(F.relu(d_02 - d_01 - d_12).square())

        # Value nonnegativity loss: IQE values are structurally nonnegative.
        value_nonnegative_loss = values.new_zeros(())

        # Advantage nonnegativity loss: all normalized pairwise advantages
        # should remain nonnegative after subtracting the detached minimum.
        all_normalized_advantages = all_advantages - min_advantages.detach()[..., None]
        advantage_nonnegative_loss = torch.mean(
            F.relu(-all_normalized_advantages).square()
        )

        # Advantage normalization loss: anchor the raw minimum advantage for
        # every pair (s_i,g_j) at zero.
        min_advantage_zero_loss = torch.mean(min_advantages.square())

        # Representation L2 loss: retained for backward compatibility and is
        # exactly zero when representation_l2_weight=0 with output LayerNorm.
        representation_l2_loss = self.representation_l2_weight * 0.5 * (
            torch.mean(state_representations.square())
            + torch.mean(next_state_representations.square())
        )

        # Direction loss: predict xi(s')-xi(s) from detached representations,
        # so this auxiliary task cannot move the learned state geometry.
        with torch.no_grad():
            direction_state_encodings = state_representations.detach()
            direction_next_encodings = next_state_representations.detach()
            direction_targets = (
                direction_next_encodings - direction_state_encodings
            )
        predicted_directions = self.predict_direction(
            direction_state_encodings,
            actions,
        )
        direction_loss = F.mse_loss(predicted_directions, direction_targets)

        loss = (
            value_td_loss
            + advantage_td_loss
            + same_state_loss
            + next_state_loss
            + triangle_loss
            + value_nonnegative_loss
            + advantage_nonnegative_loss
            + min_advantage_zero_loss
            + representation_l2_loss
            + direction_loss
        )
        return {
            "loss": loss,
            "td_loss": td_loss,
            "value_td_loss": value_td_loss,
            "advantage_td_loss": advantage_td_loss,
            "same_state_loss": same_state_loss,
            "next_state_loss": next_state_loss,
            "triangle_loss": triangle_loss,
            "value_nonnegative_loss": value_nonnegative_loss,
            "advantage_nonnegative_loss": advantage_nonnegative_loss,
            "min_advantage_zero_loss": min_advantage_zero_loss,
            "representation_l2_loss": representation_l2_loss,
            "direction_loss": direction_loss,
        }

    def compute_debug_rows(self, batch: dict[str, torch.Tensor]) -> list[dict[str, float]]:
        observations = self._as_observation_batch(batch["observations"])
        next_observations = self._as_observation_batch(batch["next_observations"])
        actions = batch["actions"].to(self.device, dtype=torch.long).reshape(-1)
        if observations.shape[0] < 4:
            raise ValueError("compute_debug_rows needs at least 4 samples.")

        with torch.no_grad():
            goal_observations = observations[1:]
            values = self.values(observations[:-1], goal_observations)
            advantages = self.compute_advantage(observations[:-1], actions[:-1], goal_observations)
            all_advantages = self.compute_all_advantages(observations[:-1], goal_observations)
            min_advantages = all_advantages.min(dim=-1).values
            normalized_advantages = advantages - min_advantages
            chosen_q = values + normalized_advantages
            next_values = self.values(next_observations[:-1], goal_observations)
            state_is_goal = self._state_numbers(observations[:-1]) == self._state_numbers(
                goal_observations
            )
            raw_next_state_is_goal = self._state_numbers(next_observations[:-1]) == self._state_numbers(
                goal_observations
            )
            next_state_is_goal = torch.logical_and(~state_is_goal, raw_next_state_is_goal)
            targets = self._make_td_targets(
                next_values,
                state_is_goal,
                next_state_is_goal,
            )
            td_errors = chosen_q - targets
            value_targets = torch.clamp(
                targets - normalized_advantages,
                min=0.0,
                max=self._q_max(),
            )
            advantage_targets = torch.clamp(
                targets - values,
                min=0.0,
                max=self._q_max(),
            )
            value_td_errors = values - value_targets
            advantage_td_errors = advantages - advantage_targets

            d_01 = self.values(observations[:-2], observations[1:-1])
            d_12 = self.values(observations[1:-1], observations[2:])
            d_02 = self.values(observations[:-2], observations[2:])
            triangle_loss_elements = F.relu(d_02 - d_01 - d_12).square()
            state_encodings = self.encode_state(observations).detach()
            next_state_encodings = self.encode_state(next_observations).detach()
            direction_targets = next_state_encodings - state_encodings
            predicted_directions = self.predict_direction(state_encodings, actions)
            direction_loss_elements = torch.mean(
                (predicted_directions - direction_targets).square(),
                dim=-1,
            )

            state_numbers = self._state_numbers(observations)
            next_state_numbers = self._state_numbers(next_observations)
            goal_numbers = self._state_numbers(goal_observations)

        rows = []
        for index in range(td_errors.shape[0]):
            rows.append(
                {
                    "index": index,
                    "state": self._debug_int(state_numbers[index]),
                    "next_state": self._debug_int(next_state_numbers[index]),
                    "goal_state": self._debug_int(goal_numbers[index]),
                    "action": self._debug_int(actions[index]),
                    "value": self._debug_float(values[index]),
                    "estimated_advantage": self._debug_float(advantages[index]),
                    "min_advantage": self._debug_float(min_advantages[index]),
                    "normalized_advantage": self._debug_float(normalized_advantages[index]),
                    "chosen_q": self._debug_float(chosen_q[index]),
                    "target_q": self._debug_float(targets[index]),
                    "td_error": self._debug_float(td_errors[index]),
                    "td_loss": self._debug_float(
                        F.smooth_l1_loss(
                            chosen_q[index : index + 1],
                            targets[index : index + 1],
                            beta=0.1,
                        )
                    ),
                    "value_target": self._debug_float(value_targets[index]),
                    "value_td_error": self._debug_float(value_td_errors[index]),
                    "value_td_loss": self._debug_float(
                        F.smooth_l1_loss(
                            values[index : index + 1],
                            value_targets[index : index + 1],
                            beta=0.1,
                        )
                    ),
                    "advantage_target": self._debug_float(advantage_targets[index]),
                    "advantage_td_error": self._debug_float(advantage_td_errors[index]),
                    "advantage_td_loss": self._debug_float(
                        F.smooth_l1_loss(
                            advantages[index : index + 1],
                            advantage_targets[index : index + 1],
                            beta=0.1,
                        )
                    ),
                    "next_value": self._debug_float(next_values[index]),
                    "state_is_goal": self._debug_int(state_is_goal[index]),
                    "next_state_is_goal": self._debug_int(next_state_is_goal[index]),
                    "triangle_loss": (
                        self._debug_float(triangle_loss_elements[index])
                        if index < triangle_loss_elements.shape[0]
                        else self._debug_float(torch.zeros((), device=self.device))
                    ),
                    "direction_loss": self._debug_float(direction_loss_elements[index]),
                }
            )
        return rows

    def _build_encoder(
        self,
        observation_dim: int,
        hidden_dim: int,
        encoding_dim: int,
    ) -> torch.nn.Sequential:
        layers: list[torch.nn.Module] = [
            torch.nn.Linear(observation_dim, hidden_dim),
            torch.nn.LayerNorm(hidden_dim),
            torch.nn.ReLU(),
            torch.nn.Linear(hidden_dim, hidden_dim),
            torch.nn.LayerNorm(hidden_dim),
            torch.nn.ReLU(),
            torch.nn.Linear(hidden_dim, encoding_dim),
        ]
        if self.encoding_layer_norm:
            layers.append(torch.nn.LayerNorm(encoding_dim))
        return torch.nn.Sequential(*layers)

    def compute_all_advantages(
        self,
        observations: torch.Tensor,
        goal_observations: torch.Tensor,
    ) -> torch.Tensor:
        actions = torch.arange(self.num_actions, device=self.device)
        repeated_observations = observations.repeat_interleave(self.num_actions, dim=0)
        repeated_goals = goal_observations.repeat_interleave(self.num_actions, dim=0)
        repeated_actions = actions.repeat(observations.shape[0])
        return self.compute_advantage(
            repeated_observations,
            repeated_actions,
            repeated_goals,
        ).reshape(observations.shape[0], self.num_actions)

    def compute_pairwise_advantages(
        self,
        observations: torch.Tensor,
        goal_observations: torch.Tensor,
    ) -> torch.Tensor:
        """Return A(s_i,a,g_j) for all states, goals, and actions in parallel."""
        observations = self._as_observation_batch(observations)
        goal_observations = self._as_observation_batch(goal_observations)

        # Split the first Linear over its concatenated (state, action, goal)
        # inputs. Broadcasting the resulting hidden vectors avoids constructing
        # a much larger BxBxAx(2*observation_dim+num_actions) input tensor.
        input_layer = self.advantage[0]
        layer_norm = self.advantage[1]
        activation = self.advantage[2]
        output_layer = self.advantage[3]
        state_end = self.observation_dim
        action_end = state_end + self.num_actions
        state_hidden = F.linear(
            observations,
            input_layer.weight[:, :state_end],
        )
        action_hidden = F.linear(
            torch.eye(
                self.num_actions,
                device=self.device,
                dtype=observations.dtype,
            ),
            input_layer.weight[:, state_end:action_end],
        )
        goal_hidden = F.linear(
            goal_observations,
            input_layer.weight[:, action_end:],
        )
        hidden = (
            state_hidden[:, None, None, :]
            + action_hidden[None, None, :, :]
            + goal_hidden[None, :, None, :]
        )
        if input_layer.bias is not None:
            hidden = hidden + input_layer.bias
        hidden = activation(layer_norm(hidden))
        return output_layer(hidden).squeeze(-1)

    def _normalize_advantages(self, advantages: torch.Tensor) -> torch.Tensor:
        min_advantages = advantages.min(dim=-1, keepdim=True).values.detach()
        return advantages - min_advantages

    def _make_td_targets(
        self,
        next_values: torch.Tensor,
        state_is_goal: torch.Tensor,
        next_state_is_goal: torch.Tensor,
    ) -> torch.Tensor:
        targets = 1.0 + next_values
        targets = targets.clone()
        targets[next_state_is_goal] = 1.0
        targets[state_is_goal] = 0.0
        return torch.clamp(targets, min=0.0, max=self._q_max())

    def _q_max(self) -> float:
        if self.max_q_value is None:
            return float("inf")
        return float(self.max_q_value)

    def _build_mrn_head(
        self,
        encoding_dim: int,
        mrn_hidden_dim: int,
    ) -> torch.nn.Sequential:
        return torch.nn.Sequential(
            torch.nn.Linear(encoding_dim, mrn_hidden_dim, bias=False),
            torch.nn.ReLU(),
            torch.nn.Linear(mrn_hidden_dim, mrn_hidden_dim, bias=False),
            torch.nn.ReLU(),
            torch.nn.Linear(mrn_hidden_dim, 1, bias=False),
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

    def _build_direction_network(
        self,
        encoding_dim: int,
        num_actions: int,
        hidden_dim: int,
    ) -> torch.nn.Sequential:
        return torch.nn.Sequential(
            torch.nn.Linear(encoding_dim + num_actions, hidden_dim),
            torch.nn.LayerNorm(hidden_dim),
            torch.nn.ReLU(),
            torch.nn.Linear(hidden_dim, encoding_dim),
        )

    def _mrn_features(
        self,
        state_encodings: torch.Tensor,
        goal_encodings: torch.Tensor,
    ) -> torch.Tensor:
        half = self.encoding_dim // 2
        symmetric = torch.abs(state_encodings[..., :half] - goal_encodings[..., :half])
        asymmetric = F.relu(state_encodings[..., half:] - goal_encodings[..., half:])
        return torch.cat([symmetric, asymmetric], dim=-1)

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

    def _state_numbers(self, observations: torch.Tensor) -> torch.Tensor:
        return torch.argmax(observations, dim=-1)

    def _debug_int(self, value: torch.Tensor | int) -> str:
        if isinstance(value, torch.Tensor):
            value = int(value.detach().cpu())
        return f"{value:3d}"

    def _debug_float(self, value: torch.Tensor | float) -> str:
        if isinstance(value, torch.Tensor):
            value = float(value.detach().cpu())
        return f"{value:8.4f}"
