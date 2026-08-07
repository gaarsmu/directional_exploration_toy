from __future__ import annotations

import argparse
import csv
import json
from collections import deque
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from gridworld_vector_env import GridworldVectorEnv
from qrl_directional_agent import QRLDirectionalAgent
from run_mrn_experiment import resolve_device, save_model_checkpoint
from run_wang_iqe_gridworld_experiment import evaluate_agent, infer_grid_room_regions
from wang_iqe_directional_agent import WangIQEDirectionalAgent


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--env-id", type=str, default="Gym-Gridworlds/Rooms-Labyrinth-5x5-v0")
    parser.add_argument("--output-dir", type=str, default="experiments/offline_rooms5_iqe_models")
    parser.add_argument("--observation-types", nargs="+", default=["one_hot", "bev", "coord"], choices=("one_hot", "bev", "coord"))
    parser.add_argument(
        "--training-modes",
        nargs="+",
        default=["oracle", "td_uniform"],
        choices=(
            "oracle",
            "td_uniform",
            "qde",
            "matrix_qde",
            "qde_uniform",
            "matrix_qde_uniform",
            "td_qde",
            "matrix_td_qde",
        ),
    )
    parser.add_argument("--num-updates", type=int, default=500_000)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--loss-report-interval", type=int, default=5_000)
    parser.add_argument("--eval-interval", type=int, default=50_000)
    parser.add_argument("--room-grid-rows", type=int, default=5)
    parser.add_argument("--room-grid-cols", type=int, default=5)
    parser.add_argument("--max-episode-steps", type=int, default=100)
    parser.add_argument("--hidden-dim", type=int, default=128)
    parser.add_argument("--encoding-dim", type=int, default=12)
    parser.add_argument("--iqe-dim-per-component", type=int, default=4)
    parser.add_argument("--iqe-reduction", choices=("sum", "maxmean"), default="maxmean")
    parser.add_argument("--learning-rate", type=float, default=3e-3)
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument("--smooth-l1-beta", type=float, default=0.1)
    parser.add_argument("--direction-loss-weight", type=float, default=1.0)
    parser.add_argument("--qde-local-loss-weight", type=float, default=1.0)
    parser.add_argument("--qde-goal-loss-weight", type=float, default=1.0)
    parser.add_argument("--qde-global-push-offset", type=float, default=15.0)
    parser.add_argument("--qde-global-push-beta", type=float, default=0.1)
    parser.add_argument("--max-q-value", type=float, default=100.0)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--gym-gridworlds-path", type=str, default="/scratch/work/mustafa3/gym_gridworlds")
    parser.add_argument("--quiet", action="store_true")
    return parser.parse_args()


def log(message: str, quiet: bool) -> None:
    if not quiet:
        print(message, flush=True)


def build_transition_table(env: GridworldVectorEnv) -> torch.Tensor:
    raw_env = env.envs[0].unwrapped
    original_pos = raw_env.agent_pos
    transitions = torch.empty((env.n_states, env.num_actions), dtype=torch.long, device=env.device)
    for state in range(env.n_states):
        for action in range(env.num_actions):
            raw_env.set_state(state)
            _, _, _, _, info = raw_env.step(int(action))
            transitions[state, action] = int(info["state"])
    raw_env.agent_pos = original_pos
    return transitions


def compute_shortest_distances(
    transitions: torch.Tensor,
    reachable_mask: torch.Tensor,
    max_q_value: float,
) -> torch.Tensor:
    transitions_cpu = transitions.detach().cpu()
    reachable_cpu = reachable_mask.detach().cpu()
    n_states, num_actions = transitions_cpu.shape
    distances = torch.full((n_states, n_states), float(max_q_value), dtype=torch.float32)
    for source in torch.nonzero(reachable_cpu, as_tuple=False).reshape(-1).tolist():
        distances[source, source] = 0.0
        queue: deque[int] = deque([source])
        while queue:
            state = queue.popleft()
            next_distance = distances[source, state] + 1.0
            for action in range(num_actions):
                next_state = int(transitions_cpu[state, action])
                if not bool(reachable_cpu[next_state]):
                    continue
                if next_distance < distances[source, next_state]:
                    distances[source, next_state] = next_distance
                    queue.append(next_state)
    return distances.to(transitions.device)


def make_agent(
    args: argparse.Namespace,
    env: GridworldVectorEnv,
    observation_type: str,
    device: torch.device,
) -> tuple[WangIQEDirectionalAgent, dict[str, Any]]:
    encoder_architecture = "conv" if observation_type == "bev" else "mlp"
    agent_init = {
        "observation_dim": env.observation_dim,
        "num_actions": env.num_actions,
        "n_envs": 1,
        "observation_shape": env.observation_shape,
        "encoder_architecture": encoder_architecture,
        "hidden_dim": args.hidden_dim,
        "encoding_dim": args.encoding_dim,
        "iqe_dim_per_component": args.iqe_dim_per_component,
        "iqe_reduction": args.iqe_reduction,
        "buffer_size": max(args.batch_size, 4),
        "train_batch_size": args.batch_size,
        "learning_rate": args.learning_rate,
        "max_grad_norm": args.max_grad_norm,
        "max_q_value": args.max_q_value,
        "encoding_layer_norm": True,
        "future_goal_fraction": 0.5,
        "iqe_loss_mode": "single_goal",
        "iqe_future_goals_per_transition": 1,
        "one_step_state_loss_weight": 0.0,
        "direction_mode": "learned",
        "verbose": False,
    }
    agent = WangIQEDirectionalAgent(**agent_init, device=device)
    return agent, agent_init


def make_state_iqe_agent(
    args: argparse.Namespace,
    env: GridworldVectorEnv,
    observation_type: str,
    device: torch.device,
) -> tuple[QRLDirectionalAgent, dict[str, Any]]:
    encoder_architecture = "conv" if observation_type == "bev" else "mlp"
    agent_init = {
        "observation_dim": env.observation_dim,
        "num_actions": env.num_actions,
        "n_envs": 1,
        "observation_shape": env.observation_shape,
        "encoder_architecture": encoder_architecture,
        "hidden_dim": args.hidden_dim,
        "encoding_dim": args.encoding_dim,
        "iqe_dim_per_component": args.iqe_dim_per_component,
        "iqe_reduction": args.iqe_reduction,
        "buffer_size": max(args.batch_size, 4),
        "train_batch_size": args.batch_size,
        "learning_rate": args.learning_rate,
        "max_grad_norm": args.max_grad_norm,
        "encoding_layer_norm": True,
        "qrl_global_push_offset": args.qde_global_push_offset,
        "qrl_global_push_beta": args.qde_global_push_beta,
        "qrl_direction_mode": "learned",
        "qrl_direction_weight": args.direction_loss_weight,
        "verbose": False,
    }
    agent = QRLDirectionalAgent(**agent_init, device=device)
    return agent, agent_init


def sample_uniform_batch(
    *,
    batch_size: int,
    walkable_states: torch.Tensor,
    transitions: torch.Tensor,
    device: torch.device,
) -> dict[str, torch.Tensor]:
    state_indices = torch.randint(walkable_states.numel(), (batch_size,), device=device)
    goal_indices = torch.randint(walkable_states.numel(), (batch_size,), device=device)
    states = walkable_states[state_indices]
    goals = walkable_states[goal_indices]
    actions = torch.randint(transitions.shape[1], (batch_size,), device=device)
    next_states = transitions[states, actions]
    goal_actions = torch.randint(transitions.shape[1], (batch_size,), device=device)
    return {
        "states": states,
        "actions": actions,
        "next_states": next_states,
        "goals": goals,
        "goal_actions": goal_actions,
    }


def direction_loss(
    agent: WangIQEDirectionalAgent | QRLDirectionalAgent,
    observations: torch.Tensor,
    next_observations: torch.Tensor,
    actions: torch.Tensor,
) -> torch.Tensor:
    with torch.no_grad():
        state_encodings = agent.encode_state(observations).detach()
        next_state_encodings = agent.encode_state(next_observations).detach()
        targets = next_state_encodings - state_encodings
    predicted = agent.predict_direction(state_encodings, actions)
    return F.mse_loss(predicted, targets)


def compute_oracle_losses(
    *,
    agent: WangIQEDirectionalAgent,
    env: GridworldVectorEnv,
    batch: dict[str, torch.Tensor],
    distances: torch.Tensor,
    transitions: torch.Tensor,
    smooth_l1_beta: float,
    direction_loss_weight: float,
) -> dict[str, torch.Tensor]:
    observations = env.observations_for_states(batch["states"])
    next_observations = env.observations_for_states(batch["next_states"])
    goal_observations = env.observations_for_states(batch["goals"])

    next_for_all_actions = transitions[batch["states"]]
    exact_q = 1.0 + distances[next_for_all_actions, batch["goals"][:, None]]
    exact_q = torch.clamp(exact_q, min=0.0, max=agent._q_max())
    exact_q[batch["states"] == batch["goals"]] = 0.0

    # Oracle value loss: directly regress the model's action costs to exact
    # shortest-path Q*(s,a,g) values from the full known transition graph.
    estimated_q = agent.q_values(observations, goal_observations)
    q_loss = F.smooth_l1_loss(estimated_q, exact_q, beta=smooth_l1_beta)

    # Direction loss: learn phi(s') - phi(s), while stopping representation
    # gradients so this auxiliary model does not shape the value representation.
    dir_loss = direction_loss(agent, observations, next_observations, batch["actions"])

    loss = q_loss + direction_loss_weight * dir_loss
    return {
        "loss": loss,
        "q_loss": q_loss,
        "direction_loss": dir_loss,
    }


def compute_td_uniform_losses(
    *,
    agent: WangIQEDirectionalAgent,
    env: GridworldVectorEnv,
    batch: dict[str, torch.Tensor],
    smooth_l1_beta: float,
    direction_loss_weight: float,
) -> dict[str, torch.Tensor]:
    observations = env.observations_for_states(batch["states"])
    next_observations = env.observations_for_states(batch["next_states"])
    goal_observations = env.observations_for_states(batch["goals"])
    actions = batch["actions"]
    goal_actions = batch["goal_actions"]
    indices = torch.arange(actions.shape[0], device=agent.device)

    state_action_encodings = agent.encode_state_actions(observations)
    next_state_action_encodings = agent.encode_state_actions(next_observations)
    goal_state_action_encodings = agent.encode_state_actions(goal_observations)
    current_encodings = state_action_encodings[indices, actions]
    goal_encodings = goal_state_action_encodings[indices, goal_actions]
    distances = agent.value_head(current_encodings, goal_encodings)

    with torch.no_grad():
        next_distances = agent.value_head(
            next_state_action_encodings,
            goal_encodings[:, None, :],
        )
        targets = 1.0 + next_distances.min(dim=-1).values
        same_state_action = (batch["states"] == batch["goals"]) & (actions == goal_actions)
        targets[same_state_action] = 0.0
        targets = torch.clamp(targets, min=0.0, max=agent._q_max())

    # TD loss: learn distances only from uniformly sampled true environment
    # transitions and uniformly sampled goals, with no exploration bias.
    td_loss = F.smooth_l1_loss(distances, targets, beta=smooth_l1_beta)

    # Direction loss: same auxiliary transition-delta model as oracle training.
    dir_loss = direction_loss(agent, observations, next_observations, actions)

    loss = td_loss + direction_loss_weight * dir_loss
    return {
        "loss": loss,
        "td_loss": td_loss,
        "direction_loss": dir_loss,
        "target_mean": targets.mean(),
        "distance_mean": distances.mean(),
    }


def compute_qde_losses(
    *,
    agent: QRLDirectionalAgent,
    env: GridworldVectorEnv,
    batch: dict[str, torch.Tensor],
    distances: torch.Tensor,
    walkable_states: torch.Tensor,
    smooth_l1_beta: float,
    direction_loss_weight: float,
    local_loss_weight: float,
    goal_loss_weight: float,
    global_push_offset: float,
    global_push_beta: float,
    matrix_goals: bool,
    td_style_goal_loss: bool,
) -> dict[str, torch.Tensor]:
    observations = env.observations_for_states(batch["states"])
    next_observations = env.observations_for_states(batch["next_states"])
    goal_states = walkable_states if matrix_goals else batch["goals"]
    goal_observations = env.observations_for_states(goal_states)

    state_encodings = agent.encode_state(observations)
    next_state_encodings = agent.encode_state(next_observations)
    goal_encodings = agent.encode_goal(goal_observations)

    # Local one-step loss: observed transitions should have distance at most one.
    # The one-sided penalty is the QRL local constraint relu(d(s,s') - 1)^2.
    local_distances = agent.value_head(state_encodings, next_state_encodings)
    local_loss = F.relu(local_distances - 1.0).square().mean()

    if matrix_goals:
        goal_distances = agent.value_head(state_encodings[:, None, :], goal_encodings[None, :, :])
        same_goal_mask = batch["states"][:, None] == goal_states[None, :]
        exact_goal_distances = distances[batch["states"][:, None], goal_states[None, :]]
    else:
        goal_distances = agent.value_head(state_encodings, goal_encodings)
        same_goal_mask = batch["states"] == goal_states
        exact_goal_distances = distances[batch["states"], goal_states]

    if td_style_goal_loss:
        # QRL-style global push: sampled non-identical state-goal pairs are pushed
        # apart with softplus shaping, so already-large distances stop dominating.
        valid_goal_distances = goal_distances[~same_goal_mask]
        if valid_goal_distances.numel() == 0:
            goal_loss = goal_distances.new_zeros(())
        else:
            goal_loss = F.softplus(
                global_push_offset - valid_goal_distances,
                beta=global_push_beta,
            ).mean()
        goal_error = (goal_distances.detach() - exact_goal_distances).abs().mean()
    else:
        # Oracle distance loss: regress state-state IQE distances directly to
        # exact shortest-path distances from the known transition graph.
        goal_loss = F.smooth_l1_loss(
            goal_distances,
            exact_goal_distances,
            beta=smooth_l1_beta,
        )
        goal_error = (goal_distances.detach() - exact_goal_distances).abs().mean()

    # Direction loss: learn phi(s') - phi(s) from state representation and action,
    # with representation gradients stopped for the auxiliary direction model.
    dir_loss = direction_loss(agent, observations, next_observations, batch["actions"])

    loss = (
        local_loss_weight * local_loss
        + goal_loss_weight * goal_loss
        + direction_loss_weight * dir_loss
    )
    return {
        "loss": loss,
        "local_loss": local_loss,
        "goal_loss": goal_loss,
        "direction_loss": dir_loss,
        "goal_error": goal_error,
        "local_distance_mean": local_distances.mean(),
        "goal_distance_mean": goal_distances.mean(),
        "num_goals": goal_distances.new_tensor(float(goal_states.numel())),
        "td_style_goal_loss": goal_distances.new_tensor(float(td_style_goal_loss)),
    }


def evaluate_distances(
    *,
    agent: WangIQEDirectionalAgent,
    env: GridworldVectorEnv,
    distances: torch.Tensor,
    distance_states: torch.Tensor,
    update: int,
    output_dir: Path,
) -> dict[str, float]:
    import matplotlib.pyplot as plt

    was_training = agent.training
    agent.eval()
    with torch.no_grad():
        observations = env.observations_for_states(distance_states).to(agent.device)
        estimated_rows = []
        for start in range(0, observations.shape[0], 32):
            state_chunk = observations[start : start + 32]
            repeated_states = state_chunk.repeat_interleave(observations.shape[0], dim=0)
            repeated_goals = observations.unsqueeze(0).expand(
                state_chunk.shape[0],
                *observations.shape,
            ).reshape(state_chunk.shape[0] * observations.shape[0], *observations.shape[1:])
            values = agent.values(repeated_states, repeated_goals)
            estimated_rows.append(values.reshape(state_chunk.shape[0], observations.shape[0]))
        estimated = torch.cat(estimated_rows, dim=0)
        exact = distances[distance_states[:, None], distance_states[None, :]]
        error = estimated - exact
    if was_training:
        agent.train()

    output_dir.mkdir(parents=True, exist_ok=True)
    np.savez(
        output_dir / f"distance_matrices_update_{update:09d}.npz",
        estimated=estimated.detach().cpu().numpy(),
        exact=exact.detach().cpu().numpy(),
        error=error.detach().cpu().numpy(),
        states=distance_states.detach().cpu().numpy(),
    )
    fig, axes = plt.subplots(1, 3, figsize=(12, 4), constrained_layout=True)
    for axis, title, values in zip(
        axes,
        ("Estimated", "Exact", "Error"),
        (estimated.detach().cpu(), exact.detach().cpu(), error.detach().cpu()),
    ):
        image = axis.imshow(values.numpy(), aspect="auto", origin="lower")
        axis.set_title(title)
        axis.set_xlabel("goal")
        axis.set_ylabel("state")
        fig.colorbar(image, ax=axis)
    fig.savefig(output_dir / f"distance_error_update_{update:09d}.png", dpi=150)
    plt.close(fig)

    return {
        "update": float(update),
        "value_mae": float(error.abs().mean().item()),
        "value_max_abs_error": float(error.abs().max().item()),
    }


def write_history(path: Path, rows: list[dict[str, float]]) -> None:
    if not rows:
        return
    with open(path, "w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def format_loss_parts(losses: dict[str, torch.Tensor]) -> str:
    parts = []
    for key, value in losses.items():
        if value.ndim != 0:
            continue
        parts.append(f"{key}={float(value.detach().cpu()):.4f}")
    return ", ".join(parts)


def average_loss_buffer(loss_buffer: list[dict[str, float]], update: int) -> dict[str, float]:
    if not loss_buffer:
        return {"update": float(update)}
    keys = loss_buffer[0].keys()
    record = {"update": float(update)}
    for key in keys:
        record[key] = float(np.mean([item[key] for item in loss_buffer]))
    return record


def train_one(
    *,
    args: argparse.Namespace,
    training_mode: str,
    observation_type: str,
    device: torch.device,
) -> None:
    run_dir = Path(args.output_dir) / f"{training_mode}_{observation_type}"
    run_dir.mkdir(parents=True, exist_ok=True)
    env = GridworldVectorEnv(
        env_id=args.env_id,
        n_envs=1,
        device=device,
        seed=args.seed,
        gym_gridworlds_path=args.gym_gridworlds_path,
        max_episode_steps=args.max_episode_steps,
        observation_type=observation_type,
    )
    transitions = build_transition_table(env)
    # In gym_gridworlds this mask is non-wall/non-pit, i.e. all walkable cells.
    # Distances between disconnected walkable components remain max_q_value.
    walkable_states = torch.nonzero(env.reachable_mask, as_tuple=False).reshape(-1)
    distances = compute_shortest_distances(transitions, env.reachable_mask, args.max_q_value)
    np.savez(
        run_dir / "true_distances_all_states.npz",
        distances=distances.detach().cpu().numpy(),
        reachable_mask=env.reachable_mask.detach().cpu().numpy(),
        max_q_value=np.asarray(args.max_q_value, dtype=np.float32),
    )
    room_masks, room_centers = infer_grid_room_regions(
        env.reachable_mask.detach().cpu(),
        env.grid_shape,
        args.room_grid_rows,
        args.room_grid_cols,
    )
    del room_masks
    distance_states = torch.as_tensor(list(room_centers.values()), dtype=torch.long, device=device)
    if distance_states.numel() == 0:
        distance_states = walkable_states

    state_iqe_modes = {
        "qde",
        "matrix_qde",
        "qde_uniform",
        "matrix_qde_uniform",
        "td_qde",
        "matrix_td_qde",
    }
    if training_mode in state_iqe_modes:
        agent, agent_init = make_state_iqe_agent(args, env, observation_type, device)
    else:
        agent, agent_init = make_agent(args, env, observation_type, device)
    loss_history: list[dict[str, float]] = []
    eval_history: list[dict[str, float]] = []
    loss_buffer: list[dict[str, float]] = []

    log(f"training {training_mode}/{observation_type} -> {run_dir}", args.quiet)
    for update in range(1, args.num_updates + 1):
        batch = sample_uniform_batch(
            batch_size=args.batch_size,
            walkable_states=walkable_states,
            transitions=transitions,
            device=device,
        )
        if training_mode == "oracle":
            losses = compute_oracle_losses(
                agent=agent,
                env=env,
                batch=batch,
                distances=distances,
                transitions=transitions,
                smooth_l1_beta=args.smooth_l1_beta,
                direction_loss_weight=args.direction_loss_weight,
            )
        elif training_mode == "td_uniform":
            losses = compute_td_uniform_losses(
                agent=agent,
                env=env,
                batch=batch,
                smooth_l1_beta=args.smooth_l1_beta,
                direction_loss_weight=args.direction_loss_weight,
            )
        elif training_mode in state_iqe_modes:
            losses = compute_qde_losses(
                agent=agent,
                env=env,
                batch=batch,
                distances=distances,
                walkable_states=walkable_states,
                smooth_l1_beta=args.smooth_l1_beta,
                direction_loss_weight=args.direction_loss_weight,
                local_loss_weight=args.qde_local_loss_weight,
                goal_loss_weight=args.qde_goal_loss_weight,
                global_push_offset=args.qde_global_push_offset,
                global_push_beta=args.qde_global_push_beta,
                matrix_goals=training_mode in {"matrix_qde", "matrix_qde_uniform", "matrix_td_qde"},
                td_style_goal_loss=training_mode in {"qde_uniform", "matrix_qde_uniform", "td_qde", "matrix_td_qde"},
            )
        else:
            raise ValueError(f"Unknown training mode: {training_mode}")

        agent.optimizer.zero_grad(set_to_none=True)
        losses["loss"].backward()
        if args.max_grad_norm is not None:
            torch.nn.utils.clip_grad_norm_(agent.parameters(), args.max_grad_norm)
        agent.optimizer.step()

        loss_buffer.append({key: float(value.detach().cpu()) for key, value in losses.items()})
        if (
            update == 1
            or update % args.loss_report_interval == 0
            or update == args.num_updates
        ):
            record = average_loss_buffer(loss_buffer, update)
            loss_history.append(record)
            write_history(run_dir / "loss_history.csv", loss_history)
            loss_text = ", ".join(
                f"{key}={value:.4f}"
                for key, value in record.items()
                if key != "update"
            )
            log(
                f"{training_mode}/{observation_type} update {update}: "
                f"average over {len(loss_buffer)} updates: {loss_text}",
                args.quiet,
            )
            loss_buffer.clear()

        if update == 1 or update % args.eval_interval == 0 or update == args.num_updates:
            eval_record = evaluate_distances(
                agent=agent,
                env=env,
                distances=distances,
                distance_states=distance_states,
                update=update,
                output_dir=run_dir,
            )
            eval_history.append(eval_record)
            evaluate_agent(
                agent=agent,
                env=env,
                step=update,
                eval_dir=run_dir,
                debug_batch_size=0,
                distance_eval_max_states=64,
                distance_eval_states=distance_states,
                distance_eval_title=f"{training_mode} room-center distances",
            )
            write_history(run_dir / "distance_error_history.csv", eval_history)
            log(
                f"{training_mode}/{observation_type} eval {update}: "
                f"value_mae={eval_record['value_mae']:.4f}, "
                f"value_max_abs_error={eval_record['value_max_abs_error']:.4f}",
                args.quiet,
            )

    summary = {
        "training_mode": training_mode,
        "agent_class": agent.__class__.__name__,
        "observation_type": observation_type,
        "env_id": args.env_id,
        "num_updates": args.num_updates,
        "batch_size": args.batch_size,
        "loss_report_interval": args.loss_report_interval,
        "eval_interval": args.eval_interval,
        "max_q_value": args.max_q_value,
        "qde_local_loss_weight": args.qde_local_loss_weight if training_mode in state_iqe_modes else None,
        "qde_goal_loss_weight": args.qde_goal_loss_weight if training_mode in state_iqe_modes else None,
        "qde_global_push_offset": args.qde_global_push_offset if training_mode in state_iqe_modes else None,
        "qde_global_push_beta": args.qde_global_push_beta if training_mode in state_iqe_modes else None,
        "room_centers": room_centers,
        "final_eval": eval_history[-1] if eval_history else {},
    }
    (run_dir / "experiment_summary.json").write_text(json.dumps(summary, indent=2))
    save_model_checkpoint(agent, run_dir / "model.pt", agent_init, summary)
    env.close()


def main() -> None:
    args = parse_args()
    if args.seed is not None:
        torch.manual_seed(args.seed)
        np.random.seed(args.seed)
    device = resolve_device(args.device)
    Path(args.output_dir).mkdir(parents=True, exist_ok=True)
    (Path(args.output_dir) / "command_config.json").write_text(json.dumps(vars(args), indent=2))
    for training_mode in args.training_modes:
        for observation_type in args.observation_types:
            train_one(
                args=args,
                training_mode=training_mode,
                observation_type=observation_type,
                device=device,
            )


if __name__ == "__main__":
    main()
