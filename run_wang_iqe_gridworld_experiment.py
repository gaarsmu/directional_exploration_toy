from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch

from gridworld_vector_env import GridworldVectorEnv
from run_mrn_experiment import (
    average_losses,
    format_losses,
    log,
    print_progress,
    resolve_device,
    sample_run_directions,
    save_experiment_summary,
    save_loss_dynamics,
    save_model_checkpoint,
    write_progress_event,
)
from wang_iqe_directional_agent import WangIQEDirectionalAgent
from qrl_directional_agent import QRLDirectionalAgent
from td_iqe_v2_directional_agent import TDIQEV2DirectionalAgent


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--agent",
        choices=("wang_iqe", "qrl_directional", "td_iqe_v2"),
        default="wang_iqe",
    )
    parser.add_argument("--env-id", type=str, default="Gym-Gridworlds/FourRooms-13x13-v0")
    parser.add_argument("--n-envs", type=int, default=16)
    parser.add_argument("--total-time-steps", type=int, default=100_000)
    parser.add_argument("--warm-up-steps", type=int, default=10_000)
    parser.add_argument("--no-warmup-eval", action="store_true")
    parser.add_argument("--learning-starts", type=int, default=2_000)
    parser.add_argument("--n-steps", type=int, default=None)
    parser.add_argument("--n-eval", type=int, default=20_000)
    parser.add_argument("--loss-report-steps", type=int, default=100)
    parser.add_argument("--debug-batch-size", type=int, default=256)
    parser.add_argument("--model-path", type=str, default=None)
    parser.add_argument("--eval-dir", type=str, default="figures_gridworld_wang_iqe")
    parser.add_argument("--buffer-size", type=int, default=100_000)
    parser.add_argument("--train-batch-size", type=int, default=128)
    parser.add_argument("--hidden-dim", type=int, default=128)
    parser.add_argument("--encoding-dim", type=int, default=8)
    parser.add_argument("--observation-type", choices=("one_hot", "bev", "coord"), default="one_hot")
    parser.add_argument("--encoder-architecture", choices=("mlp", "conv"), default=None)
    parser.add_argument("--iqe-dim-per-component", type=int, default=4)
    parser.add_argument("--iqe-reduction", choices=("sum", "maxmean"), default="maxmean")
    parser.add_argument("--learning-rate", type=float, default=3e-3)
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument("--max-q-value", type=float, default=None)
    parser.add_argument("--encoding-layer-norm", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--future-goal-fraction", type=float, default=0.5)
    parser.add_argument("--iqe-loss-mode", choices=("single_goal", "matrix_future"), default="single_goal")
    parser.add_argument("--iqe-future-goals-per-transition", type=int, default=2)
    parser.add_argument("--one-step-state-loss-weight", type=float, default=1.0)
    parser.add_argument("--qrl-local-cost", type=float, default=1.0)
    parser.add_argument("--qrl-epsilon", type=float, default=0.05)
    parser.add_argument("--qrl-lagrange-init", type=float, default=0.01)
    parser.add_argument("--qrl-global-push-offset", type=float, default=15.0)
    parser.add_argument("--qrl-global-push-beta", type=float, default=0.1)
    parser.add_argument("--qrl-dynamics-weight", type=float, default=0.1)
    parser.add_argument("--qrl-direction-mode", choices=("learned", "dynamics"), default="learned")
    parser.add_argument("--qrl-direction-weight", type=float, default=1.0)
    parser.add_argument("--td-iqe-v2-local-cost", type=float, default=1.0)
    parser.add_argument("--td-iqe-v2-local-epsilon", type=float, default=0.05)
    parser.add_argument("--td-iqe-v2-lagrange-init", type=float, default=0.01)
    parser.add_argument("--td-iqe-v2-target-tau", type=float, default=0.005)
    parser.add_argument("--td-iqe-v2-smooth-l1-beta", type=float, default=0.1)
    parser.add_argument("--direction-mode", choices=("learned", "natural"), default="natural")
    parser.add_argument("--action-temperature", type=float, default=0.0)
    parser.add_argument("--direction-noise", type=float, default=0.0)
    parser.add_argument("--direction-selection", choices=("random", "covariance"), default="random")
    parser.add_argument("--random-direction-sampler", choices=("gauss", "sign"), default="gauss")
    parser.add_argument(
        "--direction-update",
        choices=("fixed", "radial_start", "radial_mean", "less_visited_target"),
        default="fixed",
        help=(
            "How to update the exploration direction during an episode. "
            "fixed keeps the sampled direction. radial_start uses phi(s)-phi(start). "
            "radial_mean uses phi(s)-mean_phi over the trajectory so far. "
            "less_visited_target samples a reachable target state by inverse true counts."
        ),
    )
    parser.add_argument("--covariance-direction-candidates", type=int, default=64)
    parser.add_argument("--covariance-direction-eps", type=float, default=1e-3)
    parser.add_argument("--covariance-direction-temperature", type=float, default=0.0)
    parser.add_argument("--covariance-direction-buffer-size", type=int, default=4096)
    parser.add_argument("--covariance-direction-min-buffer", type=int, default=32)
    parser.add_argument("--track-direction-progress", action="store_true")
    parser.add_argument("--max-episode-steps", type=int, default=None)
    parser.add_argument("--gym-gridworlds-path", type=str, default="/scratch/work/mustafa3/gym_gridworlds")
    parser.add_argument("--distance-eval-max-states", type=int, default=256)
    parser.add_argument("--distance-eval-room-centers", action="store_true")
    parser.add_argument("--room-grid-rows", type=int, default=3)
    parser.add_argument("--room-grid-cols", type=int, default=3)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--quiet", action="store_true")
    parser.add_argument("--progress-file", type=str, default=None)
    return parser.parse_args()


def stack_batch(items: list[dict[str, torch.Tensor]]) -> dict[str, torch.Tensor]:
    batch = defaultdict(list)
    for item in items:
        for key, value in item.items():
            batch[key].append(value)
    return {key: torch.stack(values) for key, values in batch.items()}


def sample_less_visited_states(
    visit_counts: torch.Tensor,
    reachable_mask: torch.Tensor,
    n_samples: int,
) -> torch.Tensor:
    weights = torch.zeros_like(visit_counts, dtype=torch.float32)
    weights[reachable_mask] = 1.0 / (visit_counts[reachable_mask].float() + 1.0)
    if torch.sum(weights) <= 0:
        weights[reachable_mask] = 1.0
    return torch.multinomial(weights, n_samples, replacement=True)


def encode_states(
    agent: WangIQEDirectionalAgent | QRLDirectionalAgent,
    env: GridworldVectorEnv,
    states: torch.Tensor,
) -> torch.Tensor:
    return agent.encode_state(env.observations_for_states(states))


def positive_iqe_direction(direction: torch.Tensor) -> torch.Tensor:
    """Keep a random nonempty subset of positive IQE coordinate increases."""
    positive = torch.clamp(direction, min=0.0)
    flat = positive.reshape(-1, positive.shape[-1]).clone()
    for row_index in range(flat.shape[0]):
        positive_coordinates = torch.nonzero(flat[row_index] > 0, as_tuple=False).reshape(-1)
        if positive_coordinates.numel() == 0:
            continue
        n_active = int(
            torch.randint(
                1,
                positive_coordinates.numel() + 1,
                (),
                device=flat.device,
            ).item()
        )
        selected = positive_coordinates[
            torch.randperm(positive_coordinates.numel(), device=flat.device)[:n_active]
        ]
        mask = torch.zeros_like(flat[row_index], dtype=torch.bool)
        mask[selected] = True
        flat[row_index] = torch.where(mask, flat[row_index], torch.zeros_like(flat[row_index]))
    return flat.reshape_as(positive)


def save_coverage_dynamics(
    coverage_history: list[dict[str, float]],
    eval_dir: str | Path,
) -> None:
    if not coverage_history:
        return
    import matplotlib.pyplot as plt

    eval_path = Path(eval_dir)
    eval_path.mkdir(parents=True, exist_ok=True)
    with open(eval_path / "coverage_history.csv", "w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(coverage_history[0].keys()))
        writer.writeheader()
        writer.writerows(coverage_history)
    steps = [item["step"] for item in coverage_history]
    covered = [item["covered_states"] for item in coverage_history]
    reachable = [item["reachable_states"] for item in coverage_history]
    fig, axis = plt.subplots(figsize=(9, 4), constrained_layout=True)
    axis.plot(steps, covered, label="covered reachable states")
    axis.plot(steps, reachable, label="reachable states", linestyle="--", alpha=0.6)
    axis.set_xlabel("environment steps")
    axis.set_ylabel("states")
    axis.set_title("Gridworld reachable-state coverage")
    axis.grid(True, alpha=0.3)
    axis.legend()
    fig.savefig(eval_path / "coverage_dynamics.png", dpi=150)
    plt.close(fig)


def save_report_coverage_dynamics(
    report_coverage_history: list[dict[str, float]],
    eval_dir: str | Path,
) -> None:
    if not report_coverage_history:
        return
    import matplotlib.pyplot as plt

    eval_path = Path(eval_dir)
    with open(eval_path / "report_coverage_history.csv", "w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(report_coverage_history[0].keys()))
        writer.writeheader()
        writer.writerows(report_coverage_history)
    steps = [item["step"] for item in report_coverage_history]
    recent = [item["recent_nonzero_states"] for item in report_coverage_history]
    total = [item["total_covered_states"] for item in report_coverage_history]
    fig, axis = plt.subplots(figsize=(9, 4), constrained_layout=True)
    axis.plot(steps, recent, label="recent reachable states")
    axis.plot(steps, total, label="total reachable states")
    axis.set_xlabel("environment steps")
    axis.set_ylabel("states")
    axis.set_title("Coverage at loss reports")
    axis.grid(True, alpha=0.3)
    axis.legend()
    fig.savefig(eval_path / "report_coverage_dynamics.png", dpi=150)
    plt.close(fig)


def corner_state_indices(grid_shape: tuple[int, int]) -> dict[str, int]:
    n_rows, n_cols = grid_shape
    return {
        "top_left": 0,
        "top_right": n_cols - 1,
        "bottom_left": (n_rows - 1) * n_cols,
        "bottom_right": n_rows * n_cols - 1,
    }


def format_grid_counts(
    counts: torch.Tensor,
    grid_shape: tuple[int, int],
    reachable_mask: torch.Tensor,
    width: int = 4,
) -> str:
    counts_cpu = counts.detach().cpu().reshape(grid_shape)
    reachable_cpu = reachable_mask.detach().cpu().reshape(grid_shape)
    rows = []
    for row in range(grid_shape[0]):
        cells = []
        for col in range(grid_shape[1]):
            if bool(reachable_cpu[row, col]):
                cells.append(f"{int(counts_cpu[row, col]):{width}d}")
            else:
                cells.append(" " * (width - 1) + "#")
        rows.append("[" + " ".join(cells) + "]")
    return "\n".join(rows)


def update_corner_first_visits(
    corner_first_visits: dict[str, int | None],
    corner_states: dict[str, int],
    visited: torch.Tensor,
    step: int,
    quiet: bool,
) -> None:
    for name, state in corner_states.items():
        if corner_first_visits[name] is None and bool(visited[state].item()):
            corner_first_visits[name] = step
            log(f"\n{name} corner first visited at step {step}", quiet)


def infer_grid_room_regions(
    reachable_mask: torch.Tensor,
    grid_shape: tuple[int, int],
    room_grid_rows: int,
    room_grid_cols: int,
) -> tuple[dict[str, torch.Tensor], dict[str, int]]:
    if room_grid_rows <= 0 or room_grid_cols <= 0:
        raise ValueError("room_grid_rows and room_grid_cols must be positive.")

    reachable_grid = reachable_mask.detach().cpu().reshape(grid_shape)
    n_rows, n_cols = grid_shape
    row_counts = reachable_grid.sum(dim=1)
    col_counts = reachable_grid.sum(dim=0)
    row_threshold = max(1, n_cols // 3)
    col_threshold = max(1, n_rows // 3)
    divider_rows = [
        index
        for index in range(1, n_rows - 1)
        if int(row_counts[index]) <= row_threshold
    ]
    divider_cols = [
        index
        for index in range(1, n_cols - 1)
        if int(col_counts[index]) <= col_threshold
    ]
    if len(divider_rows) < room_grid_rows - 1 or len(divider_cols) < room_grid_cols - 1:
        raise ValueError(
            "Could not infer enough room dividers from reachable_mask. "
            "Use this option on regular grid-of-rooms maps."
        )

    divider_rows = divider_rows[: room_grid_rows - 1]
    divider_cols = divider_cols[: room_grid_cols - 1]
    row_bounds = [0, *divider_rows, n_rows - 1]
    col_bounds = [0, *divider_cols, n_cols - 1]
    room_masks: dict[str, torch.Tensor] = {}
    room_centers: dict[str, int] = {}

    for room_row in range(room_grid_rows):
        row_start = row_bounds[room_row] + 1
        row_end = row_bounds[room_row + 1] - 1
        for room_col in range(room_grid_cols):
            col_start = col_bounds[room_col] + 1
            col_end = col_bounds[room_col + 1] - 1
            name = f"room_{room_row}_{room_col}"
            mask_grid = torch.zeros(grid_shape, dtype=torch.bool)
            mask_grid[row_start : row_end + 1, col_start : col_end + 1] = reachable_grid[
                row_start : row_end + 1,
                col_start : col_end + 1,
            ]
            mask = mask_grid.reshape(-1)
            room_masks[name] = mask.to(reachable_mask.device)

            states = torch.nonzero(mask, as_tuple=False).squeeze(-1)
            center_row = 0.5 * (row_start + row_end)
            center_col = 0.5 * (col_start + col_end)
            state_rows = torch.div(states, n_cols, rounding_mode="floor").float()
            state_cols = (states % n_cols).float()
            nearest = torch.argmin((state_rows - center_row) ** 2 + (state_cols - center_col) ** 2)
            room_centers[name] = int(states[nearest].item())

    return room_masks, room_centers


def count_reached_rooms(visited: torch.Tensor, room_masks: dict[str, torch.Tensor]) -> int:
    return sum(
        1 for mask in room_masks.values()
        if bool(torch.any(visited & mask.to(visited.device)).item())
    )


def evaluate_agent(
    agent: WangIQEDirectionalAgent,
    env: GridworldVectorEnv,
    step: int,
    eval_dir: str | Path,
    debug_batch_size: int,
    distance_eval_max_states: int,
    visited: torch.Tensor | None = None,
    distance_eval_states: torch.Tensor | None = None,
    distance_eval_title: str = "Estimated reachable-state distances",
) -> None:
    eval_path = Path(eval_dir)
    eval_path.mkdir(parents=True, exist_ok=True)
    was_training = agent.training
    agent.eval()
    reachable_states = torch.nonzero(env.reachable_mask, as_tuple=False).squeeze(-1)
    if distance_eval_states is None:
        distance_states = reachable_states
        if distance_states.numel() > distance_eval_max_states:
            distance_states = distance_states[:distance_eval_max_states]
    else:
        distance_states = distance_eval_states.to(env.reachable_mask.device, dtype=torch.long)
    with torch.no_grad():
        encoding_observations = env.observations_for_states(reachable_states).to(agent.device)
        distance_observations = env.observations_for_states(distance_states).to(agent.device)
        encodings = agent.encode_state(encoding_observations)
        estimated = []
        for start in range(0, distance_observations.shape[0], 32):
            state_chunk = distance_observations[start : start + 32]
            repeated_states = state_chunk.repeat_interleave(distance_observations.shape[0], dim=0)
            repeated_goals = distance_observations.unsqueeze(0).expand(
                state_chunk.shape[0],
                *distance_observations.shape,
            ).reshape(
                state_chunk.shape[0] * distance_observations.shape[0],
                *distance_observations.shape[1:],
            )
            values = agent.values(repeated_states, repeated_goals)
            estimated.append(values.reshape(state_chunk.shape[0], distance_observations.shape[0]))
        estimated_steps = torch.cat(estimated, dim=0)
    if was_training:
        agent.train()

    _save_grid_encoding_figure(
        encodings.detach().cpu(),
        reachable_states.cpu(),
        env.grid_shape,
        env.reachable_mask.detach().cpu(),
        step,
        eval_path,
        visited.detach().cpu() if visited is not None else None,
    )
    _save_distance_figure(estimated_steps.detach().cpu(), step, eval_path, distance_eval_title)
    if debug_batch_size > 0 and len(agent.data_buffer) >= 4:
        rows = agent.compute_debug_rows(agent.data_buffer.sample(min(debug_batch_size, len(agent.data_buffer))))
        if rows:
            with open(eval_path / f"debug_batch_step_{step:09d}.csv", "w", newline="") as file:
                writer = csv.DictWriter(file, fieldnames=list(rows[0].keys()))
                writer.writeheader()
                writer.writerows(rows)


def _save_distance_figure(
    values: torch.Tensor,
    step: int,
    eval_path: Path,
    title: str,
) -> None:
    import matplotlib.pyplot as plt

    fig, axis = plt.subplots(figsize=(5, 4), constrained_layout=True)
    image = axis.imshow(values.numpy(), aspect="auto", origin="lower")
    axis.set_title(title)
    axis.set_xlabel("goal index")
    axis.set_ylabel("state index")
    fig.colorbar(image, ax=axis)
    fig.savefig(eval_path / f"distances_step_{step:09d}.png", dpi=150)
    plt.close(fig)


def _save_grid_encoding_figure(
    encodings: torch.Tensor,
    states: torch.Tensor,
    grid_shape: tuple[int, int],
    reachable_mask: torch.Tensor,
    step: int,
    eval_path: Path,
    visited: torch.Tensor | None = None,
) -> None:
    import matplotlib.pyplot as plt

    n_coords = encodings.shape[1]
    total_panels = n_coords + (1 if visited is not None else 0)
    n_cols = min(4, total_panels)
    n_rows = (total_panels + n_cols - 1) // n_cols
    fig, axes = plt.subplots(
        n_rows,
        n_cols,
        figsize=(3.2 * n_cols, 3.0 * n_rows),
        constrained_layout=True,
    )
    axes = np.asarray(axes, dtype=object).reshape(-1).tolist()
    full_reachable = reachable_mask.reshape(-1).bool()
    cmap = plt.get_cmap("coolwarm").copy()
    cmap.set_bad(color="lightgray")
    panel_index = 0

    if visited is not None:
        axis = axes[panel_index]
        visit_values = torch.full((full_reachable.numel(),), float("nan"))
        visited_flat = visited.reshape(-1).bool()
        visit_values[full_reachable] = 0.0
        visit_values[visited_flat & full_reachable] = 1.0
        image = axis.imshow(visit_values.reshape(grid_shape).numpy(), origin="upper", cmap="viridis", vmin=0.0, vmax=1.0)
        axis.set_title("visited")
        axis.set_xticks([])
        axis.set_yticks([])
        fig.colorbar(image, ax=axis, fraction=0.046, pad=0.04)
        panel_index += 1

    for coord in range(n_coords):
        axis = axes[panel_index + coord]
        values = torch.full((full_reachable.numel(),), float("nan"))
        values[states.long()] = encodings[:, coord]
        values[~full_reachable] = float("nan")
        grid_values = values.reshape(grid_shape).numpy()
        image = axis.imshow(grid_values, origin="upper", cmap=cmap)
        axis.set_title(f"coord {coord}")
        axis.set_xticks([])
        axis.set_yticks([])
        fig.colorbar(image, ax=axis, fraction=0.046, pad=0.04)

    for axis in axes[panel_index + n_coords:]:
        axis.axis("off")

    fig.suptitle("Mean action embedding coordinates on grid")
    fig.savefig(eval_path / f"encodings_step_{step:09d}.png", dpi=150)
    plt.close(fig)


def run_experiment(args: argparse.Namespace) -> dict[str, Any]:
    if args.seed is not None:
        torch.manual_seed(args.seed)
    device = resolve_device(args.device)
    env = GridworldVectorEnv(
        env_id=args.env_id,
        n_envs=args.n_envs,
        device=device,
        seed=args.seed,
        gym_gridworlds_path=args.gym_gridworlds_path,
        max_episode_steps=args.max_episode_steps,
        observation_type=args.observation_type,
    )
    encoder_architecture = args.encoder_architecture
    if encoder_architecture is None:
        encoder_architecture = "conv" if args.observation_type == "bev" else "mlp"
    common_agent_kwargs = {
        "observation_dim": env.observation_dim,
        "num_actions": env.num_actions,
        "n_envs": args.n_envs,
        "observation_shape": env.observation_shape,
        "encoder_architecture": encoder_architecture,
        "hidden_dim": args.hidden_dim,
        "encoding_dim": args.encoding_dim,
        "iqe_dim_per_component": args.iqe_dim_per_component,
        "iqe_reduction": args.iqe_reduction,
        "buffer_size": args.buffer_size,
        "train_batch_size": args.train_batch_size,
        "learning_rate": args.learning_rate,
        "max_grad_norm": args.max_grad_norm,
        "encoding_layer_norm": args.encoding_layer_norm,
        "verbose": not args.quiet,
        "device": device,
    }
    if args.agent == "qrl_directional":
        agent = QRLDirectionalAgent(
            **common_agent_kwargs,
            qrl_local_cost=args.qrl_local_cost,
            qrl_epsilon=args.qrl_epsilon,
            qrl_lagrange_init=args.qrl_lagrange_init,
            qrl_global_push_offset=args.qrl_global_push_offset,
            qrl_global_push_beta=args.qrl_global_push_beta,
            qrl_dynamics_weight=args.qrl_dynamics_weight,
            qrl_direction_mode=args.qrl_direction_mode,
            qrl_direction_weight=args.qrl_direction_weight,
        )
    elif args.agent == "td_iqe_v2":
        effective_max_q_value = (
            float(args.max_episode_steps)
            if args.max_episode_steps is not None
            else float(args.max_q_value or env.n_states)
        )
        agent = TDIQEV2DirectionalAgent(
            **common_agent_kwargs,
            max_q_value=effective_max_q_value,
            future_goal_fraction=args.future_goal_fraction,
            iqe_future_goals_per_transition=args.iqe_future_goals_per_transition,
            one_step_state_loss_weight=args.one_step_state_loss_weight,
            direction_mode=args.direction_mode,
            td_smooth_l1_beta=args.td_iqe_v2_smooth_l1_beta,
            local_cost=args.td_iqe_v2_local_cost,
            local_epsilon=args.td_iqe_v2_local_epsilon,
            lagrange_init=args.td_iqe_v2_lagrange_init,
            target_tau=args.td_iqe_v2_target_tau,
        )
    else:
        effective_max_q_value = (
            float(args.max_episode_steps)
            if args.max_episode_steps is not None
            else float(args.max_q_value or env.n_states)
        )
        agent = WangIQEDirectionalAgent(
            **common_agent_kwargs,
            max_q_value=effective_max_q_value,
            future_goal_fraction=args.future_goal_fraction,
            iqe_loss_mode=args.iqe_loss_mode,
            iqe_future_goals_per_transition=args.iqe_future_goals_per_transition,
            one_step_state_loss_weight=args.one_step_state_loss_weight,
            direction_mode=args.direction_mode,
        )
    agent_init = {
        "observation_dim": env.observation_dim,
        "num_actions": env.num_actions,
        "n_envs": args.n_envs,
        "observation_shape": env.observation_shape,
        "encoder_architecture": encoder_architecture,
        "hidden_dim": args.hidden_dim,
        "encoding_dim": args.encoding_dim,
        "iqe_dim_per_component": args.iqe_dim_per_component,
        "iqe_reduction": args.iqe_reduction,
        "buffer_size": args.buffer_size,
        "train_batch_size": args.train_batch_size,
        "learning_rate": args.learning_rate,
        "max_grad_norm": args.max_grad_norm,
        "encoding_layer_norm": args.encoding_layer_norm,
        "verbose": not args.quiet,
    }
    if args.agent == "qrl_directional":
        agent_init.update(
            {
                "qrl_local_cost": args.qrl_local_cost,
                "qrl_epsilon": args.qrl_epsilon,
                "qrl_lagrange_init": args.qrl_lagrange_init,
                "qrl_global_push_offset": args.qrl_global_push_offset,
                "qrl_global_push_beta": args.qrl_global_push_beta,
                "qrl_dynamics_weight": args.qrl_dynamics_weight,
                "qrl_direction_mode": args.qrl_direction_mode,
                "qrl_direction_weight": args.qrl_direction_weight,
            }
        )
    elif args.agent == "td_iqe_v2":
        agent_init.update(
            {
                "max_q_value": effective_max_q_value,
                "future_goal_fraction": args.future_goal_fraction,
                "iqe_future_goals_per_transition": args.iqe_future_goals_per_transition,
                "one_step_state_loss_weight": args.one_step_state_loss_weight,
                "direction_mode": args.direction_mode,
                "td_smooth_l1_beta": args.td_iqe_v2_smooth_l1_beta,
                "local_cost": args.td_iqe_v2_local_cost,
                "local_epsilon": args.td_iqe_v2_local_epsilon,
                "lagrange_init": args.td_iqe_v2_lagrange_init,
                "target_tau": args.td_iqe_v2_target_tau,
            }
        )
    else:
        agent_init.update(
            {
                "max_q_value": effective_max_q_value,
                "future_goal_fraction": args.future_goal_fraction,
                "iqe_loss_mode": args.iqe_loss_mode,
                "iqe_future_goals_per_transition": args.iqe_future_goals_per_transition,
                "one_step_state_loss_weight": args.one_step_state_loss_weight,
                "direction_mode": args.direction_mode,
            }
        )
    n_steps = args.n_envs if args.n_steps is None else args.n_steps
    learning_starts = args.warm_up_steps if args.learning_starts is None else args.learning_starts
    observations = env.reset()
    run_directions = sample_run_directions(
        agent=agent,
        n_envs=args.n_envs,
        encoding_dim=args.encoding_dim,
        device=device,
        direction_selection=args.direction_selection,
        covariance_direction_candidates=args.covariance_direction_candidates,
        covariance_direction_eps=args.covariance_direction_eps,
        covariance_direction_temperature=args.covariance_direction_temperature,
        covariance_direction_buffer_size=args.covariance_direction_buffer_size,
        covariance_direction_min_buffer=args.covariance_direction_min_buffer,
        random_direction_sampler=args.random_direction_sampler,
    )
    with torch.no_grad():
        initial_encodings = agent.encode_state(observations)
    trajectory_start_encodings = initial_encodings.clone()
    trajectory_encoding_sums = initial_encodings.clone()
    trajectory_encoding_counts = torch.ones(args.n_envs, 1, dtype=torch.float32, device=device)
    env_ids = torch.arange(args.n_envs, device=device)
    episode_ids = torch.zeros(args.n_envs, dtype=torch.long, device=device)
    episode_steps = torch.zeros(args.n_envs, dtype=torch.long, device=device)
    collected_steps = 0
    steps_since_update = 0
    update_count = 0
    eval_count = 0
    next_eval_step = args.n_eval
    direction_progress_resets = 0
    visited = torch.zeros(env.n_states, dtype=torch.bool, device=device)
    report_visits = torch.zeros(env.n_states, dtype=torch.long, device=device)
    total_visit_counts = torch.zeros(env.n_states, dtype=torch.long, device=device)
    visited[env.states] = True
    total_visit_counts.index_add_(0, env.states, torch.ones_like(env.states, dtype=torch.long))
    report_visits.index_add_(0, env.states, torch.ones_like(env.states, dtype=torch.long))
    target_states = torch.full((args.n_envs,), -1, dtype=torch.long, device=device)
    target_encodings = torch.zeros(args.n_envs, args.encoding_dim, dtype=torch.float32, device=device)
    if args.direction_update == "less_visited_target":
        target_states = sample_less_visited_states(total_visit_counts, env.reachable_mask, args.n_envs)
        with torch.no_grad():
            target_encodings = encode_states(agent, env, target_states)
            run_directions = positive_iqe_direction(target_encodings - trajectory_start_encodings)
        zero_targets = torch.linalg.norm(run_directions, dim=-1) <= 1e-8
        if torch.any(zero_targets):
            run_directions[zero_targets] = sample_run_directions(
                agent=agent,
                n_envs=int(zero_targets.sum()),
                encoding_dim=args.encoding_dim,
                device=device,
                direction_selection="random",
                covariance_direction_candidates=args.covariance_direction_candidates,
                covariance_direction_eps=args.covariance_direction_eps,
                covariance_direction_temperature=args.covariance_direction_temperature,
                covariance_direction_buffer_size=args.covariance_direction_buffer_size,
                covariance_direction_min_buffer=args.covariance_direction_min_buffer,
                random_direction_sampler=args.random_direction_sampler,
            )
    corner_states = corner_state_indices(env.grid_shape)
    corner_first_visits: dict[str, int | None] = {
        name: 0 if bool(visited[state].item()) else None
        for name, state in corner_states.items()
    }
    room_masks: dict[str, torch.Tensor] = {}
    room_centers: dict[str, int] = {}
    distance_eval_states: torch.Tensor | None = None
    distance_eval_title = "Estimated reachable-state distances"
    if args.distance_eval_room_centers:
        room_masks, room_centers = infer_grid_room_regions(
            env.reachable_mask,
            env.grid_shape,
            args.room_grid_rows,
            args.room_grid_cols,
        )
        distance_eval_states = torch.tensor(
            list(room_centers.values()),
            dtype=torch.long,
            device=device,
        )
        distance_eval_title = "Estimated room-center distances"
    reachable_total = int(env.reachable_mask.sum())
    total_rooms = len(room_masks)
    reached_rooms = count_reached_rooms(visited, room_masks) if room_masks else 0
    coverage_history = [
        {
            "step": 0.0,
            "covered_states": float((visited & env.reachable_mask).sum()),
            "reachable_states": float(reachable_total),
            "reached_rooms": float(reached_rooms),
            "total_rooms": float(total_rooms),
        }
    ]
    report_coverage_history: list[dict[str, float]] = []
    loss_history: list[dict[str, float]] = []
    losses_since_report: list[dict[str, float]] = []
    rollout: list[dict[str, torch.Tensor]] = []
    write_progress_event(args.progress_file, "started", collected_steps)
    has_warmup_eval = args.no_warmup_eval or args.warm_up_steps <= 0
    if has_warmup_eval:
        evaluate_agent(
            agent,
            env,
            0,
            args.eval_dir,
            args.debug_batch_size,
            args.distance_eval_max_states,
            visited=visited,
            distance_eval_states=distance_eval_states,
            distance_eval_title=distance_eval_title,
        )
        eval_count += 1
        write_progress_event(args.progress_file, "eval_completed", collected_steps, eval_count)
    print_progress(collected_steps, args.total_time_steps, args.quiet)

    while collected_steps < args.total_time_steps:
        is_warmup = collected_steps < args.warm_up_steps
        policy_directions = run_directions
        if not is_warmup and args.direction_update != "fixed":
            with torch.no_grad():
                current_encodings = agent.encode_state(observations)
                if args.direction_update == "radial_start":
                    policy_directions = positive_iqe_direction(current_encodings - trajectory_start_encodings)
                elif args.direction_update == "radial_mean":
                    mean_encodings = trajectory_encoding_sums / trajectory_encoding_counts.clamp_min(1.0)
                    policy_directions = positive_iqe_direction(current_encodings - mean_encodings)
                elif args.direction_update == "less_visited_target":
                    policy_directions = run_directions
                small_direction = torch.linalg.norm(policy_directions, dim=-1) <= 1e-8
                if torch.any(small_direction):
                    policy_directions = policy_directions.clone()
                    policy_directions[small_direction] = run_directions[small_direction]
        current_states = env.states.clone()
        actions = (
            agent.random_actions()
            if is_warmup
            else agent.act_toward_directions(
                observations,
                policy_directions,
                action_temperature=args.action_temperature,
                direction_noise=args.direction_noise,
            )
        )
        transition_episode_steps = episode_steps.clone()
        next_observations, rewards, terminated, truncated, info = env.step(actions)
        transitions = actions.numel()
        collected_steps += transitions
        episode_steps += 1

        should_track_progress = args.track_direction_progress or args.direction_update == "less_visited_target"
        if should_track_progress and not is_warmup:
            with torch.no_grad():
                previous_encodings = agent.encode_state(observations)
                next_step_encodings = agent.encode_state(next_observations)
                previous_projection = torch.sum(policy_directions * previous_encodings, dim=-1)
                next_projection = torch.sum(policy_directions * next_step_encodings, dim=-1)
                stalled = next_projection <= previous_projection
            if torch.any(stalled):
                if args.direction_update == "less_visited_target":
                    run_directions[stalled] = positive_iqe_direction(
                        target_encodings[stalled] - next_step_encodings[stalled]
                    )
                    zero_recomputed = stalled & (torch.linalg.norm(run_directions, dim=-1) <= 1e-8)
                    if torch.any(zero_recomputed):
                        run_directions[zero_recomputed] = sample_run_directions(
                            agent=agent,
                            n_envs=int(zero_recomputed.sum()),
                            encoding_dim=args.encoding_dim,
                            device=device,
                            direction_selection="random",
                            covariance_direction_candidates=args.covariance_direction_candidates,
                            covariance_direction_eps=args.covariance_direction_eps,
                            covariance_direction_temperature=args.covariance_direction_temperature,
                            covariance_direction_buffer_size=args.covariance_direction_buffer_size,
                            covariance_direction_min_buffer=args.covariance_direction_min_buffer,
                            random_direction_sampler=args.random_direction_sampler,
                        )
                else:
                    run_directions[stalled] = sample_run_directions(
                        agent=agent,
                        n_envs=int(stalled.sum()),
                        encoding_dim=args.encoding_dim,
                        device=device,
                        direction_selection=args.direction_selection,
                        covariance_direction_candidates=args.covariance_direction_candidates,
                        covariance_direction_eps=args.covariance_direction_eps,
                        covariance_direction_temperature=args.covariance_direction_temperature,
                        covariance_direction_buffer_size=args.covariance_direction_buffer_size,
                        covariance_direction_min_buffer=args.covariance_direction_min_buffer,
                        random_direction_sampler=args.random_direction_sampler,
                    )
                direction_progress_resets += int(stalled.sum())

        visited[info["states"]] = True
        total_visit_counts.index_add_(0, info["states"], torch.ones_like(info["states"], dtype=torch.long))
        report_visits.index_add_(0, info["states"], torch.ones_like(info["states"], dtype=torch.long))
        reached_rooms = count_reached_rooms(visited, room_masks) if room_masks else 0
        update_corner_first_visits(
            corner_first_visits,
            corner_states,
            visited,
            collected_steps,
            args.quiet,
        )
        steps_since_update += transitions
        rollout.append(
            {
                "observations": observations,
                "actions": actions,
                "next_observations": next_observations,
                "rewards": rewards,
                "terminated": terminated,
                "truncated": truncated,
                "states": current_states,
                "next_states": info["states"],
                "env_steps": info["steps"],
                "env_ids": env_ids,
                "episode_ids": episode_ids,
                "episode_steps": transition_episode_steps,
            }
        )
        done = terminated | truncated
        post_step_observations = env.observe()
        with torch.no_grad():
            next_encodings = agent.encode_state(next_observations)
            post_step_encodings = agent.encode_state(post_step_observations)
        if torch.any(~done):
            active = ~done
            trajectory_encoding_sums[active] += next_encodings[active]
            trajectory_encoding_counts[active] += 1.0
        if torch.any(done):
            episode_steps[done] = 0
            episode_ids[done] += 1
            trajectory_start_encodings[done] = post_step_encodings[done]
            trajectory_encoding_sums[done] = post_step_encodings[done]
            trajectory_encoding_counts[done] = 1.0
            if args.direction_update == "less_visited_target":
                new_target_states = sample_less_visited_states(
                    total_visit_counts,
                    env.reachable_mask,
                    int(done.sum()),
                )
                target_states[done] = new_target_states
                with torch.no_grad():
                    target_encodings[done] = encode_states(agent, env, new_target_states)
                run_directions[done] = positive_iqe_direction(
                    target_encodings[done] - post_step_encodings[done]
                )
                zero_targets = done & (torch.linalg.norm(run_directions, dim=-1) <= 1e-8)
                if torch.any(zero_targets):
                    run_directions[zero_targets] = sample_run_directions(
                        agent=agent,
                        n_envs=int(zero_targets.sum()),
                        encoding_dim=args.encoding_dim,
                        device=device,
                        direction_selection="random",
                        covariance_direction_candidates=args.covariance_direction_candidates,
                        covariance_direction_eps=args.covariance_direction_eps,
                        covariance_direction_temperature=args.covariance_direction_temperature,
                        covariance_direction_buffer_size=args.covariance_direction_buffer_size,
                        covariance_direction_min_buffer=args.covariance_direction_min_buffer,
                        random_direction_sampler=args.random_direction_sampler,
                    )
            else:
                run_directions[done] = sample_run_directions(
                    agent=agent,
                    n_envs=int(done.sum()),
                    encoding_dim=args.encoding_dim,
                    device=device,
                    direction_selection=args.direction_selection,
                    covariance_direction_candidates=args.covariance_direction_candidates,
                    covariance_direction_eps=args.covariance_direction_eps,
                    covariance_direction_temperature=args.covariance_direction_temperature,
                    covariance_direction_buffer_size=args.covariance_direction_buffer_size,
                    covariance_direction_min_buffer=args.covariance_direction_min_buffer,
                    random_direction_sampler=args.random_direction_sampler,
                )
        observations = post_step_observations

        if steps_since_update >= n_steps:
            batch = stack_batch(rollout)
            if collected_steps >= learning_starts:
                losses = agent.update(batch)
                if losses:
                    record = {"step": float(collected_steps), **losses}
                    loss_history.append(record)
                    losses_since_report.append(record)
                update_count += 1
            else:
                agent.observe(batch)
            rollout.clear()
            steps_since_update = 0

            if losses_since_report and update_count % args.loss_report_steps == 0:
                report_coverage_history.append(
                    {
                        "step": float(collected_steps),
                        "update": float(update_count),
                        "recent_nonzero_states": float((report_visits[env.reachable_mask] > 0).sum()),
                        "total_covered_states": float((visited & env.reachable_mask).sum()),
                        "reachable_states": float(reachable_total),
                        "reached_rooms": float(reached_rooms),
                        "total_rooms": float(total_rooms),
                    }
                )
                log(
                    f"average losses over last {len(losses_since_report)} updates "
                    f"at update {update_count}: {format_losses(average_losses(losses_since_report))}",
                    args.quiet,
                )
                log(
                    f"covered states={(visited & env.reachable_mask).sum().item()}/{reachable_total}",
                    args.quiet,
                )
                if room_masks:
                    log(f"rooms reached={reached_rooms}/{total_rooms}", args.quiet)
                log(
                    "recent coverage counts grid (# = unreachable)\n"
                    + format_grid_counts(report_visits, env.grid_shape, env.reachable_mask),
                    args.quiet,
                )
                report_visits.zero_()
                losses_since_report.clear()

        if not has_warmup_eval and collected_steps >= args.warm_up_steps:
            covered_states = int((visited & env.reachable_mask).sum().item())
            log(
                f"\ncoverage after random warm-up at step {collected_steps}: "
                f"covered states={covered_states}/{reachable_total}",
                args.quiet,
            )
            if room_masks:
                log(f"rooms reached after random warm-up={reached_rooms}/{total_rooms}", args.quiet)
            evaluate_agent(
                agent,
                env,
                collected_steps,
                args.eval_dir,
                args.debug_batch_size,
                args.distance_eval_max_states,
                visited=visited,
                distance_eval_states=distance_eval_states,
                distance_eval_title=distance_eval_title,
            )
            eval_count += 1
            write_progress_event(args.progress_file, "eval_completed", collected_steps, eval_count)
            coverage_history.append(
                {
                    "step": float(collected_steps),
                    "covered_states": float((visited & env.reachable_mask).sum()),
                    "reachable_states": float(reachable_total),
                    "reached_rooms": float(reached_rooms),
                    "total_rooms": float(total_rooms),
                }
            )
            has_warmup_eval = True

        if collected_steps >= next_eval_step:
            evaluate_agent(
                agent,
                env,
                collected_steps,
                args.eval_dir,
                args.debug_batch_size,
                args.distance_eval_max_states,
                visited=visited,
                distance_eval_states=distance_eval_states,
                distance_eval_title=distance_eval_title,
            )
            eval_count += 1
            write_progress_event(args.progress_file, "eval_completed", collected_steps, eval_count)
            coverage_history.append(
                {
                    "step": float(collected_steps),
                    "covered_states": float((visited & env.reachable_mask).sum()),
                    "reachable_states": float(reachable_total),
                    "reached_rooms": float(reached_rooms),
                    "total_rooms": float(total_rooms),
                }
            )
            while next_eval_step <= collected_steps:
                next_eval_step += args.n_eval
        print_progress(collected_steps, args.total_time_steps, args.quiet)

    save_loss_dynamics(loss_history, args.eval_dir)
    save_coverage_dynamics(coverage_history, args.eval_dir)
    save_report_coverage_dynamics(report_coverage_history, args.eval_dir)
    log(
        "\nfinal total coverage counts grid (# = unreachable)\n"
        + format_grid_counts(visited.long(), env.grid_shape, env.reachable_mask, width=2),
        args.quiet,
    )
    log(f"corner_first_visit_steps={corner_first_visits}", args.quiet)
    if room_masks:
        log(f"rooms reached={reached_rooms}/{total_rooms}", args.quiet)
    summary = {
        "algorithm": args.agent,
        "env_id": args.env_id,
        "grid_shape": env.grid_shape,
        "collected_steps": collected_steps,
        "warm_up_steps": args.warm_up_steps,
        "learning_starts": learning_starts,
        "update_count": update_count,
        "eval_count": eval_count,
        "covered_states": (visited & env.reachable_mask).sum(),
        "reachable_states": reachable_total,
        "direction_selection": args.direction_selection,
        "random_direction_sampler": args.random_direction_sampler,
        "direction_update": args.direction_update,
        "direction_mode": args.direction_mode,
        "iqe_loss_mode": (
            "single_goal" if args.agent == "td_iqe_v2"
            else args.iqe_loss_mode if args.agent == "wang_iqe"
            else None
        ),
        "iqe_future_goals_per_transition": (
            args.iqe_future_goals_per_transition
            if args.agent in ("wang_iqe", "td_iqe_v2")
            else None
        ),
        "one_step_state_loss_weight": (
            args.one_step_state_loss_weight
            if args.agent in ("wang_iqe", "td_iqe_v2")
            else None
        ),
        "qrl_direction_mode": args.qrl_direction_mode if args.agent == "qrl_directional" else None,
        "td_iqe_v2_local_cost": (
            args.td_iqe_v2_local_cost if args.agent == "td_iqe_v2" else None
        ),
        "td_iqe_v2_local_epsilon": (
            args.td_iqe_v2_local_epsilon if args.agent == "td_iqe_v2" else None
        ),
        "td_iqe_v2_lagrange_init": (
            args.td_iqe_v2_lagrange_init if args.agent == "td_iqe_v2" else None
        ),
        "td_iqe_v2_target_tau": (
            args.td_iqe_v2_target_tau if args.agent == "td_iqe_v2" else None
        ),
        "td_iqe_v2_smooth_l1_beta": (
            args.td_iqe_v2_smooth_l1_beta if args.agent == "td_iqe_v2" else None
        ),
        "observation_type": args.observation_type,
        "encoder_architecture": encoder_architecture,
        "direction_progress_resets": direction_progress_resets,
        "target_states": target_states,
        "true_visit_counts": total_visit_counts,
        "corner_states": corner_states,
        "corner_first_visit_steps": corner_first_visits,
        "room_centers": room_centers,
        "reached_rooms": reached_rooms,
        "total_rooms": total_rooms,
        "loss_history": loss_history,
        "report_coverage_history": report_coverage_history,
    }
    checkpoint_path = Path(args.model_path) if args.model_path else Path(args.eval_dir) / "model.pt"
    save_experiment_summary(summary, args.eval_dir)
    save_model_checkpoint(agent, checkpoint_path, agent_init, summary)
    write_progress_event(args.progress_file, "finished", collected_steps, eval_count)
    env.close()
    return summary


def main() -> None:
    args = parse_args()
    summary = run_experiment(args)
    log("Gridworld Wang IQE experiment finished", args.quiet)
    log(f"covered_states={summary['covered_states']}/{summary['reachable_states']}", args.quiet)


if __name__ == "__main__":
    main()
