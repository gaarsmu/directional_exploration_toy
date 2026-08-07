from __future__ import annotations

import argparse
import csv
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from generate_gridworld_expert_dataset import DEFAULT_BANK_REPEATS, env_slug
from gridworld_coordinate_dataset import (
    CoordinateDataset,
    GridworldObservationTransform,
    load_coordinate_dataset,
)
from qrl_directional_agent import QRLDirectionalAgent
from run_mrn_experiment import resolve_device, save_model_checkpoint
from run_wang_iqe_gridworld_experiment import infer_grid_room_regions


ENV_IDS = {
    3: "Gym-Gridworlds/Rooms-Labyrinth-3x3-v0",
    5: "Gym-Gridworlds/Rooms-Labyrinth-5x5-v0",
    7: "Gym-Gridworlds/Rooms-Labyrinth-7x7-v0",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train QRL or trajectory-matrix QRL2 from expert coordinate datasets."
    )
    parser.add_argument("--algorithm", choices=("qrl", "qrl2"), required=True)
    parser.add_argument("--room-sizes", nargs="+", type=int, default=[3, 5, 7], choices=(3, 5, 7))
    parser.add_argument(
        "--observation-types",
        nargs="+",
        default=["coord", "ohe"],
        choices=("ohe", "one_hot", "coord", "bev"),
    )
    parser.add_argument(
        "--dataset-dir",
        type=Path,
        default=Path("datasets/gridworld_rooms_expert"),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("experiments/expert_rooms_qrl_qrl2/results"),
    )
    parser.add_argument("--dataset-seed", type=int, default=0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--num-updates", type=int, default=500_000)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--num-future-samples", type=int, default=4)
    parser.add_argument("--loss-report-interval", type=int, default=5_000)
    parser.add_argument("--eval-interval", type=int, default=50_000)
    parser.add_argument("--hidden-dim", type=int, default=128)
    parser.add_argument("--encoding-dim", type=int, default=12)
    parser.add_argument("--iqe-dim-per-component", type=int, default=4)
    parser.add_argument("--iqe-reduction", choices=("sum", "maxmean"), default="maxmean")
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument("--qrl-epsilon", type=float, default=0.05)
    parser.add_argument("--qrl-lagrange-init", type=float, default=0.01)
    parser.add_argument("--direction-loss-weight", type=float, default=1.0)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--quiet", action="store_true")
    return parser.parse_args()


def log(message: str, quiet: bool) -> None:
    if not quiet:
        print(message, flush=True)


@dataclass(frozen=True)
class PlannerData:
    grid: np.ndarray
    coordinates: np.ndarray
    distances: np.ndarray
    action_ids: np.ndarray


def load_planner(path: Path) -> PlannerData:
    with np.load(path, allow_pickle=False) as data:
        return PlannerData(
            grid=data["grid"],
            coordinates=data["coordinates"],
            distances=data["distances"],
            action_ids=data["action_ids"],
        )


def resolve_dataset_paths(
    dataset_dir: Path,
    env_id: str,
    dataset_seed: int,
) -> tuple[Path, Path]:
    repeats = DEFAULT_BANK_REPEATS[env_id]
    slug = env_slug(env_id)
    dataset_path = dataset_dir / f"{slug}_seed{dataset_seed}_passes{repeats}.npz"
    planner_path = dataset_dir / "planners" / f"{slug}.npz"
    missing = [str(path) for path in (dataset_path, planner_path) if not path.exists()]
    if missing:
        raise FileNotFoundError(
            "Missing generated expert data: "
            + ", ".join(missing)
            + ". Run generate_gridworld_expert_dataset.py first."
        )
    return dataset_path, planner_path


class ExpertBatchSampler:
    """Uniform transition sampler with exact trajectory-aware future lookup."""

    def __init__(self, dataset: CoordinateDataset, seed: int) -> None:
        if len(dataset) == 0:
            raise ValueError("expert dataset contains no transitions")
        self.dataset = dataset
        self.rng = np.random.default_rng(seed)
        self.episode_starts = dataset.episode_start_indices[dataset.episode_ids]
        self.episode_lengths = dataset.episode_lengths[dataset.episode_ids]

    def sample(
        self,
        batch_size: int,
        num_future_samples: int,
    ) -> dict[str, np.ndarray]:
        if batch_size <= 0 or num_future_samples <= 0:
            raise ValueError("batch_size and num_future_samples must be positive")
        indices = self.rng.integers(len(self.dataset), size=batch_size)
        random_goal_indices = self.rng.integers(len(self.dataset), size=batch_size)
        starts = self.episode_starts[indices]
        lengths = self.episode_lengths[indices]
        steps = self.dataset.episode_steps[indices]
        remaining = lengths - steps
        if np.any(remaining <= 0):
            raise RuntimeError("sampled an invalid transition at or beyond its episode end")

        offsets = np.ones((batch_size, num_future_samples), dtype=np.int64)
        if num_future_samples > 1:
            random_fraction = self.rng.random((batch_size, num_future_samples - 1))
            offsets[:, 1:] = 1 + np.floor(random_fraction * remaining[:, None]).astype(np.int64)
        future_positions = indices[:, None] + offsets
        episode_ends = starts + lengths
        before_terminal = future_positions < episode_ends[:, None]
        clipped_positions = np.minimum(future_positions, episode_ends[:, None] - 1)
        future_coordinates = self.dataset.observations[clipped_positions].copy()
        terminal_coordinates = self.dataset.next_observations[episode_ends - 1]
        future_coordinates[~before_terminal] = np.broadcast_to(
            terminal_coordinates[:, None, :],
            future_coordinates.shape,
        )[~before_terminal]

        return {
            "observations": self.dataset.observations[indices],
            "next_observations": self.dataset.next_observations[indices],
            "actions": self.dataset.actions[indices],
            "random_goals": self.dataset.observations[random_goal_indices],
            "future_observations": future_coordinates,
            "future_steps": offsets.astype(np.float32),
        }


def make_agent(
    args: argparse.Namespace,
    transform: GridworldObservationTransform,
    num_actions: int,
    observation_type: str,
    device: torch.device,
) -> tuple[QRLDirectionalAgent, dict[str, Any]]:
    canonical_type = "ohe" if observation_type == "one_hot" else observation_type
    if canonical_type == "bev":
        observation_shape = (transform.height, transform.width, 8)
        observation_dim = int(np.prod(observation_shape))
        encoder_architecture = "conv"
    elif canonical_type == "coord":
        observation_shape = (2,)
        observation_dim = 2
        encoder_architecture = "mlp"
    else:
        observation_shape = (transform.n_states,)
        observation_dim = transform.n_states
        encoder_architecture = "mlp"

    agent_init = {
        "observation_dim": observation_dim,
        "num_actions": num_actions,
        "n_envs": 1,
        "observation_shape": observation_shape,
        "encoder_architecture": encoder_architecture,
        "hidden_dim": args.hidden_dim,
        "encoding_dim": args.encoding_dim,
        "iqe_dim_per_component": args.iqe_dim_per_component,
        "iqe_reduction": args.iqe_reduction,
        "buffer_size": max(4, args.batch_size),
        "train_batch_size": args.batch_size,
        "learning_rate": args.learning_rate,
        "max_grad_norm": args.max_grad_norm,
        "encoding_layer_norm": True,
        "qrl_local_cost": 1.0,
        "qrl_epsilon": args.qrl_epsilon,
        "qrl_lagrange_init": args.qrl_lagrange_init,
        "qrl_lagrange_parameterization": "exp",
        "qrl_global_push_offset": 5.0,
        "qrl_global_push_beta": 0.01,
        "qrl_dynamics_weight": 0.0,
        "qrl_direction_mode": "learned",
        "qrl_direction_weight": args.direction_loss_weight,
        "verbose": not args.quiet,
    }
    return QRLDirectionalAgent(**agent_init, device=device), agent_init


def qrl_global_push(distances: torch.Tensor) -> torch.Tensor:
    """Original QRL shaping: 100 * softplus(5 - distance / 100)."""

    return (100.0 * F.softplus(5.0 - distances / 100.0)).mean()


def direction_loss(
    agent: QRLDirectionalAgent,
    state_encodings: torch.Tensor,
    next_state_encodings: torch.Tensor,
    actions: torch.Tensor,
) -> torch.Tensor:
    targets = next_state_encodings.detach() - state_encodings.detach()
    predictions = agent.predict_direction(state_encodings.detach(), actions)
    return F.mse_loss(predictions, targets)


def finish_losses(
    agent: QRLDirectionalAgent,
    global_push_loss: torch.Tensor,
    local_sq_deviation: torch.Tensor,
    direction: torch.Tensor,
    direction_weight: float,
) -> dict[str, torch.Tensor]:
    lagrange = agent.lagrange_multiplier
    local_violation = local_sq_deviation - agent.qrl_epsilon
    local_constraint_loss = lagrange.detach() * local_sq_deviation
    lagrange_loss = -lagrange * local_violation.detach()
    total = global_push_loss + local_constraint_loss + lagrange_loss + direction_weight * direction
    return {
        "loss": total,
        "global_push_loss": global_push_loss,
        "local_constraint_loss": local_constraint_loss,
        "lagrange_loss": lagrange_loss,
        "local_sq_deviation": local_sq_deviation,
        "local_violation": local_violation,
        "direction_loss": direction,
        "lagrange": lagrange,
    }


def compute_qrl_losses(
    agent: QRLDirectionalAgent,
    transform: GridworldObservationTransform,
    batch: dict[str, np.ndarray],
    observation_type: str,
    direction_weight: float,
) -> dict[str, torch.Tensor]:
    observations = transform(batch["observations"], observation_type)
    next_observations = transform(batch["next_observations"], observation_type)
    random_goals = transform(batch["random_goals"], observation_type)
    actions = torch.as_tensor(batch["actions"], dtype=torch.long, device=agent.device)

    state_encodings = agent.encode_state(observations)
    next_encodings = agent.encode_state(next_observations)
    goal_encodings = agent.encode_goal(random_goals)

    negative_distances = agent.value_head(state_encodings, goal_encodings)
    global_push_loss = qrl_global_push(negative_distances)
    local_distances = agent.value_head(state_encodings, next_encodings)
    local_sq_deviation = F.relu(local_distances - 1.0).square().mean()
    directional = direction_loss(agent, state_encodings, next_encodings, actions)
    losses = finish_losses(
        agent,
        global_push_loss,
        local_sq_deviation,
        directional,
        direction_weight,
    )
    losses.update(
        {
            "negative_distance_mean": negative_distances.mean(),
            "local_distance_mean": local_distances.mean(),
            "num_global_pairs": negative_distances.new_tensor(float(negative_distances.numel())),
        }
    )
    return losses


def compute_qrl2_losses(
    agent: QRLDirectionalAgent,
    transform: GridworldObservationTransform,
    batch: dict[str, np.ndarray],
    observation_type: str,
    direction_weight: float,
) -> dict[str, torch.Tensor]:
    observations = transform(batch["observations"], observation_type)
    next_observations = transform(batch["next_observations"], observation_type)
    random_goals = transform(batch["random_goals"], observation_type)
    future_shape = batch["future_observations"].shape
    future_observations = transform(
        batch["future_observations"].reshape(-1, 2),
        observation_type,
    )
    actions = torch.as_tensor(batch["actions"], dtype=torch.long, device=agent.device)
    future_steps = torch.as_tensor(batch["future_steps"], device=agent.device)

    state_encodings = agent.encode_state(observations)
    next_encodings = agent.encode_state(next_observations)
    random_goal_encodings = agent.encode_goal(random_goals)
    flat_future_encodings = agent.encode_goal(future_observations)
    future_encodings = flat_future_encodings.reshape(
        future_shape[0], future_shape[1], agent.encoding_dim
    )

    # QRL2 local constraint: every sampled k-step future should be no farther
    # than its demonstrated path length k. The first future always has k=1.
    future_distances = agent.value_head(state_encodings[:, None, :], future_encodings)
    local_sq_deviation = F.relu(future_distances - future_steps).square().mean()

    # QRL2 global push: cross every anchor with every random goal and every
    # sampled future from the complete batch. Exact self-pairs are excluded.
    global_goal_encodings = torch.cat((random_goal_encodings, flat_future_encodings), dim=0)
    global_goal_coordinates = np.concatenate(
        (batch["random_goals"], batch["future_observations"].reshape(-1, 2)),
        axis=0,
    )
    distance_matrix = agent.value_head.cdist(state_encodings, global_goal_encodings)
    self_pair_mask = torch.as_tensor(
        np.all(batch["observations"][:, None, :] == global_goal_coordinates[None, :, :], axis=-1),
        dtype=torch.bool,
        device=agent.device,
    )
    valid_distances = distance_matrix[~self_pair_mask]
    if valid_distances.numel() == 0:
        raise RuntimeError("QRL2 global pair matrix contains only self-pairs")
    global_push_loss = qrl_global_push(valid_distances)

    directional = direction_loss(agent, state_encodings, next_encodings, actions)
    losses = finish_losses(
        agent,
        global_push_loss,
        local_sq_deviation,
        directional,
        direction_weight,
    )
    losses.update(
        {
            "negative_distance_mean": valid_distances.mean(),
            "local_distance_mean": future_distances.mean(),
            "future_step_mean": future_steps.mean(),
            "num_global_pairs": valid_distances.new_tensor(float(valid_distances.numel())),
        }
    )
    return losses


def average_records(records: list[dict[str, float]], update: int) -> dict[str, float]:
    keys = records[0].keys()
    return {
        "update": float(update),
        **{key: float(np.mean([record[key] for record in records])) for key in keys},
    }


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    with path.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def room_center_data(
    planner: PlannerData,
    room_size: int,
) -> tuple[list[str], np.ndarray, np.ndarray, str]:
    height, width = planner.grid.shape
    reachable = torch.zeros(height * width, dtype=torch.bool)
    state_ids = np.ravel_multi_index(planner.coordinates.T, planner.grid.shape)
    reachable[torch.as_tensor(state_ids, dtype=torch.long)] = True
    _, centers = infer_grid_room_regions(reachable, planner.grid.shape, room_size, room_size)
    labels = list(centers.keys())
    center_state_ids = np.asarray([centers[label] for label in labels], dtype=np.int64)
    center_coordinates = np.column_stack(np.unravel_index(center_state_ids, planner.grid.shape)).astype(
        np.int16
    )
    center_label = f"room_{room_size // 2}_{room_size // 2}"
    return labels, center_state_ids, center_coordinates, center_label


def evaluate_room_centers(
    agent: QRLDirectionalAgent,
    transform: GridworldObservationTransform,
    planner: PlannerData,
    room_size: int,
    observation_type: str,
    update: int,
    run_dir: Path,
) -> dict[str, float]:
    import matplotlib.pyplot as plt

    labels, center_state_ids, center_coordinates, start_label = room_center_data(planner, room_size)
    start_index = labels.index(start_label)
    start_coordinate = center_coordinates[start_index]
    compact_by_state = np.full(planner.grid.size, -1, dtype=np.int32)
    planner_state_ids = np.ravel_multi_index(planner.coordinates.T, planner.grid.shape)
    compact_by_state[planner_state_ids] = np.arange(planner.coordinates.shape[0], dtype=np.int32)
    start_compact = compact_by_state[center_state_ids[start_index]]
    goal_compact = compact_by_state[center_state_ids]
    exact = planner.distances[start_compact, goal_compact].astype(np.float32)

    was_training = agent.training
    agent.eval()
    with torch.no_grad():
        starts = np.repeat(start_coordinate[None, :], len(labels), axis=0)
        estimated = agent.values(
            transform(starts, observation_type),
            transform(center_coordinates, observation_type),
        ).detach().cpu().numpy()
    if was_training:
        agent.train()
    errors = np.abs(estimated - exact)

    rows: list[dict[str, Any]] = []
    for label, true_value, estimate, error in zip(labels, exact, estimated, errors):
        rows.append(
            {
                "target_room": label,
                "true_distance": f"{float(true_value):.3f}",
                "estimated_distance": f"{float(estimate):.3f}",
                "absolute_error": f"{float(error):.3f}",
            }
        )
    rows.append(
        {
            "target_room": "total_absolute_error",
            "true_distance": "",
            "estimated_distance": "",
            "absolute_error": f"{float(errors.sum()):.3f}",
        }
    )
    update_stem = f"room_center_distances_update_{update:09d}"
    write_csv(run_dir / f"{update_stem}.csv", rows)
    write_aligned_table(run_dir / f"{update_stem}.txt", rows)
    write_csv(run_dir / "room_center_distances.csv", rows)
    write_aligned_table(run_dir / "room_center_distances.txt", rows)

    x = np.arange(len(labels))
    fig, axes = plt.subplots(2, 1, figsize=(max(8, len(labels) * 0.42), 7), constrained_layout=True)
    width_bar = 0.42
    axes[0].bar(x - width_bar / 2, exact, width_bar, label="true")
    axes[0].bar(x + width_bar / 2, estimated, width_bar, label="estimated")
    axes[0].set_ylabel("distance")
    axes[0].set_title(f"Distances from {start_label}")
    axes[0].legend()
    axes[1].bar(x, errors, color="tab:red")
    axes[1].set_ylabel("absolute error")
    axes[1].set_title(f"Total absolute error: {errors.sum():.3f}")
    axes[1].set_xticks(x, labels, rotation=75, ha="right")
    figure_path = run_dir / f"{update_stem}.png"
    fig.savefig(figure_path, dpi=160)
    fig.savefig(run_dir / "room_center_distances.png", dpi=160)
    plt.close(fig)

    return {
        "update": float(update),
        "room_center_mae": float(errors.mean()),
        "room_center_sum_absolute_error": float(errors.sum()),
        "room_center_max_absolute_error": float(errors.max()),
    }


def write_aligned_table(path: Path, rows: list[dict[str, Any]]) -> None:
    headers = list(rows[0].keys())
    widths = {
        header: max(len(header), *(len(str(row[header])) for row in rows))
        for header in headers
    }
    lines = ["  ".join(header.ljust(widths[header]) for header in headers)]
    lines.append("  ".join("-" * widths[header] for header in headers))
    for row in rows:
        lines.append("  ".join(str(row[header]).ljust(widths[header]) for header in headers))
    path.write_text("\n".join(lines) + "\n")


def save_loss_figure(path: Path, history: list[dict[str, float]]) -> None:
    import matplotlib.pyplot as plt

    if not history:
        return
    keys = [key for key in history[0] if key != "update"]
    fig, axis = plt.subplots(figsize=(9, 5), constrained_layout=True)
    updates = [row["update"] for row in history]
    for key in keys:
        values = np.asarray([row[key] for row in history])
        if np.all(np.isfinite(values)):
            axis.plot(updates, values, label=key)
    axis.set_xlabel("update")
    axis.set_ylabel("average value")
    axis.set_yscale("symlog", linthresh=1e-4)
    axis.legend(fontsize=7, ncol=2)
    fig.savefig(path, dpi=160)
    plt.close(fig)


def train_one(
    args: argparse.Namespace,
    room_size: int,
    observation_type: str,
    device: torch.device,
) -> None:
    # Make each run reproducible independently of which other map/observation
    # combinations were trained before it in the same Slurm process.
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    env_id = ENV_IDS[room_size]
    canonical_type = "ohe" if observation_type == "one_hot" else observation_type
    dataset_path, planner_path = resolve_dataset_paths(args.dataset_dir, env_id, args.dataset_seed)
    dataset = load_coordinate_dataset(dataset_path)
    planner = load_planner(planner_path)
    transform = GridworldObservationTransform(planner.grid, device=device)
    sampler = ExpertBatchSampler(dataset, seed=args.seed)
    agent, agent_init = make_agent(
        args,
        transform,
        num_actions=len(planner.action_ids),
        observation_type=canonical_type,
        device=device,
    )
    run_dir = args.output_dir / f"{args.algorithm}_rooms{room_size}_{canonical_type}_seed{args.seed}"
    run_dir.mkdir(parents=True, exist_ok=True)
    config = {
        **vars(args),
        "dataset_dir": str(args.dataset_dir),
        "output_dir": str(args.output_dir),
        "room_size": room_size,
        "env_id": env_id,
        "observation_type": canonical_type,
        "dataset_path": str(dataset_path),
        "planner_path": str(planner_path),
    }
    (run_dir / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    log(
        f"training {args.algorithm} rooms={room_size} observation={canonical_type} "
        f"on {len(dataset)} expert transitions",
        args.quiet,
    )

    loss_history: list[dict[str, float]] = []
    eval_history: list[dict[str, float]] = []
    loss_buffer: list[dict[str, float]] = []
    for update in range(1, args.num_updates + 1):
        future_samples = args.num_future_samples if args.algorithm == "qrl2" else 1
        batch = sampler.sample(args.batch_size, future_samples)
        if args.algorithm == "qrl":
            losses = compute_qrl_losses(
                agent,
                transform,
                batch,
                canonical_type,
                args.direction_loss_weight,
            )
        else:
            losses = compute_qrl2_losses(
                agent,
                transform,
                batch,
                canonical_type,
                args.direction_loss_weight,
            )

        agent.optimizer.zero_grad(set_to_none=True)
        losses["loss"].backward()
        gradient_norm = torch.nn.utils.clip_grad_norm_(agent.parameters(), args.max_grad_norm)
        agent.optimizer.step()
        scalar_losses = {key: float(value.detach().cpu()) for key, value in losses.items()}
        scalar_losses["gradient_norm"] = float(gradient_norm.detach().cpu())
        loss_buffer.append(scalar_losses)

        if update == 1 or update % args.loss_report_interval == 0 or update == args.num_updates:
            record = average_records(loss_buffer, update)
            loss_history.append(record)
            write_csv(run_dir / "loss_history.csv", loss_history)
            log(
                f"{args.algorithm}/rooms{room_size}/{canonical_type} update {update}: "
                + ", ".join(
                    f"{key}={value:.4f}" for key, value in record.items() if key != "update"
                ),
                args.quiet,
            )
            loss_buffer.clear()

        if update == 1 or update % args.eval_interval == 0 or update == args.num_updates:
            evaluation = evaluate_room_centers(
                agent,
                transform,
                planner,
                room_size,
                canonical_type,
                update,
                run_dir,
            )
            eval_history.append(evaluation)
            write_csv(run_dir / "room_center_error_history.csv", eval_history)
            log(
                f"evaluation {update}: room-center MAE={evaluation['room_center_mae']:.4f}, "
                f"sum={evaluation['room_center_sum_absolute_error']:.4f}",
                args.quiet,
            )

    save_loss_figure(run_dir / "loss_dynamics.png", loss_history)
    summary = {
        "algorithm": args.algorithm,
        "env_id": env_id,
        "room_size": room_size,
        "observation_type": canonical_type,
        "dataset_path": str(dataset_path),
        "dataset_transitions": len(dataset),
        "num_updates": args.num_updates,
        "batch_size": args.batch_size,
        "num_future_samples": args.num_future_samples if args.algorithm == "qrl2" else 1,
        "final_evaluation": eval_history[-1],
    }
    (run_dir / "experiment_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    save_model_checkpoint(agent, run_dir / "model.pt", agent_init, summary)


def main() -> None:
    args = parse_args()
    if args.num_updates <= 0 or args.batch_size <= 0:
        raise ValueError("num-updates and batch-size must be positive")
    if args.eval_interval <= 0 or args.loss_report_interval <= 0:
        raise ValueError("reporting intervals must be positive")
    if args.max_grad_norm <= 0:
        raise ValueError("max-grad-norm must be positive")
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = resolve_device(args.device)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for room_size in args.room_sizes:
        for observation_type in args.observation_types:
            train_one(args, room_size, observation_type, device)


if __name__ == "__main__":
    main()
