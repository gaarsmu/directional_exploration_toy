from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch

from pointmaze_discrete_env import PointMazeDiscreteVectorEnv, plot_pointmaze_zones
from run_mrn_experiment import (
    average_losses,
    format_coverage_counts,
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
from run_wang_iqe_gridworld_experiment import positive_iqe_direction
from wang_iqe_directional_agent import WangIQEDirectionalAgent


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--env-id", type=str, default="medium")
    parser.add_argument("--zones-path", type=str, default="pointmaze_zones_medium.json")
    parser.add_argument("--n-envs", type=int, default=16)
    parser.add_argument("--total-time-steps", type=int, default=500_000)
    parser.add_argument("--warm-up-steps", type=int, default=50_000)
    parser.add_argument("--no-warmup-eval", action="store_true")
    parser.add_argument("--learning-starts", type=int, default=10_000)
    parser.add_argument("--n-steps", type=int, default=None)
    parser.add_argument("--n-eval", type=int, default=100_000)
    parser.add_argument("--loss-report-steps", type=int, default=1_000)
    parser.add_argument("--model-path", type=str, default=None)
    parser.add_argument("--eval-dir", type=str, default="figures_pointmaze_wang_iqe")
    parser.add_argument("--buffer-size", type=int, default=100_000)
    parser.add_argument("--train-batch-size", type=int, default=128)
    parser.add_argument("--hidden-dim", type=int, default=128)
    parser.add_argument("--encoding-dim", type=int, default=12)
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
    parser.add_argument("--direction-mode", choices=("learned", "natural"), default="natural")
    parser.add_argument("--action-temperature", type=float, default=0.0)
    parser.add_argument("--direction-noise", type=float, default=0.0)
    parser.add_argument("--direction-selection", choices=("random", "covariance"), default="random")
    parser.add_argument(
        "--direction-update",
        choices=("fixed", "radial_start", "radial_mean"),
        default="fixed",
    )
    parser.add_argument("--covariance-direction-candidates", type=int, default=64)
    parser.add_argument("--covariance-direction-eps", type=float, default=1e-3)
    parser.add_argument("--covariance-direction-temperature", type=float, default=0.0)
    parser.add_argument("--covariance-direction-buffer-size", type=int, default=4096)
    parser.add_argument("--covariance-direction-min-buffer", type=int, default=32)
    parser.add_argument("--track-direction-progress", action="store_true")
    parser.add_argument("--max-episode-steps", type=int, default=100)
    parser.add_argument("--action-scale", type=float, default=1.0)
    parser.add_argument("--fixed-start-x", type=float, default=0.0)
    parser.add_argument("--fixed-start-y", type=float, default=0.0)
    parser.add_argument("--ogbench-path", type=str, default="/scratch/work/mustafa3/ogbench")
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


def load_zones(path: str | Path) -> tuple[str | None, list[dict[str, Any]]]:
    payload = json.loads(Path(path).read_text())
    zones = payload.get("zones")
    if not isinstance(zones, list) or not zones:
        raise ValueError(f"No zones found in {path}.")
    return payload.get("maze_size"), zones


def save_zone_coverage_dynamics(
    coverage_history: list[dict[str, float]],
    report_history: list[dict[str, float]],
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
    if report_history:
        with open(eval_path / "report_coverage_history.csv", "w", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=list(report_history[0].keys()))
            writer.writeheader()
            writer.writerows(report_history)

    steps = [item["step"] for item in coverage_history]
    reached = [item["zones_reached"] for item in coverage_history]
    total = [item["total_zones"] for item in coverage_history]
    fig, axis = plt.subplots(figsize=(8, 4), constrained_layout=True)
    axis.plot(steps, reached, label="zones reached")
    axis.plot(steps, total, linestyle="--", alpha=0.6, label="total zones")
    axis.set_xlabel("environment steps")
    axis.set_ylabel("zones")
    axis.set_title("PointMaze zone coverage")
    axis.grid(True, alpha=0.3)
    axis.legend()
    fig.savefig(eval_path / "coverage_dynamics.png", dpi=150)
    plt.close(fig)


def save_zone_evaluation(
    agent: WangIQEDirectionalAgent,
    env: PointMazeDiscreteVectorEnv,
    step: int,
    eval_dir: str | Path,
    visited_zones: torch.Tensor,
) -> None:
    import matplotlib.pyplot as plt

    eval_path = Path(eval_dir)
    eval_path.mkdir(parents=True, exist_ok=True)
    zone_ids = torch.arange(env.num_zones, device=env.device)
    zone_observations = env.observations_for_zones(zone_ids)
    with torch.no_grad():
        encodings = agent.encode_state(zone_observations).detach().cpu()
        repeated_states = zone_observations.repeat_interleave(env.num_zones, dim=0)
        repeated_goals = zone_observations.repeat(env.num_zones, 1)
        estimated = agent.values(repeated_states, repeated_goals).reshape(env.num_zones, env.num_zones).detach().cpu()

    fig, axes = plt.subplots(1, 2, figsize=(12, 5), constrained_layout=True)
    plot_pointmaze_zones(env, ax=axes[0], alpha=0.25)
    centers = env.zone_centers.detach().cpu().numpy()
    visited_np = visited_zones.detach().cpu().numpy().astype(bool)
    axes[0].scatter(
        centers[:, 0],
        centers[:, 1],
        c=np.where(visited_np, "tab:green", "tab:red"),
        marker="o",
        s=70,
        edgecolors="white",
        linewidths=0.8,
    )
    axes[0].set_title("visited zones")
    image = axes[1].imshow(estimated.numpy(), cmap="viridis")
    axes[1].set_title("estimated zone-to-zone values")
    axes[1].set_xlabel("goal zone")
    axes[1].set_ylabel("state zone")
    fig.colorbar(image, ax=axes[1], fraction=0.046, pad=0.04)
    fig.savefig(eval_path / f"zones_step_{step:09d}.png", dpi=150)
    plt.close(fig)

    n_coords = encodings.shape[1]
    n_cols = 4
    n_rows = int(np.ceil(n_coords / n_cols))
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(4 * n_cols, 3.5 * n_rows), constrained_layout=True)
    axes = np.asarray(axes).reshape(-1)
    for coord in range(n_coords):
        ax = axes[coord]
        plot_pointmaze_zones(env, ax=ax, alpha=0.12, show_cell_centers=False)
        sc = ax.scatter(
            centers[:, 0],
            centers[:, 1],
            c=encodings[:, coord].numpy(),
            cmap="coolwarm",
            s=90,
            edgecolors="white",
            linewidths=0.8,
        )
        ax.set_title(f"coord {coord}")
        fig.colorbar(sc, ax=ax, fraction=0.046, pad=0.04)
    for ax in axes[n_coords:]:
        ax.axis("off")
    fig.suptitle("Mean action embedding coordinates at zone centers")
    fig.savefig(eval_path / f"encodings_step_{step:09d}.png", dpi=150)
    plt.close(fig)


def run_experiment(args: argparse.Namespace) -> dict[str, Any]:
    if args.seed is not None:
        torch.manual_seed(args.seed)
        np.random.seed(args.seed)
    device = resolve_device(args.device)
    zone_maze_size, zones = load_zones(args.zones_path)
    env_id = args.env_id
    if env_id == "from_zones":
        if zone_maze_size is None:
            raise ValueError("--env-id from_zones requires maze_size in the zones JSON.")
        env_id = zone_maze_size
    env = PointMazeDiscreteVectorEnv(
        env_id=env_id,
        n_envs=args.n_envs,
        device=device,
        seed=args.seed,
        ogbench_path=args.ogbench_path,
        max_episode_steps=args.max_episode_steps,
        action_scale=args.action_scale,
        zones=zones,
        fixed_start_xy=(args.fixed_start_x, args.fixed_start_y),
    )
    observation_dim = int(np.prod(env.observation_shape))
    effective_max_q_value = float(args.max_episode_steps if args.max_q_value is None else args.max_q_value)
    agent = WangIQEDirectionalAgent(
        observation_dim=observation_dim,
        num_actions=env.num_actions,
        n_envs=args.n_envs,
        observation_shape=env.observation_shape,
        encoder_architecture="mlp",
        hidden_dim=args.hidden_dim,
        encoding_dim=args.encoding_dim,
        iqe_dim_per_component=args.iqe_dim_per_component,
        iqe_reduction=args.iqe_reduction,
        buffer_size=args.buffer_size,
        train_batch_size=args.train_batch_size,
        learning_rate=args.learning_rate,
        max_grad_norm=args.max_grad_norm,
        max_q_value=effective_max_q_value,
        encoding_layer_norm=args.encoding_layer_norm,
        future_goal_fraction=args.future_goal_fraction,
        iqe_loss_mode=args.iqe_loss_mode,
        iqe_future_goals_per_transition=args.iqe_future_goals_per_transition,
        one_step_state_loss_weight=args.one_step_state_loss_weight,
        direction_mode=args.direction_mode,
        verbose=not args.quiet,
        device=device,
    )
    agent_init = {
        "observation_dim": observation_dim,
        "num_actions": env.num_actions,
        "n_envs": args.n_envs,
        "observation_shape": env.observation_shape,
        "encoder_architecture": "mlp",
        "hidden_dim": args.hidden_dim,
        "encoding_dim": args.encoding_dim,
        "iqe_dim_per_component": args.iqe_dim_per_component,
        "iqe_reduction": args.iqe_reduction,
        "buffer_size": args.buffer_size,
        "train_batch_size": args.train_batch_size,
        "learning_rate": args.learning_rate,
        "max_grad_norm": args.max_grad_norm,
        "max_q_value": effective_max_q_value,
        "encoding_layer_norm": args.encoding_layer_norm,
        "future_goal_fraction": args.future_goal_fraction,
        "iqe_loss_mode": args.iqe_loss_mode,
        "iqe_future_goals_per_transition": args.iqe_future_goals_per_transition,
        "one_step_state_loss_weight": args.one_step_state_loss_weight,
        "direction_mode": args.direction_mode,
        "verbose": not args.quiet,
    }
    n_steps = args.n_envs if args.n_steps is None else args.n_steps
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
    )
    with torch.no_grad():
        initial_encodings = agent.encode_state(observations)
    trajectory_start_encodings = initial_encodings.clone()
    trajectory_encoding_sums = initial_encodings.clone()
    trajectory_encoding_counts = torch.ones(args.n_envs, 1, dtype=torch.float32, device=device)
    env_ids = torch.arange(args.n_envs, device=device)
    episode_ids = torch.zeros(args.n_envs, dtype=torch.long, device=device)
    episode_steps = torch.zeros(args.n_envs, dtype=torch.long, device=device)
    visited_zones = torch.zeros(env.num_zones, dtype=torch.bool, device=device)
    report_zone_visits = torch.zeros(env.num_zones, dtype=torch.long, device=device)
    total_zone_visits = torch.zeros(env.num_zones, dtype=torch.long, device=device)
    initial_zones = env.zones_current
    valid_initial = initial_zones >= 0
    if torch.any(valid_initial):
        visited_zones[initial_zones[valid_initial]] = True
        total_zone_visits.index_add_(0, initial_zones[valid_initial], torch.ones_like(initial_zones[valid_initial]))
        report_zone_visits.index_add_(0, initial_zones[valid_initial], torch.ones_like(initial_zones[valid_initial]))

    collected_steps = 0
    steps_since_update = 0
    update_count = 0
    eval_count = 0
    next_eval_step = args.n_eval
    direction_progress_resets = 0
    rollout: list[dict[str, torch.Tensor]] = []
    loss_history: list[dict[str, float]] = []
    losses_since_report: list[dict[str, float]] = []
    coverage_history = [
        {
            "step": 0.0,
            "covered_states": float(visited_zones.sum()),
            "reachable_states": float(env.num_zones),
            "zones_reached": float(visited_zones.sum()),
            "total_zones": float(env.num_zones),
            "reached_rooms": float(visited_zones.sum()),
            "total_rooms": float(env.num_zones),
        }
    ]
    report_history: list[dict[str, float]] = []

    write_progress_event(args.progress_file, "started", collected_steps)
    has_warmup_eval = args.no_warmup_eval or args.warm_up_steps <= 0
    if has_warmup_eval:
        save_zone_evaluation(agent, env, 0, args.eval_dir, visited_zones)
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
                small = torch.linalg.norm(policy_directions, dim=-1) <= 1e-8
                if torch.any(small):
                    policy_directions = policy_directions.clone()
                    policy_directions[small] = run_directions[small]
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

        valid_next_zones = info["zones"] >= 0
        if torch.any(valid_next_zones):
            next_zone_ids = info["zones"][valid_next_zones]
            visited_zones[next_zone_ids] = True
            total_zone_visits.index_add_(0, next_zone_ids, torch.ones_like(next_zone_ids))
            report_zone_visits.index_add_(0, next_zone_ids, torch.ones_like(next_zone_ids))

        if args.track_direction_progress and not is_warmup:
            with torch.no_grad():
                previous_encodings = agent.encode_state(observations)
                next_step_encodings = agent.encode_state(next_observations)
                stalled = torch.sum(policy_directions * next_step_encodings, dim=-1) <= torch.sum(
                    policy_directions * previous_encodings,
                    dim=-1,
                )
            if torch.any(stalled):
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
                )
                direction_progress_resets += int(stalled.sum())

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
            )
        observations = post_step_observations
        steps_since_update += transitions

        if steps_since_update >= n_steps:
            batch = stack_batch(rollout)
            if collected_steps >= args.learning_starts:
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
                report_history.append(
                    {
                        "step": float(collected_steps),
                        "update": float(update_count),
                        "recent_nonzero_states": float((report_zone_visits > 0).sum()),
                        "total_covered_states": float(visited_zones.sum()),
                        "reachable_states": float(env.num_zones),
                        "recent_nonzero_zones": float((report_zone_visits > 0).sum()),
                        "zones_reached": float(visited_zones.sum()),
                        "total_zones": float(env.num_zones),
                        "reached_rooms": float(visited_zones.sum()),
                        "total_rooms": float(env.num_zones),
                        "direction_progress_resets": float(direction_progress_resets),
                    }
                )
                log(
                    f"average losses over last {len(losses_since_report)} updates "
                    f"at update {update_count}: {format_losses(average_losses(losses_since_report))}",
                    args.quiet,
                )
                log(f"zones reached={int(visited_zones.sum())}/{env.num_zones}", args.quiet)
                log("recent zone visit counts: " + format_coverage_counts(report_zone_visits), args.quiet)
                report_zone_visits.zero_()
                losses_since_report.clear()

        if not has_warmup_eval and collected_steps >= args.warm_up_steps:
            log(
                f"\ncoverage after random warm-up at step {collected_steps}: "
                f"zones reached={int(visited_zones.sum())}/{env.num_zones}",
                args.quiet,
            )
            save_zone_evaluation(agent, env, collected_steps, args.eval_dir, visited_zones)
            eval_count += 1
            write_progress_event(args.progress_file, "eval_completed", collected_steps, eval_count)
            coverage_history.append(
                {
                    "step": float(collected_steps),
                    "covered_states": float(visited_zones.sum()),
                    "reachable_states": float(env.num_zones),
                    "zones_reached": float(visited_zones.sum()),
                    "total_zones": float(env.num_zones),
                    "reached_rooms": float(visited_zones.sum()),
                    "total_rooms": float(env.num_zones),
                }
            )
            has_warmup_eval = True

        if collected_steps >= next_eval_step:
            save_zone_evaluation(agent, env, collected_steps, args.eval_dir, visited_zones)
            eval_count += 1
            write_progress_event(args.progress_file, "eval_completed", collected_steps, eval_count)
            coverage_history.append(
                {
                    "step": float(collected_steps),
                    "covered_states": float(visited_zones.sum()),
                    "reachable_states": float(env.num_zones),
                    "zones_reached": float(visited_zones.sum()),
                    "total_zones": float(env.num_zones),
                    "reached_rooms": float(visited_zones.sum()),
                    "total_rooms": float(env.num_zones),
                }
            )
            next_eval_step += args.n_eval

        print_progress(collected_steps, args.total_time_steps, args.quiet)

    if not args.quiet:
        print()
    summary = {
        "algorithm": "wang_iqe_pointmaze",
        "env_id": env_id,
        "zones_path": str(args.zones_path),
        "n_envs": args.n_envs,
        "total_time_steps": args.total_time_steps,
        "warm_up_steps": args.warm_up_steps,
        "learning_starts": args.learning_starts,
        "max_episode_steps": args.max_episode_steps,
        "fixed_start_xy": [args.fixed_start_x, args.fixed_start_y],
        "zones_reached": int(visited_zones.sum()),
        "total_zones": env.num_zones,
        "zone_visit_counts": total_zone_visits.detach().cpu().tolist(),
        "direction_progress_resets": direction_progress_resets,
        "loss_history": loss_history,
    }
    eval_path = Path(args.eval_dir)
    eval_path.mkdir(parents=True, exist_ok=True)
    save_loss_dynamics(loss_history, eval_path)
    save_zone_coverage_dynamics(coverage_history, report_history, eval_path)
    save_experiment_summary(summary, eval_path)
    model_path = Path(args.model_path) if args.model_path is not None else eval_path / "model.pt"
    save_model_checkpoint(agent, model_path, agent_init, summary)
    env.close()
    return summary


def main() -> None:
    run_experiment(parse_args())


if __name__ == "__main__":
    main()
