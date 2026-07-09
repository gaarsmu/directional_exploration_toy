from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import torch

from line_environment import LineEnvironment, ObservationMode
from run_mrn_experiment import (
    average_losses,
    evaluate_agent,
    format_coverage_bars,
    format_coverage_counts,
    format_losses,
    log,
    print_progress,
    resolve_device,
    sample_run_directions,
    save_coverage_dynamics,
    save_experiment_summary,
    save_loss_dynamics,
    save_model_checkpoint,
    save_report_coverage_dynamics,
    stack_batch,
    write_progress_event,
)
from wang_iqe_directional_agent import WangIQEDirectionalAgent


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=128)
    parser.add_argument("--n-envs", type=int, default=16)
    parser.add_argument("--total-time-steps", type=int, default=10_000)
    parser.add_argument("--warm-up-steps", type=int, default=1_024)
    parser.add_argument("--learning-starts", type=int, default=None)
    parser.add_argument("--episode-length", type=int, default=16)
    parser.add_argument("--backward-half-trajectory", action="store_true")
    parser.add_argument("--track-direction-progress", action="store_true")
    parser.add_argument("--n-steps", type=int, default=None)
    parser.add_argument("--n-eval", type=int, default=20_000)
    parser.add_argument("--loss-report-steps", type=int, default=100)
    parser.add_argument("--debug-batch-size", type=int, default=256)
    parser.add_argument("--model-path", type=str, default=None)
    parser.add_argument(
        "--eval-dir",
        type=str,
        default=str(Path(__file__).resolve().parent / "figures_wang_iqe"),
    )
    parser.add_argument("--buffer-size", type=int, default=100_000)
    parser.add_argument("--train-batch-size", type=int, default=256)
    parser.add_argument("--hidden-dim", type=int, default=128)
    parser.add_argument("--encoding-dim", type=int, default=8)
    parser.add_argument("--iqe-dim-per-component", type=int, default=4)
    parser.add_argument(
        "--iqe-reduction",
        choices=("sum", "maxmean"),
        default="maxmean",
    )
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument("--max-q-value", type=float, default=None)
    parser.add_argument(
        "--encoding-layer-norm",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument("--future-goal-fraction", type=float, default=0.5)
    parser.add_argument(
        "--direction-mode",
        choices=("learned", "natural"),
        default="learned",
    )
    parser.add_argument("--action-temperature", type=float, default=0.0)
    parser.add_argument("--direction-noise", type=float, default=0.0)
    parser.add_argument(
        "--direction-selection",
        choices=("random", "covariance"),
        default="random",
    )
    parser.add_argument("--covariance-direction-candidates", type=int, default=64)
    parser.add_argument("--covariance-direction-eps", type=float, default=1e-3)
    parser.add_argument("--covariance-direction-temperature", type=float, default=0.0)
    parser.add_argument("--covariance-direction-buffer-size", type=int, default=4096)
    parser.add_argument("--covariance-direction-min-buffer", type=int, default=32)
    parser.add_argument(
        "--observation-mode",
        choices=("integer", "one_hot"),
        default="one_hot",
    )
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--quiet", action="store_true")
    parser.add_argument("--progress-file", type=str, default=None)
    return parser.parse_args()


def run_experiment(
    n: int = 128,
    n_envs: int = 16,
    total_time_steps: int = 10_000,
    warm_up_steps: int = 1_024,
    learning_starts: int | None = None,
    episode_length: int = 16,
    backward_half_trajectory: bool = False,
    track_direction_progress: bool = False,
    n_steps: int | None = None,
    n_eval: int = 20_000,
    loss_report_steps: int = 100,
    debug_batch_size: int = 256,
    model_path: str | Path | None = None,
    eval_dir: str | Path = "figures_wang_iqe",
    buffer_size: int = 100_000,
    train_batch_size: int = 256,
    hidden_dim: int = 128,
    encoding_dim: int = 8,
    iqe_dim_per_component: int = 4,
    iqe_reduction: str = "maxmean",
    learning_rate: float = 1e-3,
    max_grad_norm: float | None = 1.0,
    max_q_value: float | None = None,
    encoding_layer_norm: bool = True,
    future_goal_fraction: float = 0.5,
    direction_mode: str = "learned",
    action_temperature: float = 0.0,
    direction_noise: float = 0.0,
    direction_selection: str = "random",
    covariance_direction_candidates: int = 64,
    covariance_direction_eps: float = 1e-3,
    covariance_direction_temperature: float = 0.0,
    covariance_direction_buffer_size: int = 4096,
    covariance_direction_min_buffer: int = 32,
    observation_mode: ObservationMode = "one_hot",
    device: str | torch.device = "auto",
    seed: int | None = None,
    quiet: bool = False,
    progress_file: str | Path | None = None,
) -> dict[str, Any]:
    if total_time_steps <= 0:
        raise ValueError("total_time_steps must be positive.")
    if warm_up_steps < 0:
        raise ValueError("warm_up_steps must be non-negative.")
    if learning_starts is not None and learning_starts < 0:
        raise ValueError("learning_starts must be non-negative or None.")
    if episode_length <= 0:
        raise ValueError("episode_length must be positive.")
    if n_eval <= 0 or loss_report_steps <= 0:
        raise ValueError("n_eval and loss_report_steps must be positive.")
    if action_temperature < 0 or direction_noise < 0:
        raise ValueError("action_temperature and direction_noise must be non-negative.")

    if seed is not None:
        torch.manual_seed(seed)
    device = resolve_device(device)
    log(f"using device={device}", quiet)
    n_steps = n_envs if n_steps is None else n_steps
    learning_starts = warm_up_steps if learning_starts is None else learning_starts

    env = LineEnvironment(
        n=n,
        n_envs=n_envs,
        observation_mode=observation_mode,
        max_steps=None,
        device=device,
    )
    if observation_mode != "one_hot":
        raise ValueError("WangIQEDirectionalAgent expects one_hot observations.")

    effective_max_q = n if max_q_value is None else max_q_value
    agent = WangIQEDirectionalAgent(
        observation_dim=n,
        num_actions=env.num_actions,
        n_envs=n_envs,
        hidden_dim=hidden_dim,
        encoding_dim=encoding_dim,
        iqe_dim_per_component=iqe_dim_per_component,
        iqe_reduction=iqe_reduction,
        buffer_size=buffer_size,
        train_batch_size=train_batch_size,
        learning_rate=learning_rate,
        max_grad_norm=max_grad_norm,
        max_q_value=effective_max_q,
        encoding_layer_norm=encoding_layer_norm,
        future_goal_fraction=future_goal_fraction,
        direction_mode=direction_mode,
        verbose=not quiet,
        device=device,
    )
    agent_init = {
        "observation_dim": n,
        "num_actions": env.num_actions,
        "n_envs": n_envs,
        "hidden_dim": hidden_dim,
        "encoding_dim": encoding_dim,
        "iqe_dim_per_component": iqe_dim_per_component,
        "iqe_reduction": iqe_reduction,
        "buffer_size": buffer_size,
        "train_batch_size": train_batch_size,
        "learning_rate": learning_rate,
        "max_grad_norm": max_grad_norm,
        "max_q_value": effective_max_q,
        "encoding_layer_norm": encoding_layer_norm,
        "future_goal_fraction": future_goal_fraction,
        "direction_mode": direction_mode,
        "verbose": not quiet,
    }

    observations = env.reset()
    run_directions = sample_run_directions(
        agent=agent,
        n_envs=n_envs,
        encoding_dim=encoding_dim,
        device=device,
        direction_selection=direction_selection,
        covariance_direction_candidates=covariance_direction_candidates,
        covariance_direction_eps=covariance_direction_eps,
        covariance_direction_temperature=covariance_direction_temperature,
        covariance_direction_buffer_size=covariance_direction_buffer_size,
        covariance_direction_min_buffer=covariance_direction_min_buffer,
    )
    env_ids = torch.arange(n_envs, device=device)
    episode_ids = torch.zeros(n_envs, dtype=torch.long, device=device)
    episode_steps = torch.zeros(n_envs, dtype=torch.long, device=device)
    visited_states = torch.zeros(n, dtype=torch.bool, device=device)
    visited_states[env.states] = True
    visit_counts = torch.zeros(n, dtype=torch.long, device=device)
    report_visit_counts = torch.zeros(n, dtype=torch.long, device=device)
    increments = torch.ones_like(env.states, dtype=torch.long)
    visit_counts.index_add_(0, env.states, increments)
    report_visit_counts.index_add_(0, env.states, increments)
    left_first_visit_step = 0 if bool(visited_states[0]) else None
    right_first_visit_step = 0 if bool(visited_states[n - 1]) else None
    collected_steps = 0
    steps_since_update = 0
    update_count = 0
    eval_count = 0
    next_eval_step = n_eval
    direction_progress_resets = 0
    loss_history: list[dict[str, float]] = []
    losses_since_report: list[dict[str, float]] = []
    coverage_history = [
        {"step": 0.0, "covered_states": float(visited_states.sum())}
    ]
    report_coverage_history: list[dict[str, float]] = []
    has_reported_warmup_coverage = warm_up_steps == 0
    rollout: list[dict[str, torch.Tensor]] = []

    write_progress_event(progress_file, "started", collected_steps)
    evaluate_agent(agent, n, 0, eval_dir, debug_batch_size)
    eval_count += 1
    write_progress_event(progress_file, "eval_completed", collected_steps, eval_count)
    log(f"initial coverage={int(visited_states.sum())}/{n}", quiet)
    print_progress(collected_steps, total_time_steps, quiet)

    while collected_steps < total_time_steps:
        is_warmup = collected_steps < warm_up_steps
        policy_directions = run_directions
        if backward_half_trajectory:
            backward_mask = episode_steps >= episode_length // 2
            policy_directions = torch.where(
                backward_mask[:, None],
                -run_directions,
                run_directions,
            )
        actions = (
            agent.random_actions()
            if is_warmup
            else agent.act_toward_directions(
                observations,
                policy_directions,
                action_temperature=action_temperature,
                direction_noise=direction_noise,
            )
        )
        transition_episode_steps = episode_steps.clone()
        next_observations, rewards, terminated, truncated, info = env.step(actions)
        transitions = actions.numel()
        collected_steps += transitions
        episode_steps += 1

        if track_direction_progress and not is_warmup:
            with torch.no_grad():
                previous_projection = torch.sum(
                    policy_directions * agent.encode_state(observations),
                    dim=-1,
                )
                next_projection = torch.sum(
                    policy_directions * agent.encode_state(next_observations),
                    dim=-1,
                )
                stalled_mask = next_projection <= previous_projection
            if torch.any(stalled_mask):
                run_directions[stalled_mask] = sample_run_directions(
                    agent=agent,
                    n_envs=int(stalled_mask.sum()),
                    encoding_dim=encoding_dim,
                    device=device,
                    direction_selection=direction_selection,
                    covariance_direction_candidates=covariance_direction_candidates,
                    covariance_direction_eps=covariance_direction_eps,
                    covariance_direction_temperature=covariance_direction_temperature,
                    covariance_direction_buffer_size=covariance_direction_buffer_size,
                    covariance_direction_min_buffer=covariance_direction_min_buffer,
                )
                direction_progress_resets += int(stalled_mask.sum())

        visited_states[info["states"]] = True
        increments = torch.ones_like(info["states"], dtype=torch.long)
        visit_counts.index_add_(0, info["states"], increments)
        report_visit_counts.index_add_(0, info["states"], increments)
        if left_first_visit_step is None and bool(visited_states[0]):
            left_first_visit_step = collected_steps
        if right_first_visit_step is None and bool(visited_states[n - 1]):
            right_first_visit_step = collected_steps
        if not has_reported_warmup_coverage and collected_steps >= warm_up_steps:
            coverage_history.append(
                {
                    "step": float(collected_steps),
                    "covered_states": float(visited_states.sum()),
                }
            )
            has_reported_warmup_coverage = True

        steps_since_update += transitions
        rollout.append(
            {
                "observations": observations,
                "actions": actions,
                "next_observations": next_observations,
                "rewards": rewards,
                "terminated": terminated,
                "truncated": truncated,
                "states": info["states"],
                "env_steps": info["steps"],
                "env_ids": env_ids,
                "episode_ids": episode_ids,
                "episode_steps": transition_episode_steps,
            }
        )

        reset_mask = episode_steps >= episode_length
        if torch.any(reset_mask):
            next_observations = env.reset(env_mask=reset_mask)
            run_directions[reset_mask] = sample_run_directions(
                agent=agent,
                n_envs=int(reset_mask.sum()),
                encoding_dim=encoding_dim,
                device=device,
                direction_selection=direction_selection,
                covariance_direction_candidates=covariance_direction_candidates,
                covariance_direction_eps=covariance_direction_eps,
                covariance_direction_temperature=covariance_direction_temperature,
                covariance_direction_buffer_size=covariance_direction_buffer_size,
                covariance_direction_min_buffer=covariance_direction_min_buffer,
            )
            episode_steps[reset_mask] = 0
            episode_ids[reset_mask] += 1
            reset_states = env.states[reset_mask]
            visited_states[reset_states] = True
            increments = torch.ones_like(reset_states, dtype=torch.long)
            visit_counts.index_add_(0, reset_states, increments)
            report_visit_counts.index_add_(0, reset_states, increments)
        observations = next_observations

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

            if losses_since_report and update_count % loss_report_steps == 0:
                report_coverage_history.append(
                    {
                        "step": float(collected_steps),
                        "update": float(update_count),
                        "recent_nonzero_states": float(
                            (report_visit_counts > 0).sum()
                        ),
                        "total_covered_states": float(visited_states.sum()),
                    }
                )
                log(
                    f"average losses over last {len(losses_since_report)} updates "
                    f"at update {update_count}: "
                    f"{format_losses(average_losses(losses_since_report))}",
                    quiet,
                )
                log(
                    f"recent coverage norm   "
                    f"|{format_coverage_bars(report_visit_counts)}|",
                    quiet,
                )
                log(
                    f"recent coverage counts "
                    f"[{format_coverage_counts(report_visit_counts)}]",
                    quiet,
                )
                report_visit_counts.zero_()
                losses_since_report.clear()

        if collected_steps >= next_eval_step:
            evaluate_agent(
                agent,
                n,
                collected_steps,
                eval_dir,
                debug_batch_size,
            )
            eval_count += 1
            write_progress_event(
                progress_file,
                "eval_completed",
                collected_steps,
                eval_count,
            )
            coverage_history.append(
                {
                    "step": float(collected_steps),
                    "covered_states": float(visited_states.sum()),
                }
            )
            while next_eval_step <= collected_steps:
                next_eval_step += n_eval
        print_progress(collected_steps, total_time_steps, quiet)

    save_loss_dynamics(loss_history, eval_dir)
    save_coverage_dynamics(coverage_history, eval_dir)
    save_report_coverage_dynamics(report_coverage_history, eval_dir)
    summary = {
        "algorithm": "wang_iqe_directional",
        "collected_steps": collected_steps,
        "warm_up_steps": warm_up_steps,
        "learning_starts": learning_starts,
        "update_count": update_count,
        "eval_count": eval_count,
        "loss_history": loss_history,
        "report_coverage_history": report_coverage_history,
        "covered_states": visited_states.sum(),
        "left_first_visit_step": left_first_visit_step,
        "right_first_visit_step": right_first_visit_step,
        "final_states": env.states,
        "final_env_steps": env.steps,
        "track_direction_progress": track_direction_progress,
        "direction_progress_resets": direction_progress_resets,
        "direction_selection": direction_selection,
        "direction_mode": direction_mode,
        "future_goal_fraction": future_goal_fraction,
    }
    checkpoint_path = (
        Path(eval_dir) / "model.pt"
        if model_path is None
        else Path(model_path)
    )
    save_experiment_summary(summary, eval_dir)
    save_model_checkpoint(agent, checkpoint_path, agent_init, summary)
    write_progress_event(progress_file, "finished", collected_steps, eval_count)
    return summary


def main() -> None:
    args = parse_args()
    summary = run_experiment(
        n=args.n,
        n_envs=args.n_envs,
        total_time_steps=args.total_time_steps,
        warm_up_steps=args.warm_up_steps,
        learning_starts=args.learning_starts,
        episode_length=args.episode_length,
        backward_half_trajectory=args.backward_half_trajectory,
        track_direction_progress=args.track_direction_progress,
        n_steps=args.n_steps,
        n_eval=args.n_eval,
        loss_report_steps=args.loss_report_steps,
        debug_batch_size=args.debug_batch_size,
        model_path=args.model_path,
        eval_dir=args.eval_dir,
        buffer_size=args.buffer_size,
        train_batch_size=args.train_batch_size,
        hidden_dim=args.hidden_dim,
        encoding_dim=args.encoding_dim,
        iqe_dim_per_component=args.iqe_dim_per_component,
        iqe_reduction=args.iqe_reduction,
        learning_rate=args.learning_rate,
        max_grad_norm=args.max_grad_norm,
        max_q_value=args.max_q_value,
        encoding_layer_norm=args.encoding_layer_norm,
        future_goal_fraction=args.future_goal_fraction,
        direction_mode=args.direction_mode,
        action_temperature=args.action_temperature,
        direction_noise=args.direction_noise,
        direction_selection=args.direction_selection,
        covariance_direction_candidates=args.covariance_direction_candidates,
        covariance_direction_eps=args.covariance_direction_eps,
        covariance_direction_temperature=args.covariance_direction_temperature,
        covariance_direction_buffer_size=args.covariance_direction_buffer_size,
        covariance_direction_min_buffer=args.covariance_direction_min_buffer,
        observation_mode=args.observation_mode,
        device=args.device,
        seed=args.seed,
        quiet=args.quiet,
        progress_file=args.progress_file,
    )
    log("Wang IQE directional experiment finished", args.quiet)
    log(f"collected_steps={summary['collected_steps']}", args.quiet)
    log(f"covered_states={int(summary['covered_states'])}", args.quiet)


if __name__ == "__main__":
    main()
