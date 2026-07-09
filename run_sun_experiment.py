from __future__ import annotations

import argparse
import json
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
    save_coverage_dynamics,
    save_experiment_summary,
    save_loss_dynamics,
    save_report_coverage_dynamics,
    stack_batch,
    write_progress_event,
)
from sun_mrn_agent import SUNMRNAgent


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=128)
    parser.add_argument("--n-envs", type=int, default=16)
    parser.add_argument("--total-time-steps", type=int, default=10_000)
    parser.add_argument("--warm-up-steps", type=int, default=1_024)
    parser.add_argument("--learning-starts", type=int, default=None)
    parser.add_argument("--episode-length", type=int, default=16)
    parser.add_argument("--n-steps", type=int, default=None)
    parser.add_argument("--n-eval", type=int, default=20_000)
    parser.add_argument("--loss-report-steps", type=int, default=100)
    parser.add_argument("--debug-batch-size", type=int, default=256)
    parser.add_argument("--model-path", type=str, default=None)
    parser.add_argument(
        "--eval-dir",
        type=str,
        default=str(Path(__file__).resolve().parent / "figures_sun_mrn"),
    )
    parser.add_argument("--buffer-size", type=int, default=100_000)
    parser.add_argument("--train-batch-size", type=int, default=256)
    parser.add_argument("--hidden-dim", type=int, default=128)
    parser.add_argument("--encoding-dim", type=int, default=8)
    parser.add_argument("--mrn-hidden-dim", type=int, default=128)
    parser.add_argument("--value-architecture", choices=("mrn", "iqe"), default="mrn")
    parser.add_argument("--iqe-dim-per-component", type=int, default=4)
    parser.add_argument("--iqe-reduction", choices=("sum", "maxmean"), default="maxmean")
    parser.add_argument("--iqe-batch-training", action="store_true")
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--goal-encoder-perturbation", type=float, default=1e-3)
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument("--max-q-value", type=float, default=None)
    parser.add_argument("--representation-l2-weight", type=float, default=1e-4)
    parser.add_argument("--encoding-layer-norm", action="store_true")
    parser.add_argument("--beta-bar", type=float, default=0.0)
    parser.add_argument("--batch-size-goal", type=int, default=256)
    parser.add_argument("--epsilon", type=float, default=0.0)
    parser.add_argument("--eps-goal", type=float, default=0.0)
    parser.add_argument("--use-goal-enc", action=argparse.BooleanOptionalAction, default=False)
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


def save_sun_model_checkpoint(
    agent: SUNMRNAgent,
    model_path: str | Path,
    agent_init: dict[str, Any],
    summary: dict[str, Any],
) -> None:
    path = Path(model_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "agent_init": agent_init,
            "agent_state_dict": agent.state_dict(),
            "optimizer_state_dict": agent.optimizer.state_dict(),
            "true_counts": agent.true_counts,
            "goal_states": agent.goal_states,
            "goal_actions": agent.goal_actions,
            "summary": summary,
        },
        path,
    )


def run_experiment(
    n: int = 128,
    n_envs: int = 16,
    total_time_steps: int = 10_000,
    warm_up_steps: int = 1_024,
    learning_starts: int | None = None,
    episode_length: int = 16,
    n_steps: int | None = None,
    n_eval: int = 20_000,
    loss_report_steps: int = 100,
    debug_batch_size: int = 256,
    model_path: str | Path | None = None,
    eval_dir: str | Path = "figures_sun_mrn",
    buffer_size: int = 100_000,
    train_batch_size: int = 256,
    hidden_dim: int = 128,
    encoding_dim: int = 8,
    mrn_hidden_dim: int = 128,
    value_architecture: str = "mrn",
    iqe_dim_per_component: int = 4,
    iqe_reduction: str = "maxmean",
    iqe_batch_training: bool = False,
    learning_rate: float = 1e-3,
    goal_encoder_perturbation: float = 1e-3,
    max_grad_norm: float | None = 1.0,
    max_q_value: float | None = None,
    representation_l2_weight: float = 1e-4,
    encoding_layer_norm: bool = False,
    beta_bar: float = 0.0,
    batch_size_goal: int = 256,
    epsilon: float = 0.0,
    eps_goal: float = 0.0,
    use_goal_enc: bool = False,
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
    if n_eval <= 0:
        raise ValueError("n_eval must be positive.")
    if loss_report_steps <= 0:
        raise ValueError("loss_report_steps must be positive.")
    if debug_batch_size <= 0:
        raise ValueError("debug_batch_size must be positive.")

    if seed is not None:
        torch.manual_seed(seed)

    device = resolve_device(device)
    log(f"using device={device}", quiet)
    n_steps = n_envs if n_steps is None else n_steps
    if n_steps <= 0:
        raise ValueError("n_steps must be positive.")
    learning_starts = warm_up_steps if learning_starts is None else learning_starts

    env = LineEnvironment(
        n=n,
        n_envs=n_envs,
        observation_mode=observation_mode,
        max_steps=None,
        device=device,
    )
    if observation_mode != "one_hot":
        raise ValueError("SUNMRNAgent currently expects one_hot observations.")

    effective_max_q_value = n if max_q_value is None else max_q_value
    agent = SUNMRNAgent(
        n_states=n,
        observation_dim=n,
        num_actions=env.num_actions,
        n_envs=n_envs,
        hidden_dim=hidden_dim,
        encoding_dim=encoding_dim,
        mrn_hidden_dim=mrn_hidden_dim,
        value_architecture=value_architecture,
        iqe_dim_per_component=iqe_dim_per_component,
        iqe_reduction=iqe_reduction,
        iqe_batch_training=iqe_batch_training,
        buffer_size=buffer_size,
        train_batch_size=train_batch_size,
        learning_rate=learning_rate,
        goal_encoder_perturbation=goal_encoder_perturbation,
        max_grad_norm=max_grad_norm,
        max_q_value=effective_max_q_value,
        representation_l2_weight=representation_l2_weight,
        encoding_layer_norm=encoding_layer_norm,
        use_goal_enc=use_goal_enc,
        verbose=not quiet,
        beta_bar=beta_bar,
        batch_size_goal=batch_size_goal,
        epsilon=epsilon,
        eps_goal=eps_goal,
        device=device,
    )
    agent_init = {
        "n_states": n,
        "observation_dim": n,
        "num_actions": env.num_actions,
        "n_envs": n_envs,
        "hidden_dim": hidden_dim,
        "encoding_dim": encoding_dim,
        "mrn_hidden_dim": mrn_hidden_dim,
        "value_architecture": value_architecture,
        "iqe_dim_per_component": iqe_dim_per_component,
        "iqe_reduction": iqe_reduction,
        "iqe_batch_training": iqe_batch_training,
        "buffer_size": buffer_size,
        "train_batch_size": train_batch_size,
        "learning_rate": learning_rate,
        "goal_encoder_perturbation": goal_encoder_perturbation,
        "max_grad_norm": max_grad_norm,
        "max_q_value": effective_max_q_value,
        "representation_l2_weight": representation_l2_weight,
        "encoding_layer_norm": encoding_layer_norm,
        "use_goal_enc": use_goal_enc,
        "verbose": not quiet,
        "beta_bar": beta_bar,
        "batch_size_goal": batch_size_goal,
        "epsilon": epsilon,
        "eps_goal": eps_goal,
    }

    observations = env.reset()
    episode_steps = torch.zeros(n_envs, dtype=torch.long, device=device)
    visited_states = torch.zeros(n, dtype=torch.bool, device=device)
    visited_states[env.states] = True
    visit_counts = torch.zeros(n, dtype=torch.long, device=device)
    report_visit_counts = torch.zeros(n, dtype=torch.long, device=device)
    initial_state_increments = torch.ones_like(env.states, dtype=torch.long)
    visit_counts.index_add_(0, env.states, initial_state_increments)
    report_visit_counts.index_add_(0, env.states, initial_state_increments)
    left_first_visit_step: int | None = 0 if bool(visited_states[0].item()) else None
    right_first_visit_step: int | None = 0 if bool(visited_states[n - 1].item()) else None
    collected_steps = 0
    steps_since_update = 0
    update_count = 0
    eval_count = 0
    next_eval_step = n_eval
    loss_history: list[dict[str, float]] = []
    losses_since_report: list[dict[str, float]] = []
    coverage_history: list[dict[str, float]] = [
        {"step": 0.0, "covered_states": float(visited_states.sum().item())}
    ]
    report_coverage_history: list[dict[str, float]] = []
    has_reported_warmup_coverage = warm_up_steps == 0
    rollout: list[dict[str, torch.Tensor]] = []

    write_progress_event(progress_file, "started", collected_steps)
    evaluate_agent(
        agent=agent,
        n=n,
        step=0,
        eval_dir=eval_dir,
        debug_batch_size=debug_batch_size,
    )
    eval_count += 1
    write_progress_event(progress_file, "eval_completed", collected_steps, eval_count)
    log(f"initial coverage={int(visited_states.sum().item())}/{n}", quiet)
    print_progress(collected_steps, total_time_steps, quiet)

    while collected_steps < total_time_steps:
        is_warmup = collected_steps < warm_up_steps
        states_before_step = env.states.clone()
        actions = agent.random_actions() if is_warmup else agent.act_sun(observations)
        agent.update_true_counts(states_before_step, actions)
        next_observations, rewards, terminated, truncated, info = env.step(actions)

        transitions = actions.numel()
        collected_steps += transitions
        episode_steps += 1
        visited_states[info["states"]] = True
        state_increments = torch.ones_like(info["states"], dtype=torch.long)
        visit_counts.index_add_(0, info["states"], state_increments)
        report_visit_counts.index_add_(0, info["states"], state_increments)
        if left_first_visit_step is None and bool(visited_states[0].item()):
            left_first_visit_step = collected_steps
            log(f"\nleft-most state first visited at step {left_first_visit_step}", quiet)
        if right_first_visit_step is None and bool(visited_states[n - 1].item()):
            right_first_visit_step = collected_steps
            log(f"\nright-most state first visited at step {right_first_visit_step}", quiet)
        if not has_reported_warmup_coverage and collected_steps >= warm_up_steps:
            coverage_history.append(
                {
                    "step": float(collected_steps),
                    "covered_states": float(visited_states.sum().item()),
                }
            )
            log(
                f"\ncoverage after random exploration at step {collected_steps}: "
                f"{int(visited_states.sum().item())}/{n}",
                quiet,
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
            }
        )

        reset_mask = episode_steps >= episode_length
        if torch.any(reset_mask):
            next_observations = env.reset(env_mask=reset_mask)
            episode_steps[reset_mask] = 0
            visited_states[env.states[reset_mask]] = True
            reset_states = env.states[reset_mask]
            reset_increments = torch.ones_like(reset_states, dtype=torch.long)
            visit_counts.index_add_(0, reset_states, reset_increments)
            report_visit_counts.index_add_(0, reset_states, reset_increments)

        observations = next_observations

        if steps_since_update >= n_steps:
            batch = stack_batch(rollout)
            if collected_steps >= learning_starts:
                losses = agent.update(batch)
                if losses:
                    loss_record = {"step": float(collected_steps), **losses}
                    loss_history.append(loss_record)
                    losses_since_report.append(loss_record)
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
                        "recent_nonzero_states": float((report_visit_counts > 0).sum().item()),
                        "total_covered_states": float(visited_states.sum().item()),
                    }
                )
                log("", quiet)
                log(
                    f"average losses over last {len(losses_since_report)} updates "
                    f"at update {update_count}: {format_losses(average_losses(losses_since_report))}",
                    quiet,
                )
                log(
                    f"coverage={int(visited_states.sum().item())}/{n}, "
                    f"left_first={left_first_visit_step}, right_first={right_first_visit_step}, "
                    f"sun_beta={agent.beta:.4f}",
                    quiet,
                )
                log(f"recent coverage norm   |{format_coverage_bars(report_visit_counts)}|", quiet)
                log(f"recent coverage counts [{format_coverage_counts(report_visit_counts)}]", quiet)
                report_visit_counts.zero_()
                losses_since_report.clear()

        if collected_steps >= next_eval_step:
            evaluate_agent(
                agent=agent,
                n=n,
                step=collected_steps,
                eval_dir=eval_dir,
                debug_batch_size=debug_batch_size,
            )
            eval_count += 1
            write_progress_event(progress_file, "eval_completed", collected_steps, eval_count)
            coverage_history.append(
                {
                    "step": float(collected_steps),
                    "covered_states": float(visited_states.sum().item()),
                }
            )
            while next_eval_step <= collected_steps:
                next_eval_step += n_eval

        print_progress(collected_steps, total_time_steps, quiet)

    log("", quiet)
    if loss_history:
        log(f"final average losses: {format_losses(average_losses(loss_history))}", quiet)
    log(
        f"final coverage={int(visited_states.sum().item())}/{n}, "
        f"left_first={left_first_visit_step}, right_first={right_first_visit_step}",
        quiet,
    )
    log(f"total coverage norm   |{format_coverage_bars(visit_counts)}|", quiet)
    log(f"total coverage counts [{format_coverage_counts(visit_counts)}]", quiet)
    save_loss_dynamics(loss_history, eval_dir)
    save_coverage_dynamics(coverage_history, eval_dir)
    save_report_coverage_dynamics(report_coverage_history, eval_dir)
    summary = {
        "collected_steps": collected_steps,
        "warm_up_steps": warm_up_steps,
        "learning_starts": learning_starts,
        "update_count": update_count,
        "eval_count": eval_count,
        "loss_history": loss_history,
        "report_coverage_history": report_coverage_history,
        "covered_states": visited_states.sum().clone(),
        "left_first_visit_step": left_first_visit_step,
        "right_first_visit_step": right_first_visit_step,
        "final_states": env.states.clone(),
        "final_env_steps": env.steps.clone(),
        "true_counts": agent.true_counts.clone(),
        **agent.sun_info(),
    }
    checkpoint_path = Path(eval_dir) / "model.pt" if model_path is None else Path(model_path)
    save_experiment_summary(summary, eval_dir)
    save_sun_model_checkpoint(agent, checkpoint_path, agent_init, summary)
    log(f"saved model checkpoint to {checkpoint_path}", quiet)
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
        mrn_hidden_dim=args.mrn_hidden_dim,
        value_architecture=args.value_architecture,
        iqe_dim_per_component=args.iqe_dim_per_component,
        iqe_reduction=args.iqe_reduction,
        iqe_batch_training=args.iqe_batch_training,
        learning_rate=args.learning_rate,
        goal_encoder_perturbation=args.goal_encoder_perturbation,
        max_grad_norm=args.max_grad_norm,
        max_q_value=args.max_q_value,
        representation_l2_weight=args.representation_l2_weight,
        encoding_layer_norm=args.encoding_layer_norm,
        beta_bar=args.beta_bar,
        batch_size_goal=args.batch_size_goal,
        epsilon=args.epsilon,
        eps_goal=args.eps_goal,
        use_goal_enc=args.use_goal_enc,
        observation_mode=args.observation_mode,
        device=args.device,
        seed=args.seed,
        quiet=args.quiet,
        progress_file=args.progress_file,
    )
    log("SUN MRN experiment finished", args.quiet)
    log(f"collected_steps={summary['collected_steps']}", args.quiet)
    log(f"update_count={summary['update_count']}", args.quiet)
    log(f"eval_count={summary['eval_count']}", args.quiet)
    log(f"covered_states={int(summary['covered_states'].item())}", args.quiet)
    log(f"left_first_visit_step={summary['left_first_visit_step']}", args.quiet)
    log(f"right_first_visit_step={summary['right_first_visit_step']}", args.quiet)
    log(f"sun_goal_success={summary['sun_goal_success']:.4f}", args.quiet)


if __name__ == "__main__":
    main()
