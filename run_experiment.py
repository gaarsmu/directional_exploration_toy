from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path
from typing import Any

import torch

from direction_explorer import DirectionExplorer
from line_environment import LineEnvironment, ObservationMode


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=128)
    parser.add_argument("--n-envs", type=int, default=16)
    parser.add_argument("--total-time-steps", type=int, default=10_000)
    parser.add_argument("--warm-up-steps", type=int, default=1_024)
    parser.add_argument("--learning-starts", type=int, default=None)
    parser.add_argument("--n-steps", type=int, default=None)
    parser.add_argument("--n-eval", type=int, default=20_000)
    parser.add_argument("--loss-report-steps", type=int, default=100)
    parser.add_argument("--debug-batch-size", type=int, default=256)
    parser.add_argument(
        "--eval-dir",
        type=str,
        default=str(Path(__file__).resolve().parent / "figures"),
    )
    parser.add_argument("--buffer-size", type=int, default=100_000)
    parser.add_argument("--train-batch-size", type=int, default=256)
    parser.add_argument("--hidden-dim", type=int, default=128)
    parser.add_argument("--encoding-dim", type=int, default=8)
    parser.add_argument("--gamma", type=float, default=0.95)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--goal-encoder-perturbation", type=float, default=1e-3)
    parser.add_argument("--use-goal-enc", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument("--no-normalize-encodings", action="store_true")
    parser.add_argument(
        "--observation-mode",
        choices=("integer", "one_hot"),
        default="one_hot",
    )
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--seed", type=int, default=None)
    return parser.parse_args()


def stack_batch(items: list[dict[str, torch.Tensor]]) -> dict[str, torch.Tensor]:
    batch = defaultdict(list)
    for item in items:
        for key, value in item.items():
            batch[key].append(value)
    return {key: torch.stack(values) for key, values in batch.items()}


def evaluate_agent(
    agent: DirectionExplorer,
    n: int,
    gamma: float,
    step: int,
    eval_dir: str | Path,
    debug_batch_size: int,
) -> None:
    eval_path = Path(eval_dir)
    eval_path.mkdir(parents=True, exist_ok=True)

    was_training = agent.training
    agent.eval()
    with torch.no_grad():
        states = torch.arange(n, device=agent.device)
        observations = torch.eye(n, device=agent.device)

        state_encodings = agent.encode_state(observations)
        goal_encodings = agent.encode_goal(observations)
        estimated_values = state_encodings @ goal_encodings.T

        pairwise_distances = torch.abs(states[:, None] - states[None, :])
        exact_values = gamma ** pairwise_distances.float()

        eps = 1e-8
        estimated_distances = -torch.log(torch.clamp(estimated_values, min=eps))
        exact_distances = -torch.log(torch.clamp(exact_values, min=eps))
        distance_errors = estimated_distances - exact_distances

    if was_training:
        agent.train()

    _save_distance_figure(
        estimated_distances.cpu(),
        exact_distances.cpu(),
        distance_errors.cpu(),
        step,
        eval_path,
    )
    _save_encoding_figure(
        state_encodings.cpu(),
        goal_encodings.cpu(),
        step,
        eval_path,
    )
    _save_debug_batch(agent, debug_batch_size, step, eval_path)


def _save_debug_batch(
    agent: DirectionExplorer,
    debug_batch_size: int,
    step: int,
    eval_path: Path,
) -> None:
    if len(agent.data_buffer) < 4:
        return

    batch_size = min(debug_batch_size, len(agent.data_buffer))
    debug_batch = agent.data_buffer.sample(batch_size)
    rows = agent.compute_debug_rows(debug_batch)
    if not rows:
        return

    with open(eval_path / f"debug_batch_step_{step:09d}.csv", "w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def _save_distance_figure(
    estimated_distances: torch.Tensor,
    exact_distances: torch.Tensor,
    distance_errors: torch.Tensor,
    step: int,
    eval_path: Path,
) -> None:
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(15, 4), constrained_layout=True)
    panels = (
        ("Estimated -log(mu)", estimated_distances),
        ("Exact -log(gamma^distance)", exact_distances),
        ("Error", distance_errors),
    )
    for axis, (title, values) in zip(axes, panels):
        image = axis.imshow(values.numpy(), aspect="auto", origin="lower")
        axis.set_title(title)
        axis.set_xlabel("goal state")
        axis.set_ylabel("state")
        fig.colorbar(image, ax=axis)

    fig.savefig(eval_path / f"distances_step_{step:09d}.png", dpi=150)
    plt.close(fig)


def _save_encoding_figure(
    state_encodings: torch.Tensor,
    goal_encodings: torch.Tensor,
    step: int,
    eval_path: Path,
) -> None:
    import matplotlib.pyplot as plt

    encoding_dim = state_encodings.shape[1]
    states = torch.arange(state_encodings.shape[0]).numpy()
    fig, axes = plt.subplots(
        encoding_dim,
        2,
        figsize=(12, max(2, 1.6 * encoding_dim)),
        sharex=True,
        constrained_layout=True,
    )
    if encoding_dim == 1:
        axes = axes[None, :]

    for coord in range(encoding_dim):
        axes[coord, 0].bar(states, state_encodings[:, coord].numpy())
        axes[coord, 0].set_ylabel(f"coord {coord}")
        axes[coord, 1].bar(states, goal_encodings[:, coord].numpy())

    axes[0, 0].set_title("state encoding xi")
    axes[0, 1].set_title("goal encoding")
    axes[-1, 0].set_xlabel("state")
    axes[-1, 1].set_xlabel("state")

    fig.savefig(eval_path / f"encodings_step_{step:09d}.png", dpi=150)
    plt.close(fig)


def save_loss_dynamics(loss_history: list[dict[str, float]], eval_dir: str | Path) -> None:
    if not loss_history:
        return

    import matplotlib.pyplot as plt

    eval_path = Path(eval_dir)
    eval_path.mkdir(parents=True, exist_ok=True)
    with open(eval_path / "loss_history.csv", "w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(loss_history[0].keys()))
        writer.writeheader()
        writer.writerows(loss_history)

    steps = [item["step"] for item in loss_history]
    loss_names = [key for key in loss_history[0] if key != "step"]

    fig, axis = plt.subplots(figsize=(10, 5), constrained_layout=True)
    for loss_name in loss_names:
        axis.plot(steps, [item[loss_name] for item in loss_history], label=loss_name)

    axis.set_title("Loss dynamics")
    axis.set_xlabel("environment steps")
    axis.set_ylabel("loss")
    axis.legend()
    axis.grid(True, alpha=0.3)

    fig.savefig(eval_path / "loss_dynamics.png", dpi=150)
    plt.close(fig)


def average_losses(loss_history: list[dict[str, float]]) -> dict[str, float]:
    if not loss_history:
        return {}
    loss_names = [key for key in loss_history[0] if key != "step"]
    return {
        key: sum(item[key] for item in loss_history) / len(loss_history)
        for key in loss_names
    }


def format_losses(losses: dict[str, float]) -> str:
    return ", ".join(f"{key}={value:.6f}" for key, value in losses.items())


def print_progress(collected_steps: int, total_time_steps: int) -> None:
    width = 30
    fraction = min(collected_steps / total_time_steps, 1.0)
    filled = int(width * fraction)
    bar = "#" * filled + "." * (width - filled)
    print(
        f"\rsteps [{bar}] {collected_steps}/{total_time_steps} ({100.0 * fraction:5.1f}%)",
        end="",
        flush=True,
    )


def resolve_device(device: str | torch.device) -> torch.device:
    if str(device) == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device)


def run_experiment(
    n: int = 128,
    n_envs: int = 16,
    total_time_steps: int = 10_000,
    warm_up_steps: int = 1_024,
    learning_starts: int | None = None,
    n_steps: int | None = None,
    n_eval: int = 20_000,
    loss_report_steps: int = 100,
    debug_batch_size: int = 256,
    eval_dir: str | Path = "eval_outputs",
    buffer_size: int = 100_000,
    train_batch_size: int = 256,
    hidden_dim: int = 128,
    encoding_dim: int = 8,
    gamma: float = 0.95,
    learning_rate: float = 1e-3,
    goal_encoder_perturbation: float = 1e-3,
    max_grad_norm: float | None = 1.0,
    normalize_encodings: bool = True,
    use_goal_enc: bool = True,
    observation_mode: ObservationMode = "one_hot",
    device: str | torch.device = "auto",
    seed: int | None = None,
) -> dict[str, Any]:
    if total_time_steps <= 0:
        raise ValueError("total_time_steps must be positive.")
    if warm_up_steps < 0:
        raise ValueError("warm_up_steps must be non-negative.")
    if learning_starts is not None and learning_starts < 0:
        raise ValueError("learning_starts must be non-negative or None.")
    if n_eval <= 0:
        raise ValueError("n_eval must be positive.")
    if loss_report_steps <= 0:
        raise ValueError("loss_report_steps must be positive.")
    if debug_batch_size <= 0:
        raise ValueError("debug_batch_size must be positive.")

    if seed is not None:
        torch.manual_seed(seed)

    device = resolve_device(device)
    print(f"using device={device}")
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
        raise ValueError("DirectionExplorer currently expects one_hot observations.")

    agent = DirectionExplorer(
        observation_dim=n,
        num_actions=env.num_actions,
        n_envs=n_envs,
        hidden_dim=hidden_dim,
        encoding_dim=encoding_dim,
        buffer_size=buffer_size,
        train_batch_size=train_batch_size,
        gamma=gamma,
        learning_rate=learning_rate,
        goal_encoder_perturbation=goal_encoder_perturbation,
        max_grad_norm=max_grad_norm,
        normalize_encodings=normalize_encodings,
        use_goal_enc=use_goal_enc,
        device=device,
    )

    observations = env.reset()
    collected_steps = 0
    steps_since_update = 0
    update_count = 0
    eval_count = 0
    next_eval_step = n_eval
    loss_history: list[dict[str, float]] = []
    losses_since_report: list[dict[str, float]] = []
    rollout: list[dict[str, torch.Tensor]] = []
    print_progress(collected_steps, total_time_steps)

    while collected_steps < total_time_steps:
        is_warmup = collected_steps < warm_up_steps
        if is_warmup:
            actions = agent.random_actions()
        else:
            actions = agent.act(observations)

        next_observations, rewards, terminated, truncated, info = env.step(actions)

        transitions = actions.numel()
        collected_steps += transitions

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
                print()
                print(
                    f"average losses over last {len(losses_since_report)} updates "
                    f"at update {update_count}: {format_losses(average_losses(losses_since_report))}"
                )
                losses_since_report.clear()

        if collected_steps >= next_eval_step:
            evaluate_agent(
                agent=agent,
                n=n,
                gamma=gamma,
                step=collected_steps,
                eval_dir=eval_dir,
                debug_batch_size=debug_batch_size,
            )
            eval_count += 1
            while next_eval_step <= collected_steps:
                next_eval_step += n_eval

        print_progress(collected_steps, total_time_steps)

    print()
    if loss_history:
        print(f"final average losses: {format_losses(average_losses(loss_history))}")
    save_loss_dynamics(loss_history, eval_dir)

    return {
        "collected_steps": collected_steps,
        "warm_up_steps": warm_up_steps,
        "learning_starts": learning_starts,
        "update_count": update_count,
        "eval_count": eval_count,
        "loss_history": loss_history,
        "final_states": env.states.clone(),
        "final_env_steps": env.steps.clone(),
    }


def main() -> None:
    args = parse_args()
    summary = run_experiment(
        n=args.n,
        n_envs=args.n_envs,
        total_time_steps=args.total_time_steps,
        warm_up_steps=args.warm_up_steps,
        learning_starts=args.learning_starts,
        n_steps=args.n_steps,
        n_eval=args.n_eval,
        loss_report_steps=args.loss_report_steps,
        debug_batch_size=args.debug_batch_size,
        eval_dir=args.eval_dir,
        buffer_size=args.buffer_size,
        train_batch_size=args.train_batch_size,
        hidden_dim=args.hidden_dim,
        encoding_dim=args.encoding_dim,
        gamma=args.gamma,
        learning_rate=args.learning_rate,
        goal_encoder_perturbation=args.goal_encoder_perturbation,
        max_grad_norm=args.max_grad_norm,
        normalize_encodings=not args.no_normalize_encodings,
        use_goal_enc=args.use_goal_enc,
        observation_mode=args.observation_mode,
        device=args.device,
        seed=args.seed,
    )
    print("experiment finished")
    print(f"collected_steps={summary['collected_steps']}")
    print(f"update_count={summary['update_count']}")
    print(f"eval_count={summary['eval_count']}")
    print(f"final_states={summary['final_states'].tolist()}")
    print(f"final_env_steps={summary['final_env_steps'].tolist()}")


if __name__ == "__main__":
    main()
