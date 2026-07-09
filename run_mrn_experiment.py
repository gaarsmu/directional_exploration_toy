from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import torch

from line_environment import LineEnvironment, ObservationMode
from mrn_direction_agent import MRNDirectionAgent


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
        default=str(Path(__file__).resolve().parent / "figures_mrn"),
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


def stack_batch(items: list[dict[str, torch.Tensor]]) -> dict[str, torch.Tensor]:
    batch = defaultdict(list)
    for item in items:
        for key, value in item.items():
            batch[key].append(value)
    return {key: torch.stack(values) for key, values in batch.items()}


def evaluate_agent(
    agent: MRNDirectionAgent,
    n: int,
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
        state_grid = observations[:, None, :].expand(n, n, n).reshape(n * n, n)
        goal_grid = observations[None, :, :].expand(n, n, n).reshape(n * n, n)

        estimated_steps = agent.values(state_grid, goal_grid).reshape(n, n)

        exact_steps = torch.abs(states[:, None] - states[None, :]).float()
        errors = estimated_steps - exact_steps

        state_encodings = agent.encode_state(observations)
        goal_encodings = agent.encode_goal(observations)

    if was_training:
        agent.train()

    _save_distance_figure(estimated_steps.cpu(), exact_steps.cpu(), errors.cpu(), step, eval_path)
    _save_encoding_figure(state_encodings.cpu(), goal_encodings.cpu(), step, eval_path)
    _save_debug_batch(agent, debug_batch_size, step, eval_path)


def _save_debug_batch(
    agent: MRNDirectionAgent,
    debug_batch_size: int,
    step: int,
    eval_path: Path,
) -> None:
    if len(agent.data_buffer) < 4:
        return

    batch_size = min(debug_batch_size, len(agent.data_buffer))
    rows = agent.compute_debug_rows(agent.data_buffer.sample(batch_size))
    if not rows:
        return

    with open(eval_path / f"debug_batch_step_{step:09d}.csv", "w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def _save_distance_figure(
    estimated_steps: torch.Tensor,
    exact_steps: torch.Tensor,
    errors: torch.Tensor,
    step: int,
    eval_path: Path,
) -> None:
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(15, 4), constrained_layout=True)
    panels = (
        ("Estimated V(s,g)", estimated_steps),
        ("Exact steps", exact_steps),
        ("Error", errors),
    )
    for axis, (title, values) in zip(axes, panels):
        image = axis.imshow(values.numpy(), aspect="auto", origin="lower")
        axis.set_title(title)
        axis.set_xlabel("goal state")
        axis.set_ylabel("state")
        fig.colorbar(image, ax=axis)

    fig.savefig(eval_path / f"steps_step_{step:09d}.png", dpi=150)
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

    axes[0, 0].set_title("state encoding")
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

    axis.set_title("MRN Q loss dynamics")
    axis.set_xlabel("environment steps")
    axis.set_ylabel("loss")
    axis.legend()
    axis.grid(True, alpha=0.3)

    fig.savefig(eval_path / "loss_dynamics.png", dpi=150)
    plt.close(fig)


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
    coverage = [item["covered_states"] for item in coverage_history]

    fig, axis = plt.subplots(figsize=(10, 4), constrained_layout=True)
    axis.plot(steps, coverage)
    axis.set_title("State coverage")
    axis.set_xlabel("environment steps")
    axis.set_ylabel("covered states")
    axis.grid(True, alpha=0.3)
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
    eval_path.mkdir(parents=True, exist_ok=True)
    with open(eval_path / "report_coverage_history.csv", "w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(report_coverage_history[0].keys()))
        writer.writeheader()
        writer.writerows(report_coverage_history)

    steps = [item["step"] for item in report_coverage_history]
    recent = [item["recent_nonzero_states"] for item in report_coverage_history]
    total = [item["total_covered_states"] for item in report_coverage_history]

    fig, axis = plt.subplots(figsize=(10, 4), constrained_layout=True)
    axis.plot(steps, recent, label="recent non-zero states")
    axis.plot(steps, total, label="total covered states", alpha=0.7)
    axis.set_title("Coverage at loss reports")
    axis.set_xlabel("environment steps")
    axis.set_ylabel("states")
    axis.grid(True, alpha=0.3)
    axis.legend()
    fig.savefig(eval_path / "report_coverage_dynamics.png", dpi=150)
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


def log(message: str = "", quiet: bool = False) -> None:
    if not quiet:
        print(message)


def write_progress_event(
    progress_file: str | Path | None,
    event: str,
    step: int,
    eval_count: int | None = None,
) -> None:
    if progress_file is None:
        return
    path = Path(progress_file)
    path.parent.mkdir(parents=True, exist_ok=True)
    record: dict[str, int | str] = {
        "event": event,
        "step": int(step),
    }
    if eval_count is not None:
        record["eval_count"] = int(eval_count)
    with open(path, "a") as file:
        file.write(json.dumps(record) + "\n")
        file.flush()


def print_progress(collected_steps: int, total_time_steps: int, quiet: bool = False) -> None:
    if quiet:
        return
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


def sample_directions(
    n_envs: int,
    encoding_dim: int,
    device: torch.device,
    random_direction_sampler: str = "gauss",
) -> torch.Tensor:
    if random_direction_sampler not in ("gauss", "sign"):
        raise ValueError("random_direction_sampler must be 'gauss' or 'sign'.")
    directions = torch.zeros(n_envs, encoding_dim, device=device)
    for env_index in range(n_envs):
        n_active = int(torch.randint(1, encoding_dim + 1, (), device=device).item())
        active_coordinates = torch.randperm(encoding_dim, device=device)[:n_active]
        if random_direction_sampler == "sign":
            directions[env_index, active_coordinates] = (
                torch.randint(0, 2, (n_active,), device=device, dtype=torch.float32) * 2.0 - 1.0
            )
        else:
            directions[env_index, active_coordinates] = torch.randn(n_active, device=device)
    directions = directions / torch.linalg.norm(directions, dim=-1, keepdim=True).clamp_min(1e-8)
    return directions


def sample_covariance_directions(
    agent: MRNDirectionAgent,
    n_envs: int,
    encoding_dim: int,
    device: torch.device,
    n_candidates: int = 64,
    eps: float = 1e-3,
    temperature: float = 0.0,
    buffer_sample_size: int = 4096,
    min_buffer_size: int = 32,
    random_direction_sampler: str = "gauss",
) -> torch.Tensor:
    if n_candidates <= 0:
        raise ValueError("n_candidates must be positive.")
    if eps <= 0:
        raise ValueError("eps must be positive.")
    if temperature < 0:
        raise ValueError("temperature must be non-negative.")
    if buffer_sample_size <= 0:
        raise ValueError("buffer_sample_size must be positive.")
    if min_buffer_size <= 1:
        raise ValueError("min_buffer_size must be greater than 1.")
    if len(agent.data_buffer) < min_buffer_size:
        return sample_directions(n_envs, encoding_dim, device, random_direction_sampler=random_direction_sampler)

    with torch.no_grad():
        batch_size = min(buffer_sample_size, len(agent.data_buffer))
        observations = agent.data_buffer.sample(batch_size)["observations"]
        encodings = agent.encode_state(observations).detach()
        centered = encodings - encodings.mean(dim=0, keepdim=True)
        covariance = centered.T @ centered / max(centered.shape[0] - 1, 1)
        covariance = covariance + eps * torch.eye(encoding_dim, device=device)
        precision = torch.linalg.pinv(covariance)

        candidates = sample_directions(
            n_envs * n_candidates,
            encoding_dim,
            device,
            random_direction_sampler=random_direction_sampler,
        ).reshape(n_envs, n_candidates, encoding_dim)
        candidate_norms = torch.linalg.vector_norm(candidates, dim=-1, keepdim=True).clamp_min(1e-8)
        normalized_candidates = candidates / candidate_norms
        scores = torch.einsum(
            "bkd,de,bke->bk",
            normalized_candidates,
            precision,
            normalized_candidates,
        )
        if temperature > 0:
            probabilities = torch.softmax(scores / temperature, dim=-1)
            chosen = torch.multinomial(probabilities, num_samples=1).squeeze(-1)
        else:
            chosen = torch.argmax(scores, dim=-1)
        return candidates[torch.arange(n_envs, device=device), chosen]


def sample_run_directions(
    agent: MRNDirectionAgent,
    n_envs: int,
    encoding_dim: int,
    device: torch.device,
    direction_selection: str,
    covariance_direction_candidates: int,
    covariance_direction_eps: float,
    covariance_direction_temperature: float,
    covariance_direction_buffer_size: int,
    covariance_direction_min_buffer: int,
    random_direction_sampler: str = "gauss",
) -> torch.Tensor:
    if direction_selection == "random":
        return sample_directions(
            n_envs,
            encoding_dim,
            device,
            random_direction_sampler=random_direction_sampler,
        )
    if direction_selection == "covariance":
        return sample_covariance_directions(
            agent=agent,
            n_envs=n_envs,
            encoding_dim=encoding_dim,
            device=device,
            n_candidates=covariance_direction_candidates,
            eps=covariance_direction_eps,
            temperature=covariance_direction_temperature,
            buffer_sample_size=covariance_direction_buffer_size,
            min_buffer_size=covariance_direction_min_buffer,
            random_direction_sampler=random_direction_sampler,
        )
    raise ValueError(f"Unknown direction_selection: {direction_selection}")


def format_coverage_bars(counts: torch.Tensor) -> str:
    counts = counts.detach().float().cpu()
    if counts.numel() == 0:
        return ""
    max_count = torch.max(counts)
    if max_count <= 0:
        return "0" * counts.numel()
    indices = torch.clamp(
        torch.round(counts / max_count * 9).long(),
        min=0,
        max=9,
    )
    return "".join(str(int(index)) for index in indices)


def format_coverage_counts(counts: torch.Tensor) -> str:
    return " ".join(str(int(count)) for count in counts.detach().cpu().tolist())


def save_model_checkpoint(
    agent: MRNDirectionAgent,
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
            "summary": summary,
        },
        path,
    )


def save_experiment_summary(summary: dict[str, Any], eval_dir: str | Path) -> None:
    serializable = {}
    for key, value in summary.items():
        if key == "loss_history":
            continue
        if isinstance(value, torch.Tensor):
            if value.ndim == 0:
                serializable[key] = value.item()
            else:
                serializable[key] = value.detach().cpu().tolist()
        else:
            serializable[key] = value
    Path(eval_dir).mkdir(parents=True, exist_ok=True)
    (Path(eval_dir) / "experiment_summary.json").write_text(json.dumps(serializable, indent=2))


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
    eval_dir: str | Path = "figures_mrn",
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
    action_temperature: float = 0.0,
    direction_noise: float = 0.0,
    direction_selection: str = "random",
    covariance_direction_candidates: int = 64,
    covariance_direction_eps: float = 1e-3,
    covariance_direction_temperature: float = 0.0,
    covariance_direction_buffer_size: int = 4096,
    covariance_direction_min_buffer: int = 32,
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
    if max_q_value is not None and max_q_value <= 0:
        raise ValueError("max_q_value must be positive or None.")
    if representation_l2_weight < 0:
        raise ValueError("representation_l2_weight must be non-negative.")
    if action_temperature < 0:
        raise ValueError("action_temperature must be non-negative.")
    if direction_noise < 0:
        raise ValueError("direction_noise must be non-negative.")
    if direction_selection not in ("random", "covariance"):
        raise ValueError("direction_selection must be 'random' or 'covariance'.")
    if covariance_direction_candidates <= 0:
        raise ValueError("covariance_direction_candidates must be positive.")
    if covariance_direction_eps <= 0:
        raise ValueError("covariance_direction_eps must be positive.")
    if covariance_direction_temperature < 0:
        raise ValueError("covariance_direction_temperature must be non-negative.")
    if covariance_direction_buffer_size <= 0:
        raise ValueError("covariance_direction_buffer_size must be positive.")
    if covariance_direction_min_buffer <= 1:
        raise ValueError("covariance_direction_min_buffer must be greater than 1.")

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
        raise ValueError("MRNDirectionAgent currently expects one_hot observations.")

    agent = MRNDirectionAgent(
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
        max_q_value=n if max_q_value is None else max_q_value,
        representation_l2_weight=representation_l2_weight,
        encoding_layer_norm=encoding_layer_norm,
        use_goal_enc=use_goal_enc,
        verbose=not quiet,
        device=device,
    )
    agent_init = {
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
        "max_q_value": n if max_q_value is None else max_q_value,
        "representation_l2_weight": representation_l2_weight,
        "encoding_layer_norm": encoding_layer_norm,
        "use_goal_enc": use_goal_enc,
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
    direction_progress_resets = 0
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
        policy_directions = run_directions
        if backward_half_trajectory:
            backward_mask = episode_steps >= (episode_length // 2)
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
        next_observations, rewards, terminated, truncated, info = env.step(actions)

        transitions = actions.numel()
        collected_steps += transitions
        episode_steps += 1

        # Direction progress tracking: keep a direction only while the transition
        # increases its projection d @ xi(s). Resample stalled environments.
        if track_direction_progress and not is_warmup:
            with torch.no_grad():
                state_encodings = agent.encode_state(observations).detach()
                next_state_encodings = agent.encode_state(next_observations).detach()
                previous_projection = torch.sum(policy_directions * state_encodings, dim=-1)
                next_projection = torch.sum(policy_directions * next_state_encodings, dim=-1)
                stalled_mask = next_projection <= previous_projection
            if torch.any(stalled_mask):
                run_directions[stalled_mask] = sample_run_directions(
                    agent=agent,
                    n_envs=int(stalled_mask.sum().item()),
                    encoding_dim=encoding_dim,
                    device=device,
                    direction_selection=direction_selection,
                    covariance_direction_candidates=covariance_direction_candidates,
                    covariance_direction_eps=covariance_direction_eps,
                    covariance_direction_temperature=covariance_direction_temperature,
                    covariance_direction_buffer_size=covariance_direction_buffer_size,
                    covariance_direction_min_buffer=covariance_direction_min_buffer,
                )
                direction_progress_resets += int(stalled_mask.sum().item())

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
            run_directions[reset_mask] = sample_run_directions(
                agent=agent,
                n_envs=int(reset_mask.sum().item()),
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
                    f"left_first={left_first_visit_step}, right_first={right_first_visit_step}",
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
        "track_direction_progress": track_direction_progress,
        "direction_progress_resets": direction_progress_resets,
        "direction_selection": direction_selection,
        "covariance_direction_candidates": covariance_direction_candidates,
        "covariance_direction_eps": covariance_direction_eps,
        "covariance_direction_temperature": covariance_direction_temperature,
        "covariance_direction_buffer_size": covariance_direction_buffer_size,
        "covariance_direction_min_buffer": covariance_direction_min_buffer,
    }
    checkpoint_path = Path(eval_dir) / "model.pt" if model_path is None else Path(model_path)
    save_experiment_summary(summary, eval_dir)
    save_model_checkpoint(agent, checkpoint_path, agent_init, summary)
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
        action_temperature=args.action_temperature,
        direction_noise=args.direction_noise,
        direction_selection=args.direction_selection,
        covariance_direction_candidates=args.covariance_direction_candidates,
        covariance_direction_eps=args.covariance_direction_eps,
        covariance_direction_temperature=args.covariance_direction_temperature,
        covariance_direction_buffer_size=args.covariance_direction_buffer_size,
        covariance_direction_min_buffer=args.covariance_direction_min_buffer,
        use_goal_enc=args.use_goal_enc,
        observation_mode=args.observation_mode,
        device=args.device,
        seed=args.seed,
        quiet=args.quiet,
        progress_file=args.progress_file,
    )
    log("MRN experiment finished", args.quiet)
    log(f"collected_steps={summary['collected_steps']}", args.quiet)
    log(f"update_count={summary['update_count']}", args.quiet)
    log(f"eval_count={summary['eval_count']}", args.quiet)
    log(f"covered_states={int(summary['covered_states'].item())}", args.quiet)
    log(f"left_first_visit_step={summary['left_first_visit_step']}", args.quiet)
    log(f"right_first_visit_step={summary['right_first_visit_step']}", args.quiet)
    log(f"final_states={summary['final_states'].tolist()}", args.quiet)
    log(f"final_env_steps={summary['final_env_steps'].tolist()}", args.quiet)


if __name__ == "__main__":
    main()
