from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

from mrn_direction_agent import MRNDirectionAgent
from run_mrn_experiment import evaluate_agent, resolve_device, save_model_checkpoint


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=32)
    parser.add_argument("--n-envs", type=int, default=16)
    parser.add_argument("--num-updates", type=int, default=20_000)
    parser.add_argument("--batch-size", type=int, default=1024)
    parser.add_argument("--n-eval", type=int, default=1_000)
    parser.add_argument("--eval-dir", type=str, default="figures_true_q_mrn")
    parser.add_argument("--model-path", type=str, default=None)
    parser.add_argument("--hidden-dim", type=int, default=128)
    parser.add_argument("--encoding-dim", type=int, default=8)
    parser.add_argument("--mrn-hidden-dim", type=int, default=128)
    parser.add_argument("--value-architecture", choices=("mrn", "iqe"), default="mrn")
    parser.add_argument("--iqe-dim-per-component", type=int, default=4)
    parser.add_argument("--iqe-reduction", choices=("sum", "maxmean"), default="maxmean")
    parser.add_argument("--iqe-batch-training", action="store_true")
    parser.add_argument("--learning-rate", type=float, default=3e-3)
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument("--representation-l2-weight", type=float, default=1e-4)
    parser.add_argument("--encoding-layer-norm", action="store_true")
    parser.add_argument("--value-loss-weight", type=float, default=1.0)
    parser.add_argument("--q-loss-weight", type=float, default=1.0)
    parser.add_argument("--advantage-loss-weight", type=float, default=1.0)
    parser.add_argument("--direction-loss-weight", type=float, default=1.0)
    parser.add_argument("--use-goal-enc", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--goal-encoder-perturbation", type=float, default=1e-3)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--quiet", action="store_true")
    return parser.parse_args()


def exact_line_q_values(
    states: torch.Tensor,
    goals: torch.Tensor,
    n: int,
) -> torch.Tensor:
    actions = torch.arange(3, device=states.device)
    next_states = torch.clamp(states[:, None] + actions[None, :] - 1, min=0, max=n - 1)
    q_values = 1.0 + torch.abs(next_states - goals[:, None]).float()
    q_values[states == goals] = 0.0
    return q_values


def one_hot(states: torch.Tensor, n: int) -> torch.Tensor:
    return F.one_hot(states, num_classes=n).float()


def sample_supervised_batch(
    n: int,
    batch_size: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    states = torch.randint(n, (batch_size,), device=device)
    goals = torch.randint(n, (batch_size,), device=device)
    return states, goals, exact_line_q_values(states, goals, n)


def compute_supervised_losses(
    agent: MRNDirectionAgent,
    states: torch.Tensor,
    goals: torch.Tensor,
    exact_q_values: torch.Tensor,
    n: int,
    representation_l2_weight: float,
    value_loss_weight: float,
    q_loss_weight: float,
    advantage_loss_weight: float,
    direction_loss_weight: float,
) -> dict[str, torch.Tensor]:
    observations = one_hot(states, n)
    goal_observations = one_hot(goals, n)
    exact_values = torch.abs(states - goals).float()

    # Value supervision: learn the exact shortest-path state-to-goal distance.
    estimated_values = agent.values(observations, goal_observations)
    value_loss = F.smooth_l1_loss(estimated_values, exact_values, beta=0.1)

    # Q supervision: learn exact action costs after normalizing the advantages.
    estimated_q_values = agent.q_values(observations, goal_observations)
    q_loss = F.smooth_l1_loss(estimated_q_values, exact_q_values, beta=0.1)

    # Advantage supervision: learn the exact non-negative extra action cost.
    all_advantages = agent.compute_all_advantages(observations, goal_observations)
    normalized_advantages = agent._normalize_advantages(all_advantages)
    exact_advantages = exact_q_values - exact_values[:, None]
    advantage_loss = F.smooth_l1_loss(
        normalized_advantages,
        exact_advantages,
        beta=0.1,
    )

    # Representation regularization: keep xi norms controlled.
    state_encodings = agent.encode_state(observations)
    goal_encodings = agent.encode_goal(goal_observations)
    representation_l2_loss = representation_l2_weight * 0.5 * (
        torch.mean(state_encodings.square())
        + torch.mean(goal_encodings.square())
    )

    # Direction supervision: predict xi(s') - xi(s) for exact line transitions.
    direction_states = torch.randint(n, (states.shape[0],), device=states.device)
    direction_actions = torch.randint(3, (states.shape[0],), device=states.device)
    direction_next_states = torch.clamp(
        direction_states + direction_actions - 1,
        min=0,
        max=n - 1,
    )
    with torch.no_grad():
        direction_state_encodings = agent.encode_state(one_hot(direction_states, n)).detach()
        direction_next_encodings = agent.encode_state(one_hot(direction_next_states, n)).detach()
        direction_targets = direction_next_encodings - direction_state_encodings
    predicted_directions = agent.predict_direction(
        direction_state_encodings,
        direction_actions,
    )
    direction_loss = F.mse_loss(predicted_directions, direction_targets)

    loss = (
        value_loss_weight * value_loss
        + q_loss_weight * q_loss
        + advantage_loss_weight * advantage_loss
        + direction_loss_weight * direction_loss
        + representation_l2_loss
    )
    return {
        "loss": loss,
        "value_loss": value_loss,
        "q_loss": q_loss,
        "advantage_loss": advantage_loss,
        "direction_loss": direction_loss,
        "representation_l2_loss": representation_l2_loss,
    }


def evaluate_true_q(
    agent: MRNDirectionAgent,
    n: int,
    update: int,
    eval_dir: str | Path,
) -> dict[str, float]:
    eval_path = Path(eval_dir)
    eval_path.mkdir(parents=True, exist_ok=True)
    evaluate_agent(
        agent=agent,
        n=n,
        step=update,
        eval_dir=eval_path,
        debug_batch_size=1,
    )

    with torch.no_grad():
        states = torch.arange(n, device=agent.device)
        goals = torch.arange(n, device=agent.device)
        state_grid = states[:, None].expand(n, n).reshape(-1)
        goal_grid = goals[None, :].expand(n, n).reshape(-1)
        observations = one_hot(state_grid, n)
        goal_observations = one_hot(goal_grid, n)
        estimated_q_values = agent.q_values(observations, goal_observations).reshape(n, n, 3)
        exact_q_values = exact_line_q_values(state_grid, goal_grid, n).reshape(n, n, 3)
        errors = estimated_q_values - exact_q_values

    save_q_figure(
        estimated_q_values.cpu(),
        exact_q_values.cpu(),
        errors.cpu(),
        update,
        eval_path,
    )
    return {
        "update": float(update),
        "q_mae": float(errors.abs().mean().item()),
        "q_max_abs_error": float(errors.abs().max().item()),
    }


def save_q_figure(
    estimated_q_values: torch.Tensor,
    exact_q_values: torch.Tensor,
    errors: torch.Tensor,
    update: int,
    eval_path: Path,
) -> None:
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(3, 3, figsize=(13, 12), constrained_layout=True)
    columns = (
        ("Estimated Q*", estimated_q_values),
        ("Exact Q*", exact_q_values),
        ("Error", errors),
    )
    action_names = ("previous", "stay", "next")
    for action, action_name in enumerate(action_names):
        for column, (title, values) in enumerate(columns):
            axis = axes[action, column]
            image = axis.imshow(values[:, :, action].numpy(), aspect="auto", origin="lower")
            axis.set_title(f"{title}: {action_name}")
            axis.set_xlabel("goal state")
            axis.set_ylabel("state")
            fig.colorbar(image, ax=axis)

    fig.savefig(eval_path / f"q_values_update_{update:09d}.png", dpi=150)
    plt.close(fig)


def save_history(
    loss_history: list[dict[str, float]],
    eval_history: list[dict[str, float]],
    eval_dir: str | Path,
) -> None:
    import matplotlib.pyplot as plt

    eval_path = Path(eval_dir)
    eval_path.mkdir(parents=True, exist_ok=True)
    if loss_history:
        with open(eval_path / "supervised_loss_history.csv", "w", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=list(loss_history[0].keys()))
            writer.writeheader()
            writer.writerows(loss_history)
    if eval_history:
        with open(eval_path / "true_q_error_history.csv", "w", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=list(eval_history[0].keys()))
            writer.writeheader()
            writer.writerows(eval_history)

        fig, axis = plt.subplots(figsize=(8, 4), constrained_layout=True)
        updates = [item["update"] for item in eval_history]
        axis.plot(updates, [item["q_mae"] for item in eval_history], label="Q MAE")
        axis.plot(
            updates,
            [item["q_max_abs_error"] for item in eval_history],
            label="Q max absolute error",
        )
        axis.set_title("Oracle Q error")
        axis.set_xlabel("update")
        axis.set_ylabel("error")
        axis.grid(True, alpha=0.3)
        axis.legend()
        fig.savefig(eval_path / "true_q_error_dynamics.png", dpi=150)
        plt.close(fig)

    if loss_history:
        fig, axis = plt.subplots(figsize=(8, 4), constrained_layout=True)
        updates = [item["update"] for item in loss_history]
        for key in loss_history[0]:
            if key == "update":
                continue
            axis.plot(updates, [item[key] for item in loss_history], label=key)
        axis.set_title("Oracle training losses")
        axis.set_xlabel("update")
        axis.set_ylabel("loss")
        axis.grid(True, alpha=0.3)
        axis.legend()
        fig.savefig(eval_path / "supervised_loss_dynamics.png", dpi=150)
        plt.close(fig)


def run_training(args: argparse.Namespace) -> None:
    if args.seed is not None:
        torch.manual_seed(args.seed)
    device = resolve_device(args.device)
    eval_dir = Path(args.eval_dir)
    eval_dir.mkdir(parents=True, exist_ok=True)

    agent = MRNDirectionAgent(
        observation_dim=args.n,
        num_actions=3,
        n_envs=args.n_envs,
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
        max_q_value=args.n,
        representation_l2_weight=args.representation_l2_weight,
        encoding_layer_norm=args.encoding_layer_norm,
        use_goal_enc=args.use_goal_enc,
        verbose=False,
        device=device,
    )
    agent_init: dict[str, Any] = {
        "observation_dim": args.n,
        "num_actions": 3,
        "n_envs": args.n_envs,
        "hidden_dim": args.hidden_dim,
        "encoding_dim": args.encoding_dim,
        "mrn_hidden_dim": args.mrn_hidden_dim,
        "value_architecture": args.value_architecture,
        "iqe_dim_per_component": args.iqe_dim_per_component,
        "iqe_reduction": args.iqe_reduction,
        "iqe_batch_training": args.iqe_batch_training,
        "learning_rate": args.learning_rate,
        "goal_encoder_perturbation": args.goal_encoder_perturbation,
        "max_grad_norm": args.max_grad_norm,
        "max_q_value": args.n,
        "representation_l2_weight": args.representation_l2_weight,
        "encoding_layer_norm": args.encoding_layer_norm,
        "use_goal_enc": args.use_goal_enc,
        "verbose": False,
    }

    loss_history: list[dict[str, float]] = []
    eval_history = [evaluate_true_q(agent, args.n, 0, eval_dir)]
    for update in range(1, args.num_updates + 1):
        states, goals, exact_q_values = sample_supervised_batch(
            args.n,
            args.batch_size,
            device,
        )
        losses = compute_supervised_losses(
            agent=agent,
            states=states,
            goals=goals,
            exact_q_values=exact_q_values,
            n=args.n,
            representation_l2_weight=args.representation_l2_weight,
            value_loss_weight=args.value_loss_weight,
            q_loss_weight=args.q_loss_weight,
            advantage_loss_weight=args.advantage_loss_weight,
            direction_loss_weight=args.direction_loss_weight,
        )
        agent.optimizer.zero_grad(set_to_none=True)
        losses["loss"].backward()
        if args.max_grad_norm is not None:
            torch.nn.utils.clip_grad_norm_(agent.parameters(), args.max_grad_norm)
        agent.optimizer.step()

        loss_history.append(
            {
                "update": float(update),
                **{key: float(value.detach().cpu()) for key, value in losses.items()},
            }
        )
        if update % args.n_eval == 0 or update == args.num_updates:
            metrics = evaluate_true_q(agent, args.n, update, eval_dir)
            eval_history.append(metrics)
            if not args.quiet:
                print(
                    f"update={update}/{args.num_updates}, "
                    f"loss={loss_history[-1]['loss']:.6f}, "
                    f"q_mae={metrics['q_mae']:.6f}, "
                    f"q_max_abs_error={metrics['q_max_abs_error']:.6f}"
                )

    save_history(loss_history, eval_history, eval_dir)
    summary = {
        "num_updates": args.num_updates,
        "n": args.n,
        "value_architecture": args.value_architecture,
        "iqe_dim_per_component": args.iqe_dim_per_component,
        "iqe_reduction": args.iqe_reduction,
        "encoding_layer_norm": args.encoding_layer_norm,
        "representation_l2_weight": args.representation_l2_weight,
        "eval_history": eval_history,
        "final_loss": loss_history[-1] if loss_history else None,
    }
    (eval_dir / "experiment_summary.json").write_text(json.dumps(summary, indent=2))
    model_path = Path(args.model_path) if args.model_path else eval_dir / "model.pt"
    save_model_checkpoint(agent, model_path, agent_init, summary)
    if not args.quiet:
        print(f"saved model checkpoint to {model_path}")


def main() -> None:
    args = parse_args()
    run_training(args)


if __name__ == "__main__":
    main()
