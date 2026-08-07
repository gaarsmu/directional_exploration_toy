from __future__ import annotations

import argparse
import csv
import json
import pickle
import sys
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Directional rollout visualizer for gridworld and OGBench agents.")
    parser.add_argument("--backend", choices=("gridworld", "ogbench"), required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--num-rollouts", type=int, default=1)
    parser.add_argument("--max-steps", type=int, default=300)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--print-full-output", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--vector-print-dim", type=int, default=24)
    parser.add_argument("--reset-on-nonprogress", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--reset-on-distance-increase", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--success-tolerance", type=float, default=1.0)

    grid = parser.add_argument_group("gridworld")
    grid.add_argument("--grid-env-id", default="Gym-Gridworlds/Rooms-Labyrinth-5x5-v0")
    grid.add_argument("--grid-observation-type", choices=("one_hot", "bev", "coord", "state"), default="one_hot")
    grid.add_argument("--grid-agent-path", type=Path)
    grid.add_argument("--grid-agent-type", choices=("auto", "wang_iqe", "qrl"), default="auto")
    grid.add_argument("--grid-goal-state", type=int, default=None)
    grid.add_argument("--grid-gym-gridworlds-path", default="/scratch/work/mustafa3/gym_gridworlds")
    grid.add_argument("--grid-device", default="auto")

    ogb = parser.add_argument_group("ogbench")
    ogb.add_argument("--ogbench-run-dir", type=Path)
    ogb.add_argument("--ogbench-agent-type", choices=("qrl", "td_iqe"), default="qrl")
    ogb.add_argument("--ogbench-root", type=Path, default=Path("/scratch/work/mustafa3/ogbench"))
    ogb.add_argument("--ogbench-env-name", default=None)
    ogb.add_argument("--ogbench-dataset-dir", type=Path, default=None)
    ogb.add_argument("--checkpoint-step", type=int, default=1_000_000)
    ogb.add_argument("--langevin-starts", type=int, default=16)
    ogb.add_argument("--langevin-final-candidates", type=int, default=32)
    ogb.add_argument("--langevin-steps", type=int, default=32)
    ogb.add_argument("--langevin-lr", type=float, default=0.05)
    ogb.add_argument("--langevin-noise-start", type=float, default=0.20)
    ogb.add_argument("--langevin-noise-end", type=float, default=0.01)
    return parser.parse_args()


def vector_text(values: Any, max_dim: int | None = 24, precision: int = 3) -> str:
    array = np.asarray(values).reshape(-1)
    if max_dim is not None and array.shape[0] > max_dim:
        shown = array[:max_dim]
        suffix = f" ... ({array.shape[0]} dims)"
    else:
        shown = array
        suffix = ""
    return np.array2string(shown, precision=precision, suppress_small=True) + suffix


def jsonable(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.floating, np.integer)):
        return value.item()
    if isinstance(value, (list, tuple)):
        return [jsonable(item) for item in value]
    if isinstance(value, dict):
        return {key: jsonable(item) for key, item in value.items()}
    return value


def write_logs(output_dir: Path, rows: list[dict[str, Any]]) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / "rollout_log.jsonl").open("w") as file:
        for row in rows:
            file.write(json.dumps(jsonable(row)) + "\n")
    flat_rows = []
    for row in rows:
        flat = {}
        for key, value in row.items():
            if isinstance(value, np.ndarray):
                flat[key] = vector_text(value, max_dim=None, precision=6)
            elif isinstance(value, (list, tuple)):
                flat[key] = json.dumps(jsonable(value))
            elif isinstance(value, dict):
                flat[key] = json.dumps(jsonable(value))
            else:
                flat[key] = value
        flat_rows.append(flat)
    if flat_rows:
        fieldnames = sorted({key for row in flat_rows for key in row})
        preferred = [
            "rollout",
            "step",
            "state",
            "next_state",
            "xy_before",
            "xy_after",
            "goal",
            "action",
            "estimated_distance_before",
            "estimated_distance_after",
            "predicted_progress",
            "actual_progress",
            "reset_direction",
            "reset_reason",
            "success",
        ]
        fieldnames = [key for key in preferred if key in fieldnames] + [key for key in fieldnames if key not in preferred]
        with (output_dir / "rollout_log.csv").open("w", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(flat_rows)


def sparse_positive_direction(current_phi: np.ndarray, goal_phi: np.ndarray, rng: np.random.Generator) -> tuple[np.ndarray, dict[str, Any]]:
    raw = np.asarray(goal_phi - current_phi, dtype=np.float32)
    positive = np.maximum(raw, 0.0)
    positive_idxs = np.flatnonzero(positive > 1e-8)
    if positive_idxs.size == 0:
        norm = np.linalg.norm(raw)
        direction = raw / max(norm, 1e-8)
        return direction, {
            "raw_goal_direction": raw,
            "positive_coords": positive_idxs,
            "chosen_coords": np.array([], dtype=np.int64),
            "fallback": "raw_direction",
        }
    n_active = int(rng.integers(1, positive_idxs.size + 1))
    chosen = np.sort(rng.choice(positive_idxs, size=n_active, replace=False))
    direction = np.zeros_like(raw)
    direction[chosen] = positive[chosen]
    direction = direction / max(np.linalg.norm(direction), 1e-8)
    return direction, {
        "raw_goal_direction": raw,
        "positive_coords": positive_idxs,
        "chosen_coords": chosen,
        "fallback": None,
    }


def load_torch_checkpoint(path: Path, device: Any) -> dict[str, Any]:
    import torch

    try:
        return torch.load(path, map_location=device, weights_only=False)
    except TypeError:
        return torch.load(path, map_location=device)


def run_gridworld(args: argparse.Namespace) -> None:
    import torch
    import torch.nn.functional as F

    project_dir = Path(__file__).resolve().parent
    if str(project_dir) not in sys.path:
        sys.path.insert(0, str(project_dir))
    from gridworld_vector_env import GridworldVectorEnv
    from qrl_directional_agent import QRLDirectionalAgent
    from wang_iqe_directional_agent import WangIQEDirectionalAgent

    if args.grid_agent_path is None:
        raise ValueError("--grid-agent-path is required for --backend gridworld.")
    device = torch.device("cuda" if args.grid_device == "auto" and torch.cuda.is_available() else args.grid_device)
    if str(device) == "cuda" and not torch.cuda.is_available():
        device = torch.device("cpu")

    checkpoint = load_torch_checkpoint(args.grid_agent_path, device)
    summary = checkpoint.get("summary", {})
    agent_type = args.grid_agent_type
    if agent_type == "auto":
        algorithm = str(summary.get("algorithm", "")).lower()
        class_name = str(summary.get("agent_class", "")).lower()
        agent_type = "qrl" if "qrl" in algorithm or "qrl" in class_name else "wang_iqe"
    init = dict(checkpoint["agent_init"])
    init["device"] = device
    agent = QRLDirectionalAgent(**init) if agent_type == "qrl" else WangIQEDirectionalAgent(**init)
    agent.load_state_dict(checkpoint["agent_state_dict"])
    agent.to(device)
    agent.eval()

    env = GridworldVectorEnv(
        env_id=args.grid_env_id,
        n_envs=1,
        device=device,
        seed=args.seed,
        gym_gridworlds_path=args.grid_gym_gridworlds_path,
        max_episode_steps=args.max_steps,
        observation_type=args.grid_observation_type,
    )
    rng = np.random.default_rng(args.seed)
    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    all_rows: list[dict[str, Any]] = []
    trajectories: list[list[int]] = []
    breakpoints: list[list[int]] = []
    goal_states: list[int] = []

    def encode(obs: torch.Tensor) -> np.ndarray:
        with torch.no_grad():
            return agent.encode_state(obs).detach().cpu().numpy()[0]

    def estimate(obs: torch.Tensor, goal_obs: torch.Tensor) -> float:
        with torch.no_grad():
            return float(agent.values(obs, goal_obs).detach().cpu().item())

    def score_actions(obs: torch.Tensor, direction: np.ndarray) -> tuple[int, dict[str, Any]]:
        with torch.no_grad():
            obs = agent._as_observation_batch(obs)
            direction_t = torch.as_tensor(direction, dtype=torch.float32, device=device).reshape(1, -1)
            actions = torch.arange(agent.num_actions, device=device)
            state_enc = agent.encode_state(obs)
            predictor = getattr(agent, "predict_direction")
            if hasattr(agent, "qrl_direction_mode") and agent.qrl_direction_mode == "dynamics":
                predictor = agent.predict_delta
            pred = predictor(
                state_enc.repeat_interleave(agent.num_actions, dim=0),
                actions,
            ).reshape(1, agent.num_actions, agent.encoding_dim)
            cos = torch.sum(F.normalize(pred, p=2, dim=-1) * F.normalize(direction_t, p=2, dim=-1)[:, None, :], dim=-1)
            dots = torch.sum(pred * direction_t[:, None, :], dim=-1)
            action = int(torch.argmax(cos, dim=-1).item())
            return action, {
                "action_cosines": cos.detach().cpu().numpy()[0],
                "action_dots": dots.detach().cpu().numpy()[0],
                "predicted_deltas": pred.detach().cpu().numpy()[0],
            }

    observations = env.reset()
    for rollout in range(args.num_rollouts):
        if rollout > 0:
            observations = env.reset()
        state = int(env.states[0].detach().cpu())
        if args.grid_goal_state is None:
            candidates = torch.nonzero(env.reachable_mask, as_tuple=False).reshape(-1).detach().cpu().numpy()
            goal_state = int(rng.choice(candidates))
        else:
            goal_state = int(args.grid_goal_state)
        goal_obs = env.observations_for_states(torch.tensor([goal_state], device=device))
        current_obs = observations
        current_phi = encode(current_obs)
        goal_phi = encode(goal_obs)
        direction, direction_info = sparse_positive_direction(current_phi, goal_phi, rng)
        traj = [state]
        resets = [0]
        goal_states.append(goal_state)

        for step in range(1, args.max_steps + 1):
            state = int(env.states[0].detach().cpu())
            dist_before = estimate(current_obs, goal_obs)
            action, score_info = score_actions(current_obs, direction)
            next_obs, _, terminated, truncated, info = env.step(torch.tensor([action], device=device))
            next_state = int(info["states"][0].detach().cpu())
            next_phi = encode(next_obs)
            actual_delta = next_phi - current_phi
            actual_progress = float(actual_delta @ direction)
            predicted_delta = score_info["predicted_deltas"][action]
            predicted_progress = float(predicted_delta @ direction)
            dist_after = estimate(next_obs, goal_obs)
            success = next_state == goal_state
            reset = False
            reset_reason = ""
            estimated_goal_progress = dist_before - dist_after
            if args.reset_on_nonprogress and estimated_goal_progress <= 0:
                reset = True
                reset_reason = "estimated_goal_nonprogress"
            elif args.reset_on_distance_increase and dist_after > dist_before:
                reset = True
                reset_reason = "estimated_distance_increased"

            row = {
                "backend": "gridworld",
                "rollout": rollout,
                "step": step,
                "state": state,
                "next_state": next_state,
                "goal_state": goal_state,
                "action": action,
                "estimated_distance_before": dist_before,
                "estimated_distance_after": dist_after,
                "estimated_goal_progress": estimated_goal_progress,
                "direction": direction.copy(),
                "raw_goal_direction": direction_info["raw_goal_direction"].copy(),
                "chosen_coords": direction_info["chosen_coords"].copy(),
                "predicted_delta": predicted_delta.copy(),
                "actual_delta": actual_delta.copy(),
                "predicted_progress": predicted_progress,
                "actual_progress": actual_progress,
                "action_cosines": score_info["action_cosines"].copy(),
                "action_dots": score_info["action_dots"].copy(),
                "reset_direction": reset,
                "reset_reason": reset_reason,
                "success": success,
                "terminated": bool(terminated[0].detach().cpu()),
                "truncated": bool(truncated[0].detach().cpu()),
            }
            all_rows.append(row)
            if args.print_full_output:
                print(
                    f"grid rollout={rollout} step={step}: state={state} -> {next_state}, "
                    f"goal={goal_state}, action={action}, pred_progress={predicted_progress:.4f}, "
                    f"direction_progress={actual_progress:.4f}, goal_progress={estimated_goal_progress:.4f}, "
                    f"dist={dist_before:.3f}->{dist_after:.3f}, "
                    f"reset={reset} {reset_reason}"
                )
                print(f"  direction={vector_text(direction, args.vector_print_dim)}")
                print(f"  predicted_delta={vector_text(predicted_delta, args.vector_print_dim)}")
                print(f"  actual_delta={vector_text(actual_delta, args.vector_print_dim)}")

            traj.append(next_state)
            current_obs = next_obs
            current_phi = next_phi
            if success or bool(terminated[0]) or bool(truncated[0]):
                break
            if reset:
                direction, direction_info = sparse_positive_direction(current_phi, goal_phi, rng)
                resets.append(len(traj) - 1)
        trajectories.append(traj)
        breakpoints.append(resets)

    write_logs(output_dir, all_rows)
    plot_gridworld(env, trajectories, breakpoints, goal_states, output_dir / "rollouts.png")
    env.close()


def plot_gridworld(env: Any, trajectories: list[list[int]], breakpoints: list[list[int]], goal_states: list[int], path: Path) -> None:
    import matplotlib.patches as patches

    reachable = env.reachable_mask.detach().cpu().numpy().reshape(env.grid_shape)
    fig, ax = plt.subplots(figsize=(8, 8))
    for row in range(env.grid_shape[0]):
        for col in range(env.grid_shape[1]):
            color = "white" if reachable[row, col] else "0.25"
            ax.add_patch(patches.Rectangle((col, row), 1, 1, facecolor=color, edgecolor="0.8", linewidth=0.5))
    colors = plt.cm.tab20(np.linspace(0, 1, max(len(trajectories), 1)))
    width = env.grid_shape[1]
    for idx, traj in enumerate(trajectories):
        arr = np.asarray(traj)
        xs = arr % width + 0.5
        ys = arr // width + 0.5
        ax.plot(xs, ys, "-o", color=colors[idx % len(colors)], linewidth=1.5, markersize=3, label=f"rollout {idx}")
        for bp in breakpoints[idx]:
            ax.scatter(xs[bp], ys[bp], marker="D", color=colors[idx % len(colors)], edgecolors="black", s=45)
        goal = goal_states[idx]
        ax.scatter([goal % width + 0.5], [goal // width + 0.5], marker="*", color=colors[idx % len(colors)], edgecolors="black", s=160)
    ax.set_xlim(0, env.grid_shape[1])
    ax.set_ylim(env.grid_shape[0], 0)
    ax.set_aspect("equal")
    ax.set_title("Directional rollouts")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def load_ogbench_agent(run_dir: Path, agent_type: str, checkpoint_step: int, ogbench_root: Path) -> tuple[Any, dict[str, Any], Any, Any]:
    sys.path.insert(0, str(ogbench_root))
    sys.path.insert(0, str(ogbench_root / "impls"))
    import flax
    from agents.qrl_directional_agent import QRLDirectionalAgent, TDIQEDirectionalAgent, make_directional_qrl_config
    from utils.datasets import Dataset, GCDataset
    from utils.env_utils import make_env_and_datasets

    flags = json.loads((run_dir / "flags.json").read_text())
    max_distance = flags["config"].get("max_distance") if agent_type == "td_iqe" else None
    config = make_directional_qrl_config(
        direction_weight=flags["config"].get("direction_weight", 1.0),
        max_distance=max_distance,
    )
    env, train_raw, val_raw = make_env_and_datasets(
        flags["env_name"],
        frame_stack=config["frame_stack"],
        dataset_dir=flags.get("dataset_dir"),
    )
    train_dataset = GCDataset(Dataset.create(**train_raw), config)
    del val_raw, train_dataset
    example = GCDataset(Dataset.create(**train_raw), config).sample(1)
    cls = QRLDirectionalAgent if agent_type == "qrl" else TDIQEDirectionalAgent
    agent = cls.create(flags.get("seed", 0), example["observations"], example["actions"], config)
    with (run_dir / f"params_{checkpoint_step}.pkl").open("rb") as file:
        payload = pickle.load(file)
    agent = flax.serialization.from_state_dict(agent, payload["agent"])
    return agent, flags, env, config


def run_ogbench(args: argparse.Namespace) -> None:
    if args.ogbench_run_dir is None:
        raise ValueError("--ogbench-run-dir is required for --backend ogbench.")
    import jax
    import jax.numpy as jnp
    import matplotlib.patches as patches

    rng = np.random.default_rng(args.seed)
    agent, flags, env, _ = load_ogbench_agent(
        args.ogbench_run_dir,
        args.ogbench_agent_type,
        args.checkpoint_step,
        args.ogbench_root,
    )
    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    all_rows: list[dict[str, Any]] = []
    all_segments: list[list[np.ndarray]] = []
    all_goals: list[np.ndarray] = []
    all_starts: list[np.ndarray] = []

    def encode(obs: np.ndarray) -> np.ndarray:
        obs_batch = np.asarray(obs, dtype=np.float32)[None]
        _, phi_s, _ = agent.network.select("value")(obs_batch, obs_batch, info=True)
        return np.asarray(phi_s[0])

    def distance(obs: np.ndarray, goal: np.ndarray) -> float:
        return float(np.asarray(agent.network.select("value")(np.asarray(obs, dtype=np.float32)[None], np.asarray(goal, dtype=np.float32)[None]))[0])

    low = jnp.asarray(np.asarray(env.action_space.low, dtype=np.float32).reshape(-1))
    high = jnp.asarray(np.asarray(env.action_space.high, dtype=np.float32).reshape(-1))
    action_dim = int(low.shape[0])
    extra_candidates = max(args.langevin_final_candidates - args.langevin_starts, 0)

    def score_candidates(phi_j: Any, direction_j: Any, action_batch: Any) -> tuple[Any, Any, Any]:
        phi_batch = jnp.repeat(phi_j[None], action_batch.shape[0], axis=0)
        pred = agent.network.select("direction")(jnp.concatenate([phi_batch, action_batch], axis=-1))
        dots = jnp.sum(pred * direction_j[None], axis=-1)
        cos = dots / ((jnp.linalg.norm(pred, axis=-1) + 1e-8) * (jnp.linalg.norm(direction_j) + 1e-8))
        return pred, dots, cos

    def action_objective(phi_j: Any, direction_j: Any, action_batch: Any) -> Any:
        _, dots, cos = score_candidates(phi_j, direction_j, action_batch)
        return jnp.sum(cos + 0.01 * dots / (jnp.linalg.norm(direction_j) + 1e-8))

    @jax.jit
    def optimize_action_jit(phi_j: Any, direction_j: Any, key: Any) -> tuple[Any, Any, Any, Any]:
        key_start, key_extra, key_noise = jax.random.split(key, 3)
        actions = jax.random.uniform(
            key_start,
            shape=(args.langevin_starts, action_dim),
            minval=low,
            maxval=high,
            dtype=jnp.float32,
        )

        def step_fn(carry: tuple[Any, Any, Any, Any], step_idx: Any) -> tuple[tuple[Any, Any, Any, Any], None]:
            actions_inner, phi_inner, direction_inner, base_key = carry
            grad = jax.grad(lambda action_batch: action_objective(phi_inner, direction_inner, action_batch))(actions_inner)
            frac = step_idx / max(args.langevin_steps - 1, 1)
            noise_scale = args.langevin_noise_start + frac * (args.langevin_noise_end - args.langevin_noise_start)
            noise_key = jax.random.fold_in(base_key, step_idx)
            noise = jax.random.normal(noise_key, actions_inner.shape, dtype=actions_inner.dtype)
            actions_inner = jnp.clip(actions_inner + args.langevin_lr * grad + noise_scale * noise, low, high)
            return (actions_inner, phi_inner, direction_inner, base_key), None

        (actions, _, _, _), _ = jax.lax.scan(
            step_fn,
            (actions, phi_j, direction_j, key_noise),
            jnp.arange(args.langevin_steps),
        )
        if extra_candidates > 0:
            extra = jax.random.uniform(
                key_extra,
                shape=(extra_candidates, action_dim),
                minval=low,
                maxval=high,
                dtype=jnp.float32,
            )
            candidates = jnp.concatenate([actions, extra], axis=0)
        else:
            candidates = actions[: args.langevin_final_candidates]
        pred, dots, cos = score_candidates(phi_j, direction_j, candidates)
        return candidates, pred, dots, cos

    def optimize_action(phi: np.ndarray, direction: np.ndarray) -> dict[str, Any]:
        key = jax.random.PRNGKey(int(rng.integers(0, np.iinfo(np.uint32).max)))
        candidates, pred, dots, cos = optimize_action_jit(
            jnp.asarray(phi.astype(np.float32)),
            jnp.asarray(direction.astype(np.float32)),
            key,
        )
        candidates_np = np.asarray(candidates)
        pred_np = np.asarray(pred)
        dots_np = np.asarray(dots)
        cos_np = np.asarray(cos)
        best = int(np.argmax(cos_np))
        return {
            "action": candidates_np[best],
            "best_idx": best,
            "candidates": candidates_np,
            "predicted_deltas": pred_np,
            "dots": dots_np,
            "cosines": cos_np,
        }

    for rollout in range(args.num_rollouts):
        obs, info = env.reset()
        goal_obs = np.asarray(info["goal"], dtype=np.float32)
        start_xy = np.asarray(env.unwrapped.get_xy(), dtype=np.float32)
        goal_xy = np.asarray(env.unwrapped.cur_goal_xy, dtype=np.float32)
        all_goals.append(goal_xy.copy())
        all_starts.append(start_xy.copy())
        current_obs = np.asarray(obs, dtype=np.float32)
        current_phi = encode(current_obs)
        goal_phi = encode(goal_obs)
        direction, direction_info = sparse_positive_direction(current_phi, goal_phi, rng)
        segments = [[start_xy.copy()]]

        print(f"ogbench rollout={rollout}: task_id={getattr(env.unwrapped, 'cur_task_id', None)}, start={start_xy}, goal={goal_xy}")
        print(f"  start_phi={vector_text(current_phi, args.vector_print_dim)}")
        print(f"  goal_phi={vector_text(goal_phi, args.vector_print_dim)}")

        for step in range(1, args.max_steps + 1):
            xy_before = np.asarray(env.unwrapped.get_xy(), dtype=np.float32)
            dist_before = distance(current_obs, goal_obs)
            opt = optimize_action(current_phi, direction)
            action = opt["action"]
            next_obs, reward, terminated, truncated, step_info = env.step(action)
            next_obs = np.asarray(next_obs, dtype=np.float32)
            xy_after = np.asarray(env.unwrapped.get_xy(), dtype=np.float32)
            next_phi = encode(next_obs)
            actual_delta = next_phi - current_phi
            predicted_delta = opt["predicted_deltas"][opt["best_idx"]]
            predicted_progress = float(predicted_delta @ direction)
            actual_progress = float(actual_delta @ direction)
            dist_after = distance(next_obs, goal_obs)
            xy_goal_distance = float(np.linalg.norm(xy_after - goal_xy))
            success = bool(step_info.get("success", 0.0) > 0.0) or xy_goal_distance <= args.success_tolerance
            reset = False
            reset_reason = ""
            estimated_goal_progress = dist_before - dist_after
            if args.reset_on_nonprogress and estimated_goal_progress <= 0:
                reset = True
                reset_reason = "estimated_goal_nonprogress"
            elif args.reset_on_distance_increase and dist_after > dist_before:
                reset = True
                reset_reason = "estimated_distance_increased"

            row = {
                "backend": "ogbench",
                "rollout": rollout,
                "step": step,
                "xy_before": xy_before.copy(),
                "xy_after": xy_after.copy(),
                "goal": goal_xy.copy(),
                "action": action.copy(),
                "estimated_distance_before": dist_before,
                "estimated_distance_after": dist_after,
                "estimated_goal_progress": estimated_goal_progress,
                "direction": direction.copy(),
                "raw_goal_direction": direction_info["raw_goal_direction"].copy(),
                "chosen_coords": direction_info["chosen_coords"].copy(),
                "predicted_delta": predicted_delta.copy(),
                "actual_delta": actual_delta.copy(),
                "predicted_progress": predicted_progress,
                "actual_progress": actual_progress,
                "best_candidate_cosine": float(opt["cosines"][opt["best_idx"]]),
                "xy_goal_distance": xy_goal_distance,
                "reset_direction": reset,
                "reset_reason": reset_reason,
                "success": success,
                "terminated": bool(terminated),
                "truncated": bool(truncated),
            }
            all_rows.append(row)
            if args.print_full_output:
                print(
                    f"ogbench rollout={rollout} step={step}: xy={xy_before} -> {xy_after}, "
                    f"action={action}, pred_progress={predicted_progress:.4f}, "
                    f"direction_progress={actual_progress:.4f}, goal_progress={estimated_goal_progress:.4f}, "
                    f"dist={dist_before:.3f}->{dist_after:.3f}, goal_xy_dist={xy_goal_distance:.3f}, reset={reset} {reset_reason}"
                )
                print(f"  direction={vector_text(direction, args.vector_print_dim)}")
                print(f"  predicted_delta={vector_text(predicted_delta, args.vector_print_dim)}")
                print(f"  actual_delta={vector_text(actual_delta, args.vector_print_dim)}")
            segments[-1].append(xy_after.copy())
            current_obs = next_obs
            current_phi = next_phi
            if success or terminated or truncated:
                break
            if reset:
                direction, direction_info = sparse_positive_direction(current_phi, goal_phi, rng)
                segments.append([xy_after.copy()])
        all_segments.append(segments)

    write_logs(output_dir, all_rows)
    plot_ogbench_maze(env, all_segments, all_starts, all_goals, output_dir / "rollouts.png")


def plot_ogbench_maze(env: Any, rollout_segments: list[list[list[np.ndarray]]], starts: list[np.ndarray], goals: list[np.ndarray], path: Path) -> None:
    import matplotlib.patches as patches

    base = env.unwrapped
    fig, ax = plt.subplots(figsize=(8, 8))
    if hasattr(base, "maze_map"):
        for i in range(base.maze_map.shape[0]):
            for j in range(base.maze_map.shape[1]):
                xy = base.ij_to_xy((i, j))
                color = "0.25" if base.maze_map[i, j] == 1 else "0.92"
                ax.add_patch(
                    patches.Rectangle(
                        (xy[0] - base._maze_unit / 2, xy[1] - base._maze_unit / 2),
                        base._maze_unit,
                        base._maze_unit,
                        facecolor=color,
                        edgecolor="white",
                        linewidth=0.5,
                    )
                )
    colors = plt.cm.tab20(np.linspace(0, 1, 20))
    for rollout_idx, segments in enumerate(rollout_segments):
        for segment_idx, segment in enumerate(segments):
            arr = np.asarray(segment)
            if arr.shape[0] < 1:
                continue
            color = colors[(rollout_idx * 5 + segment_idx) % len(colors)]
            ax.plot(arr[:, 0], arr[:, 1], "-o", color=color, linewidth=1.5, markersize=2)
            ax.scatter(arr[0, 0], arr[0, 1], marker="D", color=color, edgecolors="black", s=40)
        ax.scatter(starts[rollout_idx][0], starts[rollout_idx][1], marker="o", color="lime", edgecolors="black", s=100)
        ax.scatter(goals[rollout_idx][0], goals[rollout_idx][1], marker="*", color="red", edgecolors="black", s=180)
    ax.set_aspect("equal")
    ax.set_title("Directional rollouts")
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "command.json").write_text(json.dumps(vars(args), indent=2, default=str))
    if args.backend == "gridworld":
        run_gridworld(args)
    else:
        run_ogbench(args)
    print(f"wrote outputs to {args.output_dir}")


if __name__ == "__main__":
    main()
