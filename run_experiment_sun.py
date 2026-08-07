from __future__ import annotations

import argparse
import csv
import json
import sys
import types
from pathlib import Path
from typing import Any

import numpy as np
from omegaconf import OmegaConf

from run_mrn_experiment import log, print_progress, write_progress_event
from run_wang_iqe_gridworld_experiment import (
    count_reached_rooms,
    format_grid_counts,
    infer_grid_room_regions,
    save_coverage_dynamics,
    save_report_coverage_dynamics,
)
from gridworld_sun_agent import install_sun_conv_approximators


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--env-id", type=str, default="Gym-Gridworlds/NineRooms-Loop-21x21-v0")
    parser.add_argument("--total-time-steps", type=int, default=500_000)
    parser.add_argument("--warm-up-steps", type=int, default=50_000)
    parser.add_argument("--learning-starts", type=int, default=None)
    parser.add_argument("--n-eval", type=int, default=100_000)
    parser.add_argument("--loss-report-steps", type=int, default=3_125)
    parser.add_argument("--max-episode-steps", type=int, default=100)
    parser.add_argument("--eval-dir", type=str, default="figures_gridworld_sun")
    parser.add_argument("--buffer-size", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--sequence-length", type=int, default=10)
    parser.add_argument("--batch-size-visit", type=int, default=16)
    parser.add_argument("--sequence-length-visit", type=int, default=16)
    parser.add_argument("--batch-size-goal", type=int, default=256)
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--lambda-value", type=float, default=0.95)
    parser.add_argument("--gamma-visit", type=float, default=0.99)
    parser.add_argument("--lambda-visit", type=float, default=0.95)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--hidden-size", type=int, default=64)
    parser.add_argument("--observation-type", choices=("one_hot", "bev", "coord"), default="one_hot")
    parser.add_argument("--encoder-architecture", choices=("mlp", "conv"), default=None)
    parser.add_argument("--dropout-p", type=float, default=0.1)
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument("--her-k", type=int, default=4)
    parser.add_argument("--her-shuffle-chance", type=float, default=0.1)
    parser.add_argument("--sun-config", type=str, default="sun_ratio_check_future_v2")
    parser.add_argument("--eps-init", type=float, default=1.0)
    parser.add_argument("--eps-end", type=float, default=0.1)
    parser.add_argument("--eps-steps", type=int, default=1)
    parser.add_argument("--room-grid-rows", type=int, default=3)
    parser.add_argument("--room-grid-cols", type=int, default=3)
    parser.add_argument("--tabular-rl-path", type=str, default="/scratch/work/mustafa3/tabular_rl")
    parser.add_argument("--gym-gridworlds-path", type=str, default="/scratch/work/mustafa3/gym_gridworlds")
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--quiet", action="store_true")
    parser.add_argument("--progress-interval", type=int, default=1000)
    parser.add_argument("--progress-file", type=str, default=None)
    return parser.parse_args()


def add_repo_paths(tabular_rl_path: str | Path, gym_gridworlds_path: str | Path) -> None:
    for path in (tabular_rl_path, gym_gridworlds_path):
        path = str(Path(path).resolve())
        if path not in sys.path:
            sys.path.insert(0, path)


def install_tabular_rl_wrapper_shim() -> None:
    if "src.wrappers.gym_wrappers" in sys.modules:
        return

    def get_wrapper_names(env):
        import gymnasium

        names = []
        current = env
        while isinstance(current, gymnasium.Wrapper):
            names.append(type(current).__name__)
            current = current.env
        return names

    module = types.ModuleType("src.wrappers.gym_wrappers")
    module.get_wrapper_names = get_wrapper_names
    sys.modules["src.wrappers.gym_wrappers"] = module


def resolve_sun_device(device: str) -> str:
    if device != "auto":
        return device
    try:
        import torch

        return "cuda" if torch.cuda.is_available() else "cpu"
    except Exception:
        return "cpu"


def make_env(args: argparse.Namespace):
    import gym_gridworlds  # noqa: F401  # registers Gym-Gridworlds environments
    import gymnasium as gym
    from gymnasium import ObservationWrapper
    from gymnasium.spaces import Box
    from gym_gridworlds.observation_wrappers import MatrixWrapper
    from gymnasium.wrappers import FlattenObservation

    class NormalizedCellCenterWrapper(ObservationWrapper):
        """Convert tabular state ids to normalized cell-center coordinates."""

        def __init__(self, env):
            super().__init__(env)
            self.height, self.width = self.env.unwrapped.grid.shape
            self.observation_space = Box(
                low=np.zeros(2, dtype=np.float32),
                high=np.ones(2, dtype=np.float32),
                shape=(2,),
                dtype=np.float32,
            )

        def observation(self, obs):
            obs_array = np.asarray(obs)
            state = int(obs_array) if obs_array.ndim == 0 else int(obs_array.argmax())
            row, col = np.unravel_index(state, (self.height, self.width))
            return np.asarray(
                [
                    (float(col) + 0.5) / float(self.width),
                    (float(row) + 0.5) / float(self.height),
                ],
                dtype=np.float32,
            )

    if args.observation_type == "bev":
        env = gym.make(
            args.env_id,
            max_episode_steps=args.max_episode_steps,
            observation_type="bev",
        )
        return FlattenObservation(env)

    if args.observation_type == "coord":
        env = gym.make(
            args.env_id,
            max_episode_steps=args.max_episode_steps,
            observation_type="state",
        )
        return NormalizedCellCenterWrapper(env)

    env = gym.make(
        args.env_id,
        max_episode_steps=args.max_episode_steps,
        observation_type="state",
    )
    env = MatrixWrapper(env)
    return FlattenObservation(env)


def load_sun_algorithm_config(args: argparse.Namespace) -> tuple[Any, Any]:
    config_name = args.sun_config
    if config_name.endswith(".yaml"):
        config_path = Path(config_name)
    else:
        config_path = (
            Path(args.tabular_rl_path)
            / "configs"
            / "algorithm"
            / f"{config_name}.yaml"
        )
    if not config_path.is_absolute():
        config_path = Path(args.tabular_rl_path) / "configs" / "algorithm" / config_path
    if not config_path.exists():
        raise FileNotFoundError(f"SUN algorithm config not found: {config_path}")
    config = OmegaConf.load(config_path)
    return config.agent.critic.relabeling, config.agent.actor


def make_sun_components(args: argparse.Namespace, env):
    install_tabular_rl_wrapper_shim()
    import src.actor
    import src.critic
    import src.replay_memory
    from src.approximator import CountTable
    from src.pseudocount import tabular_count

    device = resolve_sun_device(args.device)
    encoder_architecture = args.encoder_architecture
    if encoder_architecture is None:
        encoder_architecture = "conv" if args.observation_type == "bev" else "mlp"
    if encoder_architecture == "conv":
        install_sun_conv_approximators()
    learning_starts = args.warm_up_steps if args.learning_starts is None else args.learning_starts
    buffer_size = args.total_time_steps if args.buffer_size is None else args.buffer_size
    relabeling_cfg, actor_cfg = load_sun_algorithm_config(args)

    lr_cfg = OmegaConf.create({"id": "Constant", "value": 1.0})
    approximator_cfg = OmegaConf.create(
        {
            "id": "ConvMSENetwork" if encoder_architecture == "conv" else "MSENetwork",
            "optimizer_id": "AdamW",
            "noisy_net": False,
            "fta_tiles": 0,
            "maxout_experts": 4,
            "normalization": "LayerNorm",
            "nonlinearity": "LeakyReLU",
            "loss": "huber_loss",
            "device": device,
            "hidden_size": args.hidden_size,
            "dropout_p": args.dropout_p,
            "max_grad_norm": args.max_grad_norm,
            "lrate": args.learning_rate,
        }
    )
    approximator_visit_cfg = OmegaConf.create(
        {
            "id": "ConvMSEGoalNetwork" if encoder_architecture == "conv" else "MSEGoalNetwork",
            "optimizer_id": "AdamW",
            "noisy_net": False,
            "fta_tiles": 0,
            "maxout_experts": 4,
            "normalization": "LayerNorm",
            "nonlinearity": "LeakyReLU",
            "loss": "huber_loss",
            "device": device,
            "hidden_size": args.hidden_size,
            "dropout_p": args.dropout_p,
            "max_grad_norm": args.max_grad_norm,
            "lrate": args.learning_rate,
        }
    )
    critic_cfg = {
        "explore_only": True,
        "gamma": args.gamma,
        "lmbda": args.lambda_value,
        "target_copy_frequency": 1,
        "tau": 0.001,
        "clip_reward": False,
        "normalize_observation": False,
        "batch_size": args.batch_size,
        "sequence_length": args.sequence_length,
        "goal_idx": None,
        "lr": lr_cfg,
        "approximator": approximator_cfg,
        "gamma_visit": args.gamma_visit,
        "lmbda_visit": args.lambda_visit,
        "batch_size_visit": args.batch_size_visit,
        "sequence_length_visit": args.sequence_length_visit,
        "negative_visit_reward": False,
        "reward_visit_hard": True,
        "lr_visit": lr_cfg,
        "approximator_visit": approximator_visit_cfg,
        "relabeling": relabeling_cfg,
    }
    critic = src.critic.QVisitNetwork(
        env.observation_space,
        env.action_space,
        **critic_cfg,
        seed=args.seed,
    )
    actor = getattr(src.actor, actor_cfg.id)(
        critic,
        batch_size_goal=int(actor_cfg.get("batch_size_goal", args.batch_size_goal)),
        use_true_counts=True,
        random_tail=bool(actor_cfg.get("random_tail", False)),
        per_step_selection=bool(actor_cfg.get("per_step_selection", True)),
        goal_value_check=bool(actor_cfg.get("goal_value_check", True)),
        eps=actor_cfg.get(
            "eps",
            OmegaConf.create(
                {
                    "id": "LinearDecay",
                    "init_value": args.eps_init,
                    "end_value": args.eps_end,
                    "steps": args.eps_steps,
                }
            ),
        ),
        eps_goal=actor_cfg.get("eps_goal", OmegaConf.create({"id": "Constant", "value": 0.0})),
        seed=args.seed,
    )
    class BEVGridworldCount(CountTable):
        def _state_index(self, obs):
            obs = np.asarray(obs)
            flat_size = env.unwrapped.grid.size
            agent_map = obs[..., 7::8]
            if agent_map.shape[-1] != flat_size:
                agent_map = obs.reshape(*obs.shape[:-1], flat_size, 8)[..., 7]
            return agent_map.argmax(axis=-1)

        def __call__(self, obs=None, act=None):
            if obs is None:
                return super().__call__()
            return super().__call__(self._state_index(obs), act)

        def update(self, obs=None, act=None):
            return super().update(self._state_index(obs), act)

    class CoordGridworldCount(CountTable):
        def _state_index(self, obs):
            obs = np.asarray(obs, dtype=np.float32)
            flat_obs = obs.reshape(-1, 2)
            height, width = env.unwrapped.grid.shape
            cols = np.clip(np.floor(flat_obs[:, 0] * width).astype(np.int64), 0, width - 1)
            rows = np.clip(np.floor(flat_obs[:, 1] * height).astype(np.int64), 0, height - 1)
            states = rows * width + cols
            return states.reshape(obs.shape[:-1])

        def __call__(self, obs=None, act=None):
            if obs is None:
                return super().__call__()
            return super().__call__(self._state_index(obs), act)

        def update(self, obs=None, act=None):
            return super().update(self._state_index(obs), act)

    if args.observation_type == "bev":
        count = BEVGridworldCount(env.unwrapped.grid.size, env.unwrapped.action_space.n)
    elif args.observation_type == "coord":
        count = CoordGridworldCount(env.unwrapped.grid.size, env.unwrapped.action_space.n)
    else:
        count = tabular_count(env)
    critic.visit_count = count
    if args.observation_type == "bev":
        actor.goal_count = BEVGridworldCount(env.unwrapped.grid.size, env.unwrapped.action_space.n)
        actor.goal_reached_count = BEVGridworldCount(env.unwrapped.grid.size, env.unwrapped.action_space.n)
    elif args.observation_type == "coord":
        actor.goal_count = CoordGridworldCount(env.unwrapped.grid.size, env.unwrapped.action_space.n)
        actor.goal_reached_count = CoordGridworldCount(env.unwrapped.grid.size, env.unwrapped.action_space.n)
    else:
        actor.goal_count = tabular_count(env)
        actor.goal_reached_count = tabular_count(env)

    replay_memory = src.replay_memory.ReplayMemory(
        min_size=learning_starts,
        max_size=buffer_size,
        rho=0.1,
    )
    replay_memory.init(
        obs=env.observation_space.sample(),
        act=env.action_space.sample(),
        rwd=np.asarray(0.0),
        term=np.asarray(False),
        trunc=np.asarray(False),
        next_obs=env.observation_space.sample(),
    )
    return actor, critic, replay_memory, learning_starts


def coverage_from_visit_count(critic, env) -> tuple[np.ndarray, np.ndarray]:
    visits_sa = critic.visit_count()
    visits_s = visits_sa.sum(axis=-1)
    reachable_mask = env.unwrapped.grid_reachable.reshape(visits_s.shape)
    return visits_s, reachable_mask


def coverage_from_external_counts(
    total_visits: np.ndarray,
    reachable_mask: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, int]:
    visited_states = total_visits > 0
    covered_states = int((visited_states & reachable_mask).sum())
    return visited_states, reachable_mask, covered_states


def room_report(
    visited_states: np.ndarray,
    room_masks: dict[str, Any],
) -> int:
    import torch

    visited_tensor = torch.as_tensor(visited_states.reshape(-1), dtype=torch.bool)
    return count_reached_rooms(visited_tensor, room_masks)


def state_index_from_flat_matrix_obs(obs: np.ndarray) -> int:
    obs = np.asarray(obs)
    if obs.ndim >= 3 and obs.shape[-1] >= 8:
        return int(obs[..., 7].reshape(-1).argmax())
    if obs.ndim == 1 and obs.shape[0] % 8 == 0:
        return int(obs[7::8].argmax())
    return int(obs.argmax())


def state_index_from_obs(obs: np.ndarray, grid_shape: tuple[int, int], observation_type: str) -> int:
    obs = np.asarray(obs)
    if observation_type == "coord":
        height, width = grid_shape
        flat = obs.reshape(-1)
        col = int(np.clip(np.floor(float(flat[0]) * width), 0, width - 1))
        row = int(np.clip(np.floor(float(flat[1]) * height), 0, height - 1))
        return row * width + col
    return state_index_from_flat_matrix_obs(obs)


def scalarize_stats(stats: dict[str, Any]) -> dict[str, float]:
    scalar_stats = {}
    for key, value in stats.items():
        array = np.asarray(value, dtype=float)
        scalar_stats[key] = float(np.nanmean(array))
    return scalar_stats


def maybe_print_progress(
    collected_steps: int,
    total_time_steps: int,
    quiet: bool,
    progress_interval: int,
) -> None:
    if (
        collected_steps == 0
        or collected_steps >= total_time_steps
        or (progress_interval > 0 and collected_steps % progress_interval == 0)
    ):
        print_progress(collected_steps, total_time_steps, quiet)


def save_summary(summary: dict[str, Any], eval_dir: str | Path) -> None:
    path = Path(eval_dir)
    path.mkdir(parents=True, exist_ok=True)
    serializable = {}
    for key, value in summary.items():
        if isinstance(value, np.ndarray):
            serializable[key] = value.tolist()
        else:
            serializable[key] = value
    (path / "experiment_summary.json").write_text(json.dumps(serializable, indent=2))


def write_rows_csv(path: Path, rows: list[dict[str, float]]) -> None:
    if not rows:
        return
    with open(path, "w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def flush_intermediate_outputs(
    *,
    eval_dir: Path,
    args: argparse.Namespace,
    env,
    critic,
    grid_shape: tuple[int, int],
    total_visits: np.ndarray,
    reachable_mask_grid: np.ndarray,
    reachable_total: int,
    reached_rooms: int,
    total_rooms: int,
    room_centers: dict[str, int],
    collected_steps: int,
    learning_starts: int,
    update_count: int,
    eval_count: int,
    coverage_history: list[dict[str, float]],
    report_coverage_history: list[dict[str, float]],
    loss_history: list[dict[str, float]],
    status: str,
) -> None:
    visited_states, _, covered_states = coverage_from_external_counts(total_visits, reachable_mask_grid)
    write_rows_csv(eval_dir / "coverage_history.csv", coverage_history)
    write_rows_csv(eval_dir / "report_coverage_history.csv", report_coverage_history)
    write_rows_csv(eval_dir / "loss_history.csv", loss_history)

    try:
        sun_visits_s, _ = coverage_from_visit_count(critic, env)
        visit_counts_state_action = critic.visit_count()
    except Exception:
        sun_visits_s = np.zeros_like(total_visits)
        visit_counts_state_action = np.zeros((*total_visits.shape, 1), dtype=np.float32)

    np.savez(
        eval_dir / "visit_counts_partial.npz",
        visit_counts_state=total_visits,
        sun_internal_visit_counts_state=sun_visits_s,
        visit_counts_state_action=visit_counts_state_action,
        reachable_mask=reachable_mask_grid,
    )
    save_summary(
        {
            "status": status,
            "algorithm": args.sun_config,
            "sun_config": args.sun_config,
            "env_id": args.env_id,
            "grid_shape": grid_shape,
            "collected_steps": collected_steps,
            "warm_up_steps": args.warm_up_steps,
            "learning_starts": learning_starts,
            "update_count": update_count,
            "eval_count": eval_count,
            "covered_states": covered_states,
            "reachable_states": reachable_total,
            "reached_rooms": reached_rooms,
            "total_rooms": total_rooms,
            "room_centers": room_centers,
            "coverage_history": coverage_history,
            "report_coverage_history": report_coverage_history,
            "loss_history": loss_history,
        },
        eval_dir,
    )


def run_experiment(args: argparse.Namespace) -> dict[str, Any]:
    add_repo_paths(args.tabular_rl_path, args.gym_gridworlds_path)
    import torch

    env = make_env(args)
    actor, critic, replay_memory, learning_starts = make_sun_components(args, env)

    rng = np.random.default_rng(args.seed)
    actor.reset(args.seed)
    critic.reset(args.seed)
    eval_dir = Path(args.eval_dir)
    eval_dir.mkdir(parents=True, exist_ok=True)

    grid_shape = env.unwrapped.grid.shape
    reachable_mask_np = env.unwrapped.grid_reachable
    room_masks_torch, room_centers = infer_grid_room_regions(
        torch.as_tensor(reachable_mask_np.reshape(-1), dtype=torch.bool),
        grid_shape,
        args.room_grid_rows,
        args.room_grid_cols,
    )
    total_rooms = len(room_masks_torch)
    reachable_total = int(reachable_mask_np.sum())
    reachable_mask_grid = reachable_mask_np.reshape(grid_shape)
    total_visits = np.zeros(grid_shape, dtype=np.int64)
    report_visits = np.zeros(grid_shape, dtype=np.int64)

    collected_steps = 0
    update_count = 0
    next_eval_step = args.n_eval
    coverage_history: list[dict[str, float]] = []
    report_coverage_history: list[dict[str, float]] = []
    loss_history: list[dict[str, float]] = []
    losses_since_report: list[dict[str, float]] = []
    has_warmup_report = args.warm_up_steps <= 0
    eval_count = 0
    write_progress_event(args.progress_file, "started", collected_steps)
    maybe_print_progress(collected_steps, args.total_time_steps, args.quiet, args.progress_interval)

    while collected_steps < args.total_time_steps:
        episode_seed = int(args.seed + collected_steps)
        actor_rng = np.random.default_rng(episode_seed)
        critic_rng = np.random.default_rng(episode_seed)
        obs, _ = env.reset(seed=episode_seed)
        actor.reset_episode(seed=episode_seed, obs=obs)
        state_index = state_index_from_obs(obs, grid_shape, args.observation_type)
        total_visits.reshape(-1)[state_index] += 1
        report_visits.reshape(-1)[state_index] += 1

        while collected_steps < args.total_time_steps:
            action = actor(obs, actor_rng, replay_memory=replay_memory)
            next_obs, reward, terminated, truncated, _ = env.step(action)
            next_state_index = state_index_from_obs(next_obs, grid_shape, args.observation_type)
            total_visits.reshape(-1)[next_state_index] += 1
            report_visits.reshape(-1)[next_state_index] += 1

            critic.post_step(obs, action)
            if critic.visit_count is not None:
                critic.visit_count.update(obs, action)
            replay_memory.add(
                obs=obs,
                act=action,
                rwd=reward,
                term=terminated,
                trunc=truncated,
                next_obs=next_obs,
            )

            collected_steps += 1
            if replay_memory.is_ready:
                update_stats = critic.update(replay_memory=replay_memory, rng_generator=critic_rng)
                critic.post_update()
                actor.post_update()
                replay_memory.post_update()
                update_count += 1
                if update_stats:
                    record = {"step": float(collected_steps)}
                    record.update(scalarize_stats(update_stats))
                    loss_history.append(record)
                    losses_since_report.append(record)

            visited_states, _, covered_states = coverage_from_external_counts(
                total_visits,
                reachable_mask_grid,
            )
            recent_nonzero_states = int(((report_visits > 0) & reachable_mask_grid).sum())
            reached_rooms = room_report(visited_states, room_masks_torch)

            if not has_warmup_report and collected_steps >= args.warm_up_steps:
                coverage_history.append(
                    {
                        "step": float(collected_steps),
                        "covered_states": float(covered_states),
                        "reachable_states": float(reachable_total),
                        "reached_rooms": float(reached_rooms),
                        "total_rooms": float(total_rooms),
                    }
                )
                log(
                    f"coverage after random warm-up at step {collected_steps}: "
                    f"covered states={covered_states}/{reachable_total}",
                    args.quiet,
                )
                log(f"recent covered states after random warm-up={recent_nonzero_states}/{reachable_total}", args.quiet)
                log(f"rooms reached after random warm-up={reached_rooms}/{total_rooms}", args.quiet)
                log(
                    "random warm-up coverage counts grid (# = unreachable)\n"
                    + format_grid_counts(
                        torch.as_tensor(report_visits.reshape(-1)),
                        grid_shape,
                        torch.as_tensor(reachable_mask_grid.reshape(-1), dtype=torch.bool),
                    ),
                    args.quiet,
                )
                has_warmup_report = True
                flush_intermediate_outputs(
                    eval_dir=eval_dir,
                    args=args,
                    env=env,
                    critic=critic,
                    grid_shape=grid_shape,
                    total_visits=total_visits,
                    reachable_mask_grid=reachable_mask_grid,
                    reachable_total=reachable_total,
                    reached_rooms=reached_rooms,
                    total_rooms=total_rooms,
                    room_centers=room_centers,
                    collected_steps=collected_steps,
                    learning_starts=learning_starts,
                    update_count=update_count,
                    eval_count=eval_count,
                    coverage_history=coverage_history,
                    report_coverage_history=report_coverage_history,
                    loss_history=loss_history,
                    status="running",
                )

            if update_count > 0 and update_count % args.loss_report_steps == 0:
                report_coverage_history.append(
                    {
                        "step": float(collected_steps),
                        "update": float(update_count),
                        "recent_nonzero_states": float(recent_nonzero_states),
                        "total_covered_states": float(covered_states),
                        "reached_rooms": float(reached_rooms),
                        "total_rooms": float(total_rooms),
                    }
                )
                if losses_since_report:
                    mean_losses = {
                        key: float(np.mean([item[key] for item in losses_since_report]))
                        for key in losses_since_report[0]
                        if key != "step"
                    }
                    loss_text = ", ".join(f"{key}={value:.6f}" for key, value in mean_losses.items())
                else:
                    loss_text = "no update losses recorded"
                log(
                    f"average SUN losses over last {len(losses_since_report)} updates "
                    f"at update {update_count}: {loss_text}",
                    args.quiet,
                )
                log(f"covered states={covered_states}/{reachable_total}", args.quiet)
                log(f"recent covered states={recent_nonzero_states}/{reachable_total}", args.quiet)
                log(f"rooms reached={reached_rooms}/{total_rooms}", args.quiet)
                log(
                    "recent coverage counts grid (# = unreachable)\n"
                    + format_grid_counts(
                        torch.as_tensor(report_visits.reshape(-1)),
                        grid_shape,
                        torch.as_tensor(reachable_mask_grid.reshape(-1), dtype=torch.bool),
                    ),
                    args.quiet,
                )
                log(
                    "total coverage counts grid (# = unreachable)\n"
                    + format_grid_counts(
                        torch.as_tensor(total_visits.reshape(-1)),
                        grid_shape,
                        torch.as_tensor(reachable_mask_grid.reshape(-1), dtype=torch.bool),
                    ),
                    args.quiet,
                )
                report_visits.fill(0)
                losses_since_report.clear()
                flush_intermediate_outputs(
                    eval_dir=eval_dir,
                    args=args,
                    env=env,
                    critic=critic,
                    grid_shape=grid_shape,
                    total_visits=total_visits,
                    reachable_mask_grid=reachable_mask_grid,
                    reachable_total=reachable_total,
                    reached_rooms=reached_rooms,
                    total_rooms=total_rooms,
                    room_centers=room_centers,
                    collected_steps=collected_steps,
                    learning_starts=learning_starts,
                    update_count=update_count,
                    eval_count=eval_count,
                    coverage_history=coverage_history,
                    report_coverage_history=report_coverage_history,
                    loss_history=loss_history,
                    status="running",
                )

            if collected_steps >= next_eval_step:
                coverage_history.append(
                    {
                        "step": float(collected_steps),
                        "covered_states": float(covered_states),
                        "reachable_states": float(reachable_total),
                        "reached_rooms": float(reached_rooms),
                        "total_rooms": float(total_rooms),
                    }
                )
                while next_eval_step <= collected_steps:
                    next_eval_step += args.n_eval
                eval_count += 1
                write_progress_event(args.progress_file, "eval_completed", collected_steps, eval_count)
                flush_intermediate_outputs(
                    eval_dir=eval_dir,
                    args=args,
                    env=env,
                    critic=critic,
                    grid_shape=grid_shape,
                    total_visits=total_visits,
                    reachable_mask_grid=reachable_mask_grid,
                    reachable_total=reachable_total,
                    reached_rooms=reached_rooms,
                    total_rooms=total_rooms,
                    room_centers=room_centers,
                    collected_steps=collected_steps,
                    learning_starts=learning_starts,
                    update_count=update_count,
                    eval_count=eval_count,
                    coverage_history=coverage_history,
                    report_coverage_history=report_coverage_history,
                    loss_history=loss_history,
                    status="running",
                )

            obs = next_obs
            maybe_print_progress(collected_steps, args.total_time_steps, args.quiet, args.progress_interval)
            if terminated or truncated:
                break

    sun_visits_s, _ = coverage_from_visit_count(critic, env)
    visited_states, _, covered_states = coverage_from_external_counts(total_visits, reachable_mask_grid)
    reached_rooms = room_report(visited_states, room_masks_torch)

    if loss_history:
        with open(eval_dir / "loss_history.csv", "w", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=list(loss_history[0].keys()))
            writer.writeheader()
            writer.writerows(loss_history)
    save_coverage_dynamics(coverage_history, eval_dir)
    save_report_coverage_dynamics(report_coverage_history, eval_dir)
    np.savez(
        eval_dir / "visit_counts.npz",
        visit_counts_state=total_visits,
        sun_internal_visit_counts_state=sun_visits_s,
        visit_counts_state_action=critic.visit_count(),
        reachable_mask=reachable_mask_grid,
    )
    summary = {
        "status": "completed",
        "algorithm": args.sun_config,
        "sun_config": args.sun_config,
        "env_id": args.env_id,
        "grid_shape": grid_shape,
        "collected_steps": collected_steps,
        "warm_up_steps": args.warm_up_steps,
        "learning_starts": learning_starts,
        "update_count": update_count,
        "covered_states": covered_states,
        "reachable_states": reachable_total,
        "reached_rooms": reached_rooms,
        "total_rooms": total_rooms,
        "room_centers": room_centers,
        "coverage_history": coverage_history,
        "report_coverage_history": report_coverage_history,
    }
    save_summary(summary, eval_dir)
    write_progress_event(args.progress_file, "finished", collected_steps, eval_count)
    log(f"final covered states={covered_states}/{reachable_total}", args.quiet)
    log(f"final rooms reached={reached_rooms}/{total_rooms}", args.quiet)
    env.close()
    return summary


def main() -> None:
    args = parse_args()
    run_experiment(args)


if __name__ == "__main__":
    main()
