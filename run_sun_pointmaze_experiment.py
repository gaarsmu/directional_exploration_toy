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

from pointmaze_discrete_env import (
    DiscretePointMazeActionWrapper,
    build_pointmaze_zones,
    resolve_pointmaze_env_id,
)
from run_mrn_experiment import log, print_progress, write_progress_event


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--env-id", type=str, default="medium")
    parser.add_argument("--zones-path", type=str, default="pointmaze_zones_medium.json")
    parser.add_argument("--total-time-steps", type=int, default=1_000_000)
    parser.add_argument("--warm-up-steps", type=int, default=50_000)
    parser.add_argument("--learning-starts", type=int, default=10_000)
    parser.add_argument("--n-eval", type=int, default=100_000)
    parser.add_argument("--loss-report-steps", type=int, default=1_000)
    parser.add_argument("--max-episode-steps", type=int, default=300)
    parser.add_argument("--eval-dir", type=str, default="figures_pointmaze_sun")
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
    parser.add_argument("--dropout-p", type=float, default=0.1)
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument("--sun-config", type=str, default="sun_ratio_check_future_v2")
    parser.add_argument("--eps-init", type=float, default=1.0)
    parser.add_argument("--eps-end", type=float, default=0.1)
    parser.add_argument("--eps-steps", type=int, default=1)
    parser.add_argument("--action-scale", type=float, default=1.0)
    parser.add_argument("--fixed-start-x", type=float, default=0.0)
    parser.add_argument("--fixed-start-y", type=float, default=0.0)
    parser.add_argument("--tabular-rl-path", type=str, default="/scratch/work/mustafa3/tabular_rl")
    parser.add_argument("--ogbench-path", type=str, default="/scratch/work/mustafa3/ogbench")
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--quiet", action="store_true")
    parser.add_argument("--progress-interval", type=int, default=1000)
    parser.add_argument("--progress-file", type=str, default=None)
    return parser.parse_args()


def add_repo_paths(tabular_rl_path: str | Path, ogbench_path: str | Path) -> None:
    for path in (tabular_rl_path, ogbench_path):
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


def load_zones(path: str | Path) -> tuple[str | None, list[dict[str, Any]]]:
    payload = json.loads(Path(path).read_text())
    zones = payload.get("zones")
    if not isinstance(zones, list) or not zones:
        raise ValueError(f"No zones found in {path}.")
    return payload.get("maze_size"), zones


class PointMazeSingleEnv:
    def __init__(self, args: argparse.Namespace):
        import gymnasium as gym
        import ogbench  # noqa: F401

        zone_maze_size, zones = load_zones(args.zones_path)
        env_id = args.env_id
        if env_id == "from_zones":
            if zone_maze_size is None:
                raise ValueError("--env-id from_zones requires maze_size in the zones JSON.")
            env_id = zone_maze_size
        self.env_id = resolve_pointmaze_env_id(env_id)
        raw_env = gym.make(
            self.env_id,
            terminate_at_goal=False,
            add_noise_to_goal=False,
        )
        self.wrapper = DiscretePointMazeActionWrapper(
            raw_env,
            action_scale=args.action_scale,
            zones=zones,
            fixed_start_xy=(args.fixed_start_x, args.fixed_start_y),
        )
        self.observation_space = self.wrapper.observation_space
        self.action_space = self.wrapper.action_space
        self.unwrapped = self.wrapper.unwrapped
        self.zones = build_pointmaze_zones(self.wrapper.unwrapped, zones)
        self.num_zones = len(self.zones)
        self.zone_names = [zone.name for zone in self.zones]
        self.grid_shape = tuple(int(value) for value in np.asarray(self.unwrapped.maze_map).shape)
        self.n_states = int(self.grid_shape[0] * self.grid_shape[1])
        self.max_episode_steps = args.max_episode_steps
        self.episode_steps = 0

    def reset(self, *args: Any, **kwargs: Any) -> tuple[np.ndarray, dict[str, Any]]:
        self.episode_steps = 0
        return self.wrapper.reset(*args, **kwargs)

    def step(self, action: int) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        obs, reward, terminated, truncated, info = self.wrapper.step(action)
        self.episode_steps += 1
        if self.max_episode_steps is not None and self.episode_steps >= self.max_episode_steps:
            truncated = True
        return obs, reward, terminated, truncated, info

    def close(self) -> None:
        self.wrapper.close()

    def state_index_for_xy(self, xy: np.ndarray) -> int:
        i, j = self.unwrapped.xy_to_ij(np.asarray(xy, dtype=np.float32))
        i = int(np.clip(i, 0, self.grid_shape[0] - 1))
        j = int(np.clip(j, 0, self.grid_shape[1] - 1))
        return i * self.grid_shape[1] + j

    def state_index_from_obs(self, obs: np.ndarray) -> np.ndarray:
        obs = np.asarray(obs)
        xy = obs[..., :2]
        i = ((xy[..., 1] + float(self.unwrapped._offset_y) + 0.5 * float(self.unwrapped._maze_unit)) / float(self.unwrapped._maze_unit)).astype(int)
        j = ((xy[..., 0] + float(self.unwrapped._offset_x) + 0.5 * float(self.unwrapped._maze_unit)) / float(self.unwrapped._maze_unit)).astype(int)
        i = np.clip(i, 0, self.grid_shape[0] - 1)
        j = np.clip(j, 0, self.grid_shape[1] - 1)
        return i * self.grid_shape[1] + j


class PointMazeCellCount:
    def __init__(self, env: PointMazeSingleEnv):
        from src.approximator import CountTable

        self.env = env
        self.table = CountTable(env.n_states, env.action_space.n)

    def __call__(self, obs=None, act=None):
        if obs is None:
            return self.table()
        states = self.env.state_index_from_obs(obs)
        return self.table(states, act)

    def update(self, obs=None, act=None):
        states = self.env.state_index_from_obs(obs)
        return self.table.update(states, act)

    def copy_from(self, source):
        self.table.copy_from(source.table)


def load_sun_algorithm_config(args: argparse.Namespace) -> tuple[Any, Any]:
    config_path = Path(args.sun_config)
    if not config_path.suffix:
        config_path = Path(args.tabular_rl_path) / "configs" / "algorithm" / f"{args.sun_config}.yaml"
    if not config_path.is_absolute():
        config_path = Path(args.tabular_rl_path) / "configs" / "algorithm" / config_path
    if not config_path.exists():
        raise FileNotFoundError(f"SUN algorithm config not found: {config_path}")
    config = OmegaConf.load(config_path)
    return config.agent.critic.relabeling, config.agent.actor


def make_sun_components(args: argparse.Namespace, env: PointMazeSingleEnv):
    install_tabular_rl_wrapper_shim()
    import src.actor
    import src.critic
    import src.replay_memory

    learning_starts = args.learning_starts
    buffer_size = args.total_time_steps if args.buffer_size is None else args.buffer_size
    relabeling_cfg, actor_cfg = load_sun_algorithm_config(args)
    lr_cfg = OmegaConf.create({"id": "Constant", "value": 1.0})
    approximator_cfg = OmegaConf.create(
        {
            "id": "MSENetwork",
            "optimizer_id": "AdamW",
            "noisy_net": False,
            "fta_tiles": 0,
            "maxout_experts": 4,
            "normalization": "LayerNorm",
            "nonlinearity": "LeakyReLU",
            "loss": "huber_loss",
            "device": args.device,
            "hidden_size": args.hidden_size,
            "dropout_p": args.dropout_p,
            "max_grad_norm": args.max_grad_norm,
            "lrate": args.learning_rate,
        }
    )
    approximator_visit_cfg = OmegaConf.create(
        {
            "id": "MSEGoalNetwork",
            "optimizer_id": "AdamW",
            "noisy_net": False,
            "fta_tiles": 0,
            "maxout_experts": 4,
            "normalization": "LayerNorm",
            "nonlinearity": "LeakyReLU",
            "loss": "huber_loss",
            "device": args.device,
            "hidden_size": args.hidden_size,
            "dropout_p": args.dropout_p,
            "max_grad_norm": args.max_grad_norm,
            "lrate": args.learning_rate,
        }
    )
    critic = src.critic.QVisitNetwork(
        env.observation_space,
        env.action_space,
        explore_only=True,
        gamma=args.gamma,
        lmbda=args.lambda_value,
        target_copy_frequency=1,
        tau=0.001,
        clip_reward=False,
        normalize_observation=False,
        batch_size=args.batch_size,
        sequence_length=args.sequence_length,
        goal_idx=None,
        lr=lr_cfg,
        approximator=approximator_cfg,
        gamma_visit=args.gamma_visit,
        lmbda_visit=args.lambda_visit,
        batch_size_visit=args.batch_size_visit,
        sequence_length_visit=args.sequence_length_visit,
        negative_visit_reward=False,
        reward_visit_hard=True,
        lr_visit=lr_cfg,
        approximator_visit=approximator_visit_cfg,
        relabeling=relabeling_cfg,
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
    critic.visit_count = PointMazeCellCount(env)
    actor.goal_count = PointMazeCellCount(env)
    actor.goal_reached_count = PointMazeCellCount(env)
    replay_memory = src.replay_memory.ReplayMemory(min_size=learning_starts, max_size=buffer_size, rho=0.1)
    replay_memory.init(
        obs=env.observation_space.sample(),
        act=env.action_space.sample(),
        rwd=np.asarray(0.0),
        term=np.asarray(False),
        trunc=np.asarray(False),
        next_obs=env.observation_space.sample(),
    )
    return actor, critic, replay_memory, learning_starts


def scalarize_stats(stats: dict[str, Any]) -> dict[str, float]:
    return {key: float(np.nanmean(np.asarray(value, dtype=float))) for key, value in stats.items()}


def write_rows_csv(path: Path, rows: list[dict[str, float]]) -> None:
    if not rows:
        return
    with open(path, "w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def save_outputs(
    eval_dir: Path,
    coverage_history: list[dict[str, float]],
    report_history: list[dict[str, float]],
    loss_history: list[dict[str, float]],
    summary: dict[str, Any],
) -> None:
    eval_dir.mkdir(parents=True, exist_ok=True)
    write_rows_csv(eval_dir / "coverage_history.csv", coverage_history)
    write_rows_csv(eval_dir / "report_coverage_history.csv", report_history)
    write_rows_csv(eval_dir / "loss_history.csv", loss_history)
    (eval_dir / "experiment_summary.json").write_text(json.dumps(summary, indent=2))


def run_experiment(args: argparse.Namespace) -> dict[str, Any]:
    add_repo_paths(args.tabular_rl_path, args.ogbench_path)
    import torch  # noqa: F401

    rng = np.random.default_rng(args.seed)
    env = PointMazeSingleEnv(args)
    actor, critic, replay_memory, learning_starts = make_sun_components(args, env)
    actor.reset(args.seed)
    critic.reset(args.seed)
    eval_dir = Path(args.eval_dir)
    eval_dir.mkdir(parents=True, exist_ok=True)

    total_zone_visits = np.zeros(env.num_zones, dtype=np.int64)
    report_zone_visits = np.zeros(env.num_zones, dtype=np.int64)
    visited_zones = np.zeros(env.num_zones, dtype=bool)
    collected_steps = 0
    update_count = 0
    eval_count = 0
    next_eval_step = args.n_eval
    has_warmup_report = args.warm_up_steps <= 0
    coverage_history: list[dict[str, float]] = []
    report_history: list[dict[str, float]] = []
    loss_history: list[dict[str, float]] = []
    losses_since_report: list[dict[str, float]] = []
    write_progress_event(args.progress_file, "started", collected_steps)
    print_progress(collected_steps, args.total_time_steps, args.quiet)

    while collected_steps < args.total_time_steps:
        episode_seed = int(args.seed + collected_steps)
        actor_rng = np.random.default_rng(episode_seed)
        critic_rng = np.random.default_rng(episode_seed)
        obs, info = env.reset(seed=episode_seed)
        actor.reset_episode(seed=episode_seed, obs=obs)
        if info["zone"] >= 0:
            visited_zones[int(info["zone"])] = True
            total_zone_visits[int(info["zone"])] += 1
            report_zone_visits[int(info["zone"])] += 1

        while collected_steps < args.total_time_steps:
            action = actor(obs, actor_rng, replay_memory=replay_memory)
            next_obs, reward, terminated, truncated, info = env.step(action)
            if info["zone"] >= 0:
                visited_zones[int(info["zone"])] = True
                total_zone_visits[int(info["zone"])] += 1
                report_zone_visits[int(info["zone"])] += 1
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
                    record = {"step": float(collected_steps), **scalarize_stats(update_stats)}
                    loss_history.append(record)
                    losses_since_report.append(record)

            zones_reached = int(visited_zones.sum())
            if not has_warmup_report and collected_steps >= args.warm_up_steps:
                coverage_history.append(
                    {
                        "step": float(collected_steps),
                        "covered_states": float(zones_reached),
                        "reachable_states": float(env.num_zones),
                        "zones_reached": float(zones_reached),
                        "total_zones": float(env.num_zones),
                        "reached_rooms": float(zones_reached),
                        "total_rooms": float(env.num_zones),
                    }
                )
                log(f"coverage after random warm-up at step {collected_steps}: zones reached={zones_reached}/{env.num_zones}", args.quiet)
                has_warmup_report = True

            if update_count > 0 and update_count % args.loss_report_steps == 0:
                report_history.append(
                    {
                        "step": float(collected_steps),
                        "update": float(update_count),
                        "recent_nonzero_states": float((report_zone_visits > 0).sum()),
                        "total_covered_states": float(zones_reached),
                        "reachable_states": float(env.num_zones),
                        "recent_nonzero_zones": float((report_zone_visits > 0).sum()),
                        "zones_reached": float(zones_reached),
                        "total_zones": float(env.num_zones),
                        "reached_rooms": float(zones_reached),
                        "total_rooms": float(env.num_zones),
                    }
                )
                if losses_since_report:
                    mean_losses = {
                        key: float(np.mean([item[key] for item in losses_since_report]))
                        for key in losses_since_report[0]
                        if key != "step"
                    }
                    log("average SUN losses: " + ", ".join(f"{k}={v:.6f}" for k, v in mean_losses.items()), args.quiet)
                log(f"zones reached={zones_reached}/{env.num_zones}", args.quiet)
                log("recent zone visit counts: " + " ".join(str(int(v)) for v in report_zone_visits), args.quiet)
                report_zone_visits.fill(0)
                losses_since_report.clear()

            if collected_steps >= next_eval_step:
                coverage_history.append(
                    {
                        "step": float(collected_steps),
                        "covered_states": float(zones_reached),
                        "reachable_states": float(env.num_zones),
                        "zones_reached": float(zones_reached),
                        "total_zones": float(env.num_zones),
                        "reached_rooms": float(zones_reached),
                        "total_rooms": float(env.num_zones),
                    }
                )
                eval_count += 1
                write_progress_event(args.progress_file, "eval_completed", collected_steps, eval_count)
                while next_eval_step <= collected_steps:
                    next_eval_step += args.n_eval

            obs = next_obs
            if collected_steps % max(args.progress_interval, 1) == 0:
                print_progress(collected_steps, args.total_time_steps, args.quiet)
            if terminated or truncated:
                break

    summary = {
        "status": "completed",
        "algorithm": "sun_pointmaze",
        "sun_config": args.sun_config,
        "env_id": env.env_id,
        "zones_path": str(args.zones_path),
        "collected_steps": collected_steps,
        "warm_up_steps": args.warm_up_steps,
        "learning_starts": learning_starts,
        "max_episode_steps": args.max_episode_steps,
        "zones_reached": int(visited_zones.sum()),
        "total_zones": env.num_zones,
        "zone_visit_counts": total_zone_visits.tolist(),
        "coverage_history": coverage_history,
        "report_coverage_history": report_history,
    }
    save_outputs(eval_dir, coverage_history, report_history, loss_history, summary)
    write_progress_event(args.progress_file, "finished", collected_steps, eval_count)
    print_progress(collected_steps, args.total_time_steps, args.quiet)
    if not args.quiet:
        print()
    env.close()
    return summary


def main() -> None:
    run_experiment(parse_args())


if __name__ == "__main__":
    main()
