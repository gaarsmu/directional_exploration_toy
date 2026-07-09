from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch


POINTMAZE_ENV_IDS = {
    "medium": "pointmaze-medium-v0",
    "large": "pointmaze-large-v0",
    "giant": "pointmaze-giant-v0",
}


@dataclass(frozen=True)
class PointMazeZone:
    name: str
    center_xy: tuple[float, float]
    bounds_xy: tuple[float, float, float, float]


DEFAULT_POINTMAZE_ZONES: dict[str, list[dict[str, Any]]] = {
    "medium": [
        {"name": "Z1", "bounds_xy": (-1.5, 7.5, -1.5, 7.5)},
        {"name": "Z2", "bounds_xy": (14.5, 22.5, -1.5, 7.5)},
        {"name": "Z3", "bounds_xy": (6.5, 14.5, 6.5, 14.5)},
        {"name": "Z4", "bounds_xy": (-1.5, 7.5, 14.5, 22.5)},
        {"name": "Z5", "bounds_xy": (10.5, 18.5, 14.5, 22.5)},
        {"name": "Z6", "bounds_xy": (18.5, 22.5, 18.5, 22.5)},
    ],
    "large": [
        {"name": "Z1", "bounds_xy": (-1.5, 10.0, -1.5, 6.5)},
        {"name": "Z2", "bounds_xy": (22.0, 42.0, -1.5, 6.5)},
        {"name": "Z3", "bounds_xy": (-1.5, 18.0, 6.5, 14.5)},
        {"name": "Z4", "bounds_xy": (22.0, 30.0, 6.5, 14.5)},
        {"name": "Z5", "bounds_xy": (34.0, 42.0, 6.5, 18.5)},
        {"name": "Z6", "bounds_xy": (-1.5, 10.0, 18.5, 30.0)},
        {"name": "Z7", "bounds_xy": (14.0, 30.0, 18.5, 30.0)},
        {"name": "Z8", "bounds_xy": (34.0, 42.0, 22.5, 30.0)},
    ],
    "giant": [
        {"name": "Z1", "bounds_xy": (-1.5, 2.0, -1.5, 14.5)},
        {"name": "Z2", "bounds_xy": (10.0, 26.0, -1.5, 6.5)},
        {"name": "Z3", "bounds_xy": (42.0, 58.0, -1.5, 6.5)},
        {"name": "Z4", "bounds_xy": (18.0, 26.0, 10.5, 22.5)},
        {"name": "Z5", "bounds_xy": (30.0, 42.0, 6.5, 14.5)},
        {"name": "Z6", "bounds_xy": (50.0, 58.0, 10.5, 22.5)},
        {"name": "Z7", "bounds_xy": (-1.5, 10.0, 18.5, 30.5)},
        {"name": "Z8", "bounds_xy": (18.0, 30.0, 26.5, 34.5)},
        {"name": "Z9", "bounds_xy": (34.0, 46.0, 18.5, 30.5)},
        {"name": "Z10", "bounds_xy": (50.0, 58.0, 26.5, 42.0)},
        {"name": "Z11", "bounds_xy": (-1.5, 18.0, 34.5, 42.0)},
        {"name": "Z12", "bounds_xy": (26.0, 42.0, 34.5, 42.0)},
    ],
}


def make_pointmaze_action_table(action_scale: float = 1.0) -> np.ndarray:
    """Return 8 full-scale directions, 8 half-scale directions, then stay."""
    directions = np.array(
        [
            [1.0, 0.0],
            [-1.0, 0.0],
            [0.0, 1.0],
            [0.0, -1.0],
            [1.0, 1.0],
            [1.0, -1.0],
            [-1.0, 1.0],
            [-1.0, -1.0],
        ],
        dtype=np.float32,
    )
    directions = directions / np.linalg.norm(directions, axis=1, keepdims=True)
    full = action_scale * directions
    half = 0.5 * action_scale * directions
    stay = np.zeros((1, 2), dtype=np.float32)
    return np.concatenate([full, half, stay], axis=0).astype(np.float32)


def _load_ogbench(ogbench_path: str | Path | None) -> None:
    if ogbench_path is not None:
        candidate = Path(ogbench_path)
        if candidate.exists():
            sys.path.insert(0, str(candidate))
    import ogbench  # noqa: F401  # registers OGbench environments


def resolve_pointmaze_env_id(env_id_or_size: str) -> str:
    return POINTMAZE_ENV_IDS.get(env_id_or_size, env_id_or_size)


def pointmaze_size_from_env(env: Any) -> str:
    maze_type = getattr(env.unwrapped, "_maze_type", None)
    if maze_type in DEFAULT_POINTMAZE_ZONES:
        return str(maze_type)
    raise ValueError(
        "Could not infer PointMaze size. Pass zones explicitly or use one of "
        f"{sorted(DEFAULT_POINTMAZE_ZONES)}."
    )


def build_pointmaze_zones(
    env: Any,
    zones: list[dict[str, Any] | PointMazeZone] | None = None,
) -> list[PointMazeZone]:
    zone_specs = DEFAULT_POINTMAZE_ZONES[pointmaze_size_from_env(env)] if zones is None else zones
    built_zones = []
    for zone_index, spec in enumerate(zone_specs):
        if isinstance(spec, PointMazeZone):
            built_zones.append(spec)
            continue
        x_min, x_max, y_min, y_max = (float(value) for value in spec["bounds_xy"])
        name = str(spec.get("name", f"Z{zone_index + 1}"))
        center_xy = spec.get("center_xy", ((x_min + x_max) * 0.5, (y_min + y_max) * 0.5))
        built_zones.append(
            PointMazeZone(
                name=name,
                center_xy=(float(center_xy[0]), float(center_xy[1])),
                bounds_xy=(x_min, x_max, y_min, y_max),
            )
        )
    return built_zones


class DiscretePointMazeActionWrapper:
    """Single-env adapter that exposes fixed discrete controls for OGbench PointMaze."""

    def __init__(
        self,
        env: Any,
        action_scale: float = 1.0,
        zones: list[dict[str, Any] | PointMazeZone] | None = None,
        fixed_start_xy: tuple[float, float] | None = None,
        fixed_goal_xy: tuple[float, float] | None = None,
    ) -> None:
        import gymnasium as gym
        from gymnasium.spaces import Discrete

        if not isinstance(env.action_space, gym.spaces.Box):
            raise ValueError("DiscretePointMazeActionWrapper expects a continuous Box action space.")
        if int(np.prod(env.action_space.shape)) != 2:
            raise ValueError("DiscretePointMazeActionWrapper expects 2D PointMaze actions.")

        self.env = env
        self.action_table = make_pointmaze_action_table(action_scale)
        self.action_space = Discrete(self.action_table.shape[0])
        self.observation_space = env.observation_space
        self.zones = build_pointmaze_zones(env, zones)
        self.fixed_start_xy = None if fixed_start_xy is None else np.asarray(fixed_start_xy, dtype=np.float32)
        self.fixed_goal_xy = None if fixed_goal_xy is None else np.asarray(fixed_goal_xy, dtype=np.float32)

    @property
    def unwrapped(self) -> Any:
        return self.env.unwrapped

    def reset(self, *args: Any, **kwargs: Any) -> tuple[np.ndarray, dict[str, Any]]:
        if self.fixed_start_xy is not None and "options" not in kwargs:
            goal_xy = self.fixed_start_xy if self.fixed_goal_xy is None else self.fixed_goal_xy
            kwargs["options"] = {
                "task_info": {
                    "init_ij": self.unwrapped.xy_to_ij(self.fixed_start_xy),
                    "goal_ij": self.unwrapped.xy_to_ij(goal_xy),
                }
            }
        observation, info = self.env.reset(*args, **kwargs)
        info = dict(info)
        xy = self.get_xy()
        info["xy"] = xy
        info["zone"] = self.zone_id_for_xy(xy)
        return observation, info

    def step(self, action: int) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        continuous_action = self.action_table[int(action)]
        observation, reward, terminated, truncated, info = self.env.step(continuous_action)
        info = dict(info)
        xy = np.asarray(info.get("xy", self.get_xy()), dtype=np.float32)
        info["xy"] = xy
        info["zone"] = self.zone_id_for_xy(xy)
        info["discrete_action"] = int(action)
        info["continuous_action"] = continuous_action.copy()
        return observation, float(reward), bool(terminated), bool(truncated), info

    def close(self) -> None:
        self.env.close()

    def get_xy(self) -> np.ndarray:
        return np.asarray(self.unwrapped.get_xy(), dtype=np.float32)

    def set_xy(self, xy: np.ndarray) -> None:
        self.unwrapped.set_xy(np.asarray(xy, dtype=np.float64))

    def zone_id_for_xy(self, xy: np.ndarray) -> int:
        x, y = float(xy[0]), float(xy[1])
        for zone_id, zone in enumerate(self.zones):
            x_min, x_max, y_min, y_max = zone.bounds_xy
            if x_min <= x <= x_max and y_min <= y <= y_max:
                return zone_id
        return -1

    def observations_for_zones(self, zone_ids: list[int] | np.ndarray) -> np.ndarray:
        original_xy = self.get_xy()
        observations = []
        for zone_id in np.asarray(zone_ids, dtype=np.int64).reshape(-1):
            zone = self.zones[int(zone_id)]
            self.set_xy(np.asarray(zone.center_xy, dtype=np.float32))
            observations.append(np.asarray(self.unwrapped.get_ob(), dtype=np.float32))
        self.set_xy(original_xy)
        return np.stack(observations, axis=0)

class PointMazeDiscreteVectorEnv:
    """Synchronous vector adapter for OGbench PointMaze with discrete controls and zone coverage."""

    def __init__(
        self,
        env_id: str = "pointmaze-medium-v0",
        n_envs: int = 16,
        device: str | torch.device = "cpu",
        seed: int | None = None,
        ogbench_path: str | Path | None = "/scratch/work/mustafa3/ogbench",
        max_episode_steps: int | None = None,
        action_scale: float = 1.0,
        zones: list[dict[str, Any] | PointMazeZone] | None = None,
        env_kwargs: dict[str, Any] | None = None,
        fixed_start_xy: tuple[float, float] | None = None,
        fixed_goal_xy: tuple[float, float] | None = None,
    ) -> None:
        if n_envs <= 0:
            raise ValueError("n_envs must be positive.")
        _load_ogbench(ogbench_path)

        import gymnasium as gym

        self.env_id = resolve_pointmaze_env_id(env_id)
        self.n_envs = n_envs
        self.device = torch.device(device)
        self.max_episode_steps = max_episode_steps
        self._seed = seed
        self.env_kwargs = dict(env_kwargs or {})
        self.env_kwargs.setdefault("terminate_at_goal", False)
        self.env_kwargs.setdefault("add_noise_to_goal", False)

        self.envs = [
            DiscretePointMazeActionWrapper(
                gym.make(self.env_id, **self.env_kwargs),
                action_scale=action_scale,
                zones=zones,
                fixed_start_xy=fixed_start_xy,
                fixed_goal_xy=fixed_goal_xy,
            )
            for _ in range(n_envs)
        ]
        self.num_actions = int(self.envs[0].action_space.n)
        self.action_table = torch.as_tensor(self.envs[0].action_table, dtype=torch.float32, device=self.device)
        self.observation_shape = tuple(self.envs[0].observation_space.shape)
        self.zones = self.envs[0].zones
        self.num_zones = len(self.zones)
        self.zone_names = [zone.name for zone in self.zones]
        self.zone_centers = torch.tensor([zone.center_xy for zone in self.zones], dtype=torch.float32, device=self.device)
        self.zone_bounds = torch.tensor([zone.bounds_xy for zone in self.zones], dtype=torch.float32, device=self.device)
        self.maze_map = torch.as_tensor(np.asarray(self.envs[0].unwrapped.maze_map), dtype=torch.long, device=self.device)
        self.grid_shape = tuple(int(value) for value in self.maze_map.shape)
        self.n_states = int(self.grid_shape[0] * self.grid_shape[1])

        self.zones_current = torch.full((n_envs,), -1, dtype=torch.long, device=self.device)
        self.states = torch.zeros(n_envs, dtype=torch.long, device=self.device)
        self.xy = torch.zeros((n_envs, 2), dtype=torch.float32, device=self.device)
        self.observations: torch.Tensor | None = None
        self.episode_steps = torch.zeros(n_envs, dtype=torch.long, device=self.device)

    def cell_state_for_xy(self, env: DiscretePointMazeActionWrapper, xy: np.ndarray) -> int:
        i, j = env.unwrapped.xy_to_ij(np.asarray(xy, dtype=np.float32))
        i = int(np.clip(i, 0, self.grid_shape[0] - 1))
        j = int(np.clip(j, 0, self.grid_shape[1] - 1))
        return i * self.grid_shape[1] + j

    def reset(self) -> torch.Tensor:
        observations = []
        zones = []
        states = []
        xys = []
        for env_index, env in enumerate(self.envs):
            reset_seed = None if self._seed is None else self._seed + env_index
            obs, info = env.reset(seed=reset_seed)
            observations.append(obs)
            zones.append(int(info["zone"]))
            xy = np.asarray(info["xy"], dtype=np.float32)
            xys.append(xy)
            states.append(self.cell_state_for_xy(env, xy))
        self.zones_current = torch.tensor(zones, dtype=torch.long, device=self.device)
        self.states = torch.tensor(states, dtype=torch.long, device=self.device)
        self.xy = torch.as_tensor(np.stack(xys), dtype=torch.float32, device=self.device)
        self.observations = self._format_observations(observations)
        self.episode_steps.zero_()
        return self.observations

    def step(
        self,
        actions: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
        actions_cpu = actions.detach().to("cpu", dtype=torch.long).numpy()
        transition_observations: list[np.ndarray] = []
        reset_observations: list[np.ndarray] = []
        transition_zones: list[int] = []
        reset_zones: list[int] = []
        transition_states: list[int] = []
        reset_states: list[int] = []
        transition_xys: list[np.ndarray] = []
        reset_xys: list[np.ndarray] = []
        rewards: list[float] = []
        terminated: list[bool] = []
        truncated: list[bool] = []

        for env_index, (env, action) in enumerate(zip(self.envs, actions_cpu)):
            obs, reward, term, trunc, info = env.step(int(action))
            self.episode_steps[env_index] += 1
            if self.max_episode_steps is not None and self.episode_steps[env_index] >= self.max_episode_steps:
                trunc = True

            transition_observations.append(obs)
            transition_zones.append(int(info["zone"]))
            transition_xy = np.asarray(info["xy"], dtype=np.float32)
            transition_xys.append(transition_xy)
            transition_states.append(self.cell_state_for_xy(env, transition_xy))
            rewards.append(float(reward))
            terminated.append(bool(term))
            truncated.append(bool(trunc))

            if term or trunc:
                reset_obs, reset_info = env.reset()
                reset_xy = np.asarray(reset_info["xy"], dtype=np.float32)
                reset_observations.append(reset_obs)
                reset_zones.append(int(reset_info["zone"]))
                reset_xys.append(reset_xy)
                reset_states.append(self.cell_state_for_xy(env, reset_xy))
                self.episode_steps[env_index] = 0
            else:
                reset_observations.append(obs)
                reset_zones.append(int(info["zone"]))
                reset_xys.append(transition_xy)
                reset_states.append(self.cell_state_for_xy(env, transition_xy))

        transition_zones_tensor = torch.tensor(transition_zones, dtype=torch.long, device=self.device)
        transition_states_tensor = torch.tensor(transition_states, dtype=torch.long, device=self.device)
        transition_xys_tensor = torch.as_tensor(np.stack(transition_xys), dtype=torch.float32, device=self.device)
        self.zones_current = torch.tensor(reset_zones, dtype=torch.long, device=self.device)
        self.states = torch.tensor(reset_states, dtype=torch.long, device=self.device)
        self.xy = torch.as_tensor(np.stack(reset_xys), dtype=torch.float32, device=self.device)
        self.observations = self._format_observations(reset_observations)

        rewards_tensor = torch.tensor(rewards, dtype=torch.float32, device=self.device)
        terminated_tensor = torch.tensor(terminated, dtype=torch.bool, device=self.device)
        truncated_tensor = torch.tensor(truncated, dtype=torch.bool, device=self.device)
        info = {
            "xy": transition_xys_tensor,
            "zones": transition_zones_tensor,
            "states": transition_states_tensor,
            "reset_zones": self.zones_current.clone(),
            "reset_states": self.states.clone(),
            "steps": self.episode_steps.clone(),
        }
        return (
            self._format_observations(transition_observations),
            rewards_tensor,
            terminated_tensor,
            truncated_tensor,
            info,
        )

    def observe(self) -> torch.Tensor:
        if self.observations is None:
            return self.reset()
        return self.observations

    def observations_for_zones(self, zones: torch.Tensor) -> torch.Tensor:
        zones_cpu = zones.detach().to("cpu", dtype=torch.long).numpy().reshape(-1)
        observations = self.envs[0].observations_for_zones(zones_cpu)
        return torch.as_tensor(observations, dtype=torch.float32, device=self.device)

    def close(self) -> None:
        for env in self.envs:
            env.close()

    def _format_observations(self, observations: list[np.ndarray]) -> torch.Tensor:
        return torch.as_tensor(np.stack(observations), dtype=torch.float32, device=self.device)


def plot_pointmaze_zones(
    env_or_wrapper: Any,
    ax: Any | None = None,
    alpha: float = 0.28,
    show_cell_centers: bool = True,
) -> Any:
    """Plot maze walls and the configured large zone rectangles."""
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle

    wrapper = env_or_wrapper.envs[0] if isinstance(env_or_wrapper, PointMazeDiscreteVectorEnv) else env_or_wrapper
    env = wrapper.unwrapped
    zones = wrapper.zones
    maze_map = np.asarray(env.maze_map)
    maze_unit = float(env._maze_unit)
    if ax is None:
        _, ax = plt.subplots(figsize=(8, 6), constrained_layout=True)

    for i in range(maze_map.shape[0]):
        for j in range(maze_map.shape[1]):
            center_x, center_y = env.ij_to_xy((i, j))
            x_min = center_x - 0.5 * maze_unit
            y_min = center_y - 0.5 * maze_unit
            if maze_map[i, j] == 1:
                rect = Rectangle(
                    (x_min, y_min),
                    maze_unit,
                    maze_unit,
                    facecolor="black",
                    edgecolor="black",
                    linewidth=0.5,
                    alpha=0.75,
                )
            else:
                rect = Rectangle(
                    (x_min, y_min),
                    maze_unit,
                    maze_unit,
                    facecolor="white",
                    edgecolor="lightgray",
                    linewidth=0.5,
                )
            ax.add_patch(rect)
            if show_cell_centers and maze_map[i, j] == 0:
                ax.plot(center_x, center_y, marker=".", color="lightgray", markersize=2)

    cmap = plt.get_cmap("tab20")
    for zone_id, zone in enumerate(zones):
        x_min, x_max, y_min, y_max = zone.bounds_xy
        color = cmap(zone_id % cmap.N)
        rect = Rectangle(
            (x_min, y_min),
            x_max - x_min,
            y_max - y_min,
            facecolor=color,
            edgecolor=color,
            linewidth=2.0,
            alpha=alpha,
        )
        ax.add_patch(rect)
        ax.text(
            zone.center_xy[0],
            zone.center_xy[1],
            zone.name,
            ha="center",
            va="center",
            fontsize=11,
            fontweight="bold",
            color="black",
            bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.65, "pad": 1.5},
        )

    x_min = -0.5 * maze_unit - float(env._offset_x)
    x_max = (maze_map.shape[1] - 0.5) * maze_unit - float(env._offset_x)
    y_min = -0.5 * maze_unit - float(env._offset_y)
    y_max = (maze_map.shape[0] - 0.5) * maze_unit - float(env._offset_y)
    ax.set_xlim(x_min, x_max)
    ax.set_ylim(y_max, y_min)
    ax.set_aspect("equal")
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_title(f"{getattr(env, '_maze_type', 'pointmaze')} zones")
    return ax
