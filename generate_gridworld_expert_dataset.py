from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np


DEFAULT_ENV_IDS = (
    "Gym-Gridworlds/Rooms-Labyrinth-3x3-v0",
    "Gym-Gridworlds/Rooms-Labyrinth-5x5-v0",
    "Gym-Gridworlds/Rooms-Labyrinth-7x7-v0",
)

DEFAULT_BANK_REPEATS = {
    "Gym-Gridworlds/Rooms-Labyrinth-3x3-v0": 200,
    "Gym-Gridworlds/Rooms-Labyrinth-5x5-v0": 70,
    "Gym-Gridworlds/Rooms-Labyrinth-7x7-v0": 15,
}


@dataclass(frozen=True)
class Planner:
    env_id: str
    grid: np.ndarray
    coordinates: np.ndarray
    next_indices: np.ndarray
    distances: np.ndarray
    action_ids: np.ndarray


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate deterministic coordinate-only expert gridworld datasets."
    )
    parser.add_argument("--env-ids", nargs="+", default=list(DEFAULT_ENV_IDS))
    parser.add_argument("--output-dir", type=Path, default=Path("datasets/gridworld_rooms_expert"))
    parser.add_argument(
        "--bank-repeats",
        type=int,
        default=None,
        help=(
            "Use the same number of bank passes for every environment. By default, "
            "the room maps use 200 passes for 3x3, 70 for 5x5, and 15 for 7x7."
        ),
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--gym-gridworlds-path",
        type=Path,
        default=Path("/scratch/work/mustafa3/gym_gridworlds"),
    )
    parser.add_argument("--rebuild-planners", action="store_true")
    return parser.parse_args()


def env_slug(env_id: str) -> str:
    name = env_id.rsplit("/", 1)[-1]
    if name.endswith("-v0"):
        name = name[:-3]
    return name.lower().replace("-", "_")


def bank_repeats_for_env(env_id: str, global_override: int | None) -> int:
    if global_override is not None:
        if global_override <= 0:
            raise ValueError("--bank-repeats must be positive")
        return global_override
    try:
        return DEFAULT_BANK_REPEATS[env_id]
    except KeyError as error:
        raise ValueError(
            f"No default bank repeat count is defined for {env_id!r}; "
            "pass --bank-repeats explicitly."
        ) from error


def grid_digest(grid: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(grid).tobytes()).hexdigest()


def format_bytes(size_bytes: int) -> str:
    size = float(size_bytes)
    for unit in ("B", "KiB", "MiB", "GiB"):
        if size < 1024.0 or unit == "GiB":
            return f"{size:.2f} {unit}"
        size /= 1024.0
    raise RuntimeError("unreachable")


def make_environment(env_id: str, gym_gridworlds_path: Path):
    if gym_gridworlds_path.exists():
        sys.path.insert(0, str(gym_gridworlds_path))
    import gym_gridworlds  # noqa: F401
    import gymnasium as gym

    return gym.make(
        env_id,
        observation_type="state",
        random_goals=False,
        random_action_prob=0.0,
        slippery_prob=0.0,
        random_reset_prob=0.0,
        observation_noise=0.0,
    )


def build_planner(env_id: str, gym_gridworlds_path: Path) -> Planner:
    env = make_environment(env_id, gym_gridworlds_path)
    raw_env = env.unwrapped
    grid = np.asarray(raw_env.original_grid, dtype=np.int8)
    coordinates = np.argwhere(raw_env.grid_reachable).astype(np.int16)
    state_ids = np.ravel_multi_index(coordinates.T, grid.shape)
    state_to_compact = np.full(grid.size, -1, dtype=np.int32)
    state_to_compact[state_ids] = np.arange(coordinates.shape[0], dtype=np.int32)
    action_ids = np.arange(env.action_space.n, dtype=np.int8)
    next_indices = np.empty((coordinates.shape[0], action_ids.size), dtype=np.int32)

    original_position = raw_env.agent_pos
    for compact_state, state_id in enumerate(state_ids):
        for action_column, action in enumerate(action_ids):
            raw_env.set_state(int(state_id))
            _, _, _, _, info = raw_env.step(int(action))
            next_state_id = int(info["state"])
            next_compact = int(state_to_compact[next_state_id])
            if next_compact < 0:
                raise RuntimeError(
                    f"action {action} from state {state_id} entered a non-walkable cell"
                )
            next_indices[compact_state, action_column] = next_compact
    raw_env.agent_pos = original_position
    env.close()

    n_states = coordinates.shape[0]
    distances = np.full((n_states, n_states), -1, dtype=np.int16)
    for source in range(n_states):
        distances[source, source] = 0
        queue: deque[int] = deque([source])
        while queue:
            state = queue.popleft()
            next_distance = int(distances[source, state]) + 1
            for next_state in next_indices[state]:
                if distances[source, next_state] < 0:
                    distances[source, next_state] = next_distance
                    queue.append(int(next_state))

    compact_dtype = np.int16 if n_states <= np.iinfo(np.int16).max else np.int32
    return Planner(
        env_id=env_id,
        grid=grid,
        coordinates=coordinates,
        next_indices=next_indices.astype(compact_dtype),
        distances=distances,
        action_ids=action_ids,
    )


def save_planner(planner: Planner, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        env_id=np.asarray(planner.env_id),
        grid=planner.grid,
        grid_sha256=np.asarray(grid_digest(planner.grid)),
        coordinates=planner.coordinates,
        next_indices=planner.next_indices,
        distances=planner.distances,
        action_ids=planner.action_ids,
    )


def load_planner(path: Path, env_id: str) -> Planner:
    with np.load(path, allow_pickle=False) as data:
        stored_env_id = str(data["env_id"].item())
        if stored_env_id != env_id:
            raise ValueError(f"planner cache contains {stored_env_id!r}, expected {env_id!r}")
        grid = data["grid"]
        stored_digest = str(data["grid_sha256"].item())
        if grid_digest(grid) != stored_digest:
            raise ValueError(f"planner cache {path} has a mismatched grid checksum")
        return Planner(
            env_id=stored_env_id,
            grid=grid,
            coordinates=data["coordinates"],
            next_indices=data["next_indices"],
            distances=data["distances"],
            action_ids=data["action_ids"],
        )


def get_planner(
    env_id: str,
    path: Path,
    gym_gridworlds_path: Path,
    rebuild: bool,
) -> Planner:
    if path.exists() and not rebuild:
        return load_planner(path, env_id)
    planner = build_planner(env_id, gym_gridworlds_path)
    save_planner(planner, path)
    return planner


def choose_from(rng: np.random.Generator, candidates: np.ndarray) -> int:
    if candidates.size == 0:
        raise ValueError("cannot choose from an empty candidate array")
    return int(candidates[rng.integers(candidates.size)])


def make_bank_pairs(
    distances: np.ndarray,
    rng: np.random.Generator,
) -> list[tuple[int, int]]:
    """Consume start and goal banks while only pairing reachable states."""

    n_states = distances.shape[0]
    start_bank = np.ones(n_states, dtype=bool)
    goal_bank = np.ones(n_states, dtype=bool)
    pairs: list[tuple[int, int]] = []

    while start_bank.any() or goal_bank.any():
        starts_left = np.flatnonzero(start_bank)
        if starts_left.size:
            start = choose_from(rng, starts_left)
            reachable_unused_goals = np.flatnonzero(goal_bank & (distances[start] > 0))
            if reachable_unused_goals.size:
                goal = choose_from(rng, reachable_unused_goals)
            else:
                reachable_goals = np.flatnonzero(distances[start] > 0)
                goal = choose_from(rng, reachable_goals) if reachable_goals.size else start
        else:
            # A reused goal may leave a few goals in the bank. Select one first,
            # then find any state that has a nonzero finite route to it.
            goal = choose_from(rng, np.flatnonzero(goal_bank))
            possible_starts = np.flatnonzero(distances[:, goal] > 0)
            start = choose_from(rng, possible_starts) if possible_starts.size else goal

        start_bank[start] = False
        goal_bank[goal] = False
        pairs.append((start, goal))

    return pairs


def optimal_trajectory(
    planner: Planner,
    start: int,
    goal: int,
    rng: np.random.Generator,
) -> tuple[list[int], list[int]]:
    distance = int(planner.distances[start, goal])
    if distance < 0:
        raise ValueError(f"goal {goal} is unreachable from start {start}")
    states = [start]
    actions: list[int] = []
    current = start
    while current != goal:
        remaining = int(planner.distances[current, goal])
        next_states = planner.next_indices[current].astype(np.int64, copy=False)
        optimal_columns = np.flatnonzero(planner.distances[next_states, goal] == remaining - 1)
        if optimal_columns.size == 0:
            raise RuntimeError(f"planner has no optimal action from {current} to {goal}")
        action_column = choose_from(rng, optimal_columns)
        actions.append(int(planner.action_ids[action_column]))
        current = int(next_states[action_column])
        states.append(current)
    return states, actions


def append_trajectory(
    storage: dict[str, list[Any]],
    planner: Planner,
    states: list[int],
    actions: list[int],
    goal: int,
    episode_id: int,
    pass_id: int,
) -> None:
    episode_start = len(storage["actions"])
    storage["episode_start_indices"].append(episode_start)
    storage["episode_lengths"].append(len(actions))
    storage["episode_start_coordinates"].append(planner.coordinates[states[0]])
    storage["episode_goal_coordinates"].append(planner.coordinates[goal])
    storage["episode_pass_ids"].append(pass_id)
    goal_coordinate = planner.coordinates[goal]

    for step, action in enumerate(actions):
        storage["observations"].append(planner.coordinates[states[step]])
        storage["next_observations"].append(planner.coordinates[states[step + 1]])
        storage["goals"].append(goal_coordinate)
        storage["actions"].append(action)
        storage["terminals"].append(step == len(actions) - 1)
        storage["timeouts"].append(False)
        storage["episode_ids"].append(episode_id)
        storage["episode_steps"].append(step)
        storage["pass_ids"].append(pass_id)


def generate_dataset(
    planner: Planner,
    bank_repeats: int,
    seed: int,
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    if bank_repeats <= 0:
        raise ValueError("bank_repeats must be positive")
    rng = np.random.default_rng(seed)
    storage: dict[str, list[Any]] = {
        key: []
        for key in (
            "observations",
            "next_observations",
            "goals",
            "actions",
            "terminals",
            "timeouts",
            "episode_ids",
            "episode_steps",
            "pass_ids",
            "episode_start_indices",
            "episode_lengths",
            "episode_start_coordinates",
            "episode_goal_coordinates",
            "episode_pass_ids",
        )
    }
    episode_id = 0
    pass_summaries = []
    for pass_id in range(bank_repeats):
        pairs = make_bank_pairs(planner.distances, rng)
        transition_count = 0
        for start, goal in pairs:
            states, actions = optimal_trajectory(planner, start, goal, rng)
            append_trajectory(storage, planner, states, actions, goal, episode_id, pass_id)
            transition_count += len(actions)
            episode_id += 1
        pass_summaries.append(
            {
                "pass_id": pass_id,
                "episodes": len(pairs),
                "transitions": transition_count,
            }
        )

    coordinate_dtype = planner.coordinates.dtype
    dataset = {
        "observations": np.asarray(storage["observations"], dtype=coordinate_dtype).reshape(-1, 2),
        "next_observations": np.asarray(storage["next_observations"], dtype=coordinate_dtype).reshape(-1, 2),
        "goals": np.asarray(storage["goals"], dtype=coordinate_dtype).reshape(-1, 2),
        "actions": np.asarray(storage["actions"], dtype=np.int8),
        "terminals": np.asarray(storage["terminals"], dtype=bool),
        "timeouts": np.asarray(storage["timeouts"], dtype=bool),
        "episode_ids": np.asarray(storage["episode_ids"], dtype=np.int32),
        "episode_steps": np.asarray(storage["episode_steps"], dtype=np.int16),
        "pass_ids": np.asarray(storage["pass_ids"], dtype=np.int16),
        "episode_start_indices": np.asarray(storage["episode_start_indices"], dtype=np.int64),
        "episode_lengths": np.asarray(storage["episode_lengths"], dtype=np.int16),
        "episode_start_coordinates": np.asarray(
            storage["episode_start_coordinates"], dtype=coordinate_dtype
        ).reshape(-1, 2),
        "episode_goal_coordinates": np.asarray(
            storage["episode_goal_coordinates"], dtype=coordinate_dtype
        ).reshape(-1, 2),
        "episode_pass_ids": np.asarray(storage["episode_pass_ids"], dtype=np.int16),
    }
    metadata = {
        "format_version": 1,
        "env_id": planner.env_id,
        "seed": seed,
        "bank_repeats": bank_repeats,
        "grid_shape": list(planner.grid.shape),
        "grid_sha256": grid_digest(planner.grid),
        "coordinate_order": ["row", "column"],
        "coordinate_dtype": str(coordinate_dtype),
        "num_walkable_states": int(planner.coordinates.shape[0]),
        "num_episodes": int(dataset["episode_lengths"].shape[0]),
        "num_transitions": int(dataset["actions"].shape[0]),
        "observation_storage": "integer cell coordinates only",
        "tie_breaking": "uniform among shortest-path actions using the dataset RNG",
        "pass_summaries": pass_summaries,
    }
    return dataset, metadata


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    planner_dir = args.output_dir / "planners"
    total_episodes = 0
    total_transitions = 0
    total_dataset_bytes = 0
    for env_id in args.env_ids:
        bank_repeats = bank_repeats_for_env(env_id, args.bank_repeats)
        slug = env_slug(env_id)
        planner_path = planner_dir / f"{slug}.npz"
        print(f"preparing planner for {env_id}", flush=True)
        planner = get_planner(
            env_id=env_id,
            path=planner_path,
            gym_gridworlds_path=args.gym_gridworlds_path,
            rebuild=args.rebuild_planners,
        )
        print(
            f"generating {bank_repeats} bank passes with seed {args.seed} "
            f"over {planner.coordinates.shape[0]} walkable states",
            flush=True,
        )
        dataset, metadata = generate_dataset(planner, bank_repeats, args.seed)
        stem = f"{slug}_seed{args.seed}_passes{bank_repeats}"
        dataset_path = args.output_dir / f"{stem}.npz"
        metadata_path = args.output_dir / f"{stem}.json"
        metadata["dataset_file"] = dataset_path.name
        metadata["planner_file"] = str(planner_path.relative_to(args.output_dir))
        np.savez_compressed(dataset_path, **dataset)
        dataset_size_bytes = dataset_path.stat().st_size
        metadata["dataset_size_bytes"] = dataset_size_bytes
        metadata_path.write_text(json.dumps(metadata, indent=2) + "\n")
        total_episodes += metadata["num_episodes"]
        total_transitions += metadata["num_transitions"]
        total_dataset_bytes += dataset_size_bytes
        print(
            f"saved {metadata['num_episodes']} episodes and "
            f"{metadata['num_transitions']} transitions "
            f"({format_bytes(dataset_size_bytes)}) to {dataset_path}",
            flush=True,
        )
    print(
        f"finished {len(args.env_ids)} datasets: {total_episodes} episodes, "
        f"{total_transitions} transitions, {format_bytes(total_dataset_bytes)} total",
        flush=True,
    )


if __name__ == "__main__":
    main()
