from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Mapping

import numpy as np
import torch
import torch.nn.functional as F


OBSERVATION_TYPES = ("one_hot", "ohe", "bev", "coord")


@dataclass(frozen=True)
class CoordinateDataset:
    """Coordinate-only expert transitions loaded from a generated NPZ file."""

    observations: np.ndarray
    next_observations: np.ndarray
    goals: np.ndarray
    actions: np.ndarray
    terminals: np.ndarray
    timeouts: np.ndarray
    episode_ids: np.ndarray
    episode_steps: np.ndarray
    pass_ids: np.ndarray
    episode_start_indices: np.ndarray
    episode_lengths: np.ndarray
    episode_start_coordinates: np.ndarray
    episode_goal_coordinates: np.ndarray
    episode_pass_ids: np.ndarray

    def __len__(self) -> int:
        return int(self.actions.shape[0])


def load_coordinate_dataset(path: str | Path) -> CoordinateDataset:
    """Load coordinate arrays without materializing any observation encoding."""

    with np.load(path, allow_pickle=False) as data:
        return CoordinateDataset(
            **{
                field: data[field]
                for field in CoordinateDataset.__dataclass_fields__
            }
        )


class GridworldObservationTransform:
    """Vectorized conversion from integer grid coordinates to model inputs.

    The static map is kept once on the target device. BEV observations are built
    directly for a batch, so the dataset never stores large image tensors.
    """

    def __init__(
        self,
        grid: np.ndarray | torch.Tensor,
        device: str | torch.device = "cpu",
    ) -> None:
        self.device = torch.device(device)
        self.grid = torch.as_tensor(grid, dtype=torch.int8, device=self.device)
        if self.grid.ndim != 2:
            raise ValueError(f"grid must be two-dimensional, got {tuple(self.grid.shape)}")
        self.height, self.width = map(int, self.grid.shape)
        self.n_states = self.height * self.width
        self._rows = torch.arange(self.height, device=self.device).view(1, self.height, 1)
        self._cols = torch.arange(self.width, device=self.device).view(1, 1, self.width)

        # gym_gridworlds tile IDs: wall=-3 and directional doors/actions=0..3.
        tile_channels = torch.ones_like(self.grid, dtype=torch.long)
        tile_channels[self.grid == -3] = 2
        tile_channels[self.grid == 0] = 3
        tile_channels[self.grid == 1] = 4
        tile_channels[self.grid == 2] = 5
        tile_channels[self.grid == 3] = 6
        self._tile_channels = tile_channels

    @classmethod
    def from_planner_cache(
        cls,
        path: str | Path,
        device: str | torch.device = "cpu",
    ) -> GridworldObservationTransform:
        with np.load(path, allow_pickle=False) as planner:
            grid = planner["grid"]
        return cls(grid=grid, device=device)

    def __call__(
        self,
        coordinates: np.ndarray | torch.Tensor,
        observation_type: str,
    ) -> torch.Tensor:
        if observation_type not in OBSERVATION_TYPES:
            raise ValueError(
                f"observation_type must be one of {OBSERVATION_TYPES}, got {observation_type!r}"
            )
        coordinates = torch.as_tensor(coordinates, dtype=torch.long, device=self.device)
        if coordinates.ndim == 1:
            coordinates = coordinates.unsqueeze(0)
        if coordinates.ndim != 2 or coordinates.shape[1] != 2:
            raise ValueError(
                "coordinates must have shape (batch, 2) in (row, column) order, "
                f"got {tuple(coordinates.shape)}"
            )
        rows, cols = coordinates.unbind(dim=-1)
        if (
            torch.any(rows < 0)
            or torch.any(rows >= self.height)
            or torch.any(cols < 0)
            or torch.any(cols >= self.width)
        ):
            raise ValueError("coordinates contain a cell outside the grid")

        if observation_type in {"one_hot", "ohe"}:
            states = rows * self.width + cols
            return F.one_hot(states, num_classes=self.n_states).float()
        if observation_type == "coord":
            x = (cols.float() + 0.5) / float(self.width)
            y = (rows.float() + 0.5) / float(self.height)
            return torch.stack((x, y), dim=-1)
        return self._bev(rows, cols)

    def _bev(self, rows: torch.Tensor, cols: torch.Tensor) -> torch.Tensor:
        visible = (
            (self._rows - rows[:, None, None]).abs() <= 2
        ) & (
            (self._cols - cols[:, None, None]).abs() <= 2
        )
        batch_size = rows.shape[0]
        observations = torch.zeros(
            (batch_size, self.height, self.width, 8),
            dtype=torch.float32,
            device=self.device,
        )
        observations[..., 0] = (~visible).float()

        visible_tiles = F.one_hot(self._tile_channels, num_classes=7).float()
        observations[..., 1:7] = visible[..., None] * visible_tiles[..., 1:7]
        observations[torch.arange(batch_size, device=self.device), rows, cols, 7] = 1.0
        return observations


def transform_coordinate_batch(
    batch: Mapping[str, np.ndarray | torch.Tensor],
    transform: GridworldObservationTransform,
    observation_type: str,
) -> dict[str, torch.Tensor]:
    """Convert coordinate fields and preserve scalar transition fields."""

    coordinate_fields = {"observations", "next_observations", "goals"}
    index_fields = {"actions", "episode_ids", "episode_steps", "pass_ids"}
    boolean_fields = {"terminals", "timeouts"}
    result: dict[str, torch.Tensor] = {}
    for key, value in batch.items():
        if key in coordinate_fields:
            result[key] = transform(value, observation_type)
        elif key in index_fields:
            result[key] = torch.as_tensor(value, dtype=torch.long, device=transform.device)
        elif key in boolean_fields:
            result[key] = torch.as_tensor(value, dtype=torch.bool, device=transform.device)
        else:
            result[key] = torch.as_tensor(value, device=transform.device)
    return result
