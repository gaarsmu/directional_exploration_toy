from __future__ import annotations

from typing import Any

import torch


class DataBuffer:
    """Circular tensor buffer for vectorized transition batches."""

    def __init__(self, buffer_size: int, device: str | torch.device = "cpu") -> None:
        if buffer_size <= 0:
            raise ValueError("buffer_size must be positive.")
        self.buffer_size = buffer_size
        self.device = torch.device(device)
        self.storage: dict[str, torch.Tensor] = {}
        self.position = 0
        self.size = 0

    def add(self, batch: dict[str, torch.Tensor]) -> None:
        flat_batch = {key: self._flatten(value) for key, value in batch.items()}
        batch_size = next(iter(flat_batch.values())).shape[0]

        if not self.storage:
            self.storage = {
                key: torch.empty(
                    (self.buffer_size, *value.shape[1:]),
                    dtype=value.dtype,
                    device=self.device,
                )
                for key, value in flat_batch.items()
            }

        for start in range(0, batch_size, self.buffer_size):
            chunk = {key: value[start : start + self.buffer_size] for key, value in flat_batch.items()}
            self._add_chunk(chunk)

    def sample(self, batch_size: int) -> dict[str, torch.Tensor]:
        if self.size == 0:
            raise ValueError("Cannot sample from an empty buffer.")
        if batch_size <= 0:
            raise ValueError("batch_size must be positive.")
        indices = torch.randint(self.size, (batch_size,), device=self.device)
        return {key: value[indices] for key, value in self.storage.items()}

    def to(self, device: str | torch.device) -> "DataBuffer":
        self.device = torch.device(device)
        self.storage = {key: value.to(self.device) for key, value in self.storage.items()}
        return self

    def __len__(self) -> int:
        return self.size

    def _flatten(self, value: torch.Tensor) -> torch.Tensor:
        value = value.detach().to(self.device)
        if value.ndim >= 2:
            return value.reshape(value.shape[0] * value.shape[1], *value.shape[2:])
        return value.reshape(value.shape[0], *value.shape[1:])

    def _add_chunk(self, chunk: dict[str, torch.Tensor]) -> None:
        chunk_size = next(iter(chunk.values())).shape[0]
        end = self.position + chunk_size

        if end <= self.buffer_size:
            for key, value in chunk.items():
                self.storage[key][self.position:end] = value
        else:
            first_size = self.buffer_size - self.position
            second_size = end - self.buffer_size
            for key, value in chunk.items():
                self.storage[key][self.position:] = value[:first_size]
                self.storage[key][:second_size] = value[first_size:]

        self.position = end % self.buffer_size
        self.size = min(self.size + chunk_size, self.buffer_size)


class BaseAgent(torch.nn.Module):
    """Parent class for agents trained on vectorized torch environments."""

    def __init__(
        self,
        num_actions: int,
        n_envs: int,
        buffer_size: int = 100_000,
        device: str | torch.device = "cpu",
    ) -> None:
        super().__init__()
        if num_actions <= 0:
            raise ValueError("num_actions must be positive.")
        if n_envs <= 0:
            raise ValueError("n_envs must be positive.")

        self.num_actions = num_actions
        self.n_envs = n_envs
        self.device = torch.device(device)
        self.data_buffer = DataBuffer(buffer_size=buffer_size, device=self.device)

    def random_actions(self) -> torch.Tensor:
        return torch.randint(
            self.num_actions,
            (self.n_envs,),
            device=self.device,
            dtype=torch.long,
        )

    def act(self, observations: torch.Tensor) -> torch.Tensor:
        """Choose actions after warmup. Subclasses should override this."""
        del observations
        return self.random_actions()

    def observe(self, batch: dict[str, torch.Tensor]) -> None:
        """Store transitions in replay without performing a gradient update."""
        self.data_buffer.add(batch)

    def update(self, batch: dict[str, torch.Tensor]) -> dict[str, Any]:
        """Learn from a batch of experience. Subclasses should override this."""
        self.observe(batch)
        return {}

    def to(self, device: str | torch.device) -> "BaseAgent":
        self.device = torch.device(device)
        torch.nn.Module.to(self, self.device)
        self.data_buffer.to(self.device)
        return self
