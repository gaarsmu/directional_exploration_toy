from __future__ import annotations

import sys
import types
from pathlib import Path
from typing import Any

import numpy as np
import torch
from omegaconf import OmegaConf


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


class _BEVConvBody(torch.nn.Module):
    """Two conv layers followed by two LayerNorm MLP layers."""

    def __init__(
        self,
        input_shape: tuple[int, ...],
        hidden_size: int,
        output_size: int,
        conv_channels: tuple[int, int] = (32, 64),
    ) -> None:
        super().__init__()
        shape = tuple(input_shape)
        if len(shape) == 4 and shape[-1] == 1:
            shape = shape[:-1]
        if len(shape) != 3:
            raise ValueError(f"BEV conv input must be HWC, got {input_shape}.")
        height, width, channels = shape
        self.input_shape = tuple(input_shape)
        self.bev_shape = shape
        self.conv = torch.nn.Sequential(
            torch.nn.Conv2d(channels, conv_channels[0], kernel_size=3, padding=1),
            torch.nn.LeakyReLU(),
            torch.nn.Conv2d(conv_channels[0], conv_channels[1], kernel_size=3, padding=1),
            torch.nn.LeakyReLU(),
            torch.nn.Flatten(),
        )
        self.head = torch.nn.Sequential(
            torch.nn.Linear(conv_channels[1] * height * width, hidden_size),
            torch.nn.LayerNorm(hidden_size),
            torch.nn.LeakyReLU(),
            torch.nn.Linear(hidden_size, hidden_size),
            torch.nn.LayerNorm(hidden_size),
            torch.nn.LeakyReLU(),
            torch.nn.Linear(hidden_size, output_size),
        )

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        batch_shape = value.shape[: -len(self.input_shape)]
        value = value.reshape(-1, *self.input_shape)
        if len(self.input_shape) == 4 and self.input_shape[-1] == 1:
            value = value.squeeze(-1)
        value = value.permute(0, 3, 1, 2).contiguous()
        return self.head(self.conv(value)).reshape(*batch_shape, -1)


class _FlatBEVConvBody(_BEVConvBody):
    """Conv body that receives flattened HWC observations."""

    def __init__(
        self,
        flat_input_size: int,
        hidden_size: int,
        output_size: int,
        channels: int = 8,
    ) -> None:
        if flat_input_size % channels != 0:
            raise ValueError(
                f"Flat BEV size {flat_input_size} is not divisible by {channels} channels."
            )
        spatial_size = flat_input_size // channels
        side = int(round(spatial_size ** 0.5))
        if side * side != spatial_size:
            raise ValueError(
                f"Flat BEV spatial size {spatial_size} is not square; cannot infer H=W."
            )
        self.flat_input_size = flat_input_size
        super().__init__(
            input_shape=(side, side, channels),
            hidden_size=hidden_size,
            output_size=output_size,
        )

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        batch_shape = value.shape[:-1]
        value = value.reshape(-1, self.flat_input_size).reshape(
            -1,
            *self.bev_shape,
        )
        value = value.permute(0, 3, 1, 2).contiguous()
        return self.head(self.conv(value)).reshape(*batch_shape, -1)


def install_sun_conv_approximators() -> None:
    """Register BEV conv approximators in tabular_rl without modifying that repo."""
    import src.approximator

    if hasattr(src.approximator, "ConvMSENetwork"):
        return

    class ConvMSENetwork(src.approximator.MSENetwork):
        def reset(self, seed=None):
            torch.manual_seed(seed)
            self._state_encoder = torch.nn.Identity().to(self.device)
            self._network = _FlatBEVConvBody(
                flat_input_size=self.state_shape[0],
                hidden_size=self._hidden_size,
                output_size=self.n_output,
            ).to(self.device)
            self.reset_optimizer()

    class ConvMSEGoalNetwork(src.approximator.MSEGoalNetwork):
        def reset(self, seed=None):
            torch.manual_seed(seed)
            self._state_encoder = _FlatBEVConvBody(
                flat_input_size=self.state_shape[0],
                hidden_size=self._hidden_size,
                output_size=self._hidden_size,
            ).to(self.device)
            self._goal_encoder = _FlatBEVConvBody(
                flat_input_size=self.goal_shape[0],
                hidden_size=self._hidden_size,
                output_size=self._hidden_size,
            ).to(self.device)
            self._shared_body = torch.nn.Sequential(
                torch.nn.Linear(self._hidden_size * 3, self._hidden_size, bias=False),
                torch.nn.LayerNorm(self._hidden_size),
                torch.nn.LeakyReLU(),
                torch.nn.Linear(self._hidden_size, self._hidden_size, bias=False),
                torch.nn.LayerNorm(self._hidden_size),
                torch.nn.LeakyReLU(),
                torch.nn.Linear(self._hidden_size, self.n_output ** 2),
            ).to(self.device)
            self.reset_optimizer()

        def _forward(self, state, goal):
            sf = self._state_encoder(state)
            gf = self._goal_encoder(goal)
            return self._shared_body(torch.concat((sf, gf, sf * gf), dim=-1))

    src.approximator.ConvMSENetwork = ConvMSENetwork
    src.approximator.ConvMSEGoalNetwork = ConvMSEGoalNetwork


def resolve_sun_device(device: str) -> str:
    if device != "auto":
        return device
    return "cuda" if torch.cuda.is_available() else "cpu"


def load_sun_algorithm_config(
    tabular_rl_path: str | Path,
    sun_config: str,
) -> tuple[Any, Any]:
    if sun_config.endswith(".yaml"):
        config_path = Path(sun_config)
    else:
        config_path = Path(tabular_rl_path) / "configs" / "algorithm" / f"{sun_config}.yaml"
    if not config_path.is_absolute():
        config_path = Path(tabular_rl_path) / "configs" / "algorithm" / config_path
    if not config_path.exists():
        raise FileNotFoundError(f"SUN algorithm config not found: {config_path}")
    config = OmegaConf.load(config_path)
    return config.agent.critic.relabeling, config.agent.actor


class GridworldSUNAgent:
    """Local wrapper around the tabular_rl SUN ratio-check-future-v2 agent."""

    def __init__(
        self,
        env,
        tabular_rl_path: str | Path,
        gym_gridworlds_path: str | Path,
        sun_config: str = "sun_ratio_check_future_v2",
        observation_architecture: str = "mlp",
        total_time_steps: int = 500_000,
        warm_up_steps: int = 50_000,
        learning_starts: int | None = None,
        buffer_size: int | None = None,
        batch_size: int = 128,
        sequence_length: int = 10,
        batch_size_visit: int = 16,
        sequence_length_visit: int = 16,
        batch_size_goal: int = 256,
        gamma: float = 0.99,
        lambda_value: float = 0.95,
        gamma_visit: float = 0.99,
        lambda_visit: float = 0.95,
        learning_rate: float = 1e-3,
        hidden_size: int = 64,
        dropout_p: float = 0.1,
        max_grad_norm: float = 1.0,
        eps_init: float = 1.0,
        eps_end: float = 0.1,
        eps_steps: int = 1,
        device: str = "auto",
        seed: int = 0,
    ) -> None:
        if observation_architecture not in ("mlp", "conv"):
            raise ValueError("observation_architecture must be 'mlp' or 'conv'.")
        add_repo_paths(tabular_rl_path, gym_gridworlds_path)
        install_tabular_rl_wrapper_shim()
        import src.actor
        import src.critic
        import src.replay_memory
        from src.pseudocount import tabular_count

        if observation_architecture == "conv":
            install_sun_conv_approximators()

        self.env = env
        self.device = resolve_sun_device(device)
        self.learning_starts = warm_up_steps if learning_starts is None else learning_starts
        self.buffer_size = total_time_steps if buffer_size is None else buffer_size
        relabeling_cfg, actor_cfg = load_sun_algorithm_config(tabular_rl_path, sun_config)

        lr_cfg = OmegaConf.create({"id": "Constant", "value": 1.0})
        approximator_cfg = OmegaConf.create(
            {
                "id": "ConvMSENetwork" if observation_architecture == "conv" else "MSENetwork",
                "optimizer_id": "AdamW",
                "noisy_net": False,
                "fta_tiles": 0,
                "maxout_experts": 4,
                "normalization": "LayerNorm",
                "nonlinearity": "LeakyReLU",
                "loss": "huber_loss",
                "device": self.device,
                "hidden_size": hidden_size,
                "dropout_p": dropout_p,
                "max_grad_norm": max_grad_norm,
                "lrate": learning_rate,
            }
        )
        approximator_visit_cfg = OmegaConf.create(
            {
                "id": "ConvMSEGoalNetwork" if observation_architecture == "conv" else "MSEGoalNetwork",
                "optimizer_id": "AdamW",
                "noisy_net": False,
                "fta_tiles": 0,
                "maxout_experts": 4,
                "normalization": "LayerNorm",
                "nonlinearity": "LeakyReLU",
                "loss": "huber_loss",
                "device": self.device,
                "hidden_size": hidden_size,
                "dropout_p": dropout_p,
                "max_grad_norm": max_grad_norm,
                "lrate": learning_rate,
            }
        )
        critic_cfg = {
            "explore_only": True,
            "gamma": gamma,
            "lmbda": lambda_value,
            "target_copy_frequency": 1,
            "tau": 0.001,
            "clip_reward": False,
            "normalize_observation": False,
            "batch_size": batch_size,
            "sequence_length": sequence_length,
            "goal_idx": None,
            "lr": lr_cfg,
            "approximator": approximator_cfg,
            "gamma_visit": gamma_visit,
            "lmbda_visit": lambda_visit,
            "batch_size_visit": batch_size_visit,
            "sequence_length_visit": sequence_length_visit,
            "negative_visit_reward": False,
            "reward_visit_hard": True,
            "lr_visit": lr_cfg,
            "approximator_visit": approximator_visit_cfg,
            "relabeling": relabeling_cfg,
        }
        self.critic = src.critic.QVisitNetwork(
            env.observation_space,
            env.action_space,
            **critic_cfg,
            seed=seed,
        )
        self.actor = getattr(src.actor, actor_cfg.id)(
            self.critic,
            batch_size_goal=int(actor_cfg.get("batch_size_goal", batch_size_goal)),
            use_true_counts=True,
            random_tail=bool(actor_cfg.get("random_tail", False)),
            per_step_selection=bool(actor_cfg.get("per_step_selection", True)),
            goal_value_check=bool(actor_cfg.get("goal_value_check", True)),
            eps=actor_cfg.get(
                "eps",
                OmegaConf.create(
                    {
                        "id": "LinearDecay",
                        "init_value": eps_init,
                        "end_value": eps_end,
                        "steps": eps_steps,
                    }
                ),
            ),
            eps_goal=actor_cfg.get("eps_goal", OmegaConf.create({"id": "Constant", "value": 0.0})),
            seed=seed,
        )
        self.critic.visit_count = tabular_count(env)
        self.actor.goal_count = tabular_count(env)
        self.actor.goal_reached_count = tabular_count(env)

        self.replay_memory = src.replay_memory.ReplayMemory(
            min_size=self.learning_starts,
            max_size=self.buffer_size,
            rho=0.1,
        )
        self.replay_memory.init(
            obs=env.observation_space.sample(),
            act=env.action_space.sample(),
            rwd=np.asarray(0.0),
            term=np.asarray(False),
            trunc=np.asarray(False),
            next_obs=env.observation_space.sample(),
        )

    def reset(self, seed: int | None = None) -> None:
        self.actor.reset(seed)
        self.critic.reset(seed)
