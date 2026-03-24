from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Sequence, Tuple

import numpy as np
import torch
from torch import nn
from torch.distributions import Normal


LEGACY_ACTION_DIM = 7
DEXTEROUS_ACTION_DIM = 9
ACTION_DIM = LEGACY_ACTION_DIM
POS_DELTA_LIMIT = 0.04
ROT_DELTA_LIMIT = 0.25
TANH_EPS = 1e-6


def _activation(name: str) -> nn.Module:
    key = str(name).strip().lower()
    if key == "relu":
        return nn.ReLU()
    if key == "elu":
        return nn.ELU()
    return nn.Tanh()


def _build_mlp(input_dim: int, hidden_dims: Sequence[int], output_dim: int, activation: str = "tanh") -> nn.Sequential:
    layers = []
    prev_dim = int(input_dim)
    act_name = str(activation)
    for hidden_dim in hidden_dims:
        layers.append(nn.Linear(prev_dim, int(hidden_dim)))
        layers.append(_activation(act_name))
        prev_dim = int(hidden_dim)
    layers.append(nn.Linear(prev_dim, int(output_dim)))
    return nn.Sequential(*layers)


def _atanh_clipped(x: torch.Tensor) -> torch.Tensor:
    x = torch.clamp(x, -1.0 + TANH_EPS, 1.0 - TANH_EPS)
    return 0.5 * (torch.log1p(x) - torch.log1p(-x))


def normalized_action_to_env_action(action: np.ndarray) -> dict:
    arr = np.asarray(action, dtype=np.float32).reshape(-1)
    if arr.shape[0] not in (LEGACY_ACTION_DIM, DEXTEROUS_ACTION_DIM):
        raise ValueError(
            f"Unsupported local grasp action dimension {arr.shape[0]}. "
            f"Expected {LEGACY_ACTION_DIM} or {DEXTEROUS_ACTION_DIM}."
        )
    arr = np.clip(arr, -1.0, 1.0)
    payload = {
        "delta_eef_pos": np.asarray(arr[:3] * POS_DELTA_LIMIT, dtype=np.float32),
        "delta_eef_rot": np.asarray(arr[3:6] * ROT_DELTA_LIMIT, dtype=np.float32),
    }
    if arr.shape[0] == LEGACY_ACTION_DIM:
        grasp_progress = float((arr[6] + 1.0) * 0.5)
        payload["grasp_progress_cmd"] = np.asarray([grasp_progress], dtype=np.float32)
        return payload

    nonthumb_close = float((arr[6] + 1.0) * 0.5)
    thumb_close = float((arr[7] + 1.0) * 0.5)
    thumb_abd = float((arr[8] + 1.0) * 0.5)
    payload.update(
        {
            "nonthumb_close_cmd": np.asarray([nonthumb_close], dtype=np.float32),
            "thumb_close_cmd": np.asarray([thumb_close], dtype=np.float32),
            "thumb_abd_cmd": np.asarray([thumb_abd], dtype=np.float32),
            "grasp_progress_cmd": np.asarray([max(nonthumb_close, thumb_close)], dtype=np.float32),
        }
    )
    return payload


def env_action_to_normalized(action: dict) -> np.ndarray:
    pos = np.asarray(action["delta_eef_pos"], dtype=np.float32).reshape(3) / POS_DELTA_LIMIT
    rot = np.asarray(action["delta_eef_rot"], dtype=np.float32).reshape(3) / ROT_DELTA_LIMIT
    if "nonthumb_close_cmd" in action or "thumb_close_cmd" in action or "thumb_abd_cmd" in action:
        nonthumb = np.asarray(action.get("nonthumb_close_cmd", action.get("grasp_progress_cmd", [0.0])), dtype=np.float32).reshape(1)
        thumb = np.asarray(action.get("thumb_close_cmd", action.get("grasp_progress_cmd", [0.0])), dtype=np.float32).reshape(1)
        thumb_abd = np.asarray(action.get("thumb_abd_cmd", thumb), dtype=np.float32).reshape(1)
        hand_norm = 2.0 * np.concatenate([nonthumb, thumb, thumb_abd], axis=0) - 1.0
        return np.clip(np.concatenate([pos, rot, hand_norm], axis=0), -1.0, 1.0).astype(np.float32)
    grip = np.asarray(action["grasp_progress_cmd"], dtype=np.float32).reshape(1)
    grip_norm = 2.0 * grip - 1.0
    return np.clip(np.concatenate([pos, rot, grip_norm], axis=0), -1.0, 1.0).astype(np.float32)


@dataclass(frozen=True)
class LocalGraspPPOConfig:
    actor_obs_dim: int
    critic_obs_dim: int
    action_dim: int = ACTION_DIM
    actor_hidden_dims: Tuple[int, ...] = (256, 256)
    critic_hidden_dims: Tuple[int, ...] = (256, 256)
    activation: str = "tanh"
    init_log_std: float = -1.0


class ConvEncoder(nn.Module):
    def __init__(self, in_channels: int, feature_dim: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=5, stride=2, padding=2),
            nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(64, 96, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(96, 128, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((1, 1)),
        )
        self.head = nn.Linear(128, feature_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.net(x).flatten(1))


@dataclass(frozen=True)
class LocalGraspVisionPPOConfig:
    actor_low_dim_dim: int
    critic_obs_dim: int
    rgb_keys: Tuple[str, ...] = ()
    depth_keys: Tuple[str, ...] = ()
    action_dim: int = ACTION_DIM
    cnn_feature_dim: int = 128
    actor_hidden_dims: Tuple[int, ...] = (256, 256)
    critic_hidden_dims: Tuple[int, ...] = (256, 256)
    activation: str = "tanh"
    init_log_std: float = -1.0


class LocalGraspPPOPolicy(nn.Module):
    def __init__(self, cfg: LocalGraspPPOConfig):
        super().__init__()
        self.cfg = cfg
        self.actor = _build_mlp(cfg.actor_obs_dim, cfg.actor_hidden_dims, cfg.action_dim, activation=cfg.activation)
        self.critic = _build_mlp(cfg.critic_obs_dim, cfg.critic_hidden_dims, 1, activation=cfg.activation)
        self.log_std = nn.Parameter(torch.full((cfg.action_dim,), float(cfg.init_log_std), dtype=torch.float32))

    def actor_mean(self, actor_obs: torch.Tensor) -> torch.Tensor:
        return self.actor(actor_obs)

    def value(self, critic_obs: torch.Tensor) -> torch.Tensor:
        return self.critic(critic_obs).squeeze(-1)

    def deterministic_action(self, actor_obs: torch.Tensor) -> torch.Tensor:
        return torch.tanh(self.actor_mean(actor_obs))

    def _distribution(self, actor_obs: torch.Tensor) -> Tuple[Normal, torch.Tensor]:
        mean = self.actor_mean(actor_obs)
        std = torch.exp(self.log_std).expand_as(mean)
        return Normal(mean, std), mean

    def sample_action(
        self,
        actor_obs: torch.Tensor,
        critic_obs: torch.Tensor,
        deterministic: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        dist, mean = self._distribution(actor_obs)
        pre_tanh = mean if deterministic else dist.rsample()
        action = torch.tanh(pre_tanh)
        log_prob = self._log_prob_from_pre_tanh(dist, action, pre_tanh)
        value = self.value(critic_obs)
        return action, log_prob, value

    def evaluate_actions(
        self,
        actor_obs: torch.Tensor,
        critic_obs: torch.Tensor,
        actions: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        dist, _ = self._distribution(actor_obs)
        pre_tanh = _atanh_clipped(actions)
        log_prob = self._log_prob_from_pre_tanh(dist, actions, pre_tanh)
        entropy = dist.entropy().sum(dim=-1)
        value = self.value(critic_obs)
        return log_prob, entropy, value

    @staticmethod
    def _log_prob_from_pre_tanh(dist: Normal, action: torch.Tensor, pre_tanh: torch.Tensor) -> torch.Tensor:
        gaussian_log_prob = dist.log_prob(pre_tanh).sum(dim=-1)
        correction = torch.log(torch.clamp(1.0 - action.pow(2), min=TANH_EPS)).sum(dim=-1)
        return gaussian_log_prob - correction


class LocalGraspVisionPPOPolicy(nn.Module):
    def __init__(self, cfg: LocalGraspVisionPPOConfig):
        super().__init__()
        self.cfg = cfg
        self.rgb_keys = tuple(cfg.rgb_keys)
        self.depth_keys = tuple(cfg.depth_keys)
        self.rgb_encoders = nn.ModuleDict({key: ConvEncoder(3, cfg.cnn_feature_dim) for key in self.rgb_keys})
        self.depth_encoders = nn.ModuleDict({key: ConvEncoder(1, cfg.cnn_feature_dim) for key in self.depth_keys})
        actor_input_dim = int(cfg.actor_low_dim_dim) + int(cfg.cnn_feature_dim) * (
            len(self.rgb_keys) + len(self.depth_keys)
        )
        self.actor = _build_mlp(actor_input_dim, cfg.actor_hidden_dims, cfg.action_dim, activation=cfg.activation)
        self.critic = _build_mlp(cfg.critic_obs_dim, cfg.critic_hidden_dims, 1, activation=cfg.activation)
        self.log_std = nn.Parameter(torch.full((cfg.action_dim,), float(cfg.init_log_std), dtype=torch.float32))

    def _encode_actor_obs(self, actor_obs: Dict[str, torch.Tensor]) -> torch.Tensor:
        parts = []
        low_dim = actor_obs.get("low_dim")
        if low_dim is not None:
            parts.append(low_dim)
        for key, encoder in self.rgb_encoders.items():
            parts.append(encoder(actor_obs[key]))
        for key, encoder in self.depth_encoders.items():
            parts.append(encoder(actor_obs[key]))
        if not parts:
            raise ValueError("Vision PPO actor received no observation inputs.")
        return torch.cat(parts, dim=-1)

    def actor_mean(self, actor_obs: Dict[str, torch.Tensor]) -> torch.Tensor:
        return self.actor(self._encode_actor_obs(actor_obs))

    def value(self, critic_obs: torch.Tensor) -> torch.Tensor:
        return self.critic(critic_obs).squeeze(-1)

    def deterministic_action(self, actor_obs: Dict[str, torch.Tensor]) -> torch.Tensor:
        return torch.tanh(self.actor_mean(actor_obs))

    def _distribution(self, actor_obs: Dict[str, torch.Tensor]) -> Tuple[Normal, torch.Tensor]:
        mean = self.actor_mean(actor_obs)
        std = torch.exp(self.log_std).expand_as(mean)
        return Normal(mean, std), mean

    def sample_action(
        self,
        actor_obs: Dict[str, torch.Tensor],
        critic_obs: torch.Tensor,
        deterministic: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        dist, mean = self._distribution(actor_obs)
        pre_tanh = mean if deterministic else dist.rsample()
        action = torch.tanh(pre_tanh)
        log_prob = self._log_prob_from_pre_tanh(dist, action, pre_tanh)
        value = self.value(critic_obs)
        return action, log_prob, value

    def evaluate_actions(
        self,
        actor_obs: Dict[str, torch.Tensor],
        critic_obs: torch.Tensor,
        actions: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        dist, _ = self._distribution(actor_obs)
        pre_tanh = _atanh_clipped(actions)
        log_prob = self._log_prob_from_pre_tanh(dist, actions, pre_tanh)
        entropy = dist.entropy().sum(dim=-1)
        value = self.value(critic_obs)
        return log_prob, entropy, value

    @staticmethod
    def _log_prob_from_pre_tanh(dist: Normal, action: torch.Tensor, pre_tanh: torch.Tensor) -> torch.Tensor:
        gaussian_log_prob = dist.log_prob(pre_tanh).sum(dim=-1)
        correction = torch.log(torch.clamp(1.0 - action.pow(2), min=TANH_EPS)).sum(dim=-1)
        return gaussian_log_prob - correction
