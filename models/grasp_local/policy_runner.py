from __future__ import annotations

from typing import Dict

import numpy as np
import torch

from models.grasp_local.obs_builder import build_local_grasp_observation
from models.grasp_local.ppo_obs import build_actor_obs_input
from models.grasp_local.ppo_policy import (
    LocalGraspPPOConfig,
    LocalGraspPPOPolicy,
    LocalGraspVisionPPOConfig,
    LocalGraspVisionPPOPolicy,
    normalized_action_to_env_action,
)


class LocalGraspPolicyRunner:
    def __init__(self, checkpoint_path: str, device: str = "cpu"):
        if str(device).startswith("cuda") and not torch.cuda.is_available():
            print(f"[WARN] Requested device '{device}' but CUDA is unavailable; loading grasp policy on CPU.")
            device = "cpu"
        checkpoint = torch.load(checkpoint_path, map_location=device)
        self.meta: Dict[str, object] = checkpoint["meta"]
        self.device = torch.device(device)
        self.policy_type = str(self.meta.get("policy_type", "ppo_tanh_gaussian"))
        self.image_size = tuple(int(v) for v in self.meta.get("image_size", [128, 128]))
        self.include_depth = bool(self.meta.get("depth_keys", []))
        if self.policy_type == "ppo_tanh_gaussian":
            cfg = LocalGraspPPOConfig(
                actor_obs_dim=int(self.meta["actor_obs_dim"]),
                critic_obs_dim=int(self.meta["critic_obs_dim"]),
                action_dim=int(self.meta.get("action_dim", 7)),
                actor_hidden_dims=tuple(int(v) for v in self.meta["actor_hidden_dims"]),
                critic_hidden_dims=tuple(int(v) for v in self.meta["critic_hidden_dims"]),
                activation=str(self.meta.get("activation", "tanh")),
                init_log_std=float(self.meta.get("init_log_std", -1.0)),
            )
            self.model = LocalGraspPPOPolicy(cfg)
        elif self.policy_type == "ppo_tanh_gaussian_vision":
            cfg = LocalGraspVisionPPOConfig(
                actor_low_dim_dim=int(self.meta.get("actor_low_dim_dim", 0)),
                critic_obs_dim=int(self.meta["critic_obs_dim"]),
                rgb_keys=tuple(self.meta.get("rgb_keys", [])),
                depth_keys=tuple(self.meta.get("depth_keys", [])),
                action_dim=int(self.meta.get("action_dim", 7)),
                cnn_feature_dim=int(self.meta.get("cnn_feature_dim", 128)),
                actor_hidden_dims=tuple(int(v) for v in self.meta["actor_hidden_dims"]),
                critic_hidden_dims=tuple(int(v) for v in self.meta["critic_hidden_dims"]),
                activation=str(self.meta.get("activation", "tanh")),
                init_log_std=float(self.meta.get("init_log_std", -1.0)),
            )
            self.model = LocalGraspVisionPPOPolicy(cfg)
        else:
            raise ValueError(f"Unsupported checkpoint policy_type: {self.policy_type}")
        self.model.load_state_dict(checkpoint["model"])
        self.model.to(self.device)
        self.model.eval()

    def reset(self) -> None:
        return None

    @torch.no_grad()
    def action_from_observation(self, obs: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
        if self.policy_type == "ppo_tanh_gaussian":
            actor_key = str(self.meta.get("actor_obs_key", "state"))
            actor_obs = torch.from_numpy(np.asarray(obs[actor_key], dtype=np.float32)).reshape(1, -1).to(self.device)
            action = self.model.deterministic_action(actor_obs)
            return normalized_action_to_env_action(action.squeeze(0).detach().cpu().numpy())
        if self.policy_type == "ppo_tanh_gaussian_vision":
            actor_obs = build_actor_obs_input(
                obs,
                policy_kind="vision",
                actor_obs_key="",
                actor_low_dim_keys=tuple(self.meta.get("actor_low_dim_keys", [])),
                actor_rgb_keys=tuple(self.meta.get("rgb_keys", [])),
                actor_depth_keys=tuple(self.meta.get("depth_keys", [])),
                device=self.device,
            )
            action = self.model.deterministic_action(actor_obs)
            return normalized_action_to_env_action(action.squeeze(0).detach().cpu().numpy())
        raise ValueError(f"Unsupported checkpoint policy_type: {self.policy_type}")

    @torch.no_grad()
    def action_from_demo(self, demo) -> Dict[str, np.ndarray]:
        obs = build_local_grasp_observation(
            demo,
            include_rgb=bool(self.meta.get("rgb_keys", [])),
            include_depth=self.include_depth,
            include_oracle=False,
            image_size=self.image_size,
        )
        return self.action_from_observation(obs)
