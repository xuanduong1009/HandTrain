from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Dict, Tuple

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np
import torch

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.dirname(os.path.dirname(SCRIPT_DIR))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from models.grasp_local.domain_randomization import ObservationNoiseConfig, PhysicsRandomizationConfig
from models.grasp_local.env_local_tabletop import LocalTabletopEnv, LocalTabletopEnvConfig
from models.grasp_local.policy_runner import LocalGraspPolicyRunner


def load_config(path: str) -> Dict[str, object]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _physics_cfg(payload: Dict[str, object]) -> PhysicsRandomizationConfig:
    payload = dict(payload or {})
    return PhysicsRandomizationConfig(**payload)


def _obs_noise_cfg(payload: Dict[str, object]) -> ObservationNoiseConfig:
    payload = dict(payload or {})
    return ObservationNoiseConfig(**payload)


def build_env_cfg(payload: Dict[str, object]) -> LocalTabletopEnvConfig:
    data = dict(payload)
    physics_payload = data.pop("physics_randomization", {})
    obs_noise_payload = data.pop("obs_noise", {})
    return LocalTabletopEnvConfig(
        physics_randomization=_physics_cfg(physics_payload),
        obs_noise=_obs_noise_cfg(obs_noise_payload),
        **data,
    )


@torch.no_grad()
def evaluate_rollouts(
    checkpoint_path: str,
    episodes: int = 10,
    max_time: float = 0.0,
    object_name: str = "",
    vision_backend: str = "",
    reset_phase: str = "",
    warmstart_max_time: float = 0.0,
    device: str = "cpu",
    config_path: str = "",
) -> Dict[str, float]:
    runner = LocalGraspPolicyRunner(checkpoint_path, device=device)
    meta = runner.meta
    env_payload: Dict[str, object] = {}
    if config_path:
        cfg = load_config(config_path)
        env_payload = dict(cfg.get("env", {}))
    env_payload["include_rgb"] = bool(meta.get("rgb_keys", []))
    env_payload["include_depth"] = bool(meta.get("depth_keys", []))
    env_payload["include_oracle_obs"] = False
    env_payload["obs_height"] = int(meta.get("image_size", [128, 128])[0])
    env_payload["obs_width"] = int(meta.get("image_size", [128, 128])[1])
    env_payload["runtime_verbose"] = False
    if object_name:
        env_payload["object_name"] = object_name
    if vision_backend:
        env_payload["vision_backend"] = vision_backend
    if reset_phase:
        env_payload["reset_phase"] = reset_phase
    if warmstart_max_time > 0.0:
        env_payload["warmstart_max_time"] = warmstart_max_time
    if max_time > 0.0:
        env_payload["max_time"] = max_time
    env_cfg = build_env_cfg(env_payload)
    env = LocalTabletopEnv(env_cfg)
    success_count = 0
    hold_count = 0
    total_terminal_reward = 0.0
    total_return = 0.0
    total_length = 0.0
    try:
        for _ in range(int(episodes)):
            obs, _ = env.reset()
            runner.reset()
            done = False
            last_info: Dict[str, object] = {}
            ep_return = 0.0
            ep_len = 0
            while not done:
                action = runner.action_from_observation(obs)
                done, last_info = env.step_action(action)
                ep_return += float(last_info.get("reward", 0.0))
                ep_len += 1
                obs = env.get_observation()
            total_return += ep_return
            total_terminal_reward += float(last_info.get("reward", 0.0))
            total_length += float(ep_len)
            success = bool(last_info.get("success", False))
            success_count += int(success)
            hold_count += int(str(last_info.get("state", "")) == "direct_hold")
    finally:
        env.close()
    return {
        "episodes": float(episodes),
        "success_rate": float(success_count) / max(1, int(episodes)),
        "hold_rate": float(hold_count) / max(1, int(episodes)),
        "avg_return": total_return / max(1, int(episodes)),
        "avg_terminal_reward": total_terminal_reward / max(1, int(episodes)),
        "avg_episode_len": total_length / max(1, int(episodes)),
    }


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Evaluate a trained local grasp checkpoint on rollout episodes.")
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--config", default="")
    p.add_argument("--episodes", type=int, default=10)
    p.add_argument("--max-time", type=float, default=0.0)
    p.add_argument("--object", default="", choices=["", "can", "milk", "bread", "lemon"])
    p.add_argument("--vision-backend", default="")
    p.add_argument(
        "--reset-phase",
        default="",
        choices=["", "start", "direct_orient", "direct_pregrasp", "direct_insert", "direct_close", "direct_lift"],
    )
    p.add_argument("--warmstart-max-time", type=float, default=0.0)
    p.add_argument("--device", default="cpu")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    metrics = evaluate_rollouts(
        checkpoint_path=args.checkpoint,
        episodes=args.episodes,
        max_time=args.max_time,
        object_name=args.object,
        vision_backend=args.vision_backend,
        reset_phase=args.reset_phase,
        warmstart_max_time=args.warmstart_max_time,
        device=args.device,
        config_path=args.config,
    )
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
