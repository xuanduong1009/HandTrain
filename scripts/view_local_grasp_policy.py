from __future__ import annotations

import argparse
import json
import os
import sys
import time
from typing import Dict

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import mujoco
import mujoco.viewer
import numpy as np

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.dirname(SCRIPT_DIR)
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from models.grasp_local.eval_rollouts import build_env_cfg, load_config
from models.grasp_local.env_local_tabletop import LocalTabletopEnv
from models.grasp_local.policy_runner import LocalGraspPolicyRunner


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Visualize a local grasp checkpoint in the warm-start local tabletop env.")
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--config", default="configs/grasp/ppo_close_lift_lowdim.json")
    p.add_argument("--object", default="")
    p.add_argument("--vision-backend", default="")
    p.add_argument("--reset-phase", default="")
    p.add_argument("--warmstart-max-time", type=float, default=0.0)
    p.add_argument("--max-time", type=float, default=0.0)
    p.add_argument("--device", default="cpu")
    p.add_argument("--episodes", type=int, default=1)
    p.add_argument("--camera", default="", help="Fixed MuJoCo camera name to use in the viewer.")
    p.add_argument("--print-obs", action="store_true", help="Print compact rollout info at the end of each episode.")
    return p.parse_args()


def set_viewer_camera(viewer: object, model: mujoco.MjModel, camera_name: str) -> None:
    if not camera_name:
        return
    cam_id = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, camera_name))
    if cam_id < 0:
        available = []
        for idx in range(model.ncam):
            name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_CAMERA, idx)
            if name:
                available.append(name)
        raise KeyError(f"Unknown camera '{camera_name}'. Available cameras: {', '.join(available)}")
    viewer.cam.type = mujoco.mjtCamera.mjCAMERA_FIXED
    viewer.cam.fixedcamid = cam_id


def build_env_from_args(args: argparse.Namespace, runner_meta: Dict[str, object]) -> LocalTabletopEnv:
    cfg = load_config(args.config)
    env_payload = dict(cfg.get("env", {}))
    env_payload["include_rgb"] = bool(runner_meta.get("rgb_keys", []))
    env_payload["include_depth"] = bool(runner_meta.get("depth_keys", []))
    env_payload["include_oracle_obs"] = False
    env_payload["obs_height"] = int(runner_meta.get("image_size", [128, 128])[0])
    env_payload["obs_width"] = int(runner_meta.get("image_size", [128, 128])[1])
    env_payload["runtime_verbose"] = False
    if args.object:
        env_payload["object_name"] = args.object
    if args.vision_backend:
        env_payload["vision_backend"] = args.vision_backend
    if args.reset_phase:
        env_payload["reset_phase"] = args.reset_phase
    if args.warmstart_max_time > 0.0:
        env_payload["warmstart_max_time"] = float(args.warmstart_max_time)
    if args.max_time > 0.0:
        env_payload["max_time"] = float(args.max_time)
    env_cfg = build_env_cfg(env_payload)
    return LocalTabletopEnv(env_cfg)


def main() -> None:
    args = parse_args()
    runner = LocalGraspPolicyRunner(args.checkpoint, device=args.device)
    env = build_env_from_args(args, runner.meta)
    try:
        obs, info = env.reset()
        demo = env.demo
        assert demo is not None
        episode_idx = 1
        ep_return = 0.0
        ep_len = 0
        with mujoco.viewer.launch_passive(demo.model, demo.data) as viewer:
            set_viewer_camera(viewer, demo.model, args.camera)
            last_wall = time.time()
            while viewer.is_running() and episode_idx <= int(args.episodes):
                action = runner.action_from_observation(obs)
                done, step_info = env.step_action(action)
                ep_return += float(step_info.get("reward", 0.0))
                ep_len += 1
                viewer.sync()
                dt = float(demo.model.opt.timestep)
                elapsed = time.time() - last_wall
                if elapsed < dt:
                    time.sleep(dt - elapsed)
                last_wall = time.time()
                if done:
                    if args.print_obs:
                        payload = {
                            "episode": episode_idx,
                            "state": step_info.get("state", ""),
                            "success": bool(step_info.get("success", False)),
                            "attached": bool(step_info.get("attached", False)),
                            "reward": ep_return,
                            "len": ep_len,
                            "object_z": float(step_info.get("object_z", 0.0)),
                            "max_object_z": float(step_info.get("max_object_z", 0.0)),
                            "contact_hits": int(step_info.get("contact_hits", 0)),
                            "tip_contact_hits": int(step_info.get("tip_contact_hits", 0)),
                            "palm_contact_hits": int(step_info.get("palm_contact_hits", 0)),
                            "regressed": bool(step_info.get("regressed", False)),
                            "timeout": bool(step_info.get("timeout", False)),
                        }
                        print(json.dumps(payload, ensure_ascii=True))
                    episode_idx += 1
                    if episode_idx > int(args.episodes):
                        break
                    runner.reset()
                    obs, info = env.reset()
                    ep_return = 0.0
                    ep_len = 0
                    demo = env.demo
                    assert demo is not None
                    last_wall = time.time()
                    continue
                obs = env.get_observation()
    finally:
        env.close()


if __name__ == "__main__":
    main()
