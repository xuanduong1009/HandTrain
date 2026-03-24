from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass, field
from typing import Dict, Optional, Tuple

import mujoco
import numpy as np

from models.grasp_local.action_adapter import apply_local_grasp_action
from models.grasp_local.domain_randomization import (
    ObservationNoiseConfig,
    PhysicsRandomizationConfig,
    apply_physics_randomization,
)
from models.grasp_local.obs_builder import build_local_grasp_metadata, build_local_grasp_observation
from models.grasp_local.runtime import (
    DEFAULT_ONNX,
    DEFAULT_SCENE,
    REFERENCE_SCENE,
    PickAndLiftDemo,
    PickConfig,
)


@dataclass
class LocalTabletopEnvConfig:
    object_name: str = "can"
    object_names: Tuple[str, ...] = field(default_factory=tuple)
    scene: str = DEFAULT_SCENE
    onnx: str = DEFAULT_ONNX
    ref_scene: str = REFERENCE_SCENE
    pick_mode: str = "direct_pick"
    vision_backend: str = "segmentation"
    include_rgb: bool = True
    include_depth: bool = False
    include_oracle_obs: bool = False
    obs_height: int = 128
    obs_width: int = 128
    vision_render_height: int = 0
    vision_render_width: int = 0
    max_time: float = 12.0
    reset_phase: str = "start"
    warmstart_max_time: float = 1.5
    fast_reset: bool = True
    terminate_on_phase_regression: bool = False
    regression_grace_time: float = 0.25
    runtime_verbose: bool = True
    randomize_object: bool = True
    object_xy_jitter: float = 0.16
    object_yaw_jitter_deg: float = 180.0
    base_xy_jitter: float = 0.03
    reward_reach_weight: float = 0.05
    reward_fingertip_reach_weight: float = 0.08
    reward_palm_reach_weight: float = 0.10
    reward_contact_weight: float = 0.15
    reward_tip_contact_weight: float = 0.20
    reward_palm_contact_weight: float = 0.25
    reward_seated_weight: float = 0.75
    reward_attached_weight: float = 2.5
    reward_lift_weight: float = 5.0
    reward_hold_weight: float = 5.0
    reward_success_weight: float = 20.0
    reward_time_penalty: float = 0.01
    reward_regression_penalty: float = 2.0
    reward_timeout_penalty: float = 1.0
    physics_randomization: PhysicsRandomizationConfig = field(default_factory=PhysicsRandomizationConfig)
    obs_noise: ObservationNoiseConfig = field(default_factory=ObservationNoiseConfig)
    seed: int = 0


def _yaw_to_quat(yaw: float) -> np.ndarray:
    half = 0.5 * float(yaw)
    return np.array([math.cos(half), 0.0, 0.0, math.sin(half)], dtype=np.float64)


def _rotmat_to_rotvec(current_rot: np.ndarray, target_rot: np.ndarray) -> np.ndarray:
    rel = np.asarray(target_rot, dtype=np.float64) @ np.asarray(current_rot, dtype=np.float64).T
    trace = float(np.trace(rel))
    cos_theta = float(np.clip((trace - 1.0) * 0.5, -1.0, 1.0))
    theta = float(math.acos(cos_theta))
    if theta < 1e-8:
        return np.zeros(3, dtype=np.float32)
    axis = np.array(
        [
            rel[2, 1] - rel[1, 2],
            rel[0, 2] - rel[2, 0],
            rel[1, 0] - rel[0, 1],
        ],
        dtype=np.float64,
    )
    denom = 2.0 * math.sin(theta)
    if abs(denom) < 1e-8:
        return np.zeros(3, dtype=np.float32)
    axis = axis / denom
    return np.asarray(theta * axis, dtype=np.float32)


class LocalTabletopEnv:
    def __init__(self, cfg: LocalTabletopEnvConfig):
        self.cfg = cfg
        self.rng = np.random.default_rng(int(cfg.seed))
        self.demo: Optional[PickAndLiftDemo] = None
        self.episode_index = 0
        self.current_object_name = str(cfg.object_name)
        self._last_randomization_summary: Dict[str, object] = {"enabled": False}
        self._last_warmstart_info: Dict[str, object] = {"requested_phase": "start", "reached": True}
        self._episode_time_offset = 0.0
        self._build_demo()

    def _candidate_object_names(self) -> Tuple[str, ...]:
        names = [str(v).strip() for v in tuple(self.cfg.object_names or ()) if str(v).strip()]
        if not names:
            names = [str(self.cfg.object_name).strip()]
        return tuple(dict.fromkeys(names))

    def _select_episode_object_name(self) -> str:
        names = self._candidate_object_names()
        if len(names) == 1:
            return names[0]
        idx = int(self.rng.integers(0, len(names)))
        return str(names[idx])

    def _pick_cfg(self) -> PickConfig:
        vision_render_height = int(getattr(self.cfg, "vision_render_height", 0) or self.cfg.obs_height)
        vision_render_width = int(getattr(self.cfg, "vision_render_width", 0) or self.cfg.obs_width)
        vision_render_height = max(48, vision_render_height)
        vision_render_width = max(48, vision_render_width)
        return PickConfig(
            object_name=self.current_object_name,
            max_time=self.cfg.max_time,
            reach_time=2.0,
            grasp_time=2.4,
            lift_time=2.6,
            place_time=2.2,
            pick_mode=self.cfg.pick_mode,
            vision_backend=self.cfg.vision_backend,
            vision_render_height=vision_render_height,
            vision_render_width=vision_render_width,
            verbose=bool(self.cfg.runtime_verbose),
        )

    def _close_demo(self) -> None:
        if self.demo is None:
            return
        renderer = getattr(self.demo, "guidance_renderer", None)
        if renderer is not None:
            try:
                renderer.close()
            except Exception:
                pass
        self.demo = None

    def _build_demo(self) -> None:
        self._close_demo()
        self.demo = PickAndLiftDemo(
            self.cfg.scene,
            self.cfg.onnx,
            self.cfg.ref_scene,
            self._pick_cfg(),
            enable_env_contacts=True,
        )

    def _apply_domain_randomization(self) -> None:
        assert self.demo is not None
        self._last_randomization_summary = apply_physics_randomization(
            self.demo,
            self.rng,
            self.cfg.physics_randomization,
        )

    def close(self) -> None:
        self._close_demo()

    def _randomize_object_pose(self) -> None:
        assert self.demo is not None
        demo = self.demo
        if not self.cfg.randomize_object:
            return
        table_cx, table_cy, half_x, half_y = demo.table_regions[demo.table_name]
        margin_x = min(float(self.cfg.object_xy_jitter), max(0.06, float(half_x) - 0.10))
        margin_y = min(float(self.cfg.object_xy_jitter), max(0.06, float(half_y) - 0.10))
        obj_x = float(table_cx + self.rng.uniform(-margin_x, margin_x))
        obj_y = float(table_cy + self.rng.uniform(-margin_y, margin_y))
        obj_z = float(demo.object_home_pos[2])
        yaw = float(self.rng.uniform(-math.radians(self.cfg.object_yaw_jitter_deg), math.radians(self.cfg.object_yaw_jitter_deg)))
        quat = _yaw_to_quat(yaw)
        demo.data.qpos[demo.object_qadr : demo.object_qadr + 3] = np.array([obj_x, obj_y, obj_z], dtype=np.float64)
        demo.data.qpos[demo.object_qadr + 3 : demo.object_qadr + 7] = quat
        demo.data.qvel[demo.object_vadr : demo.object_vadr + 6] = 0.0
        mujoco.mj_forward(demo.model, demo.data)
        demo._snapshot_object_reference(reset_lift_metrics=True)

    def _place_base_in_local_start_pose(self) -> None:
        assert self.demo is not None
        demo = self.demo
        obj_pos = np.asarray(demo.data.xpos[demo.object_body_id], dtype=np.float64)
        base_target_xy, base_target_yaw, _, _, _, _ = demo._compute_direct_pick_base_target(obj_pos)
        jitter = self.rng.uniform(-self.cfg.base_xy_jitter, self.cfg.base_xy_jitter, size=2)
        demo.data.ctrl[:] = demo.runner.default_ctrl
        demo.data.qpos[0:2] = np.asarray(base_target_xy, dtype=np.float64) + np.asarray(jitter, dtype=np.float64)
        demo.data.qpos[3:7] = _yaw_to_quat(float(base_target_yaw))
        demo.data.qvel[0:6] = 0.0
        demo._set_right_arm_qpos(demo.raise_reach_pose)
        demo._apply_right_hand_grip(demo.cfg.direct_pick_pregrasp_grip)
        mujoco.mj_forward(demo.model, demo.data)
        demo._snapshot_object_reference(reset_lift_metrics=True)
        demo._set_state("observe_target" if demo.cfg.vision_backend != "sim_state" else "direct_orient")

    @staticmethod
    def _phase_rank(state: str) -> int:
        ranks = {
            "observe_target": 0,
            "direct_orient": 1,
            "direct_pregrasp": 2,
            "direct_descend": 3,
            "direct_insert": 4,
            "direct_close": 5,
            "direct_lift": 6,
            "direct_hold": 7,
        }
        return int(ranks.get(str(state), -1))

    def _warmstart_target_reached(self, target_phase: str) -> bool:
        assert self.demo is not None
        demo = self.demo
        target_phase = str(target_phase).strip().lower()
        if target_phase in ("", "start", "from_start"):
            return True
        state_rank = self._phase_rank(str(demo.state))
        contact_hits = int(demo._hand_object_contact_hits())
        tip_contact_hits = int(demo._object_contact_hits(demo.right_direct_tip_geom_ids))
        palm_contact_hits = int(demo._direct_pick_palm_hits())
        tip_min_dist = float(demo._direct_pick_tip_distance(distmax=0.08))
        palm_min_dist = float(demo._direct_pick_palm_distance(distmax=0.08))
        if target_phase == "direct_insert":
            return bool(
                state_rank >= 4
                and (
                    contact_hits > 0
                    or tip_contact_hits > 0
                    or palm_contact_hits > 0
                    or tip_min_dist < 0.040
                    or palm_min_dist < 0.040
                )
            )
        if target_phase == "direct_close":
            return bool(
                state_rank >= 5
                and (
                    contact_hits > 0
                    or tip_contact_hits > 0
                    or palm_contact_hits > 0
                    or tip_min_dist < 0.020
                    or palm_min_dist < 0.020
                )
            )
        if target_phase == "direct_lift":
            return bool(state_rank >= 6)
        return bool(state_rank >= self._phase_rank(target_phase))

    def _fast_reset_to_phase(self, target_phase: str) -> bool:
        assert self.demo is not None
        demo = self.demo
        target_phase = str(target_phase).strip().lower()
        if target_phase in ("", "start", "from_start"):
            return True
        if target_phase not in ("direct_orient", "direct_pregrasp", "direct_insert", "direct_close", "direct_lift"):
            return False

        obj_pos, obj_quat, _, valid = demo._get_object_pose_world()
        if not valid:
            obj_pos = np.asarray(demo.data.xpos[demo.object_body_id], dtype=np.float64)
            obj_quat = np.asarray(demo.data.xquat[demo.object_body_id], dtype=np.float64)
        (
            pregrasp_pos,
            pregrasp_rot,
            insert_pos,
            insert_rot,
            grasp_pos,
            grasp_rot,
            lift_pos,
            lift_rot,
            _,
        ) = demo._get_object_grasp_frame(obj_pos, obj_quat, demo.cfg.object_name)
        demo._refresh_direct_pick_pose_targets(
            pregrasp_pos,
            pregrasp_rot,
            insert_pos,
            insert_rot,
            grasp_pos,
            grasp_rot,
            lift_pos,
            lift_rot,
            force=True,
        )

        state_to_pose = {
            "direct_orient": (np.asarray(demo.direct_pregrasp_pose, dtype=np.float32), float(demo.cfg.direct_pick_pregrasp_grip)),
            "direct_pregrasp": (np.asarray(demo.direct_pregrasp_pose, dtype=np.float32), float(demo.cfg.direct_pick_pregrasp_grip)),
            "direct_insert": (np.asarray(demo.direct_insert_pose, dtype=np.float32), float(demo.cfg.direct_pick_insert_grip)),
            "direct_close": (np.asarray(demo.direct_grasp_pose, dtype=np.float32), 0.72),
            "direct_lift": (np.asarray(demo.direct_lift_pose, dtype=np.float32), 1.0),
        }
        target_pose, target_grip = state_to_pose[target_phase]

        demo.data.ctrl[:] = demo.runner.default_ctrl
        demo._apply_body_stand()
        demo._apply_left_arm_pose(demo.left_counter_pose)
        demo._set_right_arm_qpos(target_pose)
        demo._apply_right_arm_pose(target_pose)
        demo._apply_right_hand_grip(target_grip)

        if target_phase in ("direct_orient", "direct_pregrasp"):
            demo._set_grasp_contact_mode(False)
            demo._set_pregrasp_guard_mode("partial")
            demo._set_direct_insert_contact_gate(False, palm_only=False)
        elif target_phase == "direct_insert":
            demo._set_grasp_contact_mode(False)
            demo._set_pregrasp_guard_mode("full")
            demo._set_direct_insert_contact_gate(True, palm_only=False)
        else:
            demo._set_grasp_contact_mode(True)
            demo._set_pregrasp_guard_mode("full")
            demo._set_direct_insert_contact_gate(True, palm_only=False)

        demo._set_state(target_phase)
        demo.attached = False
        demo.attached_contact_loss_frames = 0
        demo.max_object_z = float(demo.data.xpos[demo.object_body_id][2])
        mujoco.mj_forward(demo.model, demo.data)
        for _ in range(4):
            demo._apply_body_stand()
            demo._apply_left_arm_pose(demo.left_counter_pose)
            demo._apply_right_arm_pose(target_pose)
            demo._apply_right_hand_grip(target_grip)
            mujoco.mj_step(demo.model, demo.data)
            demo._update_attachment_validity()
            demo.max_object_z = max(demo.max_object_z, float(demo.data.xpos[demo.object_body_id][2]))
        demo._snapshot_object_reference(reset_lift_metrics=True)
        self._episode_time_offset = float(demo.data.time)
        self._last_warmstart_info = {
            "requested_phase": target_phase,
            "reached": True,
            "final_state": str(demo.state),
            "warmstart_time": 0.0,
            "steps": 0,
            "fast_reset": True,
        }
        return True

    def _warmstart_to_reset_phase(self) -> None:
        assert self.demo is not None
        demo = self.demo
        requested_phase = str(self.cfg.reset_phase).strip().lower()
        if bool(self.cfg.fast_reset) and self._fast_reset_to_phase(requested_phase):
            return
        steps = 0
        reached = self._warmstart_target_reached(requested_phase)
        warmstart_start = float(demo.data.time)
        max_warmstart = max(0.0, float(self.cfg.warmstart_max_time))
        while not reached and (float(demo.data.time) - warmstart_start) < max_warmstart:
            done = bool(demo.step())
            steps += 1
            reached = self._warmstart_target_reached(requested_phase)
            if done:
                break
        self._episode_time_offset = float(demo.data.time)
        self._last_warmstart_info = {
            "requested_phase": requested_phase,
            "reached": bool(reached),
            "final_state": str(demo.state),
            "warmstart_time": float(demo.data.time - warmstart_start),
            "steps": int(steps),
        }

    def reset(self) -> Tuple[Dict[str, np.ndarray], Dict[str, object]]:
        self.episode_index += 1
        self.current_object_name = self._select_episode_object_name()
        self._build_demo()
        assert self.demo is not None
        self._randomize_object_pose()
        self._apply_domain_randomization()
        self._place_base_in_local_start_pose()
        self._warmstart_to_reset_phase()
        obs = build_local_grasp_observation(
            self.demo,
            include_rgb=self.cfg.include_rgb,
            include_depth=self.cfg.include_depth,
            include_oracle=self.cfg.include_oracle_obs,
            image_size=(int(self.cfg.obs_height), int(self.cfg.obs_width)),
            obs_noise=self.cfg.obs_noise,
            rng=self.rng,
        )
        info = self.metadata()
        info["episode_index"] = int(self.episode_index)
        return obs, info

    def metadata(self) -> Dict[str, object]:
        assert self.demo is not None
        meta = build_local_grasp_metadata(
            self.demo,
            image_size=(int(self.cfg.obs_height), int(self.cfg.obs_width)),
        )
        meta.update(
            {
                "scene": os.path.abspath(self.cfg.scene),
                "onnx": os.path.abspath(self.cfg.onnx),
                "ref_scene": os.path.abspath(self.cfg.ref_scene),
                "include_rgb": bool(self.cfg.include_rgb),
                "randomize_object": bool(self.cfg.randomize_object),
                "object_name_selected": str(self.current_object_name),
                "object_names": list(self._candidate_object_names()),
                "reset_phase": str(self.cfg.reset_phase),
                "warmstart_max_time": float(self.cfg.warmstart_max_time),
                "runtime_verbose": bool(self.cfg.runtime_verbose),
                "warmstart": dict(self._last_warmstart_info),
                "physics_randomization": {
                    "enabled": bool(self.cfg.physics_randomization.enabled),
                    "summary": dict(self._last_randomization_summary),
                },
                "obs_noise": {
                    "enabled": bool(self.cfg.obs_noise.enabled),
                    "brightness_range": [float(v) for v in self.cfg.obs_noise.brightness_range],
                    "contrast_range": [float(v) for v in self.cfg.obs_noise.contrast_range],
                    "rgb_gaussian_std": float(self.cfg.obs_noise.rgb_gaussian_std),
                    "depth_gaussian_std": float(self.cfg.obs_noise.depth_gaussian_std),
                },
                "seed": int(self.cfg.seed),
                "episode_index": int(self.episode_index),
            }
        )
        return meta

    def get_observation(self) -> Dict[str, np.ndarray]:
        assert self.demo is not None
        return build_local_grasp_observation(
            self.demo,
            include_rgb=self.cfg.include_rgb,
            include_depth=self.cfg.include_depth,
            include_oracle=self.cfg.include_oracle_obs,
            image_size=(int(self.cfg.obs_height), int(self.cfg.obs_width)),
            obs_noise=self.cfg.obs_noise,
            rng=self.rng,
        )

    def _teacher_target(self) -> Tuple[np.ndarray, np.ndarray, str]:
        assert self.demo is not None
        demo = self.demo
        obj_pos, obj_quat, _, valid = demo._get_object_pose_world()
        if not valid:
            obj_pos = np.asarray(demo.data.xpos[demo.object_body_id], dtype=np.float64)
            obj_quat = np.asarray(demo.data.xquat[demo.object_body_id], dtype=np.float64)
        (
            pregrasp_pos,
            pregrasp_rot,
            insert_pos,
            insert_rot,
            grasp_pos,
            grasp_rot,
            lift_pos,
            lift_rot,
            _,
        ) = demo._get_object_grasp_frame(obj_pos, obj_quat, demo.cfg.object_name)
        state = str(demo.state)
        if state in ("observe_target", "direct_orient", "direct_pregrasp"):
            return pregrasp_pos, pregrasp_rot, "pregrasp"
        if state in ("direct_descend", "direct_insert"):
            return insert_pos, insert_rot, "insert"
        if state in ("direct_close",):
            return grasp_pos, grasp_rot, "close"
        if state in ("direct_lift", "direct_hold"):
            return lift_pos, lift_rot, "lift"
        return pregrasp_pos, pregrasp_rot, "fallback"

    def get_teacher_action(self) -> Dict[str, np.ndarray]:
        assert self.demo is not None
        demo = self.demo
        target_pos, target_rot, _target_name = self._teacher_target()
        current_pos = np.asarray(demo._get_right_ee_world_pos(), dtype=np.float64)
        current_rot = np.asarray(demo.data.site_xmat[demo.grasp_site_id], dtype=np.float64).reshape(3, 3)
        delta_pos = np.asarray(target_pos - current_pos, dtype=np.float32)
        delta_pos = np.clip(delta_pos, -0.04, 0.04)
        delta_rot = _rotmat_to_rotvec(current_rot, np.asarray(target_rot, dtype=np.float64))
        delta_rot = np.clip(delta_rot, -0.25, 0.25)
        state = str(demo.state)
        if state in ("observe_target", "direct_orient", "direct_pregrasp"):
            nonthumb_cmd = float(demo.cfg.direct_pick_pregrasp_grip)
            thumb_cmd = 0.02
            thumb_abd_cmd = 0.02
        elif state == "direct_descend":
            nonthumb_cmd = float(demo.cfg.direct_pick_descend_grip)
            thumb_cmd = 0.06
            thumb_abd_cmd = 0.08
        elif state == "direct_insert":
            nonthumb_cmd = min(1.0, float(demo.cfg.direct_pick_insert_grip) + 0.10)
            thumb_cmd = min(1.0, float(demo.cfg.direct_pick_insert_grip) + 0.05)
            thumb_abd_cmd = 0.35
        elif state in ("direct_close", "direct_lift", "direct_hold"):
            nonthumb_cmd = 1.0
            thumb_cmd = 0.88
            thumb_abd_cmd = 0.74
        else:
            nonthumb_cmd = float(demo.last_right_grip_cmd)
            thumb_cmd = min(1.0, max(0.0, nonthumb_cmd - 0.10))
            thumb_abd_cmd = min(1.0, thumb_cmd)
        grip_cmd = float(max(nonthumb_cmd, thumb_cmd))
        return {
            "delta_eef_pos": delta_pos.astype(np.float32),
            "delta_eef_rot": delta_rot.astype(np.float32),
            "grasp_progress_cmd": np.asarray([grip_cmd], dtype=np.float32),
            "nonthumb_close_cmd": np.asarray([nonthumb_cmd], dtype=np.float32),
            "thumb_close_cmd": np.asarray([thumb_cmd], dtype=np.float32),
            "thumb_abd_cmd": np.asarray([thumb_abd_cmd], dtype=np.float32),
        }

    def _reward_terms(self) -> Dict[str, float]:
        assert self.demo is not None
        demo = self.demo
        min_hand_obj_dist = float(demo._min_hand_object_geom_distance(distmax=0.12))
        tip_min_dist = float(demo._direct_pick_tip_distance(distmax=0.12))
        palm_min_dist = float(demo._direct_pick_palm_distance(distmax=0.12))
        contact_hits = int(demo._hand_object_contact_hits())
        tip_contact_hits = int(demo._object_contact_hits(demo.right_direct_tip_geom_ids))
        palm_contact_hits = int(demo._direct_pick_palm_hits())
        palm_frame = demo._object_palm_frame_metrics()
        lift_delta = max(0.0, float(demo.data.xpos[demo.object_body_id][2]) - float(demo.object_start_z))
        reach = float(np.clip(1.0 - min_hand_obj_dist / 0.12, 0.0, 1.0))
        fingertip_reach = float(np.clip(1.0 - tip_min_dist / 0.08, 0.0, 1.0))
        palm_reach = float(np.clip(1.0 - palm_min_dist / 0.08, 0.0, 1.0))
        contact = float(np.clip(contact_hits / 6.0, 0.0, 1.0))
        tip_contact = float(np.clip(tip_contact_hits / 4.0, 0.0, 1.0))
        palm_contact = float(np.clip(palm_contact_hits / 3.0, 0.0, 1.0))
        seated = float(np.clip(float(palm_frame.get("seated", 0.0)), 0.0, 1.0))
        attached = 1.0 if demo.attached else 0.0
        lift_gate = max(seated, attached)
        lift = float(np.clip(lift_delta / 0.08, 0.0, 1.0)) * lift_gate
        hold = 1.0 if str(demo.state) == "direct_hold" else 0.0
        success = 1.0 if self.is_success() else 0.0
        return {
            "reach": float(self.cfg.reward_reach_weight) * reach,
            "fingertip_reach": float(self.cfg.reward_fingertip_reach_weight) * fingertip_reach,
            "palm_reach": float(self.cfg.reward_palm_reach_weight) * palm_reach,
            "contact": float(self.cfg.reward_contact_weight) * contact,
            "tip_contact": float(self.cfg.reward_tip_contact_weight) * tip_contact,
            "palm_contact": float(self.cfg.reward_palm_contact_weight) * palm_contact,
            "seated": float(self.cfg.reward_seated_weight) * seated,
            "attached_bonus": float(self.cfg.reward_attached_weight) * attached,
            "lift": float(self.cfg.reward_lift_weight) * lift,
            "hold": float(self.cfg.reward_hold_weight) * hold,
            "success_bonus": float(self.cfg.reward_success_weight) * success,
            "time_penalty": -float(self.cfg.reward_time_penalty),
        }

    def _reward(self) -> float:
        terms = self._reward_terms()
        return float(sum(terms.values()))

    def is_success(self) -> bool:
        assert self.demo is not None
        demo = self.demo
        lift_delta = float(demo.data.xpos[demo.object_body_id][2]) - float(demo.object_start_z)
        return bool((demo.state == "direct_hold" or demo.attached) and lift_delta > 0.04)

    def _phase_regressed(self, episode_time: float) -> bool:
        assert self.demo is not None
        if not bool(self.cfg.terminate_on_phase_regression):
            return False
        requested_phase = str(self.cfg.reset_phase)
        if requested_phase == "start":
            return False
        if float(episode_time) < float(self.cfg.regression_grace_time):
            return False
        requested_rank = self._phase_rank(requested_phase)
        current_rank = self._phase_rank(str(self.demo.state))
        return bool(current_rank < requested_rank)

    def step_teacher(self) -> Tuple[bool, Dict[str, object]]:
        assert self.demo is not None
        demo = self.demo
        done = bool(demo.step())
        palm_frame = demo._object_palm_frame_metrics()
        episode_time = float(demo.data.time - self._episode_time_offset)
        regressed = self._phase_regressed(episode_time)
        timeout = bool(episode_time >= float(self.cfg.max_time))
        reward_terms = self._reward_terms()
        if regressed:
            reward_terms["regression_penalty"] = -float(self.cfg.reward_regression_penalty)
        if timeout:
            reward_terms["timeout_penalty"] = -float(self.cfg.reward_timeout_penalty)
        info = self.metadata()
        info.update(
            {
                "sim_time": episode_time,
                "sim_time_total": float(demo.data.time),
                "reward": float(sum(reward_terms.values())),
                "success": bool(self.is_success()),
                "attached": bool(demo.attached),
                "max_object_z": float(demo.max_object_z),
                "object_z": float(demo.data.xpos[demo.object_body_id][2]),
                "state": str(demo.state),
                "state_elapsed": float(demo._state_elapsed()),
                "hand_obj_dist3": float(demo._grasp_site_dist3()),
                "grasp_site_xy_dist": float(demo._grasp_site_xy_dist()),
                "min_hand_obj_dist": float(demo._min_hand_object_geom_distance(distmax=0.08)),
                "tip_min_dist": float(demo._direct_pick_tip_distance(distmax=0.08)),
                "palm_min_dist": float(demo._direct_pick_palm_distance(distmax=0.08)),
                "contact_hits": int(demo._hand_object_contact_hits()),
                "tip_contact_hits": int(demo._object_contact_hits(demo.right_direct_tip_geom_ids)),
                "palm_contact_hits": int(demo._direct_pick_palm_hits()),
                "palm_seated": bool(float(palm_frame.get("seated", 0.0)) > 0.5),
                "regressed": bool(regressed),
                "reward_terms": {k: float(v) for k, v in reward_terms.items()},
            }
        )
        if timeout:
            done = True
            info["timeout"] = True
        if regressed:
            done = True
        return done, info

    def step_action(self, action: Dict[str, np.ndarray]) -> Tuple[bool, Dict[str, object]]:
        assert self.demo is not None
        demo = self.demo
        adapter_info = apply_local_grasp_action(demo, action)
        palm_frame = demo._object_palm_frame_metrics()
        episode_time = float(demo.data.time - self._episode_time_offset)
        regressed = self._phase_regressed(episode_time)
        timeout = bool(episode_time >= float(self.cfg.max_time))
        done = bool(self.is_success())
        reward_terms = self._reward_terms()
        if regressed:
            reward_terms["regression_penalty"] = -float(self.cfg.reward_regression_penalty)
        if timeout:
            reward_terms["timeout_penalty"] = -float(self.cfg.reward_timeout_penalty)
        info = self.metadata()
        info.update(
            {
                "sim_time": episode_time,
                "sim_time_total": float(demo.data.time),
                "reward": float(sum(reward_terms.values())),
                "success": bool(self.is_success()),
                "attached": bool(demo.attached),
                "max_object_z": float(demo.max_object_z),
                "object_z": float(demo.data.xpos[demo.object_body_id][2]),
                "state": str(demo.state),
                "state_elapsed": float(demo._state_elapsed()),
                "policy_state": str(adapter_info["policy_state"]),
                "grip_cmd": float(adapter_info["grip_cmd"]),
                "nonthumb_cmd": float(adapter_info.get("nonthumb_cmd", adapter_info["grip_cmd"])),
                "thumb_cmd": float(adapter_info.get("thumb_cmd", adapter_info["grip_cmd"])),
                "thumb_abd_cmd": float(adapter_info.get("thumb_abd_cmd", adapter_info["grip_cmd"])),
                "n_substeps": int(adapter_info.get("n_substeps", 1)),
                "hand_obj_dist3": float(demo._grasp_site_dist3()),
                "grasp_site_xy_dist": float(demo._grasp_site_xy_dist()),
                "min_hand_obj_dist": float(demo._min_hand_object_geom_distance(distmax=0.08)),
                "tip_min_dist": float(demo._direct_pick_tip_distance(distmax=0.08)),
                "palm_min_dist": float(demo._direct_pick_palm_distance(distmax=0.08)),
                "contact_hits": int(demo._hand_object_contact_hits()),
                "tip_contact_hits": int(demo._object_contact_hits(demo.right_direct_tip_geom_ids)),
                "palm_contact_hits": int(demo._direct_pick_palm_hits()),
                "palm_seated": bool(float(palm_frame.get("seated", 0.0)) > 0.5),
                "regressed": bool(regressed),
                "reward_terms": {k: float(v) for k, v in reward_terms.items()},
            }
        )
        if timeout:
            done = True
            info["timeout"] = True
        if regressed:
            done = True
        return done, info


def env_metadata_json(env: LocalTabletopEnv) -> str:
    return json.dumps(env.metadata(), ensure_ascii=True, sort_keys=True)
