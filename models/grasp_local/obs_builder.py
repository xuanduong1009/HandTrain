from __future__ import annotations

from typing import TYPE_CHECKING, Dict, Optional, Tuple

import numpy as np

from models.grasp_local.domain_randomization import (
    ObservationNoiseConfig,
    add_gaussian_noise,
    apply_depth_observation_noise,
    apply_rgb_observation_noise,
)

if TYPE_CHECKING:
    from models.grasp_local.runtime import PickAndLiftDemo


def _right_arm_joint_pos(demo: PickAndLiftDemo) -> np.ndarray:
    return np.asarray(
        [demo.data.qpos[qadr] for qadr in demo.right_arm_joint_qadrs],
        dtype=np.float32,
    )


def _right_arm_joint_vel(demo: PickAndLiftDemo) -> np.ndarray:
    return np.asarray(
        [demo.data.qvel[vadr] for vadr in demo.right_arm_dof_adrs],
        dtype=np.float32,
    )


def _right_hand_state(demo: PickAndLiftDemo) -> np.ndarray:
    values = [float(demo.data.ctrl[aid]) for aid in demo.right_hand_tendon_ids]
    if int(demo.right_thumb_abd_id) >= 0:
        values.append(float(demo.data.ctrl[demo.right_thumb_abd_id]))
    return np.asarray(values, dtype=np.float32)


def _contact_features(demo: PickAndLiftDemo) -> np.ndarray:
    hand_hits = float(np.clip(demo._hand_object_contact_hits() / 6.0, 0.0, 1.0))
    tip_hits = float(np.clip(demo._object_contact_hits(demo.right_direct_tip_geom_ids) / 4.0, 0.0, 1.0))
    palm_hits = float(np.clip(demo._direct_pick_palm_hits() / 3.0, 0.0, 1.0))
    tip_proximity = float(np.clip(1.0 - demo._direct_pick_tip_distance(distmax=0.08) / 0.08, 0.0, 1.0))
    palm_proximity = float(np.clip(1.0 - demo._direct_pick_palm_distance(distmax=0.08) / 0.08, 0.0, 1.0))
    return np.asarray([hand_hits, tip_hits, palm_hits, tip_proximity, palm_proximity], dtype=np.float32)


def _object_visible_scalar(demo: PickAndLiftDemo, vision: Dict[str, object]) -> float:
    hand = vision.get("hand", {})
    head = vision.get("head", {})
    return float(max(float(hand.get("visible", 0.0)), float(head.get("visible", 0.0))))


def _vision_source_stats(demo: PickAndLiftDemo) -> Dict[str, object]:
    try:
        vision = demo._camera_pick_gate()
        active = vision.get("active", {})
    except Exception:
        vision = {"hand": {}, "head": {}, "active": {}}
        active = {
            "source": "fallback_sim_state",
            "class_name": demo.cfg.object_name,
            "score": 0.0,
            "center_error": 1.0,
        }
    return {
        "vision": vision,
        "source": str(active.get("source", "")),
        "class_name": str(active.get("class_name", demo.cfg.object_name)),
        "score": float(active.get("score", 0.0)),
        "center_error": float(active.get("center_error", 1.0)),
        "visible": _object_visible_scalar(demo, vision) if vision.get("active") else 1.0,
    }


def _normalize_quat(quat: np.ndarray) -> np.ndarray:
    q = np.asarray(quat, dtype=np.float32).reshape(4)
    norm = float(np.linalg.norm(q))
    if norm > 1e-8:
        q = q / norm
    if q[0] < 0.0:
        q = -q
    return q.astype(np.float32)


def _state_one_hot(state_name: str) -> np.ndarray:
    states = (
        "observe_target",
        "direct_orient",
        "direct_pregrasp",
        "direct_descend",
        "direct_insert",
        "direct_close",
        "direct_lift",
        "direct_hold",
    )
    out = np.zeros(len(states), dtype=np.float32)
    if state_name in states:
        out[states.index(state_name)] = 1.0
    return out


def build_local_grasp_state(
    demo: PickAndLiftDemo,
    vision_stats: Optional[Dict[str, object]] = None,
    obs_noise: Optional[ObservationNoiseConfig] = None,
    rng: Optional[np.random.Generator] = None,
) -> np.ndarray:
    vision_stats = vision_stats or _vision_source_stats(demo)
    noise = obs_noise if obs_noise is not None else ObservationNoiseConfig(enabled=False)
    noise_rng = rng if rng is not None else np.random.default_rng()

    joint_pos = _right_arm_joint_pos(demo)
    joint_vel = _right_arm_joint_vel(demo)
    eef_pos = np.asarray(demo._get_right_ee_world_pos(), dtype=np.float32)
    eef_quat = np.asarray(demo.data.xquat[demo.grasp_body_id], dtype=np.float32)
    finger_qpos = _right_hand_state(demo)
    grasp_progress = np.asarray([float(demo.last_right_grip_cmd)], dtype=np.float32)
    object_visible = np.asarray([float(vision_stats["visible"])], dtype=np.float32)
    vision_score = np.asarray([float(vision_stats["score"])], dtype=np.float32)
    vision_center_error = np.asarray([float(vision_stats["center_error"])], dtype=np.float32)

    if noise.enabled:
        joint_pos = add_gaussian_noise(joint_pos, noise_rng, noise.joint_pos_std)
        joint_vel = add_gaussian_noise(joint_vel, noise_rng, noise.joint_vel_std)
        eef_pos = add_gaussian_noise(eef_pos, noise_rng, noise.eef_pos_std)
        eef_quat = add_gaussian_noise(eef_quat, noise_rng, noise.eef_quat_std)
        finger_qpos = add_gaussian_noise(finger_qpos, noise_rng, noise.finger_qpos_std)
        object_visible = np.clip(add_gaussian_noise(object_visible, noise_rng, noise.visibility_std), 0.0, 1.0)
        vision_score = np.clip(add_gaussian_noise(vision_score, noise_rng, noise.score_std), 0.0, 1.0)
        vision_center_error = np.clip(
            add_gaussian_noise(vision_center_error, noise_rng, noise.center_error_std),
            0.0,
            2.0,
        )
    eef_quat = _normalize_quat(eef_quat)
    return np.concatenate(
        [
            joint_pos,
            joint_vel,
            eef_pos,
            eef_quat,
            finger_qpos,
            grasp_progress,
            object_visible,
            vision_score,
            vision_center_error,
        ],
        axis=0,
    ).astype(np.float32)


def build_local_grasp_privileged_state(
    demo: PickAndLiftDemo,
    vision_stats: Optional[Dict[str, object]] = None,
) -> np.ndarray:
    vision_stats = vision_stats or _vision_source_stats(demo)
    object_pos = np.asarray(demo.data.xpos[demo.object_body_id], dtype=np.float32)
    object_quat = _normalize_quat(np.asarray(demo.data.xquat[demo.object_body_id], dtype=np.float32))
    object_linvel = np.asarray(demo.data.qvel[demo.object_vadr : demo.object_vadr + 3], dtype=np.float32)
    object_angvel = np.asarray(demo.data.qvel[demo.object_vadr + 3 : demo.object_vadr + 6], dtype=np.float32)
    contact_hits = np.asarray(
        [
            float(demo._hand_object_contact_hits()),
            float(demo._object_contact_hits(demo.right_direct_tip_geom_ids)),
            float(demo._direct_pick_palm_hits()),
        ],
        dtype=np.float32,
    )
    distances = np.asarray(
        [
            float(demo._min_hand_object_geom_distance(distmax=0.08)),
            float(demo._direct_pick_tip_distance(distmax=0.08)),
            float(demo._direct_pick_palm_distance(distmax=0.08)),
        ],
        dtype=np.float32,
    )
    return np.concatenate(
        [
            build_local_grasp_state(demo, vision_stats=vision_stats, obs_noise=ObservationNoiseConfig(enabled=False)),
            object_pos,
            object_quat,
            object_linvel,
            object_angvel,
            contact_hits,
            distances,
            _state_one_hot(str(demo.state)),
        ],
        axis=0,
    ).astype(np.float32)


def _resize_spatial_nearest(array: np.ndarray, image_size: Optional[Tuple[int, int]]) -> np.ndarray:
    arr = np.asarray(array)
    if image_size is None:
        return arr
    out_h = int(image_size[0])
    out_w = int(image_size[1])
    if out_h <= 0 or out_w <= 0:
        return arr
    if arr.ndim < 2:
        return arr
    in_h = int(arr.shape[0])
    in_w = int(arr.shape[1])
    if in_h == out_h and in_w == out_w:
        return arr
    y_idx = np.linspace(0, max(0, in_h - 1), out_h).round().astype(np.int32)
    x_idx = np.linspace(0, max(0, in_w - 1), out_w).round().astype(np.int32)
    return np.ascontiguousarray(arr[np.ix_(y_idx, x_idx)])


def build_local_grasp_observation(
    demo: PickAndLiftDemo,
    include_rgb: bool = True,
    include_depth: bool = False,
    include_oracle: bool = True,
    image_size: Optional[Tuple[int, int]] = None,
    obs_noise: Optional[ObservationNoiseConfig] = None,
    rng: Optional[np.random.Generator] = None,
) -> Dict[str, np.ndarray]:
    vision_stats = _vision_source_stats(demo)
    noise = obs_noise if obs_noise is not None else ObservationNoiseConfig(enabled=False)
    noise_rng = rng if rng is not None else np.random.default_rng()
    joint_pos = _right_arm_joint_pos(demo)
    joint_vel = _right_arm_joint_vel(demo)
    eef_pos = np.asarray(demo._get_right_ee_world_pos(), dtype=np.float32)
    eef_quat = _normalize_quat(np.asarray(demo.data.xquat[demo.grasp_body_id], dtype=np.float32))
    finger_qpos = _right_hand_state(demo)
    grasp_progress = np.asarray([float(demo.last_right_grip_cmd)], dtype=np.float32)
    object_visible = np.asarray([float(vision_stats["visible"])], dtype=np.float32)
    contact_features = _contact_features(demo)
    obs: Dict[str, np.ndarray] = {
        "joint_pos_right_arm": np.asarray(joint_pos, dtype=np.float32),
        "joint_vel_right_arm": np.asarray(joint_vel, dtype=np.float32),
        "eef_pos_world": np.asarray(eef_pos, dtype=np.float32),
        "eef_quat_world": np.asarray(eef_quat, dtype=np.float32),
        "finger_qpos": np.asarray(finger_qpos, dtype=np.float32),
        "grasp_progress": np.asarray(grasp_progress, dtype=np.float32),
        "object_visible": np.asarray(object_visible, dtype=np.float32),
        "contact_features": np.asarray(contact_features, dtype=np.float32),
        "state": build_local_grasp_state(demo, vision_stats=vision_stats, obs_noise=noise, rng=noise_rng),
        "privileged_state": build_local_grasp_privileged_state(demo, vision_stats=vision_stats),
    }
    if include_rgb:
        rgb_head = _resize_spatial_nearest(demo._camera_render_rgb(demo.guidance_camera_name), image_size)
        rgb_wrist = _resize_spatial_nearest(demo._camera_render_rgb(demo.hand_guidance_camera_name), image_size)
        rgb_head = apply_rgb_observation_noise(rgb_head, noise_rng, noise)
        rgb_wrist = apply_rgb_observation_noise(rgb_wrist, noise_rng, noise)
        obs["rgb_head"] = np.asarray(rgb_head, dtype=np.uint8)
        obs["rgb_wrist"] = np.asarray(rgb_wrist, dtype=np.uint8)
    if include_depth:
        depth_head = _resize_spatial_nearest(demo._camera_render_depth(demo.guidance_camera_name), image_size)
        depth_wrist = _resize_spatial_nearest(demo._camera_render_depth(demo.hand_guidance_camera_name), image_size)
        depth_head = apply_depth_observation_noise(depth_head, noise_rng, noise)
        depth_wrist = apply_depth_observation_noise(depth_wrist, noise_rng, noise)
        obs["depth_head"] = np.asarray(depth_head, dtype=np.float32)[..., None]
        obs["depth_wrist"] = np.asarray(depth_wrist, dtype=np.float32)[..., None]
    if include_oracle:
        obs["oracle_object_pos_world"] = np.asarray(demo.data.xpos[demo.object_body_id], dtype=np.float32)
        obs["oracle_object_quat_world"] = _normalize_quat(np.asarray(demo.data.xquat[demo.object_body_id], dtype=np.float32))
    return obs


def build_local_grasp_metadata(
    demo: PickAndLiftDemo,
    image_size: Optional[Tuple[int, int]] = None,
) -> Dict[str, object]:
    vision_stats = _vision_source_stats(demo)
    obs_height = int(image_size[0]) if image_size is not None else int(demo.guidance_camera_size[0])
    obs_width = int(image_size[1]) if image_size is not None else int(demo.guidance_camera_size[1])
    return {
        "object_name": str(demo.cfg.object_name),
        "pick_mode": str(demo.pick_mode),
        "vision_backend": str(demo.cfg.vision_backend),
        "vision_head_camera": str(demo.guidance_camera_name),
        "vision_hand_camera": str(demo.hand_guidance_camera_name),
        "vision_render_height": int(demo.guidance_camera_size[0]),
        "vision_render_width": int(demo.guidance_camera_size[1]),
        "observation_height": obs_height,
        "observation_width": obs_width,
        "state": str(demo.state),
        "table_name": str(demo.table_name),
        "table_top_z": float(demo.table_top_z),
        "vision_source": str(vision_stats["source"]),
        "vision_class": str(vision_stats["class_name"]),
        "vision_score": float(vision_stats["score"]),
        "vision_center_error": float(vision_stats["center_error"]),
        "state_dim": int(build_local_grasp_state(demo, vision_stats=vision_stats).shape[0]),
        "privileged_state_dim": int(build_local_grasp_privileged_state(demo, vision_stats=vision_stats).shape[0]),
    }
