from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple

import mujoco
import numpy as np


def _clamp_range(values: Tuple[float, float]) -> Tuple[float, float]:
    lo = float(values[0])
    hi = float(values[1])
    return (min(lo, hi), max(lo, hi))


@dataclass
class PhysicsRandomizationConfig:
    enabled: bool = False
    fingertip_friction_range: Tuple[float, float] = (0.50, 1.00)
    object_friction_scale_range: Tuple[float, float] = (0.85, 1.15)
    object_mass_scale_range: Tuple[float, float] = (0.85, 1.15)
    object_com_offset_range: float = 0.004
    right_dof_friction_scale_range: Tuple[float, float] = (0.70, 1.60)
    right_dof_armature_scale_range: Tuple[float, float] = (0.95, 1.10)
    right_dof_damping_scale_range: Tuple[float, float] = (0.80, 1.20)
    actuator_gain_scale_range: Tuple[float, float] = (0.90, 1.15)


@dataclass
class ObservationNoiseConfig:
    enabled: bool = False
    brightness_range: Tuple[float, float] = (0.90, 1.10)
    contrast_range: Tuple[float, float] = (0.90, 1.10)
    rgb_gaussian_std: float = 4.0
    rgb_cutout_prob: float = 0.15
    rgb_cutout_size_ratio_range: Tuple[float, float] = (0.08, 0.22)
    depth_gaussian_std: float = 0.01
    depth_dropout_prob: float = 0.01
    joint_pos_std: float = 0.01
    joint_vel_std: float = 0.03
    eef_pos_std: float = 0.003
    eef_quat_std: float = 0.01
    finger_qpos_std: float = 0.01
    visibility_std: float = 0.02
    score_std: float = 0.03
    center_error_std: float = 0.03


def _uniform(rng: np.random.Generator, values: Tuple[float, float], size=None):
    lo, hi = _clamp_range(values)
    return rng.uniform(lo, hi, size=size)


def _collect_right_dof_ids(demo) -> List[int]:
    model = demo.model
    dof_ids = set()
    for joint_id in range(int(model.njnt)):
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, joint_id) or ""
        if not name.startswith("right_"):
            continue
        dof_adr = int(model.jnt_dofadr[joint_id])
        if dof_adr < 0:
            continue
        joint_type = int(model.jnt_type[joint_id])
        if joint_type in (int(mujoco.mjtJoint.mjJNT_HINGE), int(mujoco.mjtJoint.mjJNT_SLIDE)):
            dof_count = 1
        elif joint_type == int(mujoco.mjtJoint.mjJNT_BALL):
            dof_count = 3
        elif joint_type == int(mujoco.mjtJoint.mjJNT_FREE):
            dof_count = 6
        else:
            dof_count = 1
        for offset in range(dof_count):
            idx = dof_adr + offset
            if 0 <= idx < int(model.nv):
                dof_ids.add(idx)
    return sorted(dof_ids)


def apply_physics_randomization(demo, rng: np.random.Generator, cfg: PhysicsRandomizationConfig) -> Dict[str, object]:
    if not cfg.enabled:
        return {"enabled": False}

    model = demo.model
    summary: Dict[str, object] = {"enabled": True}

    fingertip_geom_ids = sorted(set(int(gid) for gid in demo.right_direct_tip_geom_ids))
    if fingertip_geom_ids:
        fingertip_friction = float(_uniform(rng, cfg.fingertip_friction_range))
        for gid in fingertip_geom_ids:
            model.geom_friction[gid, 0] = fingertip_friction
        summary["fingertip_friction"] = fingertip_friction

    object_friction_scale = float(_uniform(rng, cfg.object_friction_scale_range))
    for gid in demo.object_geom_ids:
        model.geom_friction[gid, :] = np.asarray(model.geom_friction[gid, :], dtype=np.float64) * object_friction_scale
    summary["object_friction_scale"] = object_friction_scale

    object_mass_scale = float(_uniform(rng, cfg.object_mass_scale_range))
    model.body_mass[demo.object_body_id] = float(model.body_mass[demo.object_body_id]) * object_mass_scale
    model.body_inertia[demo.object_body_id, :] = (
        np.asarray(model.body_inertia[demo.object_body_id, :], dtype=np.float64) * object_mass_scale
    )
    summary["object_mass_scale"] = object_mass_scale

    com_range = float(max(0.0, cfg.object_com_offset_range))
    if com_range > 0.0:
        com_offset = np.asarray(rng.uniform(-com_range, com_range, size=3), dtype=np.float64)
        model.body_ipos[demo.object_body_id, :] = (
            np.asarray(model.body_ipos[demo.object_body_id, :], dtype=np.float64) + com_offset
        )
        summary["object_com_offset"] = com_offset.astype(np.float32).tolist()

    right_dof_ids = _collect_right_dof_ids(demo)
    if right_dof_ids:
        friction_scales = _uniform(rng, cfg.right_dof_friction_scale_range, size=len(right_dof_ids))
        armature_scales = _uniform(rng, cfg.right_dof_armature_scale_range, size=len(right_dof_ids))
        damping_scales = _uniform(rng, cfg.right_dof_damping_scale_range, size=len(right_dof_ids))
        model.dof_frictionloss[right_dof_ids] = (
            np.asarray(model.dof_frictionloss[right_dof_ids], dtype=np.float64) * np.asarray(friction_scales, dtype=np.float64)
        )
        model.dof_armature[right_dof_ids] = (
            np.asarray(model.dof_armature[right_dof_ids], dtype=np.float64) * np.asarray(armature_scales, dtype=np.float64)
        )
        model.dof_damping[right_dof_ids] = (
            np.asarray(model.dof_damping[right_dof_ids], dtype=np.float64) * np.asarray(damping_scales, dtype=np.float64)
        )
        summary["right_dof_friction_scale_mean"] = float(np.mean(friction_scales))
        summary["right_dof_armature_scale_mean"] = float(np.mean(armature_scales))
        summary["right_dof_damping_scale_mean"] = float(np.mean(damping_scales))

    actuator_ids = sorted(
        set(int(aid) for aid in (list(demo.right_arm_ids) + list(demo.right_hand_tendon_ids) + ([demo.right_thumb_abd_id] if int(demo.right_thumb_abd_id) >= 0 else [])) if int(aid) >= 0)
    )
    if actuator_ids:
        gain_scales = _uniform(rng, cfg.actuator_gain_scale_range, size=len(actuator_ids))
        for aid, scale in zip(actuator_ids, gain_scales):
            model.actuator_gainprm[aid, 0] = float(model.actuator_gainprm[aid, 0]) * float(scale)
            if model.actuator_biasprm.shape[1] > 1:
                model.actuator_biasprm[aid, 1] = -float(model.actuator_gainprm[aid, 0])
        summary["actuator_gain_scale_mean"] = float(np.mean(gain_scales))

    mujoco.mj_forward(model, demo.data)
    return summary


def apply_rgb_observation_noise(
    image: np.ndarray,
    rng: np.random.Generator,
    cfg: ObservationNoiseConfig,
) -> np.ndarray:
    img = np.asarray(image, dtype=np.float32)
    if not cfg.enabled:
        return np.asarray(np.clip(img, 0.0, 255.0), dtype=np.uint8)

    brightness = float(_uniform(rng, cfg.brightness_range))
    contrast = float(_uniform(rng, cfg.contrast_range))
    mean = float(np.mean(img))
    img = (img - mean) * contrast + mean
    img = img * brightness

    if float(cfg.rgb_gaussian_std) > 0.0:
        img = img + rng.normal(0.0, float(cfg.rgb_gaussian_std), size=img.shape)

    if rng.random() < float(max(0.0, cfg.rgb_cutout_prob)):
        h, w = int(img.shape[0]), int(img.shape[1])
        ratio = float(_uniform(rng, cfg.rgb_cutout_size_ratio_range))
        cut_h = max(1, int(round(h * ratio)))
        cut_w = max(1, int(round(w * ratio)))
        y0 = int(rng.integers(0, max(1, h - cut_h + 1)))
        x0 = int(rng.integers(0, max(1, w - cut_w + 1)))
        img[y0 : y0 + cut_h, x0 : x0 + cut_w, ...] = mean

    return np.asarray(np.clip(img, 0.0, 255.0), dtype=np.uint8)


def apply_depth_observation_noise(
    depth: np.ndarray,
    rng: np.random.Generator,
    cfg: ObservationNoiseConfig,
) -> np.ndarray:
    arr = np.asarray(depth, dtype=np.float32)
    if not cfg.enabled:
        return arr
    if float(cfg.depth_gaussian_std) > 0.0:
        arr = arr + rng.normal(0.0, float(cfg.depth_gaussian_std), size=arr.shape)
    dropout_prob = float(max(0.0, min(1.0, cfg.depth_dropout_prob)))
    if dropout_prob > 0.0:
        mask = rng.random(size=arr.shape) < dropout_prob
        arr = np.where(mask, 0.0, arr)
    return np.asarray(arr, dtype=np.float32)


def add_gaussian_noise(
    values: np.ndarray,
    rng: np.random.Generator,
    std: float,
) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float32)
    if float(std) <= 0.0:
        return arr
    return np.asarray(arr + rng.normal(0.0, float(std), size=arr.shape), dtype=np.float32)

