from __future__ import annotations

import math
from typing import TYPE_CHECKING, Dict

import mujoco
import numpy as np

if TYPE_CHECKING:
    from models.grasp_local.runtime import PickAndLiftDemo


def rotvec_to_matrix(rotvec: np.ndarray) -> np.ndarray:
    rv = np.asarray(rotvec, dtype=np.float64).reshape(3)
    theta = float(np.linalg.norm(rv))
    if theta < 1e-8:
        return np.eye(3, dtype=np.float64)
    axis = rv / theta
    x, y, z = axis
    c = math.cos(theta)
    s = math.sin(theta)
    C = 1.0 - c
    return np.array(
        [
            [c + x * x * C, x * y * C - z * s, x * z * C + y * s],
            [y * x * C + z * s, c + y * y * C, y * z * C - x * s],
            [z * x * C - y * s, z * y * C + x * s, c + z * z * C],
        ],
        dtype=np.float64,
    )


def apply_local_grasp_action(demo: "PickAndLiftDemo", action: Dict[str, np.ndarray]) -> Dict[str, object]:
    delta_pos = np.asarray(action["delta_eef_pos"], dtype=np.float64).reshape(3)
    delta_rot = np.asarray(action["delta_eef_rot"], dtype=np.float64).reshape(3)
    grip_cmd = float(np.asarray(action.get("grasp_progress_cmd", [0.0]), dtype=np.float32).reshape(-1)[0])
    nonthumb_cmd = float(np.asarray(action.get("nonthumb_close_cmd", [grip_cmd]), dtype=np.float32).reshape(-1)[0])
    thumb_cmd = float(np.asarray(action.get("thumb_close_cmd", [max(0.0, min(1.0, (grip_cmd - 0.15) / 0.85))]), dtype=np.float32).reshape(-1)[0])
    thumb_abd_cmd = float(np.asarray(action.get("thumb_abd_cmd", [max(0.0, min(1.0, (grip_cmd - 0.20) / 0.80))]), dtype=np.float32).reshape(-1)[0])
    delta_pos = np.clip(delta_pos, -0.04, 0.04)
    delta_rot = np.clip(delta_rot, -0.25, 0.25)
    grip_cmd = float(np.clip(grip_cmd, 0.0, 1.0))
    nonthumb_cmd = float(np.clip(nonthumb_cmd, 0.0, 1.0))
    thumb_cmd = float(np.clip(thumb_cmd, 0.0, 1.0))
    thumb_abd_cmd = float(np.clip(thumb_abd_cmd, 0.0, 1.0))
    grip_cmd = float(max(grip_cmd, nonthumb_cmd, thumb_cmd))

    current_pos = np.asarray(demo._get_right_ee_world_pos(), dtype=np.float64)
    current_rot = np.asarray(demo.data.site_xmat[demo.grasp_site_id], dtype=np.float64).reshape(3, 3)
    target_pos = current_pos + delta_pos
    target_rot = rotvec_to_matrix(delta_rot) @ current_rot

    if grip_cmd < 0.20:
        policy_state = "direct_pregrasp"
        demo._set_grasp_contact_mode(False)
        demo._set_pregrasp_guard_mode("palm")
        demo._set_direct_insert_contact_gate(False, palm_only=False)
    elif grip_cmd < 0.55:
        policy_state = "direct_insert"
        demo._set_grasp_contact_mode(False)
        demo._set_pregrasp_guard_mode("partial")
        demo._set_direct_insert_contact_gate(True, palm_only=False)
    else:
        policy_state = "direct_close"
        demo._set_grasp_contact_mode(True)
        demo._set_pregrasp_guard_mode("full")
        demo._set_direct_insert_contact_gate(True, palm_only=False)
    demo.state = policy_state

    demo._command_direct_pick_base_stop()
    current_arm = demo._current_right_arm_qpos()
    target_pose = demo._solve_arm_pose_to_target(
        target_pos,
        target_rot_w=target_rot,
        seeds=[current_arm, demo.direct_pregrasp_pose, demo.direct_insert_pose, demo.direct_grasp_pose],
        max_iters=20,
        regularization=0.022,
        min_palm_clearance=max(float(demo.cfg.direct_pick_table_safe_margin) + 0.02, 0.05),
        pos_weight=1.0,
        rot_weight=0.10,
    )
    demo._apply_body_stand()
    demo._apply_right_arm_pose(target_pose)
    demo._apply_left_arm_pose(demo.left_counter_pose)
    demo._apply_right_hand_grip_profile(
        grip_ratio=grip_cmd,
        nonthumb_ratio=nonthumb_cmd,
        thumb_ratio=thumb_cmd,
        thumb_abd_ratio=thumb_abd_cmd,
    )
    demo._enforce_hand_above_table(
        min_clearance=max(0.04, float(demo.cfg.direct_pick_table_safe_margin) + 0.02),
        safe_pose=target_pose,
        assist_step=0.006,
    )
    n_substeps = max(1, int(getattr(getattr(demo, "runner", None), "n_substeps", 1)))
    for _ in range(n_substeps):
        mujoco.mj_step(demo.model, demo.data)
        demo._update_attachment_validity()
        demo._enforce_table_clearance()
        demo.max_object_z = max(demo.max_object_z, float(demo.data.xpos[demo.object_body_id][2]))
    if demo._physical_hold_ok(min_lift=0.02):
        demo.attached = True
        demo.attached_contact_loss_frames = 0
    if demo._object_lifted_enough(min_lift=max(0.04, 0.5 * demo.cfg.direct_pick_lift_z)) and demo._physical_hold_ok(min_lift=0.02):
        demo.state = "direct_hold"
    return {
        "policy_state": policy_state,
        "grip_cmd": grip_cmd,
        "nonthumb_cmd": nonthumb_cmd,
        "thumb_cmd": thumb_cmd,
        "thumb_abd_cmd": thumb_abd_cmd,
        "target_pose": np.asarray(target_pose, dtype=np.float32),
        "target_pos_world": np.asarray(target_pos, dtype=np.float32),
        "n_substeps": int(n_substeps),
    }
