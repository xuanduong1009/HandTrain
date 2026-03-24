import argparse
import json
import math
import os
import sys
import time
import importlib.util
from dataclasses import dataclass
from typing import Dict, List, Optional, Set, Tuple

import mujoco
import mujoco.viewer
import numpy as np

from models.grasp_local.action_adapter import apply_local_grasp_action
from models.grasp_local.policy_runner import LocalGraspPolicyRunner

try:
    from models.grasp_local.yolo_ros_bridge import YoloRosBridge, YoloRosDetection, YoloRosUnavailable
except Exception:  # pragma: no cover - optional dependency path
    YoloRosBridge = None
    YoloRosDetection = None
    YoloRosUnavailable = RuntimeError

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.dirname(os.path.dirname(SCRIPT_DIR))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from core.custom_env_realism_test import build_sets, enable_environment_contacts
from core.play_g1_aero_pretrained import AeroPretrainedRunner, DEFAULT_ONNX, REFERENCE_SCENE


DEFAULT_SCENE = os.path.join(ROOT_DIR, "assets", "scene_aero_pretrained_custom.xml")


@dataclass
class PickConfig:
    object_name: str
    max_time: float
    reach_time: float
    grasp_time: float
    lift_time: float
    place_time: float
    pick_mode: str = "legacy"
    local_policy_checkpoint: str = ""
    local_policy_device: str = "cpu"
    verbose: bool = True
    vision_backend: str = "segmentation"
    vision_yolo_model: str = "yolov8n.pt"
    vision_yolo_device: str = "cpu"
    vision_yolo_conf: float = 0.25
    vision_target_classes: str = ""
    vision_yolo_ros_head_image_topic: str = "/mujoco/head/image_raw"
    vision_yolo_ros_head_depth_topic: str = "/mujoco/head/depth/image_raw"
    vision_yolo_ros_head_camera_info_topic: str = "/mujoco/head/camera_info"
    vision_yolo_ros_head_detections_topic: str = "/mujoco_head/detections"
    vision_yolo_ros_head_detections_3d_topic: str = "/mujoco_head/detections_3d"
    vision_yolo_ros_hand_image_topic: str = "/mujoco/hand/image_raw"
    vision_yolo_ros_hand_depth_topic: str = "/mujoco/hand/depth/image_raw"
    vision_yolo_ros_hand_camera_info_topic: str = "/mujoco/hand/camera_info"
    vision_yolo_ros_hand_detections_topic: str = "/mujoco_hand/detections"
    vision_yolo_ros_hand_detections_3d_topic: str = "/mujoco_hand/detections_3d"
    vision_yolo_ros_encoding: str = "bgr8"
    vision_yolo_ros_timeout: float = 0.75
    vision_head_camera_name: str = "robot_over_shoulder_right"
    vision_hand_camera_name: str = "robot_right_hand_pick_zoom"
    vision_render_height: int = 720
    vision_render_width: int = 960
    vision_camera_hz: float = 15.0
    vision_yolo_imgsz: int = 640
    vision_debug_dir: str = ""
    vision_debug_every_sec: float = 0.75
    vision_lock_alpha: float = 0.24
    vision_lock_max_step: float = 0.026
    vision_servo_alpha: float = 0.18
    vision_servo_alpha_close: float = 0.12
    vision_servo_max_step: float = 0.012
    vision_servo_max_step_close: float = 0.006
    vision_drives_base: bool = False
    vision_pregrasp_requires_hand_camera: bool = True
    direct_pick_use_camera_refine: bool = True
    direct_pick_pregrasp_z: float = 0.14
    direct_pick_grasp_z_offset: float = 0.02
    direct_pick_lift_z: float = 0.10
    direct_pick_pregrasp_xy_tol: float = 0.035
    direct_pick_pregrasp_z_tol: float = 0.035
    direct_pick_insert_xy_tol: float = 0.050
    direct_pick_insert_z_tol: float = 0.045
    direct_pick_grasp_xy_tol: float = 0.025
    direct_pick_grasp_z_tol: float = 0.020
    direct_pick_base_reach_radius: float = 0.42
    direct_pick_base_reach_tol: float = 0.08
    direct_pick_base_lateral_offset: float = -0.02
    direct_pick_base_yaw_tol_deg: float = 20.0
    direct_pick_orient_transition_xy_tol: float = 0.46
    direct_pick_orient_transition_yaw_tol_deg: float = 28.0
    direct_pick_max_vx: float = 0.60
    direct_pick_max_vy: float = 0.26
    direct_pick_max_wz: float = 0.95
    direct_pick_use_arm_collision_base_avoidance: bool = False
    direct_pick_camera_xy_gain: float = 0.012
    direct_pick_camera_xy_max_nudge: float = 0.018
    direct_pick_table_safe_margin: float = 0.025
    direct_pick_side_entry_xy: float = 0.030
    direct_pick_pregrasp_grip: float = 0.04
    direct_pick_descend_grip: float = 0.10
    direct_pick_insert_grip: float = 0.14
    direct_pick_close_entry_grip: float = 0.18
    direct_pick_insert_duration: float = 0.68
    direct_pick_insert_tip_tol: float = 0.020
    direct_pick_close_steps: int = 320
    direct_pick_lift_confirm_steps: int = 16
    direct_pick_fail_timeout_sec: float = 6.0
    local_policy_handoff_xy_tol: float = 0.18
    local_policy_handoff_yaw_tol_deg: float = 28.0
    observe_target_min_visible_frames: int = 4
    observe_target_hold_timeout_sec: float = 4.0
    observe_target_center_tol: float = 0.54
    observe_target_world_alpha: float = 0.70
    observe_target_xy_jump_tol: float = 0.10


def wrap_to_pi(angle: float) -> float:
    return (angle + math.pi) % (2.0 * math.pi) - math.pi


def yaw_from_quat(q: np.ndarray) -> float:
    w, x, y, z = [float(v) for v in q]
    siny_cosp = 2.0 * (w * z + x * y)
    cosy_cosp = 1.0 - 2.0 * (y * y + z * z)
    return math.atan2(siny_cosp, cosy_cosp)


def quat_conjugate(q: np.ndarray) -> np.ndarray:
    w, x, y, z = [float(v) for v in q]
    return np.array([w, -x, -y, -z], dtype=np.float64)


def quat_multiply(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
    w1, x1, y1, z1 = [float(v) for v in q1]
    w2, x2, y2, z2 = [float(v) for v in q2]
    out = np.array(
        [
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        ],
        dtype=np.float64,
    )
    norm = float(np.linalg.norm(out))
    if norm > 1e-8:
        out /= norm
    if out[0] < 0.0:
        out *= -1.0
    return out


def object_to_table(object_name: str) -> str:
    if object_name in ("can", "milk"):
        return "table1"
    if object_name in ("bread", "lemon"):
        return "table2"
    raise ValueError(f"Unsupported object: {object_name}")


def other_table(table_name: str) -> str:
    if table_name == "table1":
        return "table2"
    if table_name == "table2":
        return "table1"
    raise ValueError(f"Unsupported table: {table_name}")


class PickAndLiftDemo:
    def __init__(self, scene: str, onnx: str, ref_scene: str, cfg: PickConfig, enable_env_contacts: bool = True):
        self.cfg = cfg
        self.pick_mode = str(cfg.pick_mode)
        self.env_contacts_enabled = bool(enable_env_contacts)
        self.runner = AeroPretrainedRunner(
            scene_path=scene,
            onnx_path=onnx,
            ref_scene_path=ref_scene,
            action_scale=0.5,
            ctrl_dt=0.02,
            hand_wave=False,
        )
        self.runner.reset()
        self.model = self.runner.model
        self.data = self.runner.data
        if self.env_contacts_enabled:
            sets = build_sets(self.model)
            enable_environment_contacts(
                self.model,
                robot_contact_geoms=sets["robot_contact_geoms"],
                furniture_geoms=sets["furniture_geoms"],
                object_geoms=sets["object_geoms"],
                floor_geom=list(sets["floor_geom"])[0],
            )
            mujoco.mj_forward(self.model, self.data)

        self.right_arm_names = [
            "right_shoulder_pitch_joint",
            "right_shoulder_roll_joint",
            "right_shoulder_yaw_joint",
            "right_elbow_joint",
            "right_wrist_roll_joint",
            "right_wrist_pitch_joint",
            "right_wrist_yaw_joint",
        ]
        self.right_arm_ids = [self._actuator_id(n) for n in self.right_arm_names]
        self.right_arm_joint_ids = [self._joint_id(n) for n in self.right_arm_names]
        self.right_arm_joint_qadrs = [self._joint_qpos_addr(n) for n in self.right_arm_names]
        self.right_arm_dof_adrs = [self._joint_dof_addr(n) for n in self.right_arm_names]
        self.right_arm_default = np.array([self.runner.default_ctrl[i] for i in self.right_arm_ids], dtype=np.float32)

        self.left_arm_names = [
            "left_shoulder_pitch_joint",
            "left_shoulder_roll_joint",
            "left_shoulder_yaw_joint",
            "left_elbow_joint",
            "left_wrist_roll_joint",
            "left_wrist_pitch_joint",
            "left_wrist_yaw_joint",
        ]
        self.left_arm_ids = [self._actuator_id(n) for n in self.left_arm_names]
        self.left_arm_default = np.array([self.runner.default_ctrl[i] for i in self.left_arm_ids], dtype=np.float32)
        self.right_hand_tendon_ids = []
        for i in range(self.model.nu):
            n = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, i) or ""
            if n.startswith("right_") and n.endswith("_A_tendon"):
                self.right_hand_tendon_ids.append(i)
        self.right_hand_actuator_ids = {
            name: self._actuator_id(name)
            for name in (
                "right_index_A_tendon",
                "right_middle_A_tendon",
                "right_ring_A_tendon",
                "right_pinky_A_tendon",
                "right_th1_A_tendon",
                "right_th2_A_tendon",
            )
        }
        self.right_nonthumb_tendon_ids = [
            self.right_hand_actuator_ids[name]
            for name in ("right_index_A_tendon", "right_middle_A_tendon", "right_ring_A_tendon", "right_pinky_A_tendon")
            if self.right_hand_actuator_ids.get(name, -1) >= 0
        ]
        self.right_thumb_tendon_ids = [
            self.right_hand_actuator_ids[name]
            for name in ("right_th1_A_tendon", "right_th2_A_tendon")
            if self.right_hand_actuator_ids.get(name, -1) >= 0
        ]
        self.right_thumb_abd_id = self._actuator_id("right_thumb_A_cmc_abd")

        # Pre-grasp pose solved to put r_grasp_site near table objects.
        # Cập nhật tư thế tay tự nhiên hơn (tránh xoay vai quá mức gây mất ổn định)
        # Shoulder: Pitch, Roll, Yaw | Elbow | Wrist: Roll, Pitch, Yaw
        self.carry_pose = np.array([-0.35, -0.06, 0.10, 1.35, 0.0, -0.40, 0.05], dtype=np.float32)
        self.reach_pose = np.array([-0.459, -0.145, 0.19, 0.784, 0.266, -0.484, -0.061], dtype=np.float32)
        # Co tay lại gần người hơn (Elbow 2.0) để trọng tâm không bị lệch quá nhiều về phía trước
        self.reach_hover_pose = np.array([-0.43, -0.10, 0.16, 0.84, 0.22, -0.54, -0.04], dtype=np.float32)
        self.table_hover_pose = np.array([-0.56, -0.08, 0.18, 1.02, 0.16, -0.24, -0.02], dtype=np.float32)
        self.pregrasp_pose = np.array([-0.40, 0.05, 0.08, 0.98, 0.08, -0.60, 0.05], dtype=np.float32)
        self.table_rest_pose = np.array([-0.40, 0.08, 0.08, 1.00, 0.03, -0.62, 0.08], dtype=np.float32)
        self.lift_pose = np.array([-0.52, 0.02, 0.11, 0.92, 0.04, -0.34, 0.08], dtype=np.float32)
        self.transport_pose = np.array([-0.38, 0.04, 0.10, 0.84, 0.02, -0.22, 0.08], dtype=np.float32)
        self.left_counter_pose = self.left_arm_default + np.array([-0.12, 0.06, -0.04, 0.25, 0.0, 0.0, 0.0], dtype=np.float32)
        self.raise_reach_pose = np.array(self.reach_hover_pose, dtype=np.float32)

        self.grasp_site_id = self._site_id("r_palm_touch_zone")
        self.reach_site_id = self._site_id("right_palm")
        self.grasp_body_id = self._body_id("r_palm")
        self.object_body_id = self._body_id(cfg.object_name)
        self.pregrasp_grip = 0.34
        self.hover_open_grip = 0.22
        self.hover_guard_grip = 0.42
        self.lift_start_pose = np.array(self.reach_pose, copy=True)
        self.hold_start_pose = np.array(self.lift_pose, copy=True)
        self.object_joint_id, self.object_qadr, self.object_vadr = self._find_object_free_joint(self.object_body_id)
        self.object_body_geom_ids = self._body_geom_ids(self.object_body_id)
        self.object_geom_ids = self._body_collision_geom_ids(self.object_body_id)
        self.grasp_weld_ids = {
            name: self._equality_id(f"grasp_{name}_weld") for name in ("can", "milk", "bread", "lemon")
        }
        self.touch_sensor_ids = {
            name: self._sensor_id(name)
            for name in ("r_touch_palm", "r_touch_if", "r_touch_mf", "r_touch_rf", "r_touch_pf", "r_touch_th")
        }
        self.palm_pad_geom_ids = [self._geom_id("r_palm_collision_6"), self._geom_id("r_palm_collision_7")]
        self.guidance_camera_name = str(self.cfg.vision_head_camera_name)
        self.hand_guidance_camera_name = str(self.cfg.vision_hand_camera_name)
        self.guidance_camera_size = (
            int(max(48, self.cfg.vision_render_height)),
            int(max(48, self.cfg.vision_render_width)),
        )
        self.guidance_camera_hz = float(max(2.0, self.cfg.vision_camera_hz))
        self.guidance_renderer = None
        self.guidance_camera_ready = True
        self._camera_stats_cache: Dict[Tuple[str, int], Dict[str, float]] = {}
        self._camera_last_seen: Dict[str, Tuple[float, Dict[str, float]]] = {}
        self._yolo_detector = None
        self._yolo_ready = True
        self._yolo_ros_bridges: Dict[str, object] = {}
        self._yolo_ros_ready = True
        self._vision_warned_failures: Set[str] = set()
        self._geom_obj_type_id = int(mujoco.mjtObj.mjOBJ_GEOM)
        self.right_hand_geom_ids = self._collect_right_hand_geoms()
        self.right_grasp_geom_ids = self._collect_right_grasp_geoms()
        self.right_finger_geom_groups = self._collect_right_finger_geom_groups()
        self.right_direct_tip_geom_ids = self._collect_direct_pick_tip_geoms()
        self.right_tip_site_ids = {
            name: self._site_id(name) for name in ("r_th_tip", "r_if_tip", "r_mf_tip", "r_rf_tip", "r_pf_tip")
        }
        self.right_direct_proximity_geom_ids = self._collect_direct_pick_proximity_geoms()
        self.direct_approach_disabled_geom_ids = self._collect_direct_approach_disabled_geoms()
        self.pregrasp_guard_geom_ids = self._collect_pregrasp_guard_geoms()
        self.pregrasp_suppressed_geom_ids = self._collect_pregrasp_suppressed_geoms()
        self.pregrasp_grasp_contact_backup = {
            gid: (int(self.model.geom_contype[gid]), int(self.model.geom_conaffinity[gid]))
            for gid in self.pregrasp_suppressed_geom_ids
        }
        self.pregrasp_guard_contact_backup = {
            gid: (int(self.model.geom_contype[gid]), int(self.model.geom_conaffinity[gid]))
            for gid in self.pregrasp_guard_geom_ids
        }
        self.direct_approach_contact_backup = {
            gid: (int(self.model.geom_contype[gid]), int(self.model.geom_conaffinity[gid]))
            for gid in self.direct_approach_disabled_geom_ids
        }
        self.last_right_grip_cmd = float(self.cfg.direct_pick_pregrasp_grip)
        self.direct_insert_palm_enabled = False
        self.direct_insert_palm_only = False
        self.direct_insert_wrap_opened = False
        self.hand_clearance_site_ids = self._collect_right_hand_clearance_sites()
        self.palm_clearance_site_ids = self._collect_palm_clearance_sites()
        self.left_arm_geoms = self._collect_geoms(["l_", "left_"])
        self.right_arm_geoms = self._collect_geoms(["r_", "right_"])
        self.furniture_geoms = self._collect_geoms(["table", "chair", "wall"])
        self.floor_geom_id = self._geom_id("floor")
        self.object_contact_mask = self._contact_type_mask(self.object_geom_ids)
        self.nonobject_contact_mask = self._contact_type_mask(self.furniture_geoms | {self.floor_geom_id})
        self.object_home_pos = np.array(self.data.qpos[self.object_qadr : self.object_qadr + 3], dtype=np.float64)
        self.object_home_quat = np.array(self.data.qpos[self.object_qadr + 3 : self.object_qadr + 7], dtype=np.float64)
        self.object_start_z = float(self.data.xpos[self.object_body_id][2])
        self.vision_object_xy = self.object_home_pos[:2].copy()
        self.vision_object_z = float(self.object_home_pos[2])
        self.observe_target_xy_locked = self.object_home_pos[:2].copy()
        self.observe_target_z_locked = float(self.object_home_pos[2])
        self.observe_target_locked_stats: Dict[str, object] = {}
        self.latest_vision_stats: Dict[str, object] = {}
        self.vision_debug_last_write: Dict[str, float] = {}
        self.close_in_object_xy_ref = self.object_home_pos[:2].copy()

        self.table_name = object_to_table(cfg.object_name)
        self.drop_table_name = other_table(self.table_name)
        self.table_body_id = self._body_id(self.table_name)
        self.drop_table_body_id = self._body_id(self.drop_table_name)
        self.drop_table_geoms = {self._geom_id(f"{self.drop_table_name}_top")}
        self.table_xy = self._body_xy(self.table_body_id)
        self.drop_table_xy = self._body_xy(self.drop_table_body_id)
        self.table_top_geom_id = self._geom_id(f"{self.table_name}_top")
        self.drop_table_top_geom_id = self._geom_id(f"{self.drop_table_name}_top")
        self.table_top_z = float(self.data.geom_xpos[self.table_top_geom_id][2] + self.model.geom_size[self.table_top_geom_id][2])
        self.drop_table_top_z = float(
            self.data.geom_xpos[self.drop_table_top_geom_id][2] + self.model.geom_size[self.drop_table_top_geom_id][2]
        )
        self.table_half_x = 0.44
        self.table_half_y = 0.44
        self.object_xy = self._body_xy(self.object_body_id)
        self.approach_sign = 1.0 if self.table_name == "table1" else -1.0
        self.grasp_base_offset_x = 0.03
        self.grasp_base_offset_y = 0.34
        self.final_offset_y = 0.12
        self.standoff_offset_y = 0.26
        self.pick_lane_x = float(np.clip(self.object_xy[0] + self.grasp_base_offset_x, -0.12, 0.18))
        self.table_regions: Dict[str, Tuple[float, float, float, float]] = {}
        for tname in ("table1", "table2"):
            try:
                txy = self._body_xy(self._body_id(tname))
                self.table_regions[tname] = (float(txy[0]), float(txy[1]), 0.44, 0.44)
            except KeyError:
                pass
        self.chair_regions = []
        for cname in ("chair1", "chair2"):
            try:
                cxy = self._body_xy(self._body_id(cname))
                self.chair_regions.append((float(cxy[0]), float(cxy[1]), 0.23, 0.23))
            except KeyError:
                pass

        # Use object-centric pre-grasp anchor on near side of the target table.
        if self.table_name == "table1":
            self.manip_anchor_yaw_target = -0.5 * math.pi
        else:
            self.manip_anchor_yaw_target = 0.5 * math.pi
        near_side_y = self.table_xy[1] + self.approach_sign * (self.table_half_y + self.final_offset_y)
        standoff_y = self.table_xy[1] + self.approach_sign * (self.table_half_y + self.standoff_offset_y)
        self.final_approach_xy = np.array(
            [self.pick_lane_x, near_side_y],
            dtype=np.float64,
        )
        self.standoff_xy = np.array(
            [self.pick_lane_x, standoff_y],
            dtype=np.float64,
        )
        self.approach_xy = self.standoff_xy.copy()
        self.manip_anchor_xy_target = self.standoff_xy.copy()

        drop_object_offset_x = 0.16
        drop_object_offset_y = 0.22 if self.drop_table_name == "table1" else -0.22
        self.drop_object_xy = np.array(
            [self.drop_table_xy[0] + drop_object_offset_x, self.drop_table_xy[1] + drop_object_offset_y],
            dtype=np.float64,
        )
        if self.drop_table_name == "table1":
            self.drop_final_xy = np.array([self.drop_object_xy[0], self.drop_table_xy[1] + 0.52], dtype=np.float64)
            self.drop_standoff_xy = np.array([self.drop_object_xy[0], self.drop_table_xy[1] + 0.74], dtype=np.float64)
            self.drop_yaw_target = -0.5 * math.pi
        else:
            self.drop_final_xy = np.array([self.drop_object_xy[0], self.drop_table_xy[1] - 0.52], dtype=np.float64)
            self.drop_standoff_xy = np.array([self.drop_object_xy[0], self.drop_table_xy[1] - 0.74], dtype=np.float64)
            self.drop_yaw_target = 0.5 * math.pi

        self.table_leg_centers = []
        leg_offsets = [(-0.35, -0.35), (0.35, -0.35), (-0.35, 0.35), (0.35, 0.35)]
        for tname, (tx, ty, _, _) in self.table_regions.items():
            for ox, oy in leg_offsets:
                self.table_leg_centers.append((float(tx + ox), float(ty + oy)))

        self.state = "direct_orient" if self.pick_mode in ("direct_pick", "policy_pick") else "turn_to_table"
        self.state_t0 = float(self.data.time)
        self.attached = False
        self.manip_anchor_xy = self.manip_anchor_xy_target.copy()
        self.manip_anchor_yaw = float(self.manip_anchor_yaw_target)
        self.max_object_z = self.object_start_z
        self.drop_completed = False
        self.close_best_site_dist3 = math.inf
        self.close_best_site_xy = math.inf
        self.close_best_time = float(self.data.time)
        self.grasp_contact_start = None
        self.attach_confirm_frames = 0
        self.attached_contact_loss_frames = 0
        self.descend_start_pose = self._current_right_arm_qpos()
        self.grasp_start_pose = self._current_right_arm_qpos()
        self.hover_reach_pose = np.array(self.reach_hover_pose, copy=True)
        self.active_reach_pose = np.array(self.reach_pose, copy=True)
        self.close_reach_pose = np.array(self.reach_hover_pose, copy=True)
        self.pick_pose_refresh_time = -1.0
        self.direct_pose_refresh_time = -1.0
        self.direct_close_counter = 0
        self.direct_lift_counter = 0
        self.direct_descend_ready_frames = 0
        self.direct_insert_ready_frames = 0
        self.direct_failures = 0
        self.direct_debug_last_time = -1.0
        self.direct_close_palm_capture_latched = False
        self.direct_pregrasp_pose = np.array(self.raise_reach_pose, copy=True)
        self.direct_insert_pose = np.array(self.close_reach_pose, copy=True)
        self.direct_grasp_pose = np.array(self.close_reach_pose, copy=True)
        self.direct_lift_pose = np.array(self.lift_pose, copy=True)
        self.direct_close_pose = np.array(self.close_reach_pose, copy=True)
        self.direct_pregrasp_pos_w = np.array(self.data.xpos[self.object_body_id], dtype=np.float64)
        self.direct_insert_pos_w = np.array(self.data.xpos[self.object_body_id], dtype=np.float64)
        self.direct_grasp_pos_w = np.array(self.data.xpos[self.object_body_id], dtype=np.float64)
        self.direct_lift_pos_w = np.array(self.data.xpos[self.object_body_id], dtype=np.float64)
        self.direct_close_entry_site_pos_w = np.array(self.data.site_xpos[self.grasp_site_id], dtype=np.float64)
        self.direct_close_entry_obj_pos_w = np.array(self.data.xpos[self.object_body_id], dtype=np.float64)
        self.direct_close_entry_tip_min_dist = 0.08
        self.direct_close_entry_palm_min_dist = 0.08
        self.local_policy_runner: Optional[LocalGraspPolicyRunner] = None
        self.local_policy_active = False
        self.local_policy_last_action: Dict[str, np.ndarray] = {}
        self.local_policy_last_info: Dict[str, object] = {}
        checkpoint_path = str(getattr(self.cfg, "local_policy_checkpoint", "")).strip()
        if checkpoint_path:
            self.local_policy_runner = LocalGraspPolicyRunner(
                checkpoint_path=checkpoint_path,
                device=str(getattr(self.cfg, "local_policy_device", "cpu")),
            )
        if self.pick_mode == "policy_pick" and self.local_policy_runner is None:
            raise FileNotFoundError(
                "pick_mode=policy_pick requires --local-policy-checkpoint pointing to a trained local grasp checkpoint"
            )
        self.direct_cam_debug: Dict[str, float] = {}
        self.direct_base_debug: Dict[str, float] = {}
        self.observe_target_frames = 0
        self.observe_target_locked = bool(self.cfg.vision_backend == "sim_state")
        self.observe_target_confidence = 1.0 if self.observe_target_locked else 0.0
        self.observe_target_center_error = 1.0
        self.observe_target_source = str(self.cfg.vision_backend)
        self.observe_target_world_valid = bool(self.cfg.vision_backend == "sim_state")
        self.observe_target_last_time = -1.0
        self.release_time = None
        self._deactivate_all_grasp_welds()
        self._set_grasp_contact_mode(enabled=False)
        self._set_pregrasp_guard_mode("off")

    def _actuator_id(self, name: str) -> int:
        aid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, name)
        if aid < 0:
            raise KeyError(f"Actuator not found: {name}")
        return int(aid)

    def _joint_qpos_addr(self, name: str) -> int:
        jid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, name)
        if jid < 0:
            raise KeyError(f"Joint not found: {name}")
        return int(self.model.jnt_qposadr[jid])

    def _joint_id(self, name: str) -> int:
        jid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, name)
        if jid < 0:
            raise KeyError(f"Joint not found: {name}")
        return int(jid)

    def _joint_dof_addr(self, name: str) -> int:
        jid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, name)
        if jid < 0:
            raise KeyError(f"Joint not found: {name}")
        return int(self.model.jnt_dofadr[jid])

    def _body_id(self, name: str) -> int:
        bid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, name)
        if bid < 0:
            raise KeyError(f"Body not found: {name}")
        return int(bid)

    def _site_id(self, name: str) -> int:
        sid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, name)
        if sid < 0:
            raise KeyError(f"Site not found: {name}")
        return int(sid)

    def _equality_id(self, name: str) -> int:
        eid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_EQUALITY, name)
        if eid < 0:
            raise KeyError(f"Equality not found: {name}")
        return int(eid)

    def _sensor_id(self, name: str) -> int:
        sid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SENSOR, name)
        if sid < 0:
            raise KeyError(f"Sensor not found: {name}")
        return int(sid)

    def _geom_id(self, name: str) -> int:
        gid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, name)
        if gid < 0:
            raise KeyError(f"Geom not found: {name}")
        return int(gid)

    def _body_xy(self, body_id: int) -> np.ndarray:
        return np.array(self.data.xpos[body_id][:2], dtype=np.float64)

    def _body_geom_ids(self, body_id: int) -> Set[int]:
        out: Set[int] = set()
        for gid in range(self.model.ngeom):
            if int(self.model.geom_bodyid[gid]) == int(body_id):
                out.add(int(gid))
        return out

    def _body_collision_geom_ids(self, body_id: int) -> Set[int]:
        out: Set[int] = set()
        for gid in range(self.model.ngeom):
            if int(self.model.geom_bodyid[gid]) != int(body_id):
                continue
            name = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_GEOM, gid) or ""
            if name.endswith("_collision"):
                out.add(int(gid))
        return out or self._body_geom_ids(body_id)

    def _collect_right_hand_geoms(self) -> Set[int]:
        out: Set[int] = set()
        for gid in range(self.model.ngeom):
            name = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_GEOM, gid) or ""
            if name.startswith("r_") or name.startswith("right_"):
                out.add(int(gid))
        return out

    def _collect_right_grasp_geoms(self) -> Set[int]:
        out: Set[int] = set()
        allowed_body_prefixes = (
            "r_palm",
            "right_index_",
            "right_middle_",
            "right_ring_",
            "right_pinky_",
            "right_t_link",
            "right_thumb_",
        )
        for gid in range(self.model.ngeom):
            bid = int(self.model.geom_bodyid[gid])
            bname = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_BODY, bid) or ""
            if bname.startswith(allowed_body_prefixes):
                if int(self.model.geom_contype[gid]) == 0 and int(self.model.geom_conaffinity[gid]) == 0:
                    continue
                out.add(int(gid))
        return out

    def _geom_finger_group(self, gid: int) -> Optional[str]:
        name = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_GEOM, int(gid)) or ""
        if name.startswith("r_th_") or name.startswith("right_thumb_") or name.startswith("right_t_link"):
            return "thumb"
        if name.startswith("r_if_") or name.startswith("right_index_"):
            return "index"
        if name.startswith("r_mf_") or name.startswith("right_middle_"):
            return "middle"
        if name.startswith("r_rf_") or name.startswith("right_ring_"):
            return "ring"
        if name.startswith("r_pf_") or name.startswith("right_pinky_"):
            return "pinky"
        if name.startswith("r_palm_collision_") or name == "r_palm_touch_zone":
            return "palm"
        bid = int(self.model.geom_bodyid[int(gid)])
        bname = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_BODY, bid) or ""
        if bname.startswith("r_palm"):
            return "palm"
        if bname.startswith("right_t_link") or bname.startswith("right_thumb_"):
            return "thumb"
        if bname.startswith("right_index_"):
            return "index"
        if bname.startswith("right_middle_"):
            return "middle"
        if bname.startswith("right_ring_"):
            return "ring"
        if bname.startswith("right_pinky_"):
            return "pinky"
        return None

    def _collect_right_finger_geom_groups(self) -> Dict[str, Set[int]]:
        groups: Dict[str, Set[int]] = {
            "thumb": set(),
            "index": set(),
            "middle": set(),
            "ring": set(),
            "pinky": set(),
            "palm": set(),
        }
        for gid in sorted(self.right_grasp_geom_ids):
            group = self._geom_finger_group(gid)
            if group is not None:
                groups[group].add(int(gid))
        return groups

    def _collect_direct_pick_tip_geoms(self) -> Set[int]:
        out: Set[int] = set()
        for gid in sorted(self.right_grasp_geom_ids):
            name = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_GEOM, gid) or ""
            if name.endswith("_tip"):
                out.add(int(gid))
        return out

    def _collect_direct_pick_proximity_geoms(self) -> Set[int]:
        out: Set[int] = set(self.right_direct_tip_geom_ids)
        for gid in sorted(self.right_grasp_geom_ids):
            name = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_GEOM, gid) or ""
            if name in ("r_palm_collision_6", "r_palm_collision_7") or name.endswith("_distal_collision"):
                out.add(int(gid))
        return out or set(self.right_grasp_geom_ids)

    def _collect_direct_approach_disabled_geoms(self) -> List[int]:
        return [int(gid) for gid in sorted(self.right_grasp_geom_ids) if int(gid) not in self.right_direct_tip_geom_ids]

    def _collect_pregrasp_suppressed_geoms(self) -> List[int]:
        partial_guard_geoms = set(self._collect_pregrasp_guard_geoms())
        return [int(gid) for gid in sorted(self.right_grasp_geom_ids) if int(gid) not in partial_guard_geoms]

    def _collect_pregrasp_guard_geoms(self) -> List[int]:
        out: List[int] = []
        for gid in sorted(self.right_grasp_geom_ids):
            name = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_GEOM, gid) or ""
            if (
                name.endswith("_tip")
                or name.endswith("_distal_collision")
                or name in ("r_palm_collision_6", "r_palm_collision_7")
            ):
                out.append(int(gid))
        return out

    def _set_grasp_contact_mode(self, enabled: bool) -> None:
        for gid in self.pregrasp_suppressed_geom_ids:
            if enabled:
                contype, conaffinity = self.pregrasp_grasp_contact_backup[gid]
            else:
                contype, conaffinity = self._pregrasp_contact_bits(
                    *self.pregrasp_grasp_contact_backup[gid],
                    allow_object=False,
                )
            self.model.geom_contype[gid] = contype
            self.model.geom_conaffinity[gid] = conaffinity

    def _set_direct_approach_collision_mode(self, enabled: bool) -> None:
        for gid in self.direct_approach_disabled_geom_ids:
            if enabled:
                contype, conaffinity = self.direct_approach_contact_backup[gid]
            else:
                # During approach we only want to suppress broad hand-object
                # collisions. Keeping furniture/floor affinity prevents the
                # palm and finger links from tunneling through the table.
                contype, conaffinity = self._pregrasp_contact_bits(
                    *self.direct_approach_contact_backup[gid],
                    allow_object=False,
                )
            self.model.geom_contype[gid] = int(contype)
            self.model.geom_conaffinity[gid] = int(conaffinity)

    def _set_pregrasp_guard_mode(self, mode: str) -> None:
        for gid in self.pregrasp_guard_geom_ids:
            name = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_GEOM, gid) or ""
            allow_object = bool(
                mode == "full"
                or (mode == "partial" and name.endswith("_tip"))
                or (mode == "palm" and name in ("r_palm_collision_6", "r_palm_collision_7"))
                or (
                    mode == "palm_tip"
                    and (name.endswith("_tip") or name in ("r_palm_collision_6", "r_palm_collision_7"))
                )
            )
            if allow_object:
                contype, conaffinity = self.pregrasp_guard_contact_backup[gid]
            else:
                contype, conaffinity = self._pregrasp_contact_bits(
                    *self.pregrasp_guard_contact_backup[gid],
                    allow_object=False,
                )
            self.model.geom_contype[gid] = contype
            self.model.geom_conaffinity[gid] = conaffinity

    def _set_direct_insert_contact_gate(self, allow_palm: bool, palm_only: bool = False) -> None:
        allow_palm = bool(allow_palm)
        palm_only = bool(palm_only and allow_palm)
        if self.direct_insert_palm_enabled == allow_palm and self.direct_insert_palm_only == palm_only:
            return
        # Keep all non-tip geoms disabled first, then optionally restore only
        # the guarded palm pads (6/7) plus tips for late insert wrapping.
        self._set_direct_approach_collision_mode(enabled=False)
        if not allow_palm:
            self._set_pregrasp_guard_mode("partial")
        elif not palm_only:
            self._set_pregrasp_guard_mode("full")
        else:
            for gid in self.pregrasp_guard_geom_ids:
                name = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_GEOM, gid) or ""
                allow_object = bool(name in ("r_palm_collision_6", "r_palm_collision_7"))
                if allow_object:
                    contype, conaffinity = self.pregrasp_guard_contact_backup[gid]
                else:
                    contype, conaffinity = self._pregrasp_contact_bits(
                        *self.pregrasp_guard_contact_backup[gid],
                        allow_object=False,
                    )
                self.model.geom_contype[gid] = int(contype)
                self.model.geom_conaffinity[gid] = int(conaffinity)
        self.direct_insert_palm_enabled = allow_palm
        self.direct_insert_palm_only = palm_only

    def _collect_right_hand_clearance_sites(self) -> List[int]:
        out: List[int] = []
        for sid in range(self.model.nsite):
            name = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_SITE, sid) or ""
            if name.startswith("r_palm_collision_") or name.endswith("_tip") and name.startswith("r_"):
                out.append(int(sid))
        return out

    def _collect_palm_clearance_sites(self) -> List[int]:
        out: List[int] = []
        for sid in range(self.model.nsite):
            name = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_SITE, sid) or ""
            if name.startswith("r_palm_collision_"):
                out.append(int(sid))
        return out

    def _collect_geoms(self, prefixes: List[str]) -> Set[int]:
        out: Set[int] = set()
        for gid in range(self.model.ngeom):
            name = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_GEOM, gid) or ""
            for p in prefixes:
                if name.startswith(p):
                    out.add(int(gid))
        return out

    def _contact_type_mask(self, geom_ids: Set[int]) -> int:
        mask = 0
        for gid in geom_ids:
            mask |= int(self.model.geom_contype[gid])
        return int(mask)

    def _pregrasp_contact_bits(self, backup_contype: int, backup_conaffinity: int, allow_object: bool) -> Tuple[int, int]:
        contype = int(backup_contype)
        conaffinity = int(backup_conaffinity)
        if allow_object:
            return contype, conaffinity
        keep_bits = int(self.nonobject_contact_mask)
        if keep_bits > 0:
            contype &= keep_bits
            conaffinity &= keep_bits
        elif self.object_contact_mask > 0:
            contype &= ~int(self.object_contact_mask)
            conaffinity &= ~int(self.object_contact_mask)
        return contype, conaffinity

    def _find_object_free_joint(self, body_id: int) -> Tuple[int, int, int]:
        for j in range(self.model.njnt):
            if int(self.model.jnt_bodyid[j]) == body_id and int(self.model.jnt_type[j]) == int(mujoco.mjtJoint.mjJNT_FREE):
                return int(j), int(self.model.jnt_qposadr[j]), int(self.model.jnt_dofadr[j])
        raise RuntimeError("Object body has no free joint.")

    def _blend(self, a: np.ndarray, b: np.ndarray, t: float) -> np.ndarray:
        t = float(np.clip(t, 0.0, 1.0))
        return (1.0 - t) * a + t * b

    def _stabilize_right_wrist_pose(
        self,
        pose: np.ndarray,
        reference_pose: np.ndarray,
        wrist_blend: float,
    ) -> np.ndarray:
        out = np.asarray(pose, dtype=np.float64).copy()
        ref = np.asarray(reference_pose, dtype=np.float64)
        wrist_blend = float(np.clip(wrist_blend, 0.0, 1.0))
        out[4:] = self._blend(ref[4:], out[4:], wrist_blend)
        return out.astype(np.float32)

    def _apply_right_arm_pose(self, pose: np.ndarray) -> None:
        for aid, val in zip(self.right_arm_ids, pose):
            lo, hi = self.model.actuator_ctrlrange[aid]
            self.data.ctrl[aid] = float(np.clip(val, lo, hi))

    def _apply_left_arm_pose(self, pose: np.ndarray) -> None:
        for aid, val in zip(self.left_arm_ids, pose):
            lo, hi = self.model.actuator_ctrlrange[aid]
            self.data.ctrl[aid] = float(np.clip(val, lo, hi))

    def _natural_reach_cycle(self, base_pose: np.ndarray, phase: float, amp: float = 1.0) -> np.ndarray:
        # Small shoulder/elbow oscillation for natural arm flex/extend motion.
        s = math.sin(phase)
        pose = np.array(base_pose, dtype=np.float32).copy()
        pose[0] += float(-0.08 * amp * s)  # shoulder pitch
        pose[3] += float(0.20 * amp * s)   # elbow
        pose[5] += float(-0.06 * amp * s)  # wrist pitch
        return pose

    def _current_right_arm_qpos(self) -> np.ndarray:
        return np.array([self.data.qpos[qadr] for qadr in self.right_arm_joint_qadrs], dtype=np.float32)

    def _right_arm_pose_error(self, target_pose: np.ndarray) -> float:
        current = self._current_right_arm_qpos()
        return float(np.max(np.abs(current - np.asarray(target_pose, dtype=np.float32))))

    def _set_right_arm_qpos(self, pose: np.ndarray) -> None:
        for qadr, dadr, val in zip(self.right_arm_joint_qadrs, self.right_arm_dof_adrs, pose):
            self.data.qpos[qadr] = float(val)
            self.data.qvel[dadr] = 0.0
        mujoco.mj_forward(self.model, self.data)

    def _assist_right_arm_pose(self, target_pose: np.ndarray, max_step: float = 0.012) -> None:
        if self.state in (
            "descend_to_grasp",
            "grasp",
            "lift",
            "hold",
            "retry_recover",
            "direct_pregrasp",
            "direct_descend",
            "direct_insert",
            "direct_close",
            "direct_lift",
            "direct_hold",
        ):
            return
        if self._hand_object_contact_hits() > 0:
            return
        if self.state == "step_in_close" and self._grasp_site_dist3() < 0.12:
            return
        current = self._current_right_arm_qpos().astype(np.float64)
        target = np.asarray(target_pose, dtype=np.float64)
        next_pose = current + np.clip(target - current, -float(max_step), float(max_step))
        for qadr, dadr, val in zip(self.right_arm_joint_qadrs, self.right_arm_dof_adrs, next_pose):
            self.data.qpos[qadr] = float(val)
            self.data.qvel[dadr] = 0.0
        mujoco.mj_forward(self.model, self.data)

    def _apply_right_hand_grip(self, grip_ratio: float) -> None:
        grip_ratio = float(np.clip(grip_ratio, 0.0, 1.0))
        self.last_right_grip_cmd = float(grip_ratio)
        self._apply_right_hand_grip_profile(grip_ratio=grip_ratio)

    def _set_hand_actuator_close_ratio(self, aid: int, close_ratio: float) -> None:
        if aid < 0:
            return
        lo, hi = self.model.actuator_ctrlrange[aid]
        # Tendon ranges are "open" at high values, so close by moving toward low.
        self.data.ctrl[aid] = float(hi - float(np.clip(close_ratio, 0.0, 1.0)) * (hi - lo))

    def _apply_right_hand_grip_profile(
        self,
        grip_ratio: float,
        nonthumb_ratio: Optional[float] = None,
        thumb_ratio: Optional[float] = None,
        thumb_abd_ratio: Optional[float] = None,
    ) -> None:
        grip_ratio = float(np.clip(grip_ratio, 0.0, 1.0))
        nonthumb_ratio = float(np.clip(nonthumb_ratio if nonthumb_ratio is not None else grip_ratio, 0.0, 1.0))
        thumb_ratio = float(np.clip(thumb_ratio if thumb_ratio is not None else grip_ratio, 0.0, 1.0))
        thumb_abd_ratio = float(np.clip(thumb_abd_ratio if thumb_abd_ratio is not None else thumb_ratio, 0.0, 1.0))
        self.last_right_grip_cmd = float(max(nonthumb_ratio, thumb_ratio))
        if self.right_nonthumb_tendon_ids:
            for aid in self.right_nonthumb_tendon_ids:
                self._set_hand_actuator_close_ratio(aid, nonthumb_ratio)
        if self.right_thumb_tendon_ids:
            for aid in self.right_thumb_tendon_ids:
                self._set_hand_actuator_close_ratio(aid, thumb_ratio)
        if self.right_thumb_abd_id >= 0:
            lo, hi = self.model.actuator_ctrlrange[self.right_thumb_abd_id]
            thumb_open = hi
            thumb_closed = hi - 0.72 * (hi - lo)
            thumb_target = (1.0 - thumb_abd_ratio) * thumb_open + thumb_abd_ratio * thumb_closed
            self.data.ctrl[self.right_thumb_abd_id] = float(thumb_target)

    def _apply_body_stand(self) -> None:
        self.data.ctrl[:29] = self.runner.default_ctrl[:29]

    def _deactivate_all_grasp_welds(self) -> None:
        for eqid in self.grasp_weld_ids.values():
            self.data.eq_active[eqid] = 0
        mujoco.mj_forward(self.model, self.data)

    def _current_relpose(self, body1_id: int, body2_id: int) -> np.ndarray:
        body1_pos = np.array(self.data.xpos[body1_id], dtype=np.float64)
        body2_pos = np.array(self.data.xpos[body2_id], dtype=np.float64)
        body1_mat = np.array(self.data.xmat[body1_id], dtype=np.float64).reshape(3, 3)
        body1_quat = np.array(self.data.xquat[body1_id], dtype=np.float64)
        body2_quat = np.array(self.data.xquat[body2_id], dtype=np.float64)
        rel_pos = body1_mat.T @ (body2_pos - body1_pos)
        rel_quat = quat_multiply(quat_conjugate(body1_quat), body2_quat)
        return np.concatenate([rel_pos, rel_quat]).astype(np.float64, copy=False)

    def _desired_grasp_relpose(self) -> np.ndarray:
        relpose = self._current_relpose(self.grasp_body_id, self.object_body_id)
        return relpose

    def _activate_object_weld(self) -> None:
        return

    def _release_object_weld(self) -> None:
        self.attached = False
        self.attached_contact_loss_frames = 0
        self.release_time = float(self.data.time)

    def _navigate_command(
        self, max_vx: float = 0.55, max_vy: float = 0.35, avoidance_margin: float = 0.0, target_yaw: float = None
    ) -> Tuple[float, float, float, float, float, float]:
        base_x, base_y = float(self.data.qpos[0]), float(self.data.qpos[1])
        dx = float(self.approach_xy[0] - base_x)
        dy = float(self.approach_xy[1] - base_y)
        dist = math.hypot(dx, dy)
        yaw = yaw_from_quat(self.data.qpos[3:7])
        
        if target_yaw is not None:
            yaw_err = wrap_to_pi(target_yaw - yaw)
        else:
            desired_yaw = math.atan2(dy, dx) if dist > 0.05 else yaw
            yaw_err = wrap_to_pi(desired_yaw - yaw)
            
        c = math.cos(yaw)
        s = math.sin(yaw)
        local_x = c * dx + s * dy
        local_y = -s * dx + c * dy

        # Avoidance logic: Push robot away if too close to tables
        if avoidance_margin > 0.0:
            repulse_x, repulse_y = 0.0, 0.0
            for tname, (cx, cy, hx, hy) in self.table_regions.items():
                tx = base_x - cx
                ty = base_y - cy
                dist_x = abs(tx)
                dist_y = abs(ty)
                thresh_x = hx + avoidance_margin
                thresh_y = hy + avoidance_margin
                
                if dist_x < thresh_x and dist_y < thresh_y:
                    # Calculate penetration depth
                    pen_x = thresh_x - dist_x
                    pen_y = thresh_y - dist_y
                    gain = 1.0  # Keep mild repulsion; hard push causes drift around furniture.
                    
                    # Push away along the axis of least penetration (easiest exit)
                    if pen_x < pen_y:
                        sign = 1.0 if tx > 0 else -1.0
                        repulse_x += sign * pen_x * gain
                    else:
                        sign = 1.0 if ty > 0 else -1.0
                        repulse_y += sign * pen_y * gain
            
            # Add repulsion to local command
            local_x += (c * repulse_x + s * repulse_y)
            local_y += (-s * repulse_x + c * repulse_y)

        vx = float(np.clip(1.05 * local_x, -max_vx, max_vx))
        vy = float(np.clip(1.05 * local_y, -max_vy, max_vy))
        wz = float(np.clip(1.5 * yaw_err, -1.0, 1.0))
        return vx, vy, wz, dist, dx, dy

    def _turn_then_walk_command(
        self,
        max_vx: float,
        max_vy: float,
        avoidance_margin: float = 0.0,
        target_yaw: float = None,
        turn_in_place_threshold: float = 0.22,
        slow_move_threshold: float = 0.10,
        turn_creep_vx: float = 0.08,
    ) -> Tuple[float, float, float, float, float, float]:
        vx, vy, wz, dist, dx, dy = self._navigate_command(
            max_vx=max_vx,
            max_vy=max_vy,
            avoidance_margin=avoidance_margin,
            target_yaw=target_yaw,
        )
        yaw = yaw_from_quat(self.data.qpos[3:7])
        if target_yaw is None:
            desired_yaw = math.atan2(dy, dx) if dist > 0.05 else yaw
        else:
            desired_yaw = float(target_yaw)
        yaw_err = wrap_to_pi(desired_yaw - yaw)
        abs_yaw_err = abs(yaw_err)

        if abs_yaw_err > turn_in_place_threshold:
            min_creep_vx = min(float(turn_creep_vx), 0.22 * dist)
            turn_drive_vx = min(float(max_vx), 0.55 * dist)
            forward_vx = max(float(np.clip(vx, 0.0, max_vx)), turn_drive_vx, min_creep_vx)
            return forward_vx, 0.0, float(np.clip(1.8 * yaw_err, -1.0, 1.0)), dist, dx, dy

        if abs_yaw_err > slow_move_threshold:
            vx *= 0.55
            vy *= 0.18
        else:
            vy *= 0.12

        return vx, vy, wz, dist, dx, dy

    def _check_arm_collision_force(self) -> float:
        vy_adjust = 0.0
        hit_left = False
        hit_right = False
        
        for i in range(self.data.ncon):
            c = self.data.contact[i]
            g1, g2 = int(c.geom1), int(c.geom2)
            
            # Check left arm vs furniture
            if (g1 in self.left_arm_geoms and g2 in self.furniture_geoms) or \
               (g2 in self.left_arm_geoms and g1 in self.furniture_geoms):
                hit_left = True
            
            # Check right arm vs furniture
            if (g1 in self.right_arm_geoms and g2 in self.furniture_geoms) or \
               (g2 in self.right_arm_geoms and g1 in self.furniture_geoms):
                hit_right = True
                
        if hit_left:
            vy_adjust -= 0.07  # Hit left -> Step right (negative Y)
        if hit_right:
            vy_adjust += 0.07  # Hit right -> Step left (positive Y)
            
        return vy_adjust

    def _state_elapsed(self) -> float:
        return float(self.data.time - self.state_t0)

    def _policy_turn_command(
        self, target_yaw: float, forward_vx: float = 0.08, yaw_gain: float = 1.9, max_wz: float = 1.1
    ) -> Tuple[float, float]:
        yaw = yaw_from_quat(self.data.qpos[3:7])
        yaw_err = wrap_to_pi(float(target_yaw) - yaw)
        vx = 0.0 if abs(yaw_err) < 0.10 else float(forward_vx)
        wz = float(np.clip(yaw_gain * yaw_err, -max_wz, max_wz))
        return vx, wz

    def _set_manip_anchor(self) -> None:
        self.manip_anchor_xy = self.manip_anchor_xy_target.copy()
        self.manip_anchor_yaw = float(self.manip_anchor_yaw_target)

    def _set_anchor_to_current_base(self) -> None:
        self.manip_anchor_xy = np.array(self.data.qpos[0:2], dtype=np.float64)
        self.manip_anchor_yaw = float(yaw_from_quat(self.data.qpos[3:7]))

    def _yaw_to_xy(self, target_xy: np.ndarray) -> float:
        base_xy = np.array(self.data.qpos[0:2], dtype=np.float64)
        delta = np.array(target_xy, dtype=np.float64) - base_xy
        return float(math.atan2(delta[1], delta[0]))

    def _set_base_xy_yaw(self, xy: np.ndarray, yaw: float) -> None:
        self.data.qpos[0:2] = np.array(xy, dtype=np.float64)
        h = 0.5 * float(yaw)
        self.data.qpos[3:7] = np.array([math.cos(h), 0.0, 0.0, math.sin(h)], dtype=np.float64)
        self.data.qvel[0:6] = 0.0

    def _damp_base_motion(self, linear_scale: float = 0.15, yaw_scale: float = 0.15) -> None:
        self.data.qvel[0] *= float(linear_scale)
        self.data.qvel[1] *= float(linear_scale)
        self.data.qvel[5] *= float(yaw_scale)

    def _soft_lock_manip_anchor(self, max_xy_step: float = 0.002, max_yaw_step: float = 0.02) -> None:
        return

    def _transport_track_base(self, target_x: float, target_yaw: float, max_x_step: float = 0.015, max_yaw_step: float = 0.02) -> None:
        return

    def _soft_track_base_x(self, target_x: float, max_step: float = 0.0008) -> None:
        return

    def _soft_track_base_xy(self, target_xy: np.ndarray, max_step: float = 0.0012) -> None:
        return

    def _ensure_guidance_renderer(self) -> bool:
        if not self.guidance_camera_ready:
            return False
        if self.guidance_renderer is not None:
            return True
        try:
            self.guidance_renderer = mujoco.Renderer(
                self.model,
                height=int(self.guidance_camera_size[0]),
                width=int(self.guidance_camera_size[1]),
            )
            return True
        except Exception as exc:
            self.guidance_camera_ready = False
            if self.cfg.verbose:
                print(f"[WARN] Camera guidance disabled: {exc}")
            return False

    def _expected_object_rgb(self) -> np.ndarray:
        lookup = {
            "can": np.array([0.80, 0.20, 0.20], dtype=np.float32),
            "milk": np.array([0.95, 0.95, 0.95], dtype=np.float32),
            "bread": np.array([0.90, 0.70, 0.40], dtype=np.float32),
            "lemon": np.array([0.90, 0.90, 0.20], dtype=np.float32),
        }
        return lookup.get(self.cfg.object_name, np.array([0.80, 0.20, 0.20], dtype=np.float32))

    def _camera_id(self, camera_name: str) -> int:
        return int(mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_CAMERA, camera_name))

    def _camera_render_rgb(self, camera_name: str) -> np.ndarray:
        self.guidance_renderer.disable_depth_rendering()
        self.guidance_renderer.disable_segmentation_rendering()
        self.guidance_renderer.update_scene(self.data, camera=camera_name)
        return np.asarray(self.guidance_renderer.render(), dtype=np.uint8)

    def _camera_render_depth(self, camera_name: str) -> np.ndarray:
        self.guidance_renderer.enable_depth_rendering()
        self.guidance_renderer.disable_segmentation_rendering()
        self.guidance_renderer.update_scene(self.data, camera=camera_name)
        depth = np.asarray(self.guidance_renderer.render(), dtype=np.float32)
        self.guidance_renderer.disable_depth_rendering()
        return depth

    def _camera_render_segmentation(self, camera_name: str) -> np.ndarray:
        renderer = self.guidance_renderer
        renderer.disable_depth_rendering()
        renderer.enable_segmentation_rendering()
        renderer.update_scene(self.data, camera=camera_name)
        original_flags = renderer._scene.flags.copy()
        try:
            renderer._scene.flags[mujoco._enums.mjtRndFlag.mjRND_SEGMENT] = True
            renderer._scene.flags[mujoco._enums.mjtRndFlag.mjRND_IDCOLOR] = True
            if renderer._mjr_context is None:
                raise RuntimeError("segmentation render cannot be called after renderer close")
            if renderer._gl_context:
                renderer._gl_context.make_current()
            rgb = np.empty((renderer._height, renderer._width, 3), dtype=np.uint8)
            mujoco._render.mjr_render(renderer._rect, renderer._scene, renderer._mjr_context)
            mujoco._render.mjr_readPixels(rgb, None, renderer._rect, renderer._mjr_context)
            image3 = rgb.astype(np.uint32)
            segimage = (
                image3[:, :, 0]
                + image3[:, :, 1] * (2**8)
                + image3[:, :, 2] * (2**16)
            )
            ngeoms = int(renderer._scene.ngeom)
            segid2output = np.full((ngeoms + 1, 2), fill_value=-1, dtype=np.int32)
            visible_geoms = [g for g in renderer._scene.geoms[:ngeoms] if g.segid != -1]
            if visible_geoms:
                visible_segids = np.array([g.segid + 1 for g in visible_geoms], dtype=np.int32)
                valid_segids = (visible_segids >= 0) & (visible_segids <= ngeoms)
                if np.any(valid_segids):
                    segid2output[visible_segids[valid_segids], 0] = np.array(
                        [g.objid for g in visible_geoms],
                        dtype=np.int32,
                    )[valid_segids]
                    segid2output[visible_segids[valid_segids], 1] = np.array(
                        [g.objtype for g in visible_geoms],
                        dtype=np.int32,
                    )[valid_segids]
            valid_pixels = (segimage >= 0) & (segimage <= ngeoms)
            invalid_pixels = int(np.size(segimage) - int(np.count_nonzero(valid_pixels)))
            if invalid_pixels > 0:
                self._warn_once(
                    f"segmentation_invalid_ids:{camera_name}",
                    (
                        f"[WARN] Segmentation on camera '{camera_name}' produced "
                        f"{invalid_pixels} invalid seg ids; remapping them to background."
                    ),
                )
            seg = np.full(segimage.shape + (2,), fill_value=-1, dtype=np.int32)
            if np.any(valid_pixels):
                seg[valid_pixels] = segid2output[segimage[valid_pixels]]
            if renderer._gl_context:
                seg = np.flipud(seg)
            return seg
        finally:
            np.copyto(renderer._scene.flags, original_flags)
            renderer.disable_segmentation_rendering()

    def _draw_bbox_on_rgb(self, rgb: np.ndarray, x1: int, y1: int, x2: int, y2: int, color: Tuple[int, int, int]) -> np.ndarray:
        out = np.array(rgb, copy=True)
        h, w = out.shape[:2]
        x1 = int(np.clip(x1, 0, w - 1))
        x2 = int(np.clip(x2, 0, w - 1))
        y1 = int(np.clip(y1, 0, h - 1))
        y2 = int(np.clip(y2, 0, h - 1))
        if x2 < x1:
            x1, x2 = x2, x1
        if y2 < y1:
            y1, y2 = y2, y1
        out[y1 : min(h, y1 + 2), x1 : x2 + 1] = color
        out[max(0, y2 - 1) : y2 + 1, x1 : x2 + 1] = color
        out[y1 : y2 + 1, x1 : min(w, x1 + 2)] = color
        out[y1 : y2 + 1, max(0, x2 - 1) : x2 + 1] = color
        return out

    def _write_ppm(self, path: str, rgb: np.ndarray) -> None:
        image = np.asarray(rgb, dtype=np.uint8)
        h, w = image.shape[:2]
        with open(path, "wb") as f:
            f.write(f"P6\n{w} {h}\n255\n".encode("ascii"))
            f.write(np.ascontiguousarray(image).tobytes())

    def _resize_rgb_nearest(self, rgb: np.ndarray, out_h: int, out_w: int) -> np.ndarray:
        image = np.asarray(rgb, dtype=np.uint8)
        in_h, in_w = image.shape[:2]
        out_h = int(max(1, out_h))
        out_w = int(max(1, out_w))
        if in_h == out_h and in_w == out_w:
            return np.array(image, copy=True)
        ys = np.clip(np.round(np.linspace(0, in_h - 1, out_h)).astype(np.int32), 0, in_h - 1)
        xs = np.clip(np.round(np.linspace(0, in_w - 1, out_w)).astype(np.int32), 0, in_w - 1)
        return image[ys][:, xs]

    def _letterbox_rgb_for_yolo(self, rgb: np.ndarray) -> np.ndarray:
        image = np.asarray(rgb, dtype=np.uint8)
        target = int(max(64, self.cfg.vision_yolo_imgsz))
        in_h, in_w = image.shape[:2]
        scale = min(float(target) / max(1, in_h), float(target) / max(1, in_w))
        scaled_h = int(max(1, round(in_h * scale)))
        scaled_w = int(max(1, round(in_w * scale)))
        resized = self._resize_rgb_nearest(image, scaled_h, scaled_w)
        canvas = np.full((target, target, 3), 114, dtype=np.uint8)
        y0 = (target - scaled_h) // 2
        x0 = (target - scaled_w) // 2
        canvas[y0 : y0 + scaled_h, x0 : x0 + scaled_w] = resized
        return canvas

    def _camera_fovy_deg(self, camera_name: str) -> float:
        cam_id = self._camera_id(camera_name)
        return float(self.model.cam_fovy[cam_id])

    def _augment_vision_stats(self, camera_name: str, stats: Dict[str, object]) -> Dict[str, object]:
        height = int(self.guidance_camera_size[0])
        width = int(self.guidance_camera_size[1])
        out = dict(stats)
        out["render_height"] = height
        out["render_width"] = width
        out["render_shape"] = [height, width]
        out["camera_fovy_deg"] = float(self._camera_fovy_deg(camera_name))
        out["yolo_imgsz"] = int(max(64, self.cfg.vision_yolo_imgsz))
        bbox = out.get("bbox_xyxy")
        if isinstance(bbox, (list, tuple)) and len(bbox) == 4:
            x1, y1, x2, y2 = [int(v) for v in bbox]
            bbox_w = max(0, x2 - x1)
            bbox_h = max(0, y2 - y1)
            out["bbox_w_px"] = int(bbox_w)
            out["bbox_h_px"] = int(bbox_h)
            out["bbox_area_ratio"] = float((bbox_w * bbox_h) / max(1.0, float(width * height)))
        else:
            out["bbox_w_px"] = 0
            out["bbox_h_px"] = 0
            out["bbox_area_ratio"] = 0.0
        return out

    def _maybe_write_vision_debug(self, camera_name: str, stats: Dict[str, object]) -> None:
        debug_dir = str(self.cfg.vision_debug_dir).strip()
        if not debug_dir:
            return
        now = float(self.data.time)
        last_write = float(self.vision_debug_last_write.get(camera_name, -1e9))
        if (now - last_write) < float(self.cfg.vision_debug_every_sec):
            return
        if not self._ensure_guidance_renderer():
            return
        try:
            os.makedirs(debug_dir, exist_ok=True)
            rgb_raw = self._camera_render_rgb(camera_name)
            rgb = np.array(rgb_raw, copy=True)
            bbox = stats.get("bbox_xyxy")
            if isinstance(bbox, (list, tuple)) and len(bbox) == 4:
                rgb = self._draw_bbox_on_rgb(
                    rgb,
                    int(bbox[0]),
                    int(bbox[1]),
                    int(bbox[2]),
                    int(bbox[3]),
                    (255, 64, 64),
                )
            prefix = os.path.join(debug_dir, f"vision_{camera_name}_{int(now * 1000):08d}")
            raw_path = prefix + "_raw.ppm"
            annotated_path = prefix + "_annotated.ppm"
            yolo_path = prefix + "_yolo.ppm"
            meta_path = prefix + ".json"
            self._write_ppm(raw_path, rgb_raw)
            self._write_ppm(annotated_path, rgb)
            self._write_ppm(yolo_path, self._letterbox_rgb_for_yolo(rgb_raw))
            with open(meta_path, "w", encoding="utf-8") as f:
                json.dump(
                    {
                        "time": now,
                        "camera_name": camera_name,
                        "state": self.state,
                        "vision_backend": self.cfg.vision_backend,
                        "raw_frame_path": os.path.basename(raw_path),
                        "annotated_frame_path": os.path.basename(annotated_path),
                        "yolo_input_frame_path": os.path.basename(yolo_path),
                        "stats": self._augment_vision_stats(camera_name, stats),
                    },
                    f,
                    ensure_ascii=True,
                    indent=2,
                )
            self.vision_debug_last_write[camera_name] = now
        except Exception as exc:
            if self.cfg.verbose:
                print(f"[WARN] Failed to write vision debug frame: {exc}")

    def _camera_pixel_to_world_xy(self, camera_name: str, px: float, py: float, plane_z: float) -> Optional[np.ndarray]:
        cam_id = self._camera_id(camera_name)
        cam_pos = np.array(self.data.cam_xpos[cam_id], dtype=np.float64)
        cam_rot = np.array(self.data.cam_xmat[cam_id], dtype=np.float64).reshape(3, 3)
        fx, fy, cx, cy, width, height = self._camera_intrinsics(camera_name)
        x = (float(px) - cx) / max(1e-6, fx)
        y = -(float(py) - cy) / max(1e-6, fy)
        ray_cam = np.array([x, y, -1.0], dtype=np.float64)
        ray_cam /= max(1e-8, float(np.linalg.norm(ray_cam)))
        ray_world = cam_rot @ ray_cam
        if abs(float(ray_world[2])) < 1e-6:
            return None
        t = (float(plane_z) - float(cam_pos[2])) / float(ray_world[2])
        if t <= 0.0:
            return None
        hit = cam_pos + t * ray_world
        return np.array([float(hit[0]), float(hit[1])], dtype=np.float64)

    def _camera_intrinsics(self, camera_name: str) -> Tuple[float, float, float, float, int, int]:
        cam_id = self._camera_id(camera_name)
        height = int(self.guidance_camera_size[0])
        width = int(self.guidance_camera_size[1])
        fovy = math.radians(float(self.model.cam_fovy[cam_id]))
        fy = 0.5 * float(height) / max(1e-6, math.tan(0.5 * fovy))
        fx = fy * (float(width) / max(1.0, float(height)))
        cx = 0.5 * (float(width) - 1.0)
        cy = 0.5 * (float(height) - 1.0)
        return float(fx), float(fy), float(cx), float(cy), width, height

    def _camera_point_optical_to_world(self, camera_name: str, point_optical: np.ndarray) -> np.ndarray:
        cam_id = self._camera_id(camera_name)
        cam_pos = np.array(self.data.cam_xpos[cam_id], dtype=np.float64)
        cam_rot = np.array(self.data.cam_xmat[cam_id], dtype=np.float64).reshape(3, 3)
        point_optical = np.asarray(point_optical, dtype=np.float64)
        point_cam = np.array([float(point_optical[0]), -float(point_optical[1]), -float(point_optical[2])], dtype=np.float64)
        return cam_pos + cam_rot @ point_cam

    def _camera_bbox_depth_point_world(self, camera_name: str, bbox_xyxy: List[int]) -> Optional[np.ndarray]:
        if bbox_xyxy is None or len(bbox_xyxy) != 4:
            return None
        depth = self._camera_render_depth(camera_name)
        fx, fy, cx, cy, width, height = self._camera_intrinsics(camera_name)
        x1 = int(np.clip(int(bbox_xyxy[0]), 0, width - 1))
        y1 = int(np.clip(int(bbox_xyxy[1]), 0, height - 1))
        x2 = int(np.clip(int(bbox_xyxy[2]), 0, width - 1))
        y2 = int(np.clip(int(bbox_xyxy[3]), 0, height - 1))
        if x2 < x1:
            x1, x2 = x2, x1
        if y2 < y1:
            y1, y2 = y2, y1
        roi = np.asarray(depth[y1 : y2 + 1, x1 : x2 + 1], dtype=np.float64)
        valid = roi[np.isfinite(roi) & (roi > 0.0)]
        if valid.size <= 0:
            return None
        z = float(np.median(valid))
        u = 0.5 * (x1 + x2)
        v = 0.5 * (y1 + y2)
        x = z * (u - cx) / max(1e-6, fx)
        y = z * (v - cy) / max(1e-6, fy)
        return self._camera_point_optical_to_world(camera_name, np.array([x, y, z], dtype=np.float64))

    def _camera_mask_depth_point_world(self, camera_name: str, mask: np.ndarray) -> Optional[np.ndarray]:
        depth = self._camera_render_depth(camera_name)
        mask_bool = np.asarray(mask, dtype=bool)
        if mask_bool.size == 0 or not np.any(mask_bool):
            return None
        valid = mask_bool & np.isfinite(depth) & (depth > 0.0)
        if not np.any(valid):
            return None
        ys, xs = np.nonzero(valid)
        z = float(np.median(depth[valid]))
        u = float(xs.mean())
        v = float(ys.mean())
        fx, fy, cx, cy, _, _ = self._camera_intrinsics(camera_name)
        x = z * (u - cx) / max(1e-6, fx)
        y = z * (v - cy) / max(1e-6, fy)
        return self._camera_point_optical_to_world(camera_name, np.array([x, y, z], dtype=np.float64))

    def _camera_object_plane_z(self) -> float:
        gid = self._primary_object_collision_geom()
        if gid >= 0:
            return float(self.data.geom_xpos[gid][2])
        return float(self.data.xpos[self.object_body_id][2])

    def _camera_segmentation_stats(self, camera_name: str) -> Dict[str, float]:
        try:
            seg = self._camera_render_segmentation(camera_name)
        except Exception as exc:
            self._warn_once(
                f"segmentation:{camera_name}",
                f"[WARN] Segmentation render failed on camera '{camera_name}', falling back to color stats: {exc}",
            )
            fallback = dict(self._camera_color_stats(camera_name))
            fallback["source"] = "color_fallback"
            return fallback
        mask = (seg[:, :, 1] == self._geom_obj_type_id) & np.isin(seg[:, :, 0], list(self.object_body_geom_ids))
        pixels = int(mask.sum())
        stats: Dict[str, float] = {
            "visible": 0.0,
            "pixels": 0.0,
            "coverage": 0.0,
            "cx": 0.5,
            "cy": 0.5,
            "center_error": 1.0,
            "world_valid": 0.0,
            "world_x": float(self.data.xpos[self.object_body_id][0]),
            "world_y": float(self.data.xpos[self.object_body_id][1]),
            "source": "segmentation",
            "camera_name": camera_name,
            "class_name": str(self.cfg.object_name),
            "score": 1.0,
        }
        if pixels <= 0:
            return stats
        ys, xs = np.nonzero(mask)
        h, w = mask.shape
        x1 = int(xs.min())
        y1 = int(ys.min())
        x2 = int(xs.max())
        y2 = int(ys.max())
        cx_pix = float(xs.mean())
        cy_pix = float(ys.mean())
        cx = float(cx_pix / max(1, w - 1))
        cy = float(cy_pix / max(1, h - 1))
        center_error = float(math.hypot(cx - 0.5, cy - 0.58))
        world_xy = self._camera_pixel_to_world_xy(camera_name, cx_pix, cy_pix, self._camera_object_plane_z())
        stats.update(
            {
                "visible": 1.0,
                "pixels": float(pixels),
                "coverage": float(pixels / float(h * w)),
                "cx": cx,
                "cy": cy,
                "center_error": center_error,
                "bbox_xyxy": [x1, y1, x2, y2],
                "bbox_w_px": int(max(0, x2 - x1)),
                "bbox_h_px": int(max(0, y2 - y1)),
            }
        )
        world_xyz = self._camera_mask_depth_point_world(camera_name, mask)
        if world_xyz is not None:
            stats["world_valid"] = 1.0
            stats["world_x"] = float(world_xyz[0])
            stats["world_y"] = float(world_xyz[1])
            stats["world_z"] = float(world_xyz[2])
            stats["source"] = "segmentation_depth"
        elif world_xy is not None:
            stats["world_valid"] = 1.0
            stats["world_x"] = float(world_xy[0])
            stats["world_y"] = float(world_xy[1])
        return stats

    def _yolo_ros_topics_for_camera(self, camera_name: str) -> Tuple[str, str, str, str, str]:
        if camera_name == self.hand_guidance_camera_name:
            return (
                str(self.cfg.vision_yolo_ros_hand_image_topic),
                str(self.cfg.vision_yolo_ros_hand_depth_topic),
                str(self.cfg.vision_yolo_ros_hand_camera_info_topic),
                str(self.cfg.vision_yolo_ros_hand_detections_topic),
                str(self.cfg.vision_yolo_ros_hand_detections_3d_topic),
            )
        return (
            str(self.cfg.vision_yolo_ros_head_image_topic),
            str(self.cfg.vision_yolo_ros_head_depth_topic),
            str(self.cfg.vision_yolo_ros_head_camera_info_topic),
            str(self.cfg.vision_yolo_ros_head_detections_topic),
            str(self.cfg.vision_yolo_ros_head_detections_3d_topic),
        )

    def _ensure_yolo_ros_bridge(self, camera_name: str):
        if not self._yolo_ros_ready:
            return None
        if camera_name in self._yolo_ros_bridges:
            return self._yolo_ros_bridges[camera_name]
        if YoloRosBridge is None:
            self._yolo_ros_ready = False
            if self.cfg.verbose:
                print("[WARN] yolo_ros backend requested but bridge module is unavailable.")
            return None
        image_topic, depth_topic, camera_info_topic, detections_topic, detections_3d_topic = self._yolo_ros_topics_for_camera(camera_name)
        try:
            bridge = YoloRosBridge(
                node_name=f"mujoco_{camera_name}_bridge",
                image_topic=image_topic,
                depth_topic=depth_topic,
                camera_info_topic=camera_info_topic,
                detections_topic=detections_topic,
                detections_3d_topic=detections_3d_topic,
                image_encoding=str(self.cfg.vision_yolo_ros_encoding),
            )
        except YoloRosUnavailable as exc:
            self._yolo_ros_ready = False
            if self.cfg.verbose:
                print(f"[WARN] yolo_ros backend unavailable: {exc}")
            return None
        self._yolo_ros_bridges[camera_name] = bridge
        return bridge

    def _preferred_detection_class_names(self) -> List[str]:
        configured = [v.strip().lower() for v in str(self.cfg.vision_target_classes).split(",") if v.strip()]
        if configured:
            out: List[str] = []
            for name in configured:
                if name not in out:
                    out.append(name)
            return out
        aliases = {
            "can": ["can", "bottle", "cup"],
            "milk": ["milk", "bottle", "carton"],
            "bread": ["bread", "sandwich"],
            "lemon": ["lemon", "orange"],
        }
        target = str(self.cfg.object_name)
        names = [target]
        names.extend(aliases.get(target, []))
        out: List[str] = []
        for name in names:
            low = str(name).strip().lower()
            if low and low not in out:
                out.append(low)
        return out

    def _select_yolo_ros_detection(self, detections: List[object]):
        if not detections:
            return None
        preferred = self._preferred_detection_class_names()

        def det_key(det) -> Tuple[int, float, float]:
            class_name = str(getattr(det, "class_name", "")).strip().lower()
            is_preferred = 1 if class_name in preferred else 0
            score = float(getattr(det, "score", 0.0))
            area = float(getattr(det, "size_x", 0.0) * getattr(det, "size_y", 0.0))
            return (is_preferred, score, area)

        best = max(detections, key=det_key)
        if det_key(best)[0] <= 0 and preferred:
            return None
        return best

    def _select_yolo_ros_detection_3d(self, detections: List[object]):
        if not detections:
            return None
        preferred = self._preferred_detection_class_names()

        def det_key(det) -> Tuple[int, float, float]:
            class_name = str(getattr(det, "class_name", "")).strip().lower()
            is_preferred = 1 if class_name in preferred else 0
            score = float(getattr(det, "score", 0.0))
            volume = float(
                max(0.0, getattr(det, "size_x", 0.0))
                * max(0.0, getattr(det, "size_y", 0.0))
                * max(0.0, getattr(det, "size_z", 0.0))
            )
            return (is_preferred, score, volume)

        best = max(detections, key=det_key)
        if det_key(best)[0] <= 0 and preferred:
            return None
        return best

    def _camera_yolo_ros_stats(self, camera_name: str) -> Dict[str, float]:
        stats: Dict[str, float] = {
            "visible": 0.0,
            "pixels": 0.0,
            "coverage": 0.0,
            "cx": 0.5,
            "cy": 0.5,
            "center_error": 1.0,
            "world_valid": 0.0,
            "world_x": float(self.data.xpos[self.object_body_id][0]),
            "world_y": float(self.data.xpos[self.object_body_id][1]),
            "source": "yolo_ros",
            "camera_name": camera_name,
            "class_name": "",
            "score": 0.0,
            "world_z": float(self.data.xpos[self.object_body_id][2]),
        }
        bridge = self._ensure_yolo_ros_bridge(camera_name)
        if bridge is None:
            return stats
        try:
            rgb = self._camera_render_rgb(camera_name)
            depth = self._camera_render_depth(camera_name)
            fx, fy, cx, cy, width, height = self._camera_intrinsics(camera_name)
            bridge.publish_rgb(rgb, frame_id=camera_name)
            bridge.publish_depth(depth, frame_id=camera_name, encoding="32FC1")
            bridge.publish_camera_info(width=width, height=height, fx=fx, fy=fy, cx=cx, cy=cy, frame_id=camera_name)
            detections = bridge.latest_detections(max_age_sec=float(self.cfg.vision_yolo_ros_timeout))
            detections_3d = bridge.latest_detections_3d(max_age_sec=float(self.cfg.vision_yolo_ros_timeout))
        except Exception as exc:
            if self.cfg.verbose:
                print(f"[WARN] yolo_ros bridge failed: {exc}")
            self._yolo_ros_ready = False
            return stats
        det3d = self._select_yolo_ros_detection_3d(detections_3d)
        if det3d is not None:
            if str(getattr(det3d, "frame_id", "")).strip() == str(camera_name):
                world_xyz = self._camera_point_optical_to_world(
                    camera_name,
                    np.array(
                        [
                            float(getattr(det3d, "center_x", 0.0)),
                            float(getattr(det3d, "center_y", 0.0)),
                            float(getattr(det3d, "center_z", 0.0)),
                        ],
                        dtype=np.float64,
                    ),
                )
                stats.update(
                    {
                        "visible": 1.0,
                        "world_valid": 1.0,
                        "world_x": float(world_xyz[0]),
                        "world_y": float(world_xyz[1]),
                        "world_z": float(world_xyz[2]),
                        "source": "yolo_ros_3d",
                        "class_name": str(getattr(det3d, "class_name", "")),
                        "score": float(getattr(det3d, "score", 0.0)),
                        "size_x_m": float(getattr(det3d, "size_x", 0.0)),
                        "size_y_m": float(getattr(det3d, "size_y", 0.0)),
                        "size_z_m": float(getattr(det3d, "size_z", 0.0)),
                    }
                )
                return stats
        det = self._select_yolo_ros_detection(detections)
        if det is None:
            return stats
        h, w = self.guidance_camera_size
        cx_pix = float(getattr(det, "center_x", 0.0))
        cy_pix = float(getattr(det, "center_y", 0.0))
        size_x = max(0.0, float(getattr(det, "size_x", 0.0)))
        size_y = max(0.0, float(getattr(det, "size_y", 0.0)))
        cx = float(cx_pix / max(1, w - 1))
        cy = float(cy_pix / max(1, h - 1))
        center_error = float(math.hypot(cx - 0.5, cy - 0.58))
        world_xy = self._camera_pixel_to_world_xy(camera_name, cx_pix, cy_pix, self._camera_object_plane_z())
        stats.update(
            {
                "visible": 1.0,
                "pixels": float(size_x * size_y),
                "coverage": float((size_x * size_y) / max(1.0, float(h * w))),
                "cx": cx,
                "cy": cy,
                "center_error": center_error,
                "class_name": str(getattr(det, "class_name", "")),
                "score": float(getattr(det, "score", 0.0)),
                "bbox_xyxy": [
                    int(round(cx_pix - 0.5 * size_x)),
                    int(round(cy_pix - 0.5 * size_y)),
                    int(round(cx_pix + 0.5 * size_x)),
                    int(round(cy_pix + 0.5 * size_y)),
                ],
                "bbox_w_px": int(round(size_x)),
                "bbox_h_px": int(round(size_y)),
            }
        )
        if world_xy is not None:
            stats["world_valid"] = 1.0
            stats["world_x"] = float(world_xy[0])
            stats["world_y"] = float(world_xy[1])
        world_xyz = self._camera_bbox_depth_point_world(camera_name, stats.get("bbox_xyxy", []))
        if world_xyz is not None:
            stats["world_valid"] = 1.0
            stats["world_x"] = float(world_xyz[0])
            stats["world_y"] = float(world_xyz[1])
            stats["world_z"] = float(world_xyz[2])
            stats["source"] = "yolo_ros_depth_fallback"
        return stats

    def _ensure_yolo_detector(self) -> bool:
        if not self._yolo_ready:
            return False
        if self._yolo_detector is not None:
            return True
        if importlib.util.find_spec("ultralytics") is None:
            self._yolo_ready = False
            if self.cfg.verbose:
                print("[WARN] YOLO vision backend requested but ultralytics is not installed.")
            return False
        try:
            from ultralytics import YOLO

            self._yolo_detector = YOLO(self.cfg.vision_yolo_model)
            return True
        except Exception as exc:
            self._yolo_ready = False
            if self.cfg.verbose:
                print(f"[WARN] Failed to initialize YOLO detector: {exc}")
            return False

    def _camera_yolo_stats(self, camera_name: str) -> Dict[str, float]:
        stats: Dict[str, float] = {
            "visible": 0.0,
            "pixels": 0.0,
            "coverage": 0.0,
            "cx": 0.5,
            "cy": 0.5,
            "center_error": 1.0,
            "world_valid": 0.0,
            "world_x": float(self.data.xpos[self.object_body_id][0]),
            "world_y": float(self.data.xpos[self.object_body_id][1]),
            "source": "yolo",
            "camera_name": camera_name,
            "class_name": "",
            "score": 0.0,
        }
        if not self._ensure_yolo_detector():
            return stats
        rgb = self._camera_render_rgb(camera_name)
        try:
            results = self._yolo_detector.predict(
                source=rgb,
                verbose=False,
                device=self.cfg.vision_yolo_device,
                conf=float(self.cfg.vision_yolo_conf),
                imgsz=int(max(64, self.cfg.vision_yolo_imgsz)),
            )
        except Exception as exc:
            if self.cfg.verbose:
                print(f"[WARN] YOLO inference failed: {exc}")
            self._yolo_ready = False
            return stats
        if not results:
            return stats
        result = results[0]
        boxes = getattr(result, "boxes", None)
        if boxes is None or len(boxes) == 0:
            return stats
        names = getattr(result, "names", {}) or {}
        target_label = str(self.cfg.object_name).lower()
        best = None
        best_score = -1.0
        best_label = ""
        best_conf = 0.0
        for i in range(len(boxes)):
            cls_id = int(boxes.cls[i].item()) if hasattr(boxes, "cls") else -1
            conf = float(boxes.conf[i].item()) if hasattr(boxes, "conf") else 0.0
            label = str(names.get(cls_id, cls_id)).lower()
            if label != target_label and best is not None:
                continue
            xyxy = boxes.xyxy[i].cpu().numpy().astype(np.float64)
            score = conf + (1.0 if label == target_label else 0.0)
            if score > best_score:
                best_score = score
                best = xyxy
                best_label = label
                best_conf = conf
        if best is None:
            return stats
        x1, y1, x2, y2 = [float(v) for v in best]
        h = float(rgb.shape[0])
        w = float(rgb.shape[1])
        cx_pix = 0.5 * (x1 + x2)
        cy_pix = 0.5 * (y1 + y2)
        cx = float(cx_pix / max(1.0, w - 1.0))
        cy = float(cy_pix / max(1.0, h - 1.0))
        area = max(0.0, x2 - x1) * max(0.0, y2 - y1)
        world_xy = self._camera_pixel_to_world_xy(camera_name, cx_pix, cy_pix, self._camera_object_plane_z())
        stats.update(
            {
                "visible": 1.0,
                "pixels": float(area),
                "coverage": float(area / max(1.0, h * w)),
                "cx": cx,
                "cy": cy,
                "center_error": float(math.hypot(cx - 0.5, cy - 0.58)),
                "bbox_xyxy": [int(round(x1)), int(round(y1)), int(round(x2)), int(round(y2))],
                "bbox_w_px": int(max(0.0, x2 - x1)),
                "bbox_h_px": int(max(0.0, y2 - y1)),
                "class_name": best_label,
                "score": float(best_conf),
            }
        )
        if world_xy is not None:
            stats["world_valid"] = 1.0
            stats["world_x"] = float(world_xy[0])
            stats["world_y"] = float(world_xy[1])
        return stats

    def _camera_color_stats(self, camera_name: str) -> Dict[str, float]:
        if self.state in ("step_in_close", "descend_to_grasp", "grasp", "lift"):
            cache_hz = max(1.0, float(self.guidance_camera_hz))
        else:
            cache_hz = 2.0
        cache_key = (camera_name, int(self.data.time * cache_hz))
        cached = self._camera_stats_cache.get(cache_key)
        if cached is not None:
            return cached
        if not self._ensure_guidance_renderer():
            stats = {
                "visible": 0.0,
                "pixels": 0.0,
                "coverage": 0.0,
                "cx": 0.5,
                "cy": 0.5,
                "center_error": 1.0,
                "world_valid": 0.0,
                "world_x": float(self.data.xpos[self.object_body_id][0]),
                "world_y": float(self.data.xpos[self.object_body_id][1]),
                "source": "color",
            }
            self._camera_stats_cache[cache_key] = stats
            return stats
        rgb = self._camera_render_rgb(camera_name).astype(np.float32) / 255.0
        target_rgb = self._expected_object_rgb()
        color_err = np.linalg.norm(rgb - target_rgb[None, None, :], axis=2)
        if self.cfg.object_name == "milk":
            brightness = rgb.mean(axis=2)
            mask = (color_err < 0.22) & (brightness > 0.80)
        elif self.cfg.object_name == "bread":
            mask = (color_err < 0.24) & (rgb[:, :, 0] > rgb[:, :, 2])
        elif self.cfg.object_name == "lemon":
            mask = (color_err < 0.22) & (rgb[:, :, 1] > 0.55)
        else:
            mask = (color_err < 0.24) & (rgb[:, :, 0] > 0.35)
        pixels = int(mask.sum())
        if pixels <= 0:
            stats = {
                "visible": 0.0,
                "pixels": 0.0,
                "coverage": 0.0,
                "cx": 0.5,
                "cy": 0.5,
                "center_error": 1.0,
                "world_valid": 0.0,
                "world_x": float(self.data.xpos[self.object_body_id][0]),
                "world_y": float(self.data.xpos[self.object_body_id][1]),
                "source": "color",
                "camera_name": camera_name,
                "class_name": str(self.cfg.object_name),
                "score": 1.0,
            }
        else:
            ys, xs = np.nonzero(mask)
            h, w = mask.shape
            x1 = int(xs.min())
            y1 = int(ys.min())
            x2 = int(xs.max())
            y2 = int(ys.max())
            cx_pix = float(xs.mean())
            cy_pix = float(ys.mean())
            cx = float(xs.mean() / max(1, w - 1))
            cy = float(ys.mean() / max(1, h - 1))
            center_error = float(math.hypot(cx - 0.5, cy - 0.58))
            stats = {
                "visible": 1.0,
                "pixels": float(pixels),
                "coverage": float(pixels / float(h * w)),
                "cx": cx,
                "cy": cy,
                "center_error": center_error,
                "world_valid": 0.0,
                "world_x": float(self.data.xpos[self.object_body_id][0]),
                "world_y": float(self.data.xpos[self.object_body_id][1]),
                "source": "color",
                "camera_name": camera_name,
                "class_name": str(self.cfg.object_name),
                "score": 1.0,
                "bbox_xyxy": [x1, y1, x2, y2],
            }
            world_xy = self._camera_pixel_to_world_xy(camera_name, cx_pix, cy_pix, self._camera_object_plane_z())
            if world_xy is not None:
                stats["world_valid"] = 1.0
                stats["world_x"] = float(world_xy[0])
                stats["world_y"] = float(world_xy[1])
            self._camera_last_seen[camera_name] = (float(self.data.time), dict(stats))
        if stats["visible"] < 0.5:
            last_seen = self._camera_last_seen.get(camera_name)
            if last_seen is not None:
                seen_t, seen_stats = last_seen
                if (float(self.data.time) - float(seen_t)) <= 1.20:
                    stats = dict(seen_stats)
                    stats["visible"] = 0.6
                    stats["pixels"] = max(1.0, 0.45 * float(seen_stats["pixels"]))
                    stats["coverage"] = 0.45 * float(seen_stats["coverage"])
        self._camera_stats_cache[cache_key] = stats
        return stats

    def _camera_object_stats(self, camera_name: str) -> Dict[str, float]:
        if self.state in (
            "step_in_close",
            "descend_to_grasp",
            "grasp",
            "lift",
            "observe_target",
            "direct_pregrasp",
            "direct_descend",
            "direct_insert",
            "direct_close",
        ):
            cache_hz = max(1.0, float(self.guidance_camera_hz))
        else:
            cache_hz = 2.0
        cache_key = (f"{self.cfg.vision_backend}:{camera_name}", int(self.data.time * cache_hz))
        cached = self._camera_stats_cache.get(cache_key)
        if cached is not None:
            return cached
        if not self._ensure_guidance_renderer():
            stats = {
                "visible": 0.0,
                "pixels": 0.0,
                "coverage": 0.0,
                "cx": 0.5,
                "cy": 0.5,
                "center_error": 1.0,
                "world_valid": 0.0,
                "world_x": float(self.data.xpos[self.object_body_id][0]),
                "world_y": float(self.data.xpos[self.object_body_id][1]),
                "source": str(self.cfg.vision_backend),
            }
            self._camera_stats_cache[cache_key] = stats
            return stats
        if self.cfg.vision_backend == "yolo_ros":
            stats = self._camera_yolo_ros_stats(camera_name)
            if stats["visible"] < 0.5:
                stats = self._camera_segmentation_stats(camera_name)
                stats["source"] = "segmentation_fallback"
        elif self.cfg.vision_backend == "yolo":
            stats = self._camera_yolo_stats(camera_name)
            if stats["visible"] < 0.5:
                stats = self._camera_segmentation_stats(camera_name)
                stats["source"] = "segmentation_fallback"
        elif self.cfg.vision_backend == "color":
            stats = self._camera_color_stats(camera_name)
        elif self.cfg.vision_backend == "sim_state":
            stats = {
                "visible": 1.0,
                "pixels": 1.0,
                "coverage": 1.0,
                "cx": 0.5,
                "cy": 0.5,
                "center_error": 0.0,
                "world_valid": 1.0,
                "world_x": float(self.data.xpos[self.object_body_id][0]),
                "world_y": float(self.data.xpos[self.object_body_id][1]),
                "source": "sim_state",
            }
        else:
            stats = self._camera_segmentation_stats(camera_name)
        stats = self._augment_vision_stats(camera_name, stats)
        if stats["visible"] > 0.5:
            self._camera_last_seen[camera_name] = (float(self.data.time), dict(stats))
        elif camera_name in self._camera_last_seen:
            seen_t, seen_stats = self._camera_last_seen[camera_name]
            if (float(self.data.time) - float(seen_t)) <= 1.0:
                stats = dict(seen_stats)
                stats["visible"] = 0.6
                stats["pixels"] = max(1.0, 0.45 * float(seen_stats.get("pixels", 1.0)))
                stats["coverage"] = 0.45 * float(seen_stats.get("coverage", 0.0))
        self.latest_vision_stats[camera_name] = dict(stats)
        if stats.get("visible", 0.0) > 0.5 or self.state == "observe_target":
            self._maybe_write_vision_debug(camera_name, stats)
        self._camera_stats_cache[cache_key] = stats
        return stats

    def _best_camera_object_stats(self) -> Dict[str, float]:
        hand = self._camera_object_stats(self.hand_guidance_camera_name)
        head = self._camera_object_stats(self.guidance_camera_name)
        hand_q = self._vision_stats_quality(hand)
        head_q = self._vision_stats_quality(head)
        if self.state in ("direct_pregrasp", "direct_descend", "direct_insert", "direct_close"):
            if float(hand.get("visible", 0.0)) > 0.5 and hand_q >= (head_q - 0.20):
                return hand
        if self.state in ("observe_target", "direct_orient", "direct_pregrasp"):
            if float(head.get("visible", 0.0)) > 0.5:
                return head
            if head_q >= (hand_q - 0.15):
                return head
        return hand if hand_q >= head_q else head

    def _camera_pick_gate(self) -> Dict[str, object]:
        head = self._camera_object_stats(self.guidance_camera_name)
        hand = self._camera_object_stats(self.hand_guidance_camera_name)
        head_ready = bool(head["visible"] > 0.5 and head["pixels"] >= 1.0 and head["center_error"] <= 0.50)
        hand_ready = bool(hand["visible"] > 0.5 and hand["pixels"] >= 1.0 and hand["center_error"] <= 0.54)
        return {
            "head": head,
            "hand": hand,
            "head_ready": head_ready,
            "hand_ready": hand_ready,
            "ready": head_ready or hand_ready,
        }

    def _apply_camera_guided_approach(self, vision: Dict[str, object]) -> None:
        target_xy = np.array(self.final_approach_xy, dtype=np.float64)
        x_lo = float(self.object_xy[0] - 0.10)
        x_hi = float(self.object_xy[0] + 0.10)
        final_y = float(self.final_approach_xy[1])

        hand = vision["hand"]
        head = vision["head"]

        if hand["visible"] > 0.5 and hand["pixels"] >= 1.0:
            x_err = float(hand["cx"] - 0.50)
            y_err = float(0.60 - hand["cy"])
            target_xy[0] = float(np.clip(self.pick_lane_x - 0.10 * x_err, x_lo, x_hi))
            target_xy[1] = float(
                np.clip(
                    final_y + self.approach_sign * 0.025 * y_err,
                    min(final_y - 0.02, final_y + 0.02),
                    max(final_y - 0.02, final_y + 0.02),
                )
            )
        elif head["visible"] > 0.5 and head["pixels"] >= 1.0:
            x_err = float(head["cx"] - 0.50)
            y_err = float(0.56 - head["cy"])
            target_xy[0] = float(np.clip(self.pick_lane_x - 0.12 * x_err, x_lo, x_hi))
            target_xy[1] = float(
                np.clip(
                    final_y + self.approach_sign * 0.035 * y_err,
                    min(final_y - 0.03, final_y + 0.03),
                    max(final_y - 0.03, final_y + 0.03),
                )
            )

        self.approach_xy = 0.65 * np.array(self.approach_xy, dtype=np.float64) + 0.35 * target_xy

    def _camera_alignment_score(self, vision: Dict[str, object]) -> float:
        hand = vision["hand"]
        head = vision["head"]
        if hand["visible"] > 0.5 and hand["pixels"] >= 1.0:
            return float(hand["center_error"])
        if head["visible"] > 0.5 and head["pixels"] >= 1.0:
            return float(head["center_error"])
        return 1.0

    def _update_object_centric_approach(self, xy_gain: float = 0.85) -> None:
        site_xy = np.array(self.data.site_xpos[self.grasp_site_id][:2], dtype=np.float64)
        obj_xy = np.array(self.data.xpos[self.object_body_id][:2], dtype=np.float64)
        site_err = obj_xy - site_xy
        target_xy = self.final_approach_xy.copy()
        target_xy[0] = float(
            np.clip(
                self.pick_lane_x + xy_gain * site_err[0],
                obj_xy[0] - 0.05,
                obj_xy[0] + 0.07,
            )
        )
        target_y_center = float(self.final_approach_xy[1])
        target_y_min = target_y_center - 0.03
        target_y_max = target_y_center + 0.03
        target_xy[1] = float(
            np.clip(
                target_y_center + xy_gain * site_err[1],
                min(target_y_min, target_y_max),
                max(target_y_min, target_y_max),
            )
        )
        self.approach_xy = 0.6 * np.array(self.approach_xy, dtype=np.float64) + 0.4 * target_xy

    def _hand_object_contact_hits(self) -> int:
        hits = 0
        for i in range(self.data.ncon):
            c = self.data.contact[i]
            g1 = int(c.geom1)
            g2 = int(c.geom2)
            if (g1 in self.right_grasp_geom_ids and g2 in self.object_geom_ids) or (
                g2 in self.right_grasp_geom_ids and g1 in self.object_geom_ids
            ):
                hits += 1
        return hits

    def _object_contact_hits(self, target_geoms: Set[int]) -> int:
        hits = 0
        for i in range(self.data.ncon):
            c = self.data.contact[i]
            g1 = int(c.geom1)
            g2 = int(c.geom2)
            if (g1 in self.object_geom_ids and g2 in target_geoms) or (g2 in self.object_geom_ids and g1 in target_geoms):
                hits += 1
        return hits

    def _right_finger_contact_summary(self, include_palm: bool = False) -> Dict[str, int]:
        summary: Dict[str, int] = {
            "thumb": 0,
            "index": 0,
            "middle": 0,
            "ring": 0,
            "pinky": 0,
        }
        if include_palm:
            summary["palm"] = 0
        for i in range(self.data.ncon):
            c = self.data.contact[i]
            g1 = int(c.geom1)
            g2 = int(c.geom2)
            if g1 in self.object_geom_ids:
                hand_gid = g2
            elif g2 in self.object_geom_ids:
                hand_gid = g1
            else:
                continue
            group = self._geom_finger_group(hand_gid)
            if group is None:
                continue
            if group == "palm" and not include_palm:
                continue
            if group in summary:
                summary[group] += 1
        return summary

    def _right_finger_contact_count(self, summary: Optional[Dict[str, int]] = None, include_thumb: bool = True) -> int:
        if summary is None:
            summary = self._right_finger_contact_summary()
        fingers = ("thumb", "index", "middle", "ring", "pinky")
        if not include_thumb:
            fingers = tuple(name for name in fingers if name != "thumb")
        return int(sum(int(summary.get(name, 0) > 0) for name in fingers))

    def _min_hand_object_geom_distance(self, distmax: float = 0.20) -> float:
        return self._min_geom_set_object_distance(self.right_grasp_geom_ids, distmax=distmax)

    def _geom_name(self, gid: int) -> str:
        return mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_GEOM, int(gid)) or str(int(gid))

    def _min_geom_set_object_distance(self, geom_ids: Set[int], distmax: float = 0.20) -> float:
        best = float(distmax)
        for hand_gid in geom_ids:
            for obj_gid in self.object_geom_ids:
                hand_contype = int(self.model.geom_contype[hand_gid])
                hand_conaffinity = int(self.model.geom_conaffinity[hand_gid])
                obj_contype = int(self.model.geom_contype[obj_gid])
                obj_conaffinity = int(self.model.geom_conaffinity[obj_gid])
                if not ((hand_contype & obj_conaffinity) or (obj_contype & hand_conaffinity)):
                    continue
                dist = float(mujoco.mj_geomDistance(self.model, self.data, hand_gid, obj_gid, distmax, None))
                if dist < best:
                    best = dist
        return best

    def _min_geom_set_object_pair(self, geom_ids: Set[int], distmax: float = 0.20) -> Optional[Tuple[str, str, float]]:
        best = float(distmax)
        best_pair: Optional[Tuple[str, str, float]] = None
        for hand_gid in geom_ids:
            for obj_gid in self.object_geom_ids:
                hand_contype = int(self.model.geom_contype[hand_gid])
                hand_conaffinity = int(self.model.geom_conaffinity[hand_gid])
                obj_contype = int(self.model.geom_contype[obj_gid])
                obj_conaffinity = int(self.model.geom_conaffinity[obj_gid])
                if not ((hand_contype & obj_conaffinity) or (obj_contype & hand_conaffinity)):
                    continue
                dist = float(mujoco.mj_geomDistance(self.model, self.data, hand_gid, obj_gid, distmax, None))
                if dist < best:
                    best = dist
                    best_pair = (self._geom_name(hand_gid), self._geom_name(obj_gid), dist)
        return best_pair

    def _contact_geom_set_object_pair(self, geom_ids: Set[int]) -> Optional[Tuple[str, str, float]]:
        best_pair: Optional[Tuple[str, str, float]] = None
        best_dist = math.inf
        for i in range(self.data.ncon):
            c = self.data.contact[i]
            g1 = int(c.geom1)
            g2 = int(c.geom2)
            if g1 in geom_ids and g2 in self.object_geom_ids:
                pair = (self._geom_name(g1), self._geom_name(g2), float(c.dist))
            elif g2 in geom_ids and g1 in self.object_geom_ids:
                pair = (self._geom_name(g2), self._geom_name(g1), float(c.dist))
            else:
                continue
            if pair[2] < best_dist:
                best_dist = pair[2]
                best_pair = pair
        return best_pair

    def _direct_pick_proximity_distance(self, distmax: float = 0.20) -> float:
        return self._min_geom_set_object_distance(self.right_direct_proximity_geom_ids, distmax=distmax)

    def _direct_pick_tip_distance(self, distmax: float = 0.20) -> float:
        return self._min_geom_set_object_distance(self.right_direct_tip_geom_ids, distmax=distmax)

    def _direct_pick_palm_distance(self, distmax: float = 0.20) -> float:
        return self._min_geom_set_object_distance(set(self.palm_pad_geom_ids), distmax=distmax)

    def _direct_pick_palm_hits(self) -> int:
        return self._object_contact_hits(set(self.palm_pad_geom_ids))

    def _reach_site_xy_dist(self) -> float:
        site_xy = np.array(self.data.site_xpos[self.reach_site_id][:2], dtype=np.float64)
        obj_xy = np.array(self.data.xpos[self.object_body_id][:2], dtype=np.float64)
        return float(np.linalg.norm(site_xy - obj_xy))

    def _reach_site_dist3(self) -> float:
        site = np.array(self.data.site_xpos[self.reach_site_id], dtype=np.float64)
        obj = np.array(self.data.xpos[self.object_body_id], dtype=np.float64)
        return float(np.linalg.norm(site - obj))

    def _reach_site_past_table_edge(self, margin: float = 0.02) -> bool:
        site_y = float(self.data.site_xpos[self.reach_site_id][1])
        near_edge_y = float(self.table_xy[1] + self.approach_sign * self.table_half_y)
        return bool(self.approach_sign * (site_y - near_edge_y) <= -float(margin))

    def _attachment_contact_ok(self) -> bool:
        hand_obj_contacts = self._hand_object_contact_hits()
        hand_obj_geom_dist = self._min_hand_object_geom_distance(distmax=0.12)
        return bool(
            hand_obj_contacts >= 1
            and hand_obj_geom_dist < 0.006
            and self._min_palm_clearance_z() > (self.table_top_z - 0.010)
        )

    def _physical_hold_ok(self, min_lift: float = 0.025) -> bool:
        touch = self._right_touch_summary()
        finger_contact_summary = self._right_finger_contact_summary()
        geom_finger_count = self._right_finger_contact_count(finger_contact_summary)
        finger_touch_count = max(self._right_finger_touch_count(touch), geom_finger_count)
        hand_obj_contacts = self._hand_object_contact_hits()
        tip_contact_hits = self._object_contact_hits(self.right_direct_tip_geom_ids)
        hand_obj_geom_dist = self._min_hand_object_geom_distance(distmax=0.12)
        site_dist3 = self._grasp_site_dist3()
        site_xy_dist = self._grasp_site_xy_dist()
        z_gap = abs(float(self.data.site_xpos[self.grasp_site_id][2] - self.data.xpos[self.object_body_id][2]))
        obj_z = float(self.data.xpos[self.object_body_id][2])
        obj_speed = float(np.linalg.norm(self.data.qvel[self.object_vadr : self.object_vadr + 3]))
        object_table_hits = self._object_contact_hits({self.table_top_geom_id, self.drop_table_top_geom_id})
        direct_multifinger_ok = self._direct_multifinger_grasp_ready(
            touch=touch,
            contact_hits=hand_obj_contacts,
            tip_contact_hits=tip_contact_hits,
        )
        tip_wrap_ready = bool(
            tip_contact_hits >= 4
            and hand_obj_contacts >= 8
            and hand_obj_geom_dist < 0.010
            and site_xy_dist < 0.092
            and site_dist3 < 0.118
        )
        thumb_wrap = bool(float(touch["thumb"]) > 1e-5 or finger_contact_summary["thumb"] > 0)
        tactile_ok = (touch["palm"] > 1e-5 or finger_touch_count >= 2 or (thumb_wrap and geom_finger_count >= 3))
        dense_contact_ok = (
            hand_obj_contacts >= 3
            and hand_obj_geom_dist < 0.004
            and site_xy_dist < 0.085
            and z_gap < 0.070
        )
        if self.state.startswith("direct_"):
            tactile_ok = bool(direct_multifinger_ok or tip_wrap_ready)
            dense_contact_ok = bool(
                direct_multifinger_ok
                or tip_wrap_ready
                or (
                    hand_obj_contacts >= 5
                    and finger_touch_count >= 2
                    and thumb_wrap
                    and hand_obj_geom_dist < 0.006
                    and site_xy_dist < 0.080
                    and z_gap < 0.065
                )
                or (
                    hand_obj_contacts >= 10
                    and geom_finger_count >= 2
                    and hand_obj_geom_dist < 0.008
                    and site_xy_dist < 0.085
                    and z_gap < 0.060
                )
            )
        return bool(
            obj_z > (self.table_top_z + min_lift)
            and object_table_hits == 0
            and hand_obj_contacts >= 1
            and hand_obj_geom_dist < 0.010
            and site_dist3 < 0.11
            and site_xy_dist < 0.09
            and obj_speed < 0.90
            and (tactile_ok or dense_contact_ok)
        )

    def _update_attachment_validity(self) -> None:
        if self.state not in (
            "lift",
            "hold",
            "turn_to_drop",
            "carry_to_drop",
            "approach_drop",
            "place",
            "direct_insert",
            "direct_close",
            "direct_lift",
            "direct_hold",
        ):
            self.attached = False
            self.attached_contact_loss_frames = 0
            return
        if self._physical_hold_ok():
            self.attached = True
            self.attached_contact_loss_frames = 0
            return
        if not self.attached:
            self.attached_contact_loss_frames = 0
            return
        self.attached_contact_loss_frames += 1
        loss_limit = 60 if self.state in ("grasp", "lift", "hold", "direct_close", "direct_lift", "direct_hold") else 12
        if self.attached_contact_loss_frames >= loss_limit:
            self._release_object_weld()

    def _stabilize_object_pregrasp(self) -> None:
        return

    def _set_state(self, new_state: str) -> None:
        self.state = new_state
        self.state_t0 = float(self.data.time)
        full_grasp_contact = new_state in (
            "step_in_close",
            "descend_to_grasp",
            "grasp",
            "lift",
            "hold",
            "turn_to_drop",
            "carry_to_drop",
            "approach_drop",
            "place",
            "release",
            "direct_close",
            "direct_lift",
            "direct_hold",
        )
        direct_guard_contact = new_state in (
            "direct_pregrasp",
            "direct_descend",
            "direct_insert",
        )
        direct_tip_only_contact = new_state in (
            "observe_target",
            "direct_orient",
        )
        direct_guard_only_contact = new_state in (
            "direct_pregrasp",
            "direct_descend",
            "direct_insert",
        )
        self._set_grasp_contact_mode(enabled=full_grasp_contact)
        self._set_direct_approach_collision_mode(enabled=(not direct_tip_only_contact) and (not direct_guard_only_contact))
        if full_grasp_contact:
            self._set_pregrasp_guard_mode("full")
        elif new_state in ("direct_pregrasp", "direct_descend"):
            self._set_pregrasp_guard_mode("palm")
        elif new_state == "direct_insert":
            self._set_pregrasp_guard_mode("palm")
        elif direct_guard_contact:
            self._set_pregrasp_guard_mode("partial")
        elif new_state == "step_in_close":
            self._set_pregrasp_guard_mode("partial")
        else:
            self._set_pregrasp_guard_mode("off")
        if new_state != "direct_insert":
            self.direct_insert_palm_enabled = False
            self.direct_insert_palm_only = False
            self.direct_insert_wrap_opened = False
        if new_state not in ("grasp", "direct_close"):
            self.grasp_contact_start = None
            self.attach_confirm_frames = 0
        if new_state not in (
            "lift",
            "hold",
            "turn_to_drop",
            "carry_to_drop",
            "approach_drop",
            "place",
            "release",
            "direct_insert",
            "direct_close",
            "direct_lift",
            "direct_hold",
        ):
            self.attached_contact_loss_frames = 0
            self.attached = False
        if new_state == "raise_hand":
            self._set_anchor_to_current_base()
            self._refresh_pick_targets()
            self._snapshot_object_reference(reset_lift_metrics=True)
            self._refresh_runtime_pick_poses(force=True)
        elif new_state == "grasp":
            self._set_anchor_to_current_base()
            self._refresh_pick_targets()
            self.grasp_start_pose = self._current_right_arm_qpos()
            self._refresh_runtime_pick_poses(force=True)
        elif new_state == "lift":
            self.lift_start_pose = self._current_right_arm_qpos()
        elif new_state == "hold":
            self.hold_start_pose = self._current_right_arm_qpos()
        elif new_state == "turn_to_table":
            self._set_anchor_to_current_base()
        elif new_state == "step_in_close":
            self._refresh_pick_targets()
            self.approach_xy = self.final_approach_xy.copy()
            self._snapshot_object_reference(reset_lift_metrics=False)
            self.close_best_site_dist3 = math.inf
            self.close_best_site_xy = math.inf
            self.close_best_time = float(self.data.time)
            self._refresh_runtime_pick_poses(force=True)
        elif new_state == "descend_to_grasp":
            self._set_anchor_to_current_base()
            self._refresh_pick_targets()
            self.descend_start_pose = self._current_right_arm_qpos()
            self._refresh_runtime_pick_poses(force=True)
        elif new_state == "retry_recover":
            self._set_anchor_to_current_base()
            self._snapshot_object_reference(reset_lift_metrics=False)
            self._refresh_runtime_pick_poses(force=True)
        elif new_state == "turn_to_pick":
            self._set_anchor_to_current_base()
            self.manip_anchor_yaw = self.manip_anchor_yaw_target
        elif new_state == "turn_to_drop":
            self._set_anchor_to_current_base()
            self.manip_anchor_yaw = self._yaw_to_xy(self.drop_standoff_xy)
        elif new_state == "place":
            self._set_anchor_to_current_base()
        elif new_state == "carry_to_drop":
            self.approach_xy = self.drop_standoff_xy.copy()
        elif new_state == "approach_drop":
            self.approach_xy = self.drop_final_xy.copy()
        elif new_state == "approach_object":
            self.approach_xy = np.array([float(self.data.qpos[0]), self.final_approach_xy[1]], dtype=np.float64)
        elif new_state == "observe_target":
            self.observe_target_frames = 0
            self.observe_target_locked = bool(self.cfg.vision_backend == "sim_state")
            self.observe_target_confidence = 1.0 if self.observe_target_locked else 0.0
            self.observe_target_center_error = 1.0
            self.observe_target_source = str(self.cfg.vision_backend)
            self.observe_target_world_valid = bool(self.cfg.vision_backend == "sim_state")
            self.observe_target_xy_locked = np.asarray(self.vision_object_xy, dtype=np.float64).copy()
            self.observe_target_z_locked = float(self.vision_object_z)
            self.observe_target_locked_stats = {}
            self._set_anchor_to_current_base()
        elif new_state == "direct_orient":
            self._set_anchor_to_current_base()
            self._snapshot_object_reference(reset_lift_metrics=True)
            self.direct_close_counter = 0
            self.direct_lift_counter = 0
            self.direct_failures = 0
            self.direct_pose_refresh_time = -1.0
            self.direct_close_palm_capture_latched = False
        elif new_state == "direct_pregrasp":
            self._set_anchor_to_current_base()
            self._snapshot_object_reference(reset_lift_metrics=True)
            self.direct_close_counter = 0
            self.direct_lift_counter = 0
            self.direct_close_palm_capture_latched = False
        elif new_state == "direct_descend":
            self._set_anchor_to_current_base()
            self.direct_close_counter = 0
            self.direct_descend_ready_frames = 0
            self.direct_close_palm_capture_latched = False
        elif new_state == "direct_insert":
            self._set_anchor_to_current_base()
            self.direct_insert_ready_frames = 0
            self.direct_close_counter = 0
            self.direct_insert_wrap_opened = False
            self.direct_close_palm_capture_latched = False
        elif new_state == "direct_close":
            self._set_anchor_to_current_base()
            self.grasp_contact_start = None
            self.attach_confirm_frames = 0
            self.direct_close_counter = 0
            self.direct_close_entry_site_pos_w = np.array(self.data.site_xpos[self.grasp_site_id], dtype=np.float64)
            self.direct_close_entry_obj_pos_w = np.array(self.data.xpos[self.object_body_id], dtype=np.float64)
            self.direct_close_entry_tip_min_dist = float(self._direct_pick_tip_distance(distmax=0.08))
            self.direct_close_entry_palm_min_dist = float(self._direct_pick_palm_distance(distmax=0.08))
            close_seed = self._current_right_arm_qpos()
            self.direct_close_pose = self._stabilize_right_wrist_pose(
                close_seed,
                self.direct_insert_pose,
                wrist_blend=0.06,
            )
        elif new_state == "direct_lift":
            self.lift_start_pose = self._current_right_arm_qpos()
            self.direct_lift_counter = 0
            self.direct_close_palm_capture_latched = False
        elif new_state == "direct_hold":
            self.hold_start_pose = self._current_right_arm_qpos()
            self.direct_close_palm_capture_latched = False
        if self.cfg.verbose:
            print(f"[STATE] -> {new_state} at t={self.data.time:.2f}")

    def _grasp_site_xy_dist(self) -> float:
        site_xy = np.array(self.data.site_xpos[self.grasp_site_id][:2], dtype=np.float64)
        obj_xy = np.array(self.data.xpos[self.object_body_id][:2], dtype=np.float64)
        return float(np.linalg.norm(site_xy - obj_xy))

    def _grasp_site_dist3(self) -> float:
        site = np.array(self.data.site_xpos[self.grasp_site_id], dtype=np.float64)
        obj = np.array(self.data.xpos[self.object_body_id], dtype=np.float64)
        return float(np.linalg.norm(site - obj))

    def _min_hand_clearance_z(self) -> float:
        if not self.hand_clearance_site_ids:
            return float(self.data.site_xpos[self.grasp_site_id][2])
        return float(min(float(self.data.site_xpos[sid][2]) for sid in self.hand_clearance_site_ids))

    def _min_palm_clearance_z(self) -> float:
        if not self.palm_clearance_site_ids:
            return self._min_hand_clearance_z()
        return float(min(float(self.data.site_xpos[sid][2]) for sid in self.palm_clearance_site_ids))

    def _touch_value(self, name: str) -> float:
        sid = self.touch_sensor_ids[name]
        adr = int(self.model.sensor_adr[sid])
        dim = int(self.model.sensor_dim[sid])
        return float(np.sum(np.abs(self.data.sensordata[adr : adr + dim])))

    def _right_touch_summary(self) -> Dict[str, float]:
        return {
            "palm": self._touch_value("r_touch_palm"),
            "thumb": self._touch_value("r_touch_th"),
            "index": self._touch_value("r_touch_if"),
            "middle": self._touch_value("r_touch_mf"),
            "ring": self._touch_value("r_touch_rf"),
            "pinky": self._touch_value("r_touch_pf"),
        }

    def _snapshot_object_reference(self, reset_lift_metrics: bool = False) -> None:
        self.object_home_pos = np.array(self.data.xpos[self.object_body_id], dtype=np.float64)
        self.object_home_quat = np.array(self.data.xquat[self.object_body_id], dtype=np.float64)
        self.close_in_object_xy_ref = self.object_home_pos[:2].copy()
        if reset_lift_metrics:
            self.object_start_z = float(self.data.xpos[self.object_body_id][2])
            self.max_object_z = self.object_start_z

    def _right_finger_touch_count(self, touch: Dict[str, float] = None, threshold: float = 1e-5) -> int:
        if touch is None:
            touch = self._right_touch_summary()
        return int(sum(float(touch[name]) > threshold for name in ("thumb", "index", "middle", "ring", "pinky")))

    def _direct_multifinger_grasp_ready(
        self,
        touch: Dict[str, float] = None,
        contact_hits: Optional[int] = None,
        tip_contact_hits: Optional[int] = None,
    ) -> bool:
        if touch is None:
            touch = self._right_touch_summary()
        if contact_hits is None:
            contact_hits = self._hand_object_contact_hits()
        if tip_contact_hits is None:
            tip_contact_hits = self._object_contact_hits(self.right_direct_tip_geom_ids)
        finger_contact_summary = self._right_finger_contact_summary()
        geom_finger_count = self._right_finger_contact_count(finger_contact_summary)
        support_contact_count = self._right_finger_contact_count(finger_contact_summary, include_thumb=False)
        finger_touch_count = max(self._right_finger_touch_count(touch), geom_finger_count)
        thumb_touch = bool(float(touch["thumb"]) > 1e-5 or finger_contact_summary["thumb"] > 0)
        index_middle_touch = bool(
            float(touch["index"]) > 1e-5
            or float(touch["middle"]) > 1e-5
            or finger_contact_summary["index"] > 0
            or finger_contact_summary["middle"] > 0
        )
        hand_obj_geom_dist = self._min_hand_object_geom_distance(distmax=0.12)
        corridor = self._thumb_index_middle_corridor_metrics(np.asarray(self.data.xpos[self.object_body_id], dtype=np.float64))
        palm_frame = self._object_palm_frame_metrics()
        tip_wrap_ready = bool(
            tip_contact_hits >= 4
            and contact_hits >= 8
            and hand_obj_geom_dist < 0.010
            and self._grasp_site_xy_dist() < 0.092
            and self._grasp_site_dist3() < 0.118
        )
        geom_wrap_ready = bool(
            palm_frame["seated"] > 0.5
            and thumb_touch
            and index_middle_touch
            and geom_finger_count >= 3
            and support_contact_count >= 2
            and contact_hits >= 4
            and hand_obj_geom_dist < 0.014
            and self._grasp_site_xy_dist() < 0.095
            and self._grasp_site_dist3() < 0.120
        )
        pocket_wrap_ready = bool(
            palm_frame["near_seated"] > 0.5
            and support_contact_count >= 2
            and geom_finger_count >= 2
            and contact_hits >= 10
            and hand_obj_geom_dist < 0.008
            and self._grasp_site_xy_dist() < 0.090
            and self._grasp_site_dist3() < 0.115
        )
        return bool(
            (
                corridor["inside"] > 0.5
                and thumb_touch
                and index_middle_touch
                and finger_touch_count >= 2
                and contact_hits >= 2
                and hand_obj_geom_dist < 0.018
                and self._grasp_site_xy_dist() < 0.095
                and self._grasp_site_dist3() < 0.120
                and (tip_contact_hits >= 1 or finger_touch_count >= 3)
            )
            or (
                corridor["inside"] > 0.5
                and tip_contact_hits >= 4
                and contact_hits >= 8
                and hand_obj_geom_dist < 0.010
                and self._grasp_site_xy_dist() < 0.092
                and self._grasp_site_dist3() < 0.118
            )
            or tip_wrap_ready
            or geom_wrap_ready
            or pocket_wrap_ready
        )

    def _palm_alignment_ok(self, xy_tol: float = 0.065, z_tol: float = 0.060) -> bool:
        site = np.array(self.data.site_xpos[self.grasp_site_id], dtype=np.float64)
        obj = np.array(self.data.xpos[self.object_body_id], dtype=np.float64)
        reach_z = float(self.data.site_xpos[self.reach_site_id][2])
        site_z = float(site[2])
        return bool(
            np.linalg.norm(site[:2] - obj[:2]) < xy_tol
            and abs(site_z - float(obj[2])) < z_tol
            and site_z > (self.table_top_z + 0.030)
            and reach_z > (self.table_top_z + 0.060)
        )

    def _object_grasp_target_pos(self) -> np.ndarray:
        obj = np.array(self.data.xpos[self.object_body_id], dtype=np.float64)
        z_offsets = {
            "can": 0.010,
            "milk": 0.062,
            "bread": 0.032,
            "lemon": 0.028,
        }
        depth_offsets = {
            "can": -0.035,
            "milk": 0.034,
            "bread": 0.018,
            "lemon": 0.015,
        }
        target = np.array(
            [
                float(obj[0]),
                float(obj[1] + self.approach_sign * depth_offsets.get(self.cfg.object_name, 0.020)),
                float(max(obj[2] + z_offsets.get(self.cfg.object_name, 0.020), self.table_top_z + 0.055)),
            ],
            dtype=np.float64,
        )
        return target

    def _object_hover_target_pos(self) -> np.ndarray:
        obj = np.array(self.data.xpos[self.object_body_id], dtype=np.float64)
        z_offsets = {
            "can": 0.18,
            "milk": 0.20,
            "bread": 0.16,
            "lemon": 0.16,
        }
        depth_offsets = {
            "can": 0.11,
            "milk": 0.10,
            "bread": 0.10,
            "lemon": 0.10,
        }
        return np.array(
            [
                float(obj[0]),
                float(obj[1] + self.approach_sign * depth_offsets.get(self.cfg.object_name, 0.12)),
                float(max(self.table_top_z + z_offsets.get(self.cfg.object_name, 0.15), obj[2] + 0.08)),
            ],
            dtype=np.float64,
        )

    def _object_raise_target_pos(self) -> np.ndarray:
        obj = np.array(self.data.xpos[self.object_body_id], dtype=np.float64)
        z_offsets = {
            "can": 0.24,
            "milk": 0.25,
            "bread": 0.20,
            "lemon": 0.20,
        }
        depth_offsets = {
            "can": 0.18,
            "milk": 0.19,
            "bread": 0.14,
            "lemon": 0.14,
        }
        return np.array(
            [
                float(obj[0]),
                float(obj[1] + self.approach_sign * depth_offsets.get(self.cfg.object_name, 0.16)),
                float(max(self.table_top_z + z_offsets.get(self.cfg.object_name, 0.18), obj[2] + 0.12)),
            ],
            dtype=np.float64,
        )

    def _object_pregrasp_target_pos(self) -> np.ndarray:
        obj = np.array(self.data.xpos[self.object_body_id], dtype=np.float64)
        z_offsets = {
            "can": 0.070,
            "milk": 0.14,
            "bread": 0.13,
            "lemon": 0.12,
        }
        depth_offsets = {
            "can": -0.015,
            "milk": 0.07,
            "bread": 0.07,
            "lemon": 0.06,
        }
        return np.array(
            [
                float(obj[0]),
                float(obj[1] + self.approach_sign * depth_offsets.get(self.cfg.object_name, 0.05)),
                float(max(self.table_top_z + z_offsets.get(self.cfg.object_name, 0.09), obj[2] + 0.015)),
            ],
            dtype=np.float64,
        )

    def _refresh_pick_targets(self) -> None:
        self.object_xy = self._body_xy(self.object_body_id)
        self.pick_lane_x = float(np.clip(self.object_xy[0] + self.grasp_base_offset_x, -0.18, 0.18))
        near_side_y = self.table_xy[1] + self.approach_sign * (self.table_half_y + self.final_offset_y)
        standoff_y = self.table_xy[1] + self.approach_sign * (self.table_half_y + self.standoff_offset_y)
        self.final_approach_xy = np.array(
            [self.pick_lane_x, near_side_y],
            dtype=np.float64,
        )
        self.standoff_xy = np.array(
            [self.pick_lane_x, standoff_y],
            dtype=np.float64,
        )
        self.manip_anchor_xy_target = self.standoff_xy.copy()

    def _log_event(self, message: str) -> None:
        if self.cfg.verbose:
            print(f"[INFO] {message} at t={self.data.time:.2f}")

    def _get_right_ee_world_pos(self) -> np.ndarray:
        return np.array(self.data.site_xpos[self.grasp_site_id], dtype=np.float64)

    def _estimate_table_height(self) -> float:
        return float(self.table_top_z)

    def _vision_source_rank(self, source: str) -> int:
        key = str(source or "").strip().lower()
        if key == "sim_state":
            return 10
        if key == "yolo_ros_3d":
            return 8
        if key == "yolo_ros_depth_fallback":
            return 7
        if key == "yolo_ros":
            return 6
        if key == "yolo":
            return 5
        if key.startswith("segmentation"):
            return 4
        if key.startswith("color"):
            return 3
        return 0

    def _warn_once(self, key: str, message: str) -> None:
        if key in self._vision_warned_failures:
            return
        self._vision_warned_failures.add(key)
        if self.cfg.verbose:
            print(message)

    def _vision_stats_quality(self, stats: Dict[str, object]) -> float:
        source = str(stats.get("source", ""))
        rank = float(self._vision_source_rank(source))
        visible = float(stats.get("visible", 0.0))
        world_valid = float(stats.get("world_valid", 0.0))
        center_error = float(stats.get("center_error", 1.0))
        score = float(stats.get("score", 0.0))
        coverage = float(stats.get("coverage", 0.0))
        camera_name = str(stats.get("camera_name", ""))
        quality = 2.4 * rank + 3.0 * world_valid + 1.2 * visible + 1.6 * score + 1.4 * coverage - 2.2 * center_error
        if self.state in ("observe_target", "direct_orient", "direct_pregrasp") and camera_name == self.guidance_camera_name:
            quality += 0.65
        if self.state in ("direct_descend", "direct_insert", "direct_close") and camera_name == self.hand_guidance_camera_name:
            quality += 0.95
        return float(quality)

    def _step_toward_xy(self, current_xy: np.ndarray, target_xy: np.ndarray, max_step: float) -> np.ndarray:
        current = np.asarray(current_xy, dtype=np.float64)
        target = np.asarray(target_xy, dtype=np.float64)
        delta = target - current
        dist = float(np.linalg.norm(delta))
        if dist <= max(1e-9, float(max_step)):
            return target.copy()
        return current + (float(max_step) / dist) * delta

    def _step_toward_scalar(self, current: float, target: float, max_step: float) -> float:
        delta = float(target) - float(current)
        if abs(delta) <= float(max_step):
            return float(target)
        return float(current) + math.copysign(float(max_step), delta)

    def _update_vision_servo_target(self, vision: Dict[str, object], fallback_obj_pos: np.ndarray) -> np.ndarray:
        fallback = np.asarray(fallback_obj_pos, dtype=np.float64)
        current_xy = np.asarray(self.vision_object_xy, dtype=np.float64)
        current_z = float(self.vision_object_z)
        anchor_xy = np.asarray(self.observe_target_xy_locked, dtype=np.float64)
        anchor_z = float(self.observe_target_z_locked)
        vision_ok = bool(vision.get("visible", 0.0) > 0.5 and vision.get("world_valid", 0.0) > 0.5)
        if not vision_ok:
            target_xy = anchor_xy if self.observe_target_locked else fallback[:2]
            alpha = 0.08
            max_step = 0.004
            blended_xy = (1.0 - alpha) * current_xy + alpha * target_xy
            self.vision_object_xy = self._step_toward_xy(current_xy, blended_xy, max_step)
            self.vision_object_z = self._step_toward_scalar(current_z, float(fallback[2]), 0.005)
            return np.array(
                [float(self.vision_object_xy[0]), float(self.vision_object_xy[1]), float(fallback[2])],
                dtype=np.float64,
            )

        source = str(vision.get("source", ""))
        source_rank = self._vision_source_rank(source)
        measured_xy = np.array([float(vision["world_x"]), float(vision["world_y"])], dtype=np.float64)
        measured_z = float(vision.get("world_z", fallback[2]))
        if source_rank < 7:
            measured_xy = 0.85 * fallback[:2] + 0.15 * measured_xy
            measured_z = float(fallback[2])
        center_error = float(vision.get("center_error", 1.0))
        hand_cam = str(vision.get("camera_name", "")) == self.hand_guidance_camera_name
        measured_delta = float(np.linalg.norm(measured_xy - anchor_xy))
        coarse_refine_ok = bool(center_error < 0.60 and measured_delta < 0.16)
        medium_refine_ok = bool(center_error < 0.45 and measured_delta < 0.10)
        close_refine_ok = bool(hand_cam and center_error < 0.30 and measured_delta < 0.040)

        if self.state == "observe_target":
            alpha = max(float(self.cfg.observe_target_world_alpha), 0.78 if source_rank >= 7 else 0.70)
            max_step = 0.030 if source_rank >= 7 else 0.020
            target_xy = measured_xy
            target_z = measured_z if source_rank >= 7 else float(fallback[2])
        elif self.state == "direct_orient":
            if coarse_refine_ok:
                self.observe_target_xy_locked = self._step_toward_xy(anchor_xy, measured_xy, float(self.cfg.vision_lock_max_step))
                self.observe_target_z_locked = self._step_toward_scalar(anchor_z, measured_z, 0.020 if source_rank >= 7 else 0.008)
                anchor_xy = np.asarray(self.observe_target_xy_locked, dtype=np.float64)
                anchor_z = float(self.observe_target_z_locked)
            alpha = max(float(self.cfg.vision_lock_alpha), 0.24 if coarse_refine_ok else float(self.cfg.vision_lock_alpha))
            max_step = max(float(self.cfg.vision_lock_max_step), 0.012 if coarse_refine_ok else float(self.cfg.vision_lock_max_step))
            if coarse_refine_ok:
                measured_w = 0.30 if source_rank >= 7 else 0.18
                target_xy = (1.0 - measured_w) * anchor_xy + measured_w * measured_xy
            else:
                target_xy = anchor_xy
            target_z = anchor_z if source_rank >= 7 else float(fallback[2])
        elif self.state == "direct_pregrasp":
            pregrasp_refine_ok = bool(
                medium_refine_ok
                and (
                    source_rank >= 7
                    or hand_cam
                    or not bool(self.cfg.vision_pregrasp_requires_hand_camera)
                )
            )
            if pregrasp_refine_ok:
                self.observe_target_xy_locked = self._step_toward_xy(anchor_xy, measured_xy, 0.006 if source_rank >= 7 else 0.004)
                self.observe_target_z_locked = self._step_toward_scalar(anchor_z, measured_z, 0.010 if source_rank >= 7 else 0.004)
                anchor_xy = np.asarray(self.observe_target_xy_locked, dtype=np.float64)
                anchor_z = float(self.observe_target_z_locked)
            alpha = max(0.14, float(self.cfg.vision_servo_alpha))
            max_step = max(0.007, float(self.cfg.vision_servo_max_step))
            if pregrasp_refine_ok:
                measured_w = 0.26 if source_rank >= 7 else 0.16
                target_xy = (1.0 - measured_w) * anchor_xy + measured_w * measured_xy
            else:
                target_xy = anchor_xy
            target_z = anchor_z if source_rank >= 7 else float(fallback[2])
        elif self.state in ("direct_descend", "direct_insert", "direct_close"):
            refine_ok = bool(close_refine_ok and source_rank >= 4)
            alpha = float(self.cfg.vision_servo_alpha_close)
            max_step = float(self.cfg.vision_servo_max_step_close)
            if refine_ok:
                measured_w = 0.14 if source_rank >= 7 else 0.08
                target_xy = (1.0 - measured_w) * anchor_xy + measured_w * measured_xy
            else:
                target_xy = anchor_xy
            target_z = anchor_z if source_rank >= 7 else float(fallback[2])
        else:
            alpha = float(self.cfg.vision_servo_alpha)
            max_step = float(self.cfg.vision_servo_max_step)
            target_xy = 0.60 * measured_xy + 0.40 * anchor_xy
            target_z = measured_z if source_rank >= 7 else float(fallback[2])

        blended_xy = (1.0 - alpha) * current_xy + alpha * np.asarray(target_xy, dtype=np.float64)
        self.vision_object_xy = self._step_toward_xy(current_xy, blended_xy, max_step)
        z_max_step = 0.010 if source_rank >= 7 else 0.004
        blended_z = (1.0 - alpha) * current_z + alpha * float(target_z)
        self.vision_object_z = self._step_toward_scalar(current_z, blended_z, z_max_step)
        return np.array(
            [
                float(self.vision_object_xy[0]),
                float(self.vision_object_xy[1]),
                float(self.vision_object_z if source_rank >= 7 else fallback[2]),
            ],
            dtype=np.float64,
        )

    def _update_observed_target_lock(self, vision: Dict[str, object]) -> None:
        source_rank = self._vision_source_rank(str(vision.get("source", "")))
        if vision.get("visible", 0.0) > 0.5 and vision.get("world_valid", 0.0) > 0.5:
            if source_rank >= 7:
                self.observe_target_xy_locked = np.array(
                    [float(vision["world_x"]), float(vision["world_y"])],
                    dtype=np.float64,
                )
                self.observe_target_z_locked = float(vision.get("world_z", self.data.xpos[self.object_body_id][2]))
            else:
                self.observe_target_xy_locked = np.asarray(self.data.xpos[self.object_body_id][:2], dtype=np.float64).copy()
                self.observe_target_z_locked = float(self.data.xpos[self.object_body_id][2])
        else:
            self.observe_target_xy_locked = np.asarray(self.vision_object_xy, dtype=np.float64).copy()
            self.observe_target_z_locked = float(self.vision_object_z)
        self.observe_target_locked_stats = {
            "source": str(vision.get("source", self.cfg.vision_backend)),
            "class_name": str(vision.get("class_name", self.cfg.object_name)),
            "score": float(vision.get("score", 0.0)),
            "center_error": float(vision.get("center_error", 1.0)),
            "camera_name": str(vision.get("camera_name", "")),
            "world_z": float(vision.get("world_z", self.observe_target_z_locked)),
            "bbox_xyxy": list(vision.get("bbox_xyxy", [])) if vision.get("bbox_xyxy") is not None else [],
        }

    def _get_object_pose_world(self) -> Tuple[np.ndarray, np.ndarray, float, bool]:
        obj_pos = np.array(self.data.xpos[self.object_body_id], dtype=np.float64)
        obj_quat = np.array(self.data.xquat[self.object_body_id], dtype=np.float64)
        valid = bool(np.all(np.isfinite(obj_pos)) and np.all(np.isfinite(obj_quat)))
        if not valid:
            return obj_pos, obj_quat, 0.0, False
        if self.cfg.vision_backend != "sim_state":
            vision = self._best_camera_object_stats()
            if self.observe_target_locked or self.state == "observe_target":
                obj_pos = self._update_vision_servo_target(vision, obj_pos)
            else:
                self.vision_object_xy = 0.85 * np.asarray(self.vision_object_xy, dtype=np.float64) + 0.15 * obj_pos[:2]
                self.vision_object_z = self._step_toward_scalar(float(self.vision_object_z), float(obj_pos[2]), 0.004)
        norm = float(np.linalg.norm(obj_quat))
        if norm > 1e-8:
            obj_quat = obj_quat / norm
        obj_yaw = yaw_from_quat(obj_quat)
        return obj_pos, obj_quat, obj_yaw, True

    def _primary_object_collision_geom(self) -> int:
        for gid in sorted(self.object_geom_ids):
            name = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_GEOM, gid) or ""
            if name.endswith("_collision"):
                return int(gid)
        return int(min(self.object_geom_ids)) if self.object_geom_ids else -1

    def _object_collision_dims(self) -> Dict[str, float]:
        gid = self._primary_object_collision_geom()
        dims = {
            "geom_id": float(gid),
            "geom_type": -1.0,
            "radius": 0.030,
            "half_x": 0.030,
            "half_y": 0.030,
            "half_z": 0.060,
            "center_local_x": 0.0,
            "center_local_y": 0.0,
            "center_local_z": 0.0,
        }
        if gid < 0:
            return dims
        geom_type = int(self.model.geom_type[gid])
        size = np.array(self.model.geom_size[gid], dtype=np.float64)
        geom_pos = np.array(self.model.geom_pos[gid], dtype=np.float64)
        dims["geom_type"] = float(geom_type)
        if geom_type == int(mujoco.mjtGeom.mjGEOM_CYLINDER):
            dims["radius"] = float(size[0])
            dims["half_x"] = float(size[0])
            dims["half_y"] = float(size[0])
            dims["half_z"] = float(size[1])
        elif geom_type == int(mujoco.mjtGeom.mjGEOM_BOX):
            dims["half_x"] = float(size[0])
            dims["half_y"] = float(size[1])
            dims["half_z"] = float(size[2])
            dims["radius"] = float(max(size[0], size[1]))
        elif geom_type in (int(mujoco.mjtGeom.mjGEOM_SPHERE), int(mujoco.mjtGeom.mjGEOM_CAPSULE)):
            dims["radius"] = float(size[0])
            dims["half_x"] = float(size[0])
            dims["half_y"] = float(size[0])
            dims["half_z"] = float(max(size[0], size[1] if size.shape[0] > 1 else size[0]))
        elif geom_type == int(mujoco.mjtGeom.mjGEOM_MESH):
            mesh_id = int(self.model.geom_dataid[gid])
            if mesh_id >= 0:
                vert_adr = int(self.model.mesh_vertadr[mesh_id])
                vert_num = int(self.model.mesh_vertnum[mesh_id])
                if vert_num > 0:
                    verts = np.asarray(self.model.mesh_vert[vert_adr : vert_adr + vert_num], dtype=np.float64)
                    mins = np.min(verts, axis=0)
                    maxs = np.max(verts, axis=0)
                    half = 0.5 * (maxs - mins)
                    mesh_center = 0.5 * (maxs + mins)
                    dims["half_x"] = float(half[0])
                    dims["half_y"] = float(half[1])
                    dims["half_z"] = float(half[2])
                    dims["radius"] = float(max(half[0], half[1]))
                    geom_pos = geom_pos + mesh_center
        dims["center_local_x"] = float(geom_pos[0])
        dims["center_local_y"] = float(geom_pos[1])
        dims["center_local_z"] = float(geom_pos[2])
        return dims

    def _object_reference_world(
        self,
        obj_pos_w: np.ndarray,
        obj_quat_w: np.ndarray,
        dims: Optional[Dict[str, float]] = None,
    ) -> Tuple[np.ndarray, float, float]:
        dims = dims or self._object_collision_dims()
        center_local = np.array(
            [
                float(dims.get("center_local_x", 0.0)),
                float(dims.get("center_local_y", 0.0)),
                float(dims.get("center_local_z", 0.0)),
            ],
            dtype=np.float64,
        )
        body_rot = np.asarray(self.data.xmat[self.object_body_id], dtype=np.float64).reshape(3, 3)
        center_world = np.asarray(obj_pos_w, dtype=np.float64) + body_rot @ center_local
        top_world_z = float(center_world[2] + float(dims["half_z"]))
        bottom_world_z = float(center_world[2] - float(dims["half_z"]))
        return center_world, top_world_z, bottom_world_z

    def _direct_pick_approach_dir_xy(self, obj_pos_w: np.ndarray) -> np.ndarray:
        base_xy = np.array(self.data.qpos[:2], dtype=np.float64)
        approach_xy = np.asarray(obj_pos_w[:2], dtype=np.float64) - base_xy
        norm = float(np.linalg.norm(approach_xy))
        if norm < 1e-6:
            return np.array([0.0, -self.approach_sign], dtype=np.float64)
        return approach_xy / norm

    def _direct_pick_right_dir_xy(self) -> np.ndarray:
        yaw = yaw_from_quat(self.data.qpos[3:7])
        right_xy = np.array([math.sin(yaw), -math.cos(yaw)], dtype=np.float64)
        norm = float(np.linalg.norm(right_xy))
        if norm < 1e-6:
            return np.array([1.0, 0.0], dtype=np.float64)
        return right_xy / norm

    def _build_direct_grasp_rotation(self, approach_dir_xy: np.ndarray, top_tilt: float = 0.12) -> np.ndarray:
        forward = np.array([float(approach_dir_xy[0]), float(approach_dir_xy[1]), 0.0], dtype=np.float64)
        forward_norm = float(np.linalg.norm(forward))
        if forward_norm < 1e-6:
            forward = np.array([0.0, -self.approach_sign, 0.0], dtype=np.float64)
        else:
            forward /= forward_norm
        world_up = np.array([0.0, 0.0, 1.0], dtype=np.float64)
        z_axis = -forward + float(top_tilt) * world_up
        z_axis /= max(1e-8, float(np.linalg.norm(z_axis)))
        x_axis = np.cross(world_up, z_axis)
        if float(np.linalg.norm(x_axis)) < 1e-6:
            x_axis = np.array([-1.0, 0.0, 0.0], dtype=np.float64)
        else:
            x_axis /= float(np.linalg.norm(x_axis))
        y_axis = np.cross(z_axis, x_axis)
        y_axis /= max(1e-8, float(np.linalg.norm(y_axis)))
        return np.column_stack((x_axis, y_axis, z_axis)).astype(np.float64, copy=False)

    def _get_object_grasp_frame(
        self, obj_pos_w: np.ndarray, obj_quat_w: np.ndarray, object_type: str = None
    ) -> Tuple[
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        Dict[str, float],
    ]:
        object_type = object_type or self.cfg.object_name
        dims = self._object_collision_dims()
        object_center_w, object_top_z, _ = self._object_reference_world(obj_pos_w, obj_quat_w, dims=dims)
        approach_dir_xy = self._direct_pick_approach_dir_xy(obj_pos_w)
        right_dir_xy = self._direct_pick_right_dir_xy()
        side_entry_xy = float(max(self.cfg.direct_pick_side_entry_xy, dims["radius"] + 0.006))
        retreat_xy = float(max(0.055, dims["radius"] + 0.026))
        insert_backoff_xy = float(max(0.020, dims["radius"] + 0.006))
        palm_pocket_xy = float(max(0.006, 0.20 * dims["radius"]))
        pregrasp_side_scale = 0.85
        insert_side_scale = 0.55
        grasp_side_scale = 0.10
        grasp_top_tilt = 0.20
        if object_type == "can":
            side_entry_xy = float(max(side_entry_xy, dims["radius"] + 0.016))
            retreat_xy = float(max(retreat_xy, dims["radius"] + 0.056))
            insert_backoff_xy = float(max(0.016, dims["radius"] + 0.010))
            palm_pocket_xy = float(max(0.012, 0.46 * dims["radius"]))
            pregrasp_side_scale = 0.18
            insert_side_scale = -0.02
            grasp_side_scale = -0.01
            grasp_top_tilt = 0.02
        elif object_type == "milk":
            side_entry_xy = float(max(side_entry_xy, dims["radius"] + 0.014))
            retreat_xy = float(max(retreat_xy, dims["radius"] + 0.040))
            pregrasp_side_scale = 0.72
            insert_side_scale = 0.38
            grasp_side_scale = 0.06
        safe_margin = float(self.cfg.direct_pick_table_safe_margin)
        grasp_z = float(
            max(
                float(object_center_w[2] + min(0.022, max(0.010, 0.24 * dims["half_z"]))),
                self.table_top_z + safe_margin + 0.028,
            )
        )
        insert_z = float(max(grasp_z + 0.022, object_top_z + 0.018, self.table_top_z + safe_margin + 0.050))
        pregrasp_z = float(max(object_top_z + 0.060, insert_z + 0.050))
        lift_heights = {"can": self.cfg.direct_pick_lift_z, "milk": 0.12, "bread": 0.10, "lemon": 0.10}
        lift_z = float(
            max(
                grasp_z + lift_heights.get(object_type, self.cfg.direct_pick_lift_z),
                self.table_top_z + safe_margin + 0.12,
            )
        )
        object_xy = np.asarray(object_center_w[:2], dtype=np.float64)
        grasp_xy = object_xy - palm_pocket_xy * approach_dir_xy + grasp_side_scale * side_entry_xy * right_dir_xy
        insert_xy = object_xy - insert_backoff_xy * approach_dir_xy + insert_side_scale * side_entry_xy * right_dir_xy
        pregrasp_xy = object_xy - retreat_xy * approach_dir_xy + pregrasp_side_scale * side_entry_xy * right_dir_xy
        grasp_pos = np.array([float(grasp_xy[0]), float(grasp_xy[1]), grasp_z], dtype=np.float64)
        insert_pos = np.array([float(insert_xy[0]), float(insert_xy[1]), insert_z], dtype=np.float64)
        pregrasp_pos = np.array([float(pregrasp_xy[0]), float(pregrasp_xy[1]), pregrasp_z], dtype=np.float64)
        lift_pos = np.array([float(grasp_xy[0]), float(grasp_xy[1]), lift_z], dtype=np.float64)
        insert_dir_xy = object_xy - pregrasp_xy
        insert_dir_norm = float(np.linalg.norm(insert_dir_xy))
        if insert_dir_norm > 1e-6:
            insert_dir_xy = insert_dir_xy / insert_dir_norm
        else:
            insert_dir_xy = approach_dir_xy
        palm_rot = self._build_direct_grasp_rotation(insert_dir_xy, top_tilt=grasp_top_tilt)
        grasp_meta = {
            "radius": float(dims["radius"]),
            "half_z": float(dims["half_z"]),
            "retreat_xy": retreat_xy,
            "insert_backoff_xy": insert_backoff_xy,
            "palm_pocket_xy": palm_pocket_xy,
            "side_entry_xy": side_entry_xy,
            "pregrasp_side_scale": pregrasp_side_scale,
            "insert_side_scale": insert_side_scale,
            "grasp_side_scale": grasp_side_scale,
            "grasp_top_tilt": grasp_top_tilt,
            "grasp_z": grasp_z,
            "insert_z": insert_z,
            "pregrasp_z": pregrasp_z,
            "lift_z": lift_z,
        }
        return (
            pregrasp_pos,
            palm_rot.copy(),
            insert_pos,
            palm_rot.copy(),
            grasp_pos,
            palm_rot.copy(),
            lift_pos,
            palm_rot.copy(),
            grasp_meta,
        )

    def _compute_direct_pick_base_target(
        self, obj_pos_w: np.ndarray
    ) -> Tuple[np.ndarray, float, float, float, bool, Dict[str, float]]:
        if bool(self.cfg.vision_drives_base):
            base_obj_pos_w = np.asarray(obj_pos_w, dtype=np.float64)
            base_source = "vision"
        else:
            sim_body_pos = np.array(self.data.xpos[self.object_body_id], dtype=np.float64)
            sim_body_quat = np.array(self.data.xquat[self.object_body_id], dtype=np.float64)
            dims = self._object_collision_dims()
            base_obj_pos_w, _, _ = self._object_reference_world(sim_body_pos, sim_body_quat, dims=dims)
            base_source = "sim_state"
        base_xy = np.array(self.data.qpos[0:2], dtype=np.float64)
        current_yaw = yaw_from_quat(self.data.qpos[3:7])
        target_yaw = float(self.manip_anchor_yaw_target)
        desired_reach = float(self.cfg.direct_pick_base_reach_radius)
        if self.cfg.object_name in {"can", "milk", "bread", "lemon"}:
            desired_reach = min(desired_reach, 0.42)
        desired_local = np.array(
            [desired_reach, float(self.cfg.direct_pick_base_lateral_offset)],
            dtype=np.float64,
        )
        c = math.cos(target_yaw)
        s = math.sin(target_yaw)
        world_offset = np.array(
            [
                c * desired_local[0] - s * desired_local[1],
                s * desired_local[0] + c * desired_local[1],
            ],
            dtype=np.float64,
        )
        base_target_xy = np.array(base_obj_pos_w[:2], dtype=np.float64) - world_offset
        delta_xy = base_target_xy - base_xy
        err_local = np.array(
            [
                c * float(base_obj_pos_w[0] - base_xy[0]) + s * float(base_obj_pos_w[1] - base_xy[1]) - desired_local[0],
                -s * float(base_obj_pos_w[0] - base_xy[0]) + c * float(base_obj_pos_w[1] - base_xy[1]) - desired_local[1],
            ],
            dtype=np.float64,
        )
        base_err_xy = float(np.linalg.norm(delta_xy))
        base_err_yaw = float(wrap_to_pi(target_yaw - current_yaw))
        in_workspace = bool(
            base_err_xy < float(self.cfg.direct_pick_base_reach_tol)
            and abs(base_err_yaw) < math.radians(float(self.cfg.direct_pick_base_yaw_tol_deg))
        )
        debug = {
              "target_xy_x": float(base_target_xy[0]),
              "target_xy_y": float(base_target_xy[1]),
              "desired_reach": float(desired_reach),
              "delta_xy_x": float(delta_xy[0]),
              "delta_xy_y": float(delta_xy[1]),
            "base_target_source": base_source,
            "target_yaw": float(target_yaw),
            "object_local_x": float(err_local[0] + desired_local[0]),
            "object_local_y": float(err_local[1] + desired_local[1]),
            "target_local_x": float(desired_local[0]),
            "target_local_y": float(desired_local[1]),
        }
        return base_target_xy, target_yaw, base_err_xy, base_err_yaw, in_workspace, debug

    def _apply_direct_pick_camera_refine(self, target_pos_w: np.ndarray) -> Tuple[np.ndarray, Dict[str, float]]:
        target = np.array(target_pos_w, dtype=np.float64).copy()
        debug = {"visible": 0.0, "center_error": 1.0, "applied_forward": 0.0, "applied_lateral": 0.0}
        if not bool(self.cfg.direct_pick_use_camera_refine):
            return target, debug
        vision = self._camera_pick_gate()
        stats = None
        if vision["hand"]["visible"] > 0.5 and vision["hand"]["pixels"] >= 1.0:
            stats = vision["hand"]
        elif vision["head"]["visible"] > 0.5 and vision["head"]["pixels"] >= 1.0:
            stats = vision["head"]
        if stats is None:
            return target, debug
        lateral = float(np.clip(-self.cfg.direct_pick_camera_xy_gain * (float(stats["cx"]) - 0.50), -self.cfg.direct_pick_camera_xy_max_nudge, self.cfg.direct_pick_camera_xy_max_nudge))
        forward = float(np.clip(0.5 * self.cfg.direct_pick_camera_xy_gain * (0.56 - float(stats["cy"])), -0.5 * self.cfg.direct_pick_camera_xy_max_nudge, 0.5 * self.cfg.direct_pick_camera_xy_max_nudge))
        yaw = yaw_from_quat(self.data.qpos[3:7])
        c = math.cos(yaw)
        s = math.sin(yaw)
        target[0] += c * forward - s * lateral
        target[1] += s * forward + c * lateral
        debug = {
            "visible": float(stats["visible"]),
            "center_error": float(stats["center_error"]),
            "applied_forward": forward,
            "applied_lateral": lateral,
        }
        return target, debug

    def _ready_for_direct_descend(
        self,
        obj_valid: bool,
        in_workspace: bool,
        base_err_xy: float,
        ee_pos_w: np.ndarray,
        pregrasp_pos_w: np.ndarray,
        yaw_err: float,
        hand_z: float,
        table_z: float,
    ) -> Tuple[bool, str, Dict[str, float]]:
        xy_err = float(np.linalg.norm(np.asarray(ee_pos_w[:2], dtype=np.float64) - np.asarray(pregrasp_pos_w[:2], dtype=np.float64)))
        z_err = abs(float(ee_pos_w[2] - pregrasp_pos_w[2]))
        yaw_tol = math.radians(float(self.cfg.direct_pick_base_yaw_tol_deg))
        xy_tol = max(0.090, float(self.cfg.direct_pick_pregrasp_xy_tol))
        z_tol = max(0.075, float(self.cfg.direct_pick_pregrasp_z_tol))
        workspace_ok = bool(
            in_workspace
            or base_err_xy < max(0.15, float(self.cfg.direct_pick_base_reach_tol) + 0.07)
            or xy_err < xy_tol
        )
        ready = bool(
            obj_valid
            and workspace_ok
            and abs(float(yaw_err)) < max(yaw_tol, math.radians(25.0))
            and hand_z > (float(table_z) + max(0.020, float(self.cfg.direct_pick_table_safe_margin) - 0.005))
        )
        reason = "ready"
        if not obj_valid:
            reason = "invalid_object_pose"
        elif not workspace_ok:
            reason = "base_out_of_workspace"
        elif abs(float(yaw_err)) >= max(yaw_tol, math.radians(25.0)):
            reason = "base_yaw_not_aligned"
        elif hand_z <= (float(table_z) + max(0.020, float(self.cfg.direct_pick_table_safe_margin) - 0.005)):
            reason = "hand_too_low_for_table_safety"
        debug = {
            "xy_err": xy_err,
            "z_err": z_err,
            "yaw_err": float(yaw_err),
            "base_err_xy": float(base_err_xy),
            "hand_z": float(hand_z),
            "table_z": float(table_z),
        }
        return ready, reason, debug

    def _direct_grasp_vicinity(self, contact_hits: int, min_dist: float) -> bool:
        site_dist3 = self._grasp_site_dist3()
        site_xy_dist = self._grasp_site_xy_dist()
        return bool(
            contact_hits >= 1
            or (min_dist < 0.008 and site_xy_dist < 0.055 and site_dist3 < 0.085)
        )

    def _tip_site_world_pos(self, name: str) -> np.ndarray:
        sid = self.right_tip_site_ids[name]
        return np.array(self.data.site_xpos[sid], dtype=np.float64)

    def _thumb_index_middle_corridor_metrics(self, obj_pos_w: np.ndarray) -> Dict[str, float]:
        dims = self._object_collision_dims()
        object_center_w, _, _ = self._object_reference_world(
            np.asarray(obj_pos_w, dtype=np.float64),
            np.asarray(self.data.xquat[self.object_body_id], dtype=np.float64),
            dims=dims,
        )
        obj_xy = np.asarray(object_center_w[:2], dtype=np.float64)
        thumb_xy = self._tip_site_world_pos("r_th_tip")[:2]
        index_xy = self._tip_site_world_pos("r_if_tip")[:2]
        middle_xy = self._tip_site_world_pos("r_mf_tip")[:2]
        ring_xy = self._tip_site_world_pos("r_rf_tip")[:2]
        pinky_xy = self._tip_site_world_pos("r_pf_tip")[:2]
        index_middle_xy = 0.5 * (index_xy + middle_xy)
        finger_cluster_xy = 0.60 * index_middle_xy + 0.40 * (0.5 * (ring_xy + pinky_xy))
        corridor_mid_xy = 0.44 * thumb_xy + 0.56 * index_middle_xy
        pinch_axis = index_middle_xy - thumb_xy
        pinch_norm = float(np.linalg.norm(pinch_axis))
        if pinch_norm < 1e-6:
            pinch_axis = self._direct_pick_right_dir_xy()
            pinch_norm = float(np.linalg.norm(pinch_axis))
        pinch_axis = pinch_axis / max(1e-8, pinch_norm)
        palm_xy = np.asarray(self.data.site_xpos[self.grasp_site_id][:2], dtype=np.float64)
        pocket_axis = palm_xy - corridor_mid_xy
        pocket_norm = float(np.linalg.norm(pocket_axis))
        if pocket_norm < 1e-6:
            pocket_axis = np.array([-pinch_axis[1], pinch_axis[0]], dtype=np.float64)
            pocket_norm = float(np.linalg.norm(pocket_axis))
        pocket_axis = pocket_axis / max(1e-8, pocket_norm)
        rel_xy = obj_xy - corridor_mid_xy
        balance_err = float(np.dot(rel_xy, pinch_axis))
        depth_err = float(np.dot(rel_xy, pocket_axis))
        desired_balance = float(min(0.004, 0.12 * dims["radius"]))
        desired_depth = float(min(0.012, max(0.005, 0.35 * dims["radius"])))
        correction_xy = (balance_err - desired_balance) * pinch_axis + (depth_err - desired_depth) * pocket_axis
        corr_norm = float(np.linalg.norm(correction_xy))
        if corr_norm > 0.026:
            correction_xy *= 0.026 / max(1e-8, corr_norm)
        balance_tol = float(max(0.012, dims["radius"] * 0.32))
        depth_tol = float(max(0.016, dims["radius"] * 0.50))
        thumb_dist = float(np.linalg.norm(obj_xy - thumb_xy))
        im_dist = float(np.linalg.norm(obj_xy - index_middle_xy))
        cluster_dist = float(np.linalg.norm(obj_xy - finger_cluster_xy))
        inside = bool(
            abs(balance_err - desired_balance) < balance_tol
            and abs(depth_err - desired_depth) < depth_tol
            and thumb_dist < max(0.070, dims["radius"] + 0.026)
            and im_dist < max(0.065, dims["radius"] + 0.024)
        )
        return {
            "inside": float(inside),
            "balance_err": balance_err,
            "depth_err": depth_err,
            "desired_balance": desired_balance,
            "desired_depth": desired_depth,
            "thumb_dist": thumb_dist,
            "im_dist": im_dist,
            "cluster_dist": cluster_dist,
            "corridor_mid_x": float(corridor_mid_xy[0]),
            "corridor_mid_y": float(corridor_mid_xy[1]),
            "correction_x": float(correction_xy[0]),
            "correction_y": float(correction_xy[1]),
        }

    def _object_palm_frame_metrics(self) -> Dict[str, float]:
        dims = self._object_collision_dims()
        object_center_w, _, _ = self._object_reference_world(
            np.asarray(self.data.xpos[self.object_body_id], dtype=np.float64),
            np.asarray(self.data.xquat[self.object_body_id], dtype=np.float64),
            dims=dims,
        )
        grasp_body_pos = np.asarray(self.data.xpos[self.grasp_body_id], dtype=np.float64)
        body_rot = np.asarray(self.data.xmat[self.grasp_body_id], dtype=np.float64).reshape(3, 3)
        local = body_rot.T @ (object_center_w - grasp_body_pos)
        desired_local = np.asarray(self.model.site_pos[self.grasp_site_id], dtype=np.float64).copy()
        geom_type = int(dims["geom_type"])
        cylinder_like = bool(
            geom_type == int(mujoco.mjtGeom.mjGEOM_CYLINDER)
            or (geom_type == int(mujoco.mjtGeom.mjGEOM_MESH) and self.cfg.object_name == "can")
        )
        if cylinder_like:
            # For cylinders, use the actual palm pad collision center rather than
            # the broader touch zone so "seated in palm" matches real contact.
            pad_pos = np.mean(
                [np.asarray(self.model.geom_pos[gid], dtype=np.float64) for gid in self.palm_pad_geom_ids],
                axis=0,
            )
            desired_local = pad_pos.copy()
            desired_local[0] -= float(min(0.004, 0.14 * dims["radius"]))
            desired_local[1] -= float(max(0.014, 0.30 * dims["radius"]))
            desired_local[2] += float(max(0.028, 0.86 * dims["half_z"]))
            x_tol = float(max(0.018, 0.64 * dims["radius"]))
            y_tol = float(max(0.024, dims["radius"] + 0.012))
            z_tol = float(max(0.024, 0.56 * dims["half_z"]))
            corr_xy_cap = 0.040
            corr_z_cap = 0.030
        else:
            desired_local[2] += float(max(0.012, 0.30 * dims["half_z"]))
            x_tol = float(max(0.018, dims["radius"] + 0.004))
            y_tol = float(max(0.026, dims["radius"] + 0.006))
            z_tol = float(max(0.018, 0.30 * dims["half_z"]))
            corr_xy_cap = 0.018
            corr_z_cap = 0.012
        local_err = local - desired_local
        correction_world = body_rot @ local_err
        correction_xy = correction_world[:2].copy()
        corr_xy_norm = float(np.linalg.norm(correction_xy))
        if corr_xy_norm > corr_xy_cap:
            correction_xy *= corr_xy_cap / max(1e-8, corr_xy_norm)
        correction_z = float(np.clip(correction_world[2], -corr_z_cap, corr_z_cap))
        seated = bool(
            abs(float(local_err[0])) < x_tol
            and abs(float(local_err[1])) < y_tol
            and abs(float(local_err[2])) < z_tol
        )
        near_seated = bool(
            abs(float(local_err[0])) < (x_tol + 0.020)
            and abs(float(local_err[1])) < (y_tol + 0.050)
            and abs(float(local_err[2])) < (z_tol + 0.032)
        )
        return {
            "local_x": float(local[0]),
            "local_y": float(local[1]),
            "local_z": float(local[2]),
            "err_x": float(local_err[0]),
            "err_y": float(local_err[1]),
            "err_z": float(local_err[2]),
            "desired_x": float(desired_local[0]),
            "desired_y": float(desired_local[1]),
            "desired_z": float(desired_local[2]),
            "x_tol": x_tol,
            "y_tol": y_tol,
            "z_tol": z_tol,
            "correction_x": float(correction_xy[0]),
            "correction_y": float(correction_xy[1]),
            "correction_z": correction_z,
            "seated": float(seated),
            "near_seated": float(near_seated),
        }

    def _direct_object_in_palm(self, contact_hits: int) -> bool:
        touch = self._right_touch_summary()
        finger_contact_summary = self._right_finger_contact_summary()
        geom_finger_count = self._right_finger_contact_count(finger_contact_summary)
        support_finger_count = self._right_finger_contact_count(finger_contact_summary, include_thumb=False)
        finger_touch_count = max(self._right_finger_touch_count(touch), geom_finger_count)
        site_dist3 = self._grasp_site_dist3()
        site_xy_dist = self._grasp_site_xy_dist()
        tip_hits = self._object_contact_hits(self.right_direct_tip_geom_ids)
        tip_min_dist = self._direct_pick_tip_distance(distmax=0.05)
        corridor = self._thumb_index_middle_corridor_metrics(np.asarray(self.data.xpos[self.object_body_id], dtype=np.float64))
        palm_frame = self._object_palm_frame_metrics()
        thumb_engaged = bool(float(touch["thumb"]) > 1e-5 or finger_contact_summary["thumb"] > 0)
        support_engaged = bool(self._right_finger_contact_count(finger_contact_summary, include_thumb=False) >= 1)
        corridor_ready = bool(
            corridor["inside"] > 0.5
            and corridor["thumb_dist"] < 0.060
            and corridor["im_dist"] < 0.058
        )
        return bool(
            (
                tip_hits >= 2
                and finger_touch_count >= 1
                and support_finger_count >= 2
                and site_xy_dist < 0.080
                and site_dist3 < 0.105
                and palm_frame["seated"] > 0.5
            )
            or (
                tip_hits >= 1
                and finger_touch_count >= 2
                and support_finger_count >= 2
                and tip_min_dist < 0.008
                and site_xy_dist < 0.070
                and site_dist3 < 0.095
                and palm_frame["seated"] > 0.5
            )
            or (
                corridor_ready
                and (tip_hits >= 1 or geom_finger_count >= 3)
                and support_finger_count >= 2
                and (finger_touch_count >= 1 or contact_hits >= 1 or support_engaged)
                and site_xy_dist < 0.088
                and site_dist3 < 0.108
                and palm_frame["seated"] > 0.5
            )
            or (
                palm_frame["seated"] > 0.5
                and thumb_engaged
                and support_finger_count >= 2
                and geom_finger_count >= 3
                and contact_hits >= 4
                and site_xy_dist < 0.090
                and site_dist3 < 0.112
            )
        )

    def _direct_insert_capture_ready(
        self,
        contact_hits: int,
        tip_contact_hits: int,
        tip_min_dist: float,
        allow_insert_palm: bool,
    ) -> bool:
        touch = self._right_touch_summary()
        finger_contact_summary = self._right_finger_contact_summary()
        geom_finger_count = self._right_finger_contact_count(finger_contact_summary)
        support_finger_count = self._right_finger_contact_count(finger_contact_summary, include_thumb=False)
        thumb_engaged = bool(float(touch["thumb"]) > 1e-5 or finger_contact_summary["thumb"] > 0)
        finger_touch_count = max(self._right_finger_touch_count(touch), geom_finger_count)
        site_dist3 = self._grasp_site_dist3()
        site_xy_dist = self._grasp_site_xy_dist()
        hand_min_dist = self._direct_pick_proximity_distance(distmax=0.06)
        proximity_hits = self._object_contact_hits(self.right_direct_proximity_geom_ids)
        palm_geom_hits = max(0, proximity_hits - tip_contact_hits)
        palm_touch_real = bool(touch["palm"] > 1e-5 or palm_geom_hits > 0)
        palm_touch = bool(palm_touch_real or hand_min_dist < 0.0045)
        corridor = self._thumb_index_middle_corridor_metrics(np.asarray(self.data.xpos[self.object_body_id], dtype=np.float64))
        palm_frame = self._object_palm_frame_metrics()
        corridor_ready = bool(
            corridor["inside"] > 0.5
            and corridor["thumb_dist"] < 0.064
            and corridor["im_dist"] < 0.062
        )
        if self._direct_object_in_palm(contact_hits):
            return True
        capture_candidate = bool(
            (
                corridor_ready
                and palm_touch
                and palm_frame["seated"] > 0.5
                and (
                    tip_contact_hits >= 1
                    or finger_touch_count >= 2
                    or tip_min_dist < 0.008
                )
                and support_finger_count >= 2
                and site_xy_dist < 0.095
                and site_dist3 < 0.118
            )
            or (
                allow_insert_palm
                and palm_touch
                and (palm_frame["seated"] > 0.5 or palm_frame["near_seated"] > 0.5)
                and corridor["inside"] > 0.5
                and hand_min_dist < 0.014
                and (
                    tip_contact_hits >= 1
                    or geom_finger_count >= 2
                    or tip_min_dist < 0.010
                )
                and support_finger_count >= 1
                and site_xy_dist < 0.102
                and site_dist3 < 0.124
            )
            or (
                allow_insert_palm
                and palm_touch
                and palm_frame["near_seated"] > 0.5
                and hand_min_dist < 0.010
                and site_xy_dist < 0.112
                and site_dist3 < 0.132
                and (
                    support_finger_count >= 1
                    or geom_finger_count >= 2
                    or corridor["inside"] > 0.5
                )
            )
            or (
                allow_insert_palm
                and hand_min_dist < 0.010
                and abs(float(palm_frame["err_y"])) < 0.095
                and abs(float(palm_frame["err_z"])) < 0.055
                and site_xy_dist < 0.118
                and site_dist3 < 0.142
                and (
                    palm_frame["near_seated"] > 0.5
                    or corridor["inside"] > 0.5
                )
            )
            or (
                allow_insert_palm
                and (
                    (
                        palm_touch
                        and palm_frame["seated"] > 0.5
                        and contact_hits >= 2
                        and hand_min_dist < 0.010
                        and support_finger_count >= 2
                        and site_xy_dist < 0.086
                        and site_dist3 < 0.108
                    )
                    or (
                        palm_touch
                        and palm_frame["seated"] > 0.5
                        and tip_min_dist < 0.014
                        and (
                            tip_contact_hits >= 1
                            or finger_touch_count >= 2
                            or tip_min_dist < 0.004
                        )
                        and support_finger_count >= 2
                        and site_xy_dist < 0.082
                        and site_dist3 < 0.105
                    )
                    or (
                        palm_touch
                        and palm_frame["seated"] > 0.5
                        and tip_contact_hits >= 1
                        and (finger_touch_count >= 2 or support_finger_count >= 2)
                        and tip_min_dist < 0.016
                        and site_xy_dist < 0.078
                        and site_dist3 < 0.100
                    )
                    or (
                        palm_touch
                        and palm_frame["seated"] > 0.5
                        and (
                            support_finger_count >= 2
                            or (thumb_engaged and support_finger_count >= 1 and geom_finger_count >= 3)
                        )
                        and contact_hits >= 3
                        and hand_min_dist < 0.008
                        and site_xy_dist < 0.084
                        and site_dist3 < 0.106
                    )
                )
            )
        )
        real_capture_support = bool(
            palm_touch_real
            or tip_contact_hits >= 1
            or contact_hits >= 2
            or (
                allow_insert_palm
                and hand_min_dist < 0.0025
                and palm_frame["seated"] > 0.5
                and (
                    support_finger_count >= 1
                    or geom_finger_count >= 2
                    or corridor["inside"] > 0.5
                )
            )
        )
        stable_frame = bool(
            palm_frame["seated"] > 0.5
            or (
                palm_frame["near_seated"] > 0.5
                and abs(float(palm_frame["err_y"])) < 0.070
                and abs(float(palm_frame["err_z"])) < 0.050
            )
        )
        return bool(capture_candidate and real_capture_support and stable_frame)

    def _ee_near_target(self, ee_pos_w: np.ndarray, target_pos_w: np.ndarray, xy_tol: float, z_tol: float) -> bool:
        xy_err = float(np.linalg.norm(np.asarray(ee_pos_w[:2], dtype=np.float64) - np.asarray(target_pos_w[:2], dtype=np.float64)))
        z_err = abs(float(ee_pos_w[2] - target_pos_w[2]))
        return bool(xy_err < float(xy_tol) and z_err < float(z_tol))

    def _command_direct_pick_base_motion(self, target_xy: np.ndarray, target_yaw: float, max_vx: float, max_vy: float, max_wz: float) -> float:
        base_xy = np.array(self.data.qpos[:2], dtype=np.float64)
        yaw = yaw_from_quat(self.data.qpos[3:7])
        delta_xy = np.asarray(target_xy, dtype=np.float64) - base_xy
        c = math.cos(yaw)
        s = math.sin(yaw)
        local_x = c * float(delta_xy[0]) + s * float(delta_xy[1])
        local_y = -s * float(delta_xy[0]) + c * float(delta_xy[1])
        yaw_err = wrap_to_pi(float(target_yaw) - yaw)
        raw_vx = float(np.clip(0.95 * local_x, -max_vx, max_vx))
        raw_vy = float(np.clip(0.95 * local_y, -max_vy, max_vy))
        vx = raw_vx
        vy = raw_vy
        if abs(yaw_err) > 0.70:
            vx *= 0.35
            vy *= 0.35
        elif abs(yaw_err) > 0.35:
            vx *= 0.60
            vy *= 0.75
        wz = float(np.clip(1.6 * yaw_err, -max_wz, max_wz))
        if bool(self.cfg.direct_pick_use_arm_collision_base_avoidance):
            vy += 0.25 * self._check_arm_collision_force()
        self.direct_base_debug.update(
            {
                "vy_raw": raw_vy,
                "vx_raw": raw_vx,
                "wz_raw": float(np.clip(1.6 * yaw_err, -max_wz, max_wz)),
                "vy_final": float(vy),
                "vx_final": float(vx),
                "yaw_err_cmd": float(yaw_err),
            }
        )
        self.runner.policy_step(float(vx), float(vy), float(np.clip(wz, -max_wz, max_wz)))
        return float(np.linalg.norm(delta_xy))

    def _command_direct_pick_base_stop(self) -> None:
        self._apply_body_stand()
        self._damp_base_motion(linear_scale=0.03, yaw_scale=0.03)
        self.data.qvel[0] = 0.0
        self.data.qvel[1] = 0.0
        self.data.qvel[5] = 0.0

    def _object_lifted_enough(self, min_lift: float = 0.05) -> bool:
        obj_z = float(self.data.xpos[self.object_body_id][2])
        object_table_hits = self._object_contact_hits({self.table_top_geom_id, self.drop_table_top_geom_id})
        return bool(obj_z > (self.object_start_z + float(min_lift)) and object_table_hits == 0)

    def _fallback_to_legacy_pick(self, reason: str) -> bool:
        self.direct_failures += 1
        self._log_event(f"direct_pick fallback -> legacy ({reason})")
        self.local_policy_active = False
        if self.local_policy_runner is not None:
            self.local_policy_runner.reset()
        self.pick_mode = "legacy"
        self._set_state("turn_to_table")
        return False

    def _local_policy_handoff_ready(self, base_err_xy: float, base_err_yaw: float, in_workspace: bool) -> bool:
        if self.local_policy_runner is None or self.cfg.vision_backend == "sim_state":
            return bool(in_workspace)
        return bool(
            self.observe_target_locked
            and (
                in_workspace
                or (
                    base_err_xy < float(self.cfg.local_policy_handoff_xy_tol)
                    and abs(base_err_yaw) < math.radians(float(self.cfg.local_policy_handoff_yaw_tol_deg))
                )
            )
        )

    def _step_local_policy_pick(self) -> bool:
        if self.local_policy_runner is None:
            return self._fallback_to_legacy_pick("missing_local_policy")
        action = self.local_policy_runner.action_from_demo(self)
        adapter_info = apply_local_grasp_action(self, action)
        self.local_policy_last_action = dict(action)
        self.local_policy_last_info = dict(adapter_info)
        done = bool(self.state == "direct_hold" or (self.attached and self._object_lifted_enough(min_lift=0.04)))
        debug_payload = {
            "pick_state": self.state,
            "policy": "local_ppo",
            "grip_cmd": round(float(adapter_info["grip_cmd"]), 3),
            "camera_visible": round(float(self.direct_cam_debug.get("visible", 0.0)), 3),
            "camera_center_error": round(float(self.direct_cam_debug.get("center_error", 1.0)), 3),
            "contact_hits": self._hand_object_contact_hits(),
            "tip_contact_hits": self._object_contact_hits(self.right_direct_tip_geom_ids),
            "palm_contact_hits": self._direct_pick_palm_hits(),
            "min_hand_obj_dist": round(float(self._direct_pick_proximity_distance(distmax=0.08)), 4),
            "tip_min_dist": round(float(self._direct_pick_tip_distance(distmax=0.08)), 4),
            "palm_min_dist": round(float(self._direct_pick_palm_distance(distmax=0.08)), 4),
            "vision_source": str(self._best_camera_object_stats().get("source", self.cfg.vision_backend)),
            "vision_cam": str(self._best_camera_object_stats().get("camera_name", "")),
        }
        self._maybe_log_direct_status(debug_payload)
        return done

    def _solve_arm_pose_to_target(
        self,
        target: np.ndarray,
        target_rot_w: Optional[np.ndarray] = None,
        seeds: List[np.ndarray] = None,
        max_iters: int = 24,
        regularization: float = 0.020,
        min_palm_clearance: float = 0.05,
        pos_weight: float = 1.0,
        rot_weight: float = 0.30,
    ) -> np.ndarray:
        saved_qpos = self._current_right_arm_qpos()
        saved_qvel = np.array([self.data.qvel[dadr] for dadr in self.right_arm_dof_adrs], dtype=np.float64)
        jacp = np.zeros((3, self.model.nv), dtype=np.float64)
        jacr = np.zeros((3, self.model.nv), dtype=np.float64)
        seed_reach = np.array(self.reach_pose, dtype=np.float64)
        seed_start = np.array(self.grasp_start_pose, dtype=np.float64)
        if seeds is None:
            seeds = [seed_start, seed_reach, 0.5 * (seed_reach + seed_start)]
        best_score = math.inf
        best_pose = seed_start.copy()
        target_rot = None if target_rot_w is None else np.asarray(target_rot_w, dtype=np.float64).reshape(3, 3)

        def evaluate(candidate: np.ndarray) -> None:
            nonlocal best_score, best_pose
            self._set_right_arm_qpos(candidate)
            for _ in range(max_iters):
                site = np.array(self.data.site_xpos[self.grasp_site_id], dtype=np.float64)
                pos_err = np.asarray(target, dtype=np.float64) - site
                rot_err = np.zeros(3, dtype=np.float64)
                if target_rot is not None:
                    site_rot = np.array(self.data.site_xmat[self.grasp_site_id], dtype=np.float64).reshape(3, 3)
                    rot_err = 0.5 * (
                        np.cross(site_rot[:, 0], target_rot[:, 0])
                        + np.cross(site_rot[:, 1], target_rot[:, 1])
                        + np.cross(site_rot[:, 2], target_rot[:, 2])
                    )
                if float(np.linalg.norm(pos_err)) < 0.008 and float(np.linalg.norm(rot_err)) < 0.12:
                    break
                mujoco.mj_jacSite(self.model, self.data, jacp, jacr if target_rot is not None else None, self.grasp_site_id)
                j_pos = jacp[:, self.right_arm_dof_adrs]
                if target_rot is None:
                    j_stack = pos_weight * j_pos
                    err_stack = pos_weight * pos_err
                else:
                    j_rot = jacr[:, self.right_arm_dof_adrs]
                    j_stack = np.vstack([pos_weight * j_pos, rot_weight * j_rot])
                    err_stack = np.concatenate([pos_weight * pos_err, rot_weight * rot_err])
                lhs = j_stack @ j_stack.T + regularization * np.eye(j_stack.shape[0], dtype=np.float64)
                dq = j_stack.T @ np.linalg.solve(lhs, 0.60 * err_stack)
                dq = np.clip(dq, -0.035, 0.035)
                for idx, (jid, qadr, dadr) in enumerate(zip(self.right_arm_joint_ids, self.right_arm_joint_qadrs, self.right_arm_dof_adrs)):
                    qval = float(self.data.qpos[qadr] + dq[idx])
                    if bool(self.model.jnt_limited[jid]):
                        lo, hi = self.model.jnt_range[jid]
                        qval = float(np.clip(qval, lo, hi))
                    self.data.qpos[qadr] = qval
                    self.data.qvel[dadr] = 0.0
                mujoco.mj_forward(self.model, self.data)

            site = np.array(self.data.site_xpos[self.grasp_site_id], dtype=np.float64)
            dxy = float(np.linalg.norm(site[:2] - target[:2]))
            dz = abs(float(site[2] - target[2]))
            rot_norm = 0.0
            if target_rot is not None:
                site_rot = np.array(self.data.site_xmat[self.grasp_site_id], dtype=np.float64).reshape(3, 3)
                rot_res = 0.5 * (
                    np.cross(site_rot[:, 0], target_rot[:, 0])
                    + np.cross(site_rot[:, 1], target_rot[:, 1])
                    + np.cross(site_rot[:, 2], target_rot[:, 2])
                )
                rot_norm = float(np.linalg.norm(rot_res))
            palm_z = self._min_palm_clearance_z()
            hand_z = self._min_hand_clearance_z()
            far_side_penalty = max(0.0, -self.approach_sign * float(site[1] - target[1]) - 0.010)
            score = dxy + 0.75 * dz + 0.25 * rot_norm + 8.0 * far_side_penalty
            if palm_z < (self.table_top_z + min_palm_clearance):
                score += 140.0 * ((self.table_top_z + min_palm_clearance) - palm_z)
            hand_clearance_target = self.table_top_z + max(0.08, min_palm_clearance - 0.02)
            if hand_z < hand_clearance_target:
                score += 220.0 * (hand_clearance_target - hand_z)
            if self._hand_object_contact_hits() > 0:
                score -= 0.02
            if score < best_score:
                best_score = float(score)
                best_pose = np.array([self.data.qpos[qadr] for qadr in self.right_arm_joint_qadrs], dtype=np.float64)

        for seed in seeds:
            evaluate(seed)

        for qadr, dadr, val, vel in zip(self.right_arm_joint_qadrs, self.right_arm_dof_adrs, saved_qpos, saved_qvel):
            self.data.qpos[qadr] = float(val)
            self.data.qvel[dadr] = float(vel)
        mujoco.mj_forward(self.model, self.data)
        return best_pose.astype(np.float32)

    def _solve_runtime_reach_pose(self, max_iters: int = 24) -> np.ndarray:
        return self._solve_arm_pose_to_target(
            self._object_grasp_target_pos(),
            seeds=[self._current_right_arm_qpos(), self.close_reach_pose, self.reach_pose],
            max_iters=max_iters,
            regularization=0.020,
            min_palm_clearance=0.045,
        )

    def _refresh_runtime_pick_poses(self, force: bool = False) -> None:
        now = float(self.data.time)
        if not force and (now - self.pick_pose_refresh_time) < 0.10:
            return
        current = self._current_right_arm_qpos()
        self.raise_reach_pose = self._solve_arm_pose_to_target(
            self._object_raise_target_pos(),
            seeds=[current, self.raise_reach_pose, self.reach_hover_pose, self.carry_pose],
            max_iters=24,
            regularization=0.030,
            min_palm_clearance=0.18,
        )
        self.hover_reach_pose = self._solve_arm_pose_to_target(
            self._object_hover_target_pos(),
            seeds=[self.raise_reach_pose, current, self.hover_reach_pose, self.reach_hover_pose],
            max_iters=28,
            regularization=0.026,
            min_palm_clearance=0.12,
        )
        self.close_reach_pose = self._solve_arm_pose_to_target(
            self._object_pregrasp_target_pos(),
            seeds=[self.hover_reach_pose, self.raise_reach_pose, current, self.close_reach_pose],
            max_iters=26,
            regularization=0.024,
            min_palm_clearance=0.11,
        )
        self.active_reach_pose = self._solve_arm_pose_to_target(
            self._object_grasp_target_pos(),
            seeds=[self.close_reach_pose, current, self.active_reach_pose],
            max_iters=28,
            regularization=0.020,
            min_palm_clearance=0.08,
        )
        self.pick_pose_refresh_time = now

    def _refresh_direct_pick_pose_targets(
        self,
        pregrasp_pos_w: np.ndarray,
        pregrasp_rot_w: np.ndarray,
        insert_pos_w: np.ndarray,
        insert_rot_w: np.ndarray,
        grasp_pos_w: np.ndarray,
        grasp_rot_w: np.ndarray,
        lift_pos_w: np.ndarray,
        lift_rot_w: np.ndarray,
        force: bool = False,
    ) -> None:
        now = float(self.data.time)
        target_shift = max(
            float(np.linalg.norm(np.asarray(pregrasp_pos_w, dtype=np.float64) - np.asarray(self.direct_pregrasp_pos_w, dtype=np.float64))),
            float(np.linalg.norm(np.asarray(insert_pos_w, dtype=np.float64) - np.asarray(self.direct_insert_pos_w, dtype=np.float64))),
            float(np.linalg.norm(np.asarray(grasp_pos_w, dtype=np.float64) - np.asarray(self.direct_grasp_pos_w, dtype=np.float64))),
            float(np.linalg.norm(np.asarray(lift_pos_w, dtype=np.float64) - np.asarray(self.direct_lift_pos_w, dtype=np.float64))),
        )
        if not force and (now - self.direct_pose_refresh_time) < 0.08 and target_shift < 0.006:
            return
        current = self._current_right_arm_qpos()
        pre_clearance = max(0.08, float(pregrasp_pos_w[2] - self.table_top_z) - 0.03)
        insert_clearance = max(float(self.cfg.direct_pick_table_safe_margin) + 0.020, float(insert_pos_w[2] - self.table_top_z) - 0.015)
        grasp_clearance = max(float(self.cfg.direct_pick_table_safe_margin) + 0.012, float(grasp_pos_w[2] - self.table_top_z) - 0.02)
        lift_clearance = max(0.08, float(lift_pos_w[2] - self.table_top_z) - 0.03)
        self.direct_pregrasp_pose = self._solve_arm_pose_to_target(
            np.asarray(pregrasp_pos_w, dtype=np.float64),
            target_rot_w=np.asarray(pregrasp_rot_w, dtype=np.float64),
            seeds=[current, self.direct_pregrasp_pose, self.raise_reach_pose, self.hover_reach_pose],
            max_iters=28,
            regularization=0.022,
            min_palm_clearance=pre_clearance,
            pos_weight=1.0,
            rot_weight=0.08,
        )
        self.direct_pregrasp_pose = self._stabilize_right_wrist_pose(
            self.direct_pregrasp_pose,
            self.raise_reach_pose,
            wrist_blend=0.72,
        )
        self.direct_insert_pose = self._solve_arm_pose_to_target(
            np.asarray(insert_pos_w, dtype=np.float64),
            target_rot_w=np.asarray(insert_rot_w, dtype=np.float64),
            seeds=[self.direct_pregrasp_pose, current, self.direct_insert_pose, self.close_reach_pose],
            max_iters=30,
            regularization=0.020,
            min_palm_clearance=insert_clearance,
            pos_weight=1.0,
            rot_weight=0.10,
        )
        self.direct_insert_pose = self._stabilize_right_wrist_pose(
            self.direct_insert_pose,
            self.direct_pregrasp_pose,
            wrist_blend=0.74,
        )
        self.direct_grasp_pose = self._solve_arm_pose_to_target(
            np.asarray(grasp_pos_w, dtype=np.float64),
            target_rot_w=np.asarray(grasp_rot_w, dtype=np.float64),
            seeds=[self.direct_insert_pose, self.direct_pregrasp_pose, current, self.direct_grasp_pose],
            max_iters=30,
            regularization=0.020,
            min_palm_clearance=grasp_clearance,
            pos_weight=1.0,
            rot_weight=0.14,
        )
        self.direct_grasp_pose = self._stabilize_right_wrist_pose(
            self.direct_grasp_pose,
            self.direct_insert_pose,
            wrist_blend=0.70,
        )
        self.direct_lift_pose = self._solve_arm_pose_to_target(
            np.asarray(lift_pos_w, dtype=np.float64),
            target_rot_w=np.asarray(lift_rot_w, dtype=np.float64),
            seeds=[self.direct_grasp_pose, current, self.direct_lift_pose, self.lift_pose],
            max_iters=28,
            regularization=0.022,
            min_palm_clearance=lift_clearance,
            pos_weight=1.0,
            rot_weight=0.12,
        )
        self.direct_lift_pose = self._stabilize_right_wrist_pose(
            self.direct_lift_pose,
            self.direct_grasp_pose,
            wrist_blend=0.46,
        )
        self.direct_pregrasp_pos_w = np.asarray(pregrasp_pos_w, dtype=np.float64).copy()
        self.direct_insert_pos_w = np.asarray(insert_pos_w, dtype=np.float64).copy()
        self.direct_grasp_pos_w = np.asarray(grasp_pos_w, dtype=np.float64).copy()
        self.direct_lift_pos_w = np.asarray(lift_pos_w, dtype=np.float64).copy()
        self.direct_pose_refresh_time = now

    def _transition_direct_pick_state(self, new_state: str, reason: str = "") -> None:
        if reason:
            self._log_event(f"direct_pick transition: {self.state} -> {new_state} ({reason})")
        self._set_state(new_state)

    def _maybe_log_direct_status(self, payload: Dict[str, object]) -> None:
        now = float(self.data.time)
        if (now - self.direct_debug_last_time) < 0.35:
            return
        self.direct_debug_last_time = now
        parts = []
        for key in (
            "pick_state",
            "base_err_xy",
            "base_err_yaw",
            "camera_visible",
            "camera_center_error",
            "vision_source",
            "vision_cam",
            "vision_class",
            "vision_score",
            "vision_world_z",
            "vision_bbox",
            "vision_bbox_px",
            "observe_locked",
            "observe_frames",
            "observe_conf",
            "observe_xy",
            "observe_z",
            "observe_src",
            "insert_palm",
            "insert_palm_only",
            "grip_cmd",
            "contact_hits",
            "tip_contact_hits",
            "palm_contact_hits",
            "finger_touches",
            "finger_geom",
            "thumb_c",
            "index_c",
            "middle_c",
            "ring_c",
            "pinky_c",
            "min_hand_obj_dist",
            "tip_min_dist",
            "palm_min_dist",
            "corridor_in",
            "corridor_bal",
            "corridor_dep",
            "corridor_th",
            "corridor_im",
            "palm_seated",
            "palm_lx",
            "palm_ly",
            "palm_lz",
            "palm_ex",
            "palm_ey",
            "palm_ez",
            "closest_pair",
            "closest_tip_pair",
            "closest_palm_pair",
            "contact_pair",
            "tip_contact_pair",
            "palm_contact_pair",
        ):
            if key in payload:
                parts.append(f"{key}={payload[key]}")
        if parts and self.cfg.verbose:
            print("[DIRECT]", " ".join(parts))

    def _enforce_hand_above_table(
        self,
        min_clearance: float = 0.05,
        table_top_z: float = None,
        table_xy: np.ndarray = None,
        safe_pose: np.ndarray = None,
        assist_step: float = 0.012,
    ) -> None:
        if self.attached:
            return
        surface_z = self.table_top_z if table_top_z is None else float(table_top_z)
        table_center = self.table_xy if table_xy is None else np.asarray(table_xy, dtype=np.float64)
        site_xy = np.array(self.data.site_xpos[self.reach_site_id][:2], dtype=np.float64)
        in_table_zone = (
            abs(float(site_xy[0] - table_center[0])) < (self.table_half_x + 0.10)
            and abs(float(site_xy[1] - table_center[1])) < (self.table_half_y + 0.16)
        )
        if not in_table_zone:
            return
        min_allowed_z = surface_z + float(min_clearance)
        site_z = float(self.data.site_xpos[self.reach_site_id][2])
        palm_min_z = self._min_palm_clearance_z()
        hand_min_z = self._min_hand_clearance_z()
        if min(site_z, palm_min_z, hand_min_z) < min_allowed_z:
            target_pose = self.table_hover_pose if safe_pose is None else np.asarray(safe_pose, dtype=np.float32)
            self._apply_right_arm_pose(target_pose)
            if self._hand_object_contact_hits() == 0 and self.state not in (
                "step_in_close",
                "grasp",
                "lift",
                "hold",
                "direct_pregrasp",
                "direct_descend",
                "direct_insert",
                "direct_close",
                "direct_lift",
                "direct_hold",
            ):
                self._assist_right_arm_pose(target_pose, max_step=assist_step)
                for dadr in self.right_arm_dof_adrs:
                    self.data.qvel[dadr] = 0.0
            self._apply_right_hand_grip(self.hover_open_grip)

    def _release_object_to_drop_table(self) -> None:
        self.attached = False

    def _enforce_table_clearance(self, clearance: float = 0.06) -> None:
        x = float(self.data.qpos[0])
        y = float(self.data.qpos[1])
        changed = False

        # Tables: always eject along Y so robot stays on a near side instead of drifting through legs.
        for tname, (cx, cy, hx, hy) in self.table_regions.items():
            dx = x - cx
            dy = y - cy
            if abs(dx) < (hx + clearance) and abs(dy) < (hy + clearance):
                if tname == self.table_name:
                    s = 1.0 if tname == "table1" else -1.0
                else:
                    s = 1.0 if dy >= 0.0 else -1.0
                y = cy + s * (hy + clearance)
                changed = True

        # Chairs: generic box pushout.
        for cx, cy, hx, hy in self.chair_regions:
            dx = x - cx
            dy = y - cy
            px = (hx + clearance) - abs(dx)
            py = (hy + clearance) - abs(dy)
            if px > 0.0 and py > 0.0:
                if px < py:
                    s = 1.0 if dx >= 0.0 else -1.0
                    x = cx + s * (hx + clearance)
                else:
                    s = 1.0 if dy >= 0.0 else -1.0
                    y = cy + s * (hy + clearance)
                changed = True

        # Keep pelvis away from table legs to avoid visible foot/leg penetration.
        leg_clearance = 0.23
        for lx, ly in self.table_leg_centers:
            dx = x - lx
            dy = y - ly
            dist = math.hypot(dx, dy)
            if dist < leg_clearance:
                if dist < 1e-6:
                    dx, dy, dist = 1.0, 0.0, 1.0
                s = leg_clearance / dist
                x = lx + dx * s
                y = ly + dy * s
                changed = True

        if changed:
            self.data.qpos[0] = x
            self.data.qpos[1] = y
            self.data.qvel[0] = 0.0
            self.data.qvel[1] = 0.0
            mujoco.mj_forward(self.model, self.data)

    def _finish_step(self, done: bool) -> bool:
        mujoco.mj_step(self.model, self.data)
        self._update_attachment_validity()
        lost_hold = (not self.attached) and self.state in (
            "lift",
            "hold",
            "turn_to_drop",
            "carry_to_drop",
            "approach_drop",
            "place",
            "direct_lift",
            "direct_hold",
        )
        if self.state in ("lift", "direct_lift") and self._state_elapsed() <= 0.90:
            lost_hold = False
        if lost_hold:
            if self.cfg.verbose:
                print(f"[WARN] Lost physical hold on '{self.cfg.object_name}'; stopping instead of faking carry.")
            self.state = "dropped"
            done = True
        self._enforce_table_clearance()
        self.max_object_z = max(self.max_object_z, float(self.data.xpos[self.object_body_id][2]))
        return done

    def _step_direct_pick(self) -> bool:
        done = False
        obj_pos_w, obj_quat_w, _, obj_valid = self._get_object_pose_world()
        if not obj_valid:
            return self._fallback_to_legacy_pick("invalid_object_pose")

        (
            pregrasp_pos_w,
            pregrasp_rot_w,
            insert_pos_w,
            insert_rot_w,
            grasp_pos_w,
            grasp_rot_w,
            lift_pos_w,
            lift_rot_w,
            grasp_meta,
        ) = self._get_object_grasp_frame(
            obj_pos_w, obj_quat_w, self.cfg.object_name
        )
        insert_pos_ref = np.array(insert_pos_w, dtype=np.float64, copy=True)
        pregrasp_pos_w, cam_pre = self._apply_direct_pick_camera_refine(pregrasp_pos_w)
        insert_pos_w, cam_insert = self._apply_direct_pick_camera_refine(insert_pos_w)
        grasp_pos_w, cam_grasp = self._apply_direct_pick_camera_refine(grasp_pos_w)
        insert_shift_xy = np.asarray(insert_pos_w[:2], dtype=np.float64) - np.asarray(insert_pos_ref[:2], dtype=np.float64)
        pregrasp_pos_w = np.array(pregrasp_pos_w, dtype=np.float64, copy=True)
        pregrasp_pos_w[:2] += insert_shift_xy
        lift_pos_w = np.array([grasp_pos_w[0], grasp_pos_w[1], lift_pos_w[2]], dtype=np.float64)
        base_target_xy, base_target_yaw, base_err_xy, base_err_yaw, in_workspace, base_dbg = self._compute_direct_pick_base_target(obj_pos_w)
        best_vision = self._best_camera_object_stats()
        best_vision_rank = self._vision_source_rank(str(best_vision.get("source", "")))
        self.direct_cam_debug = {
            "visible": max(float(cam_pre["visible"]), float(cam_insert["visible"]), float(cam_grasp["visible"])),
            "center_error": min(float(cam_pre["center_error"]), float(cam_insert["center_error"]), float(cam_grasp["center_error"])),
            "source": str(best_vision.get("source", self.cfg.vision_backend)),
            "class_name": str(best_vision.get("class_name", "")),
            "score": float(best_vision.get("score", 0.0)),
            "camera_name": str(best_vision.get("camera_name", "")),
            "world_z": float(best_vision.get("world_z", obj_pos_w[2])),
        }
        self.direct_base_debug = dict(base_dbg)
        self._refresh_direct_pick_pose_targets(
            pregrasp_pos_w,
            pregrasp_rot_w,
            insert_pos_w,
            insert_rot_w,
            grasp_pos_w,
            grasp_rot_w,
            lift_pos_w,
            lift_rot_w,
        )

        ee_pos_w = self._get_right_ee_world_pos()
        hand_z = self._min_hand_clearance_z()
        table_z = self._estimate_table_height()
        policy_handoff_ready = bool(
            self.pick_mode == "policy_pick"
            and self._local_policy_handoff_ready(base_err_xy, base_err_yaw, in_workspace)
        )
        if self.pick_mode == "policy_pick" and self.local_policy_runner is not None:
            if not self.local_policy_active and policy_handoff_ready:
                self.local_policy_active = True
                self.local_policy_runner.reset()
                self._transition_direct_pick_state("direct_pregrasp", "local policy handoff")
            if self.local_policy_active and self.state in (
                "direct_pregrasp",
                "direct_descend",
                "direct_insert",
                "direct_close",
                "direct_lift",
                "direct_hold",
            ):
                return self._step_local_policy_pick()

        if self.state == "observe_target":
            vision = self._best_camera_object_stats()
            visible = bool(vision.get("visible", 0.0) > 0.5 and vision.get("world_valid", 0.0) > 0.5)
            center_error = float(vision.get("center_error", 1.0))
            self.observe_target_source = str(vision.get("source", self.cfg.vision_backend))
            self.observe_target_center_error = center_error
            self.observe_target_world_valid = visible
            if visible:
                measured_xy = np.array([float(vision["world_x"]), float(vision["world_y"])], dtype=np.float64)
                xy_jump = float(np.linalg.norm(measured_xy - np.asarray(self.vision_object_xy, dtype=np.float64)))
                takeover_frame_ok = bool(
                    float(vision.get("pixels", 0.0)) >= 450.0
                    and center_error <= max(0.68, float(self.cfg.observe_target_center_tol))
                    and xy_jump <= max(0.18, float(self.cfg.observe_target_xy_jump_tol))
                )
                if (
                    center_error <= float(self.cfg.observe_target_center_tol)
                    and xy_jump <= float(self.cfg.observe_target_xy_jump_tol)
                ) or takeover_frame_ok:
                    self.observe_target_frames += 1
                else:
                    self.observe_target_frames = max(0, self.observe_target_frames - 1)
                self.observe_target_last_time = float(self.data.time)
                self.observe_target_confidence = float(
                    np.clip(1.0 - center_error / max(1e-6, float(self.cfg.observe_target_center_tol)), 0.0, 1.0)
                )
            else:
                self.observe_target_frames = max(0, self.observe_target_frames - 1)
                self.observe_target_confidence = 0.0

            self._command_direct_pick_base_stop()
            observe_pose = np.array(self.raise_reach_pose, copy=True)
            if visible:
                observe_blend = float(
                    np.clip(
                        0.28 + 0.68 * (1.0 - center_error / max(1e-6, float(self.cfg.observe_target_center_tol))),
                        0.28,
                        0.86,
                    )
                )
                observe_pose = self._blend(self.raise_reach_pose, self.direct_pregrasp_pose, observe_blend)
            self._apply_right_arm_pose(observe_pose)
            self._apply_left_arm_pose(self.left_arm_default)
            self._apply_right_hand_grip(self.cfg.direct_pick_pregrasp_grip)
            self._enforce_hand_above_table(
                min_clearance=max(0.08, self.cfg.direct_pick_table_safe_margin + 0.05),
                safe_pose=observe_pose,
                assist_step=0.012,
            )

            if self.observe_target_frames >= int(self.cfg.observe_target_min_visible_frames):
                self.observe_target_locked = True
                self._update_observed_target_lock(vision)
                self._log_event(
                    "observe_target locked "
                    f"source={self.observe_target_source} "
                    f"world=({self.vision_object_xy[0]:.3f}, {self.vision_object_xy[1]:.3f}) "
                    f"center_err={self.observe_target_center_error:.3f}"
                )
                self._transition_direct_pick_state("direct_pregrasp", "camera target locked")
            elif self._state_elapsed() > float(self.cfg.observe_target_hold_timeout_sec):
                if visible or self.observe_target_frames > 0:
                    self.observe_target_locked = True
                    self._update_observed_target_lock(vision)
                    self._log_event(
                        "observe_target timed out with partial lock "
                        f"source={self.observe_target_source} "
                        f"world=({self.vision_object_xy[0]:.3f}, {self.vision_object_xy[1]:.3f})"
                    )
                    self._transition_direct_pick_state("direct_pregrasp", "observation timeout using last seen target")
                else:
                    self._transition_direct_pick_state("direct_pregrasp", "observation timeout fallback")

        elif self.state == "direct_orient":
            orient_tip_hits = self._object_contact_hits(self.right_direct_tip_geom_ids)
            orient_tip_min_dist = self._direct_pick_tip_distance(distmax=0.05)
            orient_pixels = float(best_vision.get("pixels", 0.0))
            orient_tip_ready = bool(
                orient_tip_hits > 0
                or (
                    orient_tip_min_dist < 0.020
                    and self._grasp_site_xy_dist() < 0.11
                    and self._grasp_site_dist3() < 0.15
                )
            )
            turn_only = abs(base_err_yaw) > math.radians(55.0)
            if turn_only:
                turn_wz = float(
                    np.clip(1.8 * base_err_yaw, -self.cfg.direct_pick_max_wz, self.cfg.direct_pick_max_wz)
                )
                self.direct_base_debug.update(
                    {
                        "vx_raw": 0.0,
                        "vy_raw": 0.0,
                        "wz_raw": turn_wz,
                        "vx_final": 0.0,
                        "vy_final": 0.0,
                        "yaw_err_cmd": float(base_err_yaw),
                    }
                )
                self.runner.policy_step(0.0, 0.0, turn_wz)
            else:
                self._command_direct_pick_base_motion(
                    base_target_xy,
                    base_target_yaw,
                    max_vx=self.cfg.direct_pick_max_vx,
                    max_vy=self.cfg.direct_pick_max_vy,
                    max_wz=self.cfg.direct_pick_max_wz,
                )
            orient_blend = float(np.clip(0.38 + 0.72 * (1.0 - base_err_xy / 0.70), 0.36, 0.96))
            if best_vision.get("visible", 0.0) > 0.5:
                orient_blend = max(orient_blend, 0.64)
            if turn_only:
                orient_pose = np.array(self.carry_pose, copy=True)
                self._apply_left_arm_pose(self.left_arm_default)
            else:
                orient_pose = self._blend(self.raise_reach_pose, self.direct_pregrasp_pose, orient_blend)
                self._apply_left_arm_pose(self.left_counter_pose)
            self._apply_right_arm_pose(orient_pose)
            self._apply_right_hand_grip(self.cfg.direct_pick_pregrasp_grip)
            self._enforce_hand_above_table(
                min_clearance=max(0.08, self.cfg.direct_pick_table_safe_margin + 0.05),
                safe_pose=orient_pose,
                assist_step=0.016,
            )
            orient_xy_tol = float(self.cfg.direct_pick_orient_transition_xy_tol)
            orient_yaw_tol = math.radians(float(self.cfg.direct_pick_orient_transition_yaw_tol_deg))
            camera_takeover_ready = bool(
                self.cfg.vision_backend != "sim_state"
                and best_vision.get("visible", 0.0) > 0.5
                and float(best_vision.get("world_valid", 0.0)) > 0.5
                and float(best_vision.get("center_error", 1.0)) < 0.68
                and orient_pixels >= 700.0
                and base_err_xy < 0.95
            )
            orient_ready = bool(
                in_workspace
                or (
                    best_vision_rank >= 4
                    and base_err_xy < max(orient_xy_tol + 0.04, float(self.cfg.direct_pick_base_reach_tol) + 0.12)
                    and abs(base_err_yaw) < max(orient_yaw_tol * 1.15, math.radians(float(self.cfg.direct_pick_base_yaw_tol_deg)))
                )
                or (
                    base_err_xy < orient_xy_tol
                    and abs(base_err_yaw) < orient_yaw_tol
                )
                or (
                    orient_tip_ready
                    and base_err_xy < max(0.30, orient_xy_tol + 0.04)
                    and abs(base_err_yaw) < max(math.radians(28.0), orient_yaw_tol * 1.25)
                )
                or camera_takeover_ready
            )
            if orient_ready:
                if self.cfg.vision_backend != "sim_state" and not self.observe_target_locked:
                    reason = "camera target in arm workspace" if camera_takeover_ready else "base in pick workspace"
                    self._transition_direct_pick_state("observe_target", reason)
                else:
                    self._transition_direct_pick_state("direct_pregrasp", "base in pick workspace")

        elif self.state == "direct_pregrasp":
            ee_xy_pregrasp_err = float(np.linalg.norm(np.asarray(ee_pos_w[:2], dtype=np.float64) - np.asarray(pregrasp_pos_w[:2], dtype=np.float64)))
            pre_contact_hits = self._object_contact_hits(self.right_direct_tip_geom_ids)
            pre_palm_hits = self._direct_pick_palm_hits()
            pre_min_dist = self._direct_pick_tip_distance(distmax=0.08)
            pre_palm_dist = self._direct_pick_palm_distance(distmax=0.08)
            pre_prox_dist = self._direct_pick_proximity_distance(distmax=0.08)
            pre_palm_frame = self._object_palm_frame_metrics()
            pregrasp_soft_ready = bool(
                (pre_palm_hits > 0 or pre_palm_dist < 0.028 or pre_prox_dist < 0.022)
                and abs(float(pre_palm_frame["err_x"])) < 0.090
                and abs(float(pre_palm_frame["err_y"])) < 0.055
                and abs(float(pre_palm_frame["err_z"])) < 0.18
            )
            tip_corridor_ready = bool(
                pre_palm_hits > 0
                or pre_contact_hits > 0
                or (
                    (pre_palm_dist < 0.016 or pre_prox_dist < 0.014)
                    and self._grasp_site_xy_dist() < 0.10
                    and self._grasp_site_dist3() < 0.14
                )
                or pregrasp_soft_ready
            )
            pregrasp_workspace_ready = bool(
                in_workspace
                or (
                    base_err_xy < max(0.16, float(self.cfg.direct_pick_base_reach_tol) + 0.05)
                    and abs(base_err_yaw) < math.radians(float(self.cfg.direct_pick_base_yaw_tol_deg) * 1.15)
                )
                or (best_vision_rank >= 7 and base_err_xy < 0.14 and ee_xy_pregrasp_err < 0.12)
                or (tip_corridor_ready and base_err_xy < 0.22)
            )
            pregrasp_base_locked = bool(
                in_workspace and abs(base_err_yaw) < math.radians(float(self.cfg.direct_pick_base_yaw_tol_deg))
                or (base_err_xy < 0.16 and abs(base_err_yaw) < math.radians(float(self.cfg.direct_pick_base_yaw_tol_deg) * 1.10) and ee_xy_pregrasp_err < 0.14)
                or (tip_corridor_ready and base_err_xy < 0.20)
                or (base_err_xy < 0.16 and abs(base_err_yaw) < math.radians(24.0))
            )
            keep_pregrasp_base_servo = bool(
                not pregrasp_base_locked
                and (
                    ee_xy_pregrasp_err > 0.16
                    or base_err_xy > 0.18
                    or abs(base_err_yaw) > math.radians(24.0)
                )
            )
            if self.cfg.vision_backend != "sim_state" and self.observe_target_locked:
                if pregrasp_base_locked or (
                    base_err_xy < 0.24
                    and abs(base_err_yaw) < math.radians(25.0)
                    and ee_xy_pregrasp_err < 0.18
                ):
                    keep_pregrasp_base_servo = False
            if self.cfg.vision_backend == "sim_state" and pregrasp_base_locked and ee_xy_pregrasp_err < 0.16:
                keep_pregrasp_base_servo = False
            if keep_pregrasp_base_servo:
                pregrasp_servo_scale = 0.55 if ee_xy_pregrasp_err > 0.22 or base_err_xy > 0.28 else 0.38
                self._command_direct_pick_base_motion(
                    base_target_xy,
                    base_target_yaw,
                    max_vx=pregrasp_servo_scale * self.cfg.direct_pick_max_vx,
                    max_vy=pregrasp_servo_scale * self.cfg.direct_pick_max_vy,
                    max_wz=0.72 * self.cfg.direct_pick_max_wz,
                )
            else:
                self._command_direct_pick_base_stop()
            self._apply_right_arm_pose(self.direct_pregrasp_pose)
            self._apply_left_arm_pose(self.left_counter_pose)
            self._apply_right_hand_grip_profile(
                grip_ratio=self.cfg.direct_pick_pregrasp_grip,
                nonthumb_ratio=self.cfg.direct_pick_pregrasp_grip,
                thumb_ratio=0.0,
                thumb_abd_ratio=0.0,
            )
            self._enforce_hand_above_table(
                min_clearance=max(0.06, self.cfg.direct_pick_table_safe_margin + 0.04),
                safe_pose=self.direct_pregrasp_pose,
                assist_step=0.012,
            )
            ee_pos_w = self._get_right_ee_world_pos()
            pregrasp_ready = self._ee_near_target(
                ee_pos_w,
                pregrasp_pos_w,
                xy_tol=self.cfg.direct_pick_pregrasp_xy_tol,
                z_tol=self.cfg.direct_pick_pregrasp_z_tol,
            )
            pregrasp_contact_ready = bool(tip_corridor_ready or pregrasp_soft_ready)
            pregrasp_transition_ready = bool(
                (pregrasp_workspace_ready or tip_corridor_ready)
                and (pregrasp_ready or pregrasp_contact_ready)
                and (
                    self._state_elapsed() > 0.05
                    or pre_palm_hits > 0
                    or pre_contact_hits > 0
                    or pre_palm_dist < 0.016
                    or pre_prox_dist < 0.014
                )
            )
            if pregrasp_transition_ready:
                self._transition_direct_pick_state("direct_descend", "pregrasp aligned")
            elif self._state_elapsed() > max(3.4, 0.8 * self.cfg.direct_pick_fail_timeout_sec):
                return self._fallback_to_legacy_pick("direct_pregrasp_timeout")

        elif self.state == "direct_descend":
            ee_xy_pregrasp_err = float(np.linalg.norm(np.asarray(ee_pos_w[:2], dtype=np.float64) - np.asarray(pregrasp_pos_w[:2], dtype=np.float64)))
            keep_base_servo = bool(
                self._state_elapsed() < 0.18
                and (
                    base_err_xy > 0.16
                    or abs(base_err_yaw) > math.radians(self.cfg.direct_pick_base_yaw_tol_deg * 1.10)
                )
            )
            if self.cfg.vision_backend != "sim_state" and self.observe_target_locked:
                keep_base_servo = False
            if self.cfg.vision_backend == "sim_state":
                keep_base_servo = False
            if best_vision_rank >= 7 and ee_xy_pregrasp_err < 0.10 and base_err_xy < 0.18:
                keep_base_servo = False
            if keep_base_servo:
                self._command_direct_pick_base_motion(
                    base_target_xy,
                    base_target_yaw,
                    max_vx=0.12 * self.cfg.direct_pick_max_vx,
                    max_vy=0.12 * self.cfg.direct_pick_max_vy,
                    max_wz=0.25 * self.cfg.direct_pick_max_wz,
                )
            else:
                self._command_direct_pick_base_stop()
            ready, reason, ready_dbg = self._ready_for_direct_descend(
                obj_valid=obj_valid,
                in_workspace=in_workspace,
                base_err_xy=base_err_xy,
                ee_pos_w=ee_pos_w,
                pregrasp_pos_w=pregrasp_pos_w,
                yaw_err=base_err_yaw,
                hand_z=hand_z,
                table_z=table_z,
            )
            contact_hits = self._object_contact_hits(self.right_direct_tip_geom_ids)
            palm_contact_hits = self._direct_pick_palm_hits()
            min_dist = self._direct_pick_tip_distance(distmax=0.08)
            palm_min_dist = self._direct_pick_palm_distance(distmax=0.08)
            proximity_dist = self._direct_pick_proximity_distance(distmax=0.08)
            palm_frame = self._object_palm_frame_metrics()
            if not ready and self._direct_grasp_vicinity(max(contact_hits, palm_contact_hits), min(min_dist, palm_min_dist, proximity_dist)):
                ready = True
                reason = "proximity_override"
            self._apply_left_arm_pose(self.left_counter_pose)
            descend_grip = float(self.cfg.direct_pick_pregrasp_grip)
            if palm_contact_hits > 0 or palm_min_dist < 0.016:
                descend_grip = min(float(self.cfg.direct_pick_descend_grip), 0.08)
            self._apply_right_hand_grip_profile(
                grip_ratio=descend_grip,
                nonthumb_ratio=descend_grip,
                thumb_ratio=0.0 if palm_contact_hits == 0 and palm_min_dist > 0.012 else min(descend_grip, 0.04),
                thumb_abd_ratio=0.0,
            )
            if not ready:
                self._apply_right_arm_pose(self.direct_pregrasp_pose)
                self._enforce_hand_above_table(
                    min_clearance=max(0.05, self.cfg.direct_pick_table_safe_margin + 0.03),
                    safe_pose=self.direct_pregrasp_pose,
                    assist_step=0.010,
                )
            else:
                descend_alpha = float(np.clip((self._state_elapsed() - 0.05) / 0.45, 0.0, 1.0))
                descend_target_pos = self._blend(
                    np.asarray(pregrasp_pos_w, dtype=np.float64),
                    np.asarray(insert_pos_w, dtype=np.float64),
                    descend_alpha,
                )
                descend_correction_gain = 0.55
                if self.cfg.vision_backend == "sim_state":
                    descend_correction_gain = max(descend_correction_gain, 0.90)
                if palm_contact_hits == 0 and palm_min_dist < 0.050:
                    descend_correction_gain = max(descend_correction_gain, 1.15)
                descend_target_pos = descend_target_pos + descend_correction_gain * np.array(
                    [
                        float(palm_frame["correction_x"]),
                        float(palm_frame["correction_y"]),
                        float(palm_frame["correction_z"]),
                    ],
                    dtype=np.float64,
                )
                descend_pose = self._solve_arm_pose_to_target(
                    descend_target_pos,
                    target_rot_w=np.asarray(insert_rot_w, dtype=np.float64),
                    seeds=[self._current_right_arm_qpos(), self.direct_pregrasp_pose, self.direct_insert_pose],
                    max_iters=20,
                    regularization=0.022,
                    min_palm_clearance=max(self.cfg.direct_pick_table_safe_margin, 0.040),
                    pos_weight=1.0,
                    rot_weight=0.10,
                )
                self._apply_right_arm_pose(descend_pose)
                self._enforce_hand_above_table(
                    min_clearance=max(self.cfg.direct_pick_table_safe_margin, 0.040),
                    safe_pose=self.direct_pregrasp_pose,
                    assist_step=0.008,
                )
            ee_pos_w = self._get_right_ee_world_pos()
            insert_ready = bool(
                (
                    self._ee_near_target(
                        ee_pos_w,
                        insert_pos_w,
                        xy_tol=self.cfg.direct_pick_insert_xy_tol,
                        z_tol=self.cfg.direct_pick_insert_z_tol,
                    )
                    and self._grasp_site_xy_dist() < 0.095
                    and self._grasp_site_dist3() < 0.125
                    and (palm_min_dist < 0.024 or proximity_dist < 0.020)
                )
                or (
                    palm_contact_hits > 0
                    and self._grasp_site_xy_dist() < 0.085
                    and self._grasp_site_dist3() < 0.120
                    and abs(float(palm_frame["err_y"])) < 0.030
                    and abs(float(palm_frame["err_z"])) < 0.045
                )
                or (
                    proximity_dist < max(0.014, float(self.cfg.direct_pick_insert_tip_tol) + 0.002)
                    and self._grasp_site_xy_dist() < 0.085
                    and self._grasp_site_dist3() < 0.120
                    and abs(float(palm_frame["err_y"])) < 0.036
                )
                or (
                    proximity_dist < 0.024
                    and palm_min_dist < 0.032
                    and self._grasp_site_xy_dist() < 0.105
                    and self._grasp_site_dist3() < 0.138
                    and abs(float(palm_frame["err_y"])) < 0.055
                    and self._state_elapsed() > 0.12
                )
                or (
                    self.cfg.vision_backend == "sim_state"
                    and palm_min_dist < 0.036
                    and self._grasp_site_xy_dist() < 0.102
                    and self._grasp_site_dist3() < 0.136
                    and abs(float(palm_frame["err_y"])) < 0.060
                    and abs(float(palm_frame["err_z"])) < 0.050
                    and self._state_elapsed() > 0.16
                )
                or (
                    self.cfg.vision_backend == "sim_state"
                    and ready
                    and base_err_xy < 0.22
                    and palm_min_dist < 0.040
                    and abs(float(palm_frame["err_x"])) < 0.050
                    and abs(float(palm_frame["err_y"])) < 0.070
                    and abs(float(palm_frame["err_z"])) < 0.060
                    and self._state_elapsed() > 0.18
                )
                or (
                    base_err_xy < 0.18
                    and abs(float(palm_frame["err_x"])) < 0.040
                    and abs(float(palm_frame["err_y"])) < 0.040
                    and abs(float(palm_frame["err_z"])) < 0.080
                    and (
                        palm_contact_hits > 0
                        or palm_min_dist < 0.018
                        or proximity_dist < 0.016
                        or min_dist < 0.016
                    )
                    and self._state_elapsed() > 0.22
                )
            )
            if ready and self._state_elapsed() > 0.14 and insert_ready:
                self.direct_descend_ready_frames += 1
            else:
                self.direct_descend_ready_frames = 0
            if self.direct_descend_ready_frames >= 3:
                self.direct_insert_ready_frames = 0
                self._transition_direct_pick_state("direct_insert", "insert level reached")
            elif self._state_elapsed() > max(2.4, 0.55 * self.cfg.direct_pick_fail_timeout_sec):
                return self._fallback_to_legacy_pick(f"direct_descend_timeout:{reason}")

        elif self.state == "direct_insert":
            self._command_direct_pick_base_stop()
            insert_duration = max(0.55, float(self.cfg.direct_pick_insert_duration))
            insert_alpha = float(np.clip(self._state_elapsed() / insert_duration, 0.0, 1.0))
            object_xy = np.asarray(obj_pos_w[:2], dtype=np.float64)
            approach_dir_xy = self._direct_pick_approach_dir_xy(obj_pos_w)
            right_dir_xy = self._direct_pick_right_dir_xy()
            corridor = self._thumb_index_middle_corridor_metrics(obj_pos_w)
            palm_frame = self._object_palm_frame_metrics()
            tip_contact_hits = self._object_contact_hits(self.right_direct_tip_geom_ids)
            tip_min_dist = self._direct_pick_tip_distance(distmax=0.08)
            palm_contact_hits = self._direct_pick_palm_hits()
            palm_min_dist = self._direct_pick_palm_distance(distmax=0.08)
            insert_hand_min_dist = self._direct_pick_proximity_distance(distmax=0.06)
            allow_insert_palm = bool(
                self.direct_insert_palm_enabled
                or self.direct_insert_palm_only
                or
                palm_contact_hits > 0
                or palm_min_dist < 0.008
                or (
                    palm_min_dist < max(0.020, float(self.cfg.direct_pick_insert_tip_tol) + 0.006)
                    and abs(float(palm_frame["err_y"])) < 0.040
                    and abs(float(palm_frame["err_z"])) < 0.055
                )
                or (
                    insert_hand_min_dist < 0.018
                    and abs(float(palm_frame["err_y"])) < 0.045
                    and abs(float(palm_frame["err_z"])) < 0.060
                )
                or (
                    insert_hand_min_dist < 0.012
                    and abs(float(palm_frame["err_y"])) < 0.075
                    and abs(float(palm_frame["err_z"])) < 0.070
                )
                or (
                    abs(float(palm_frame["err_x"])) < 0.060
                    and abs(float(palm_frame["err_y"])) < 0.055
                    and abs(float(palm_frame["err_z"])) < 0.140
                )
            )
            tip_probe_near = bool(
                tip_min_dist < max(0.012, 0.70 * float(self.cfg.direct_pick_insert_tip_tol))
                and palm_contact_hits == 0
                and palm_min_dist > 0.020
            )
            palm_near_seat = bool(
                palm_frame["seated"] > 0.5
                or palm_frame["near_seated"] > 0.5
                or (
                    abs(float(palm_frame["err_y"])) < 0.050
                    and abs(float(palm_frame["err_z"])) < 0.060
                    and insert_hand_min_dist < 0.012
                )
            )
            palm_search_mode = bool(
                allow_insert_palm
                and palm_contact_hits == 0
                and tip_contact_hits == 0
                and insert_hand_min_dist < 0.055
                and palm_min_dist < 0.060
                and abs(float(palm_frame["err_y"])) < 0.120
                and abs(float(palm_frame["err_z"])) < 0.085
            )
            if allow_insert_palm and (
                palm_near_seat
                or (
                    (palm_contact_hits > 0 or tip_contact_hits > 0)
                    and (palm_min_dist < 0.010 or insert_hand_min_dist < 0.010)
                )
            ):
                self.direct_insert_wrap_opened = True
            palm_first_only = bool(
                (self.direct_insert_palm_only or allow_insert_palm or palm_min_dist < 0.024)
                and not palm_near_seat
            )
            if self.direct_insert_wrap_opened or (self.direct_insert_palm_enabled and not self.direct_insert_palm_only):
                palm_first_only = False
            self._set_direct_insert_contact_gate(allow_insert_palm, palm_only=palm_first_only)
            wrap_forward = float(
                (1.0 - insert_alpha) * (float(grasp_meta["insert_backoff_xy"]) + 0.010)
                + insert_alpha * float(grasp_meta["palm_pocket_xy"])
            )
            wrap_side_scale = float(
                (1.0 - insert_alpha) * float(grasp_meta.get("insert_side_scale", 0.0))
                + insert_alpha * float(grasp_meta.get("grasp_side_scale", 0.0))
            )
            if allow_insert_palm:
                wrap_forward = max(float(grasp_meta["palm_pocket_xy"]) - 0.020, wrap_forward - 0.030)
                wrap_side_scale = float(np.clip(wrap_side_scale, -0.12, 0.12))
            if tip_probe_near:
                wrap_forward = max(float(grasp_meta["palm_pocket_xy"]) - 0.010, wrap_forward - 0.012)
                wrap_side_scale = float(np.clip(wrap_side_scale, -0.06, 0.06))
            wrap_xy = object_xy - wrap_forward * approach_dir_xy + wrap_side_scale * float(grasp_meta["side_entry_xy"]) * right_dir_xy
            corridor_correction_xy = np.array(
                [float(corridor["correction_x"]), float(corridor["correction_y"])],
                dtype=np.float64,
            )
            corridor_gain = float((1.0 - insert_alpha) * 0.38 + insert_alpha * 0.70)
            if allow_insert_palm:
                corridor_gain = max(corridor_gain, 0.96)
            if allow_insert_palm and palm_frame["seated"] <= 0.5 and tip_contact_hits == 0:
                corridor_gain = max(corridor_gain, 1.22)
            if palm_contact_hits == 0 and tip_contact_hits == 0:
                if palm_search_mode:
                    corridor_gain = max(
                        corridor_gain,
                        1.12 if abs(float(palm_frame["err_y"])) > 0.055 else 0.84,
                    )
                else:
                    corridor_gain = min(corridor_gain, 0.42)
            wrap_xy = wrap_xy + corridor_gain * corridor_correction_xy
            wrap_z = float(
                self._blend(
                    np.asarray([float(insert_pos_w[2])], dtype=np.float64),
                    np.asarray([float(grasp_pos_w[2])], dtype=np.float64),
                    min(1.0, self._state_elapsed() / max(0.45, 0.75 * insert_duration)),
                )[0]
            )
            seat_gain = 0.82 if palm_frame["seated"] > 0.5 else 1.52
            if allow_insert_palm and palm_frame["seated"] <= 0.5 and tip_contact_hits == 0:
                seat_gain = max(seat_gain, 2.10)
            if tip_probe_near:
                seat_gain = max(seat_gain, 2.45)
            if palm_contact_hits == 0 and tip_contact_hits == 0:
                if palm_search_mode:
                    seat_gain = max(
                        seat_gain,
                        2.55 if abs(float(palm_frame["err_y"])) > 0.060 or abs(float(palm_frame["err_z"])) > 0.030 else 1.82,
                    )
                else:
                    seat_gain = min(seat_gain, 0.72)
            wrap_xy = wrap_xy + seat_gain * np.array(
                [float(palm_frame["correction_x"]), float(palm_frame["correction_y"])],
                dtype=np.float64,
            )
            wrap_z += seat_gain * float(palm_frame["correction_z"])
            insert_target_pos = np.array([float(wrap_xy[0]), float(wrap_xy[1]), wrap_z], dtype=np.float64)
            insert_rot_weight = 0.12
            if tip_probe_near:
                current_insert_pos = np.asarray(self._get_right_ee_world_pos(), dtype=np.float64)
                insert_target_pos = 0.78 * current_insert_pos + 0.22 * insert_target_pos
                insert_target_pos[:2] -= 0.006 * approach_dir_xy
                insert_target_pos[2] -= 0.004
                insert_rot_weight = 0.08
            insert_probe_only = bool(
                palm_contact_hits == 0
                and tip_contact_hits == 0
                and palm_min_dist < 0.050
                and insert_hand_min_dist < 0.050
            )
            if insert_probe_only:
                current_insert_pos = np.asarray(self._get_right_ee_world_pos(), dtype=np.float64)
                insert_target_pos = np.array(current_insert_pos, copy=True)
                probe_push_xy = 0.020
                probe_drop_z = 0.008
                if palm_search_mode:
                    probe_push_xy = 0.032 if palm_min_dist < 0.055 else 0.024
                    probe_drop_z = 0.012 if abs(float(palm_frame["err_z"])) < 0.050 else 0.008
                insert_target_pos[:2] += probe_push_xy * approach_dir_xy
                insert_target_pos[2] -= probe_drop_z
                insert_rot_weight = min(insert_rot_weight, 0.04)
            insert_pose = self._solve_arm_pose_to_target(
                insert_target_pos,
                target_rot_w=np.asarray(grasp_rot_w, dtype=np.float64),
                seeds=[self._current_right_arm_qpos(), self.direct_insert_pose, self.direct_grasp_pose],
                max_iters=20,
                regularization=0.020,
                min_palm_clearance=max(
                    self.cfg.direct_pick_table_safe_margin,
                    0.026 if palm_search_mode else 0.032,
                ),
                pos_weight=1.0,
                rot_weight=insert_rot_weight,
            )
            self._apply_right_arm_pose(insert_pose)
            self._apply_left_arm_pose(self.left_counter_pose)
            insert_grip = float(self.cfg.direct_pick_insert_grip)
            if palm_first_only:
                insert_grip = min(insert_grip, 0.03)
            elif tip_contact_hits > 0 or (
                tip_min_dist < max(0.020, float(self.cfg.direct_pick_insert_tip_tol) + 0.004)
                and palm_min_dist < 0.022
            ):
                insert_grip = max(insert_grip, min(float(self.cfg.direct_pick_close_entry_grip), 0.22))
            if tip_probe_near:
                insert_grip = min(insert_grip, 0.05)
            if insert_probe_only:
                insert_grip = min(insert_grip, 0.08)
            if palm_search_mode:
                insert_grip = min(insert_grip, 0.05 if palm_first_only else 0.07)
            if allow_insert_palm:
                if palm_near_seat:
                    insert_grip = max(insert_grip, 0.18)
                if palm_frame["seated"] > 0.5:
                    insert_grip = max(insert_grip, 0.26)
                else:
                    insert_grip = min(insert_grip, 0.12)
            if palm_search_mode and palm_frame["seated"] <= 0.5:
                insert_grip = min(insert_grip, 0.06 if palm_first_only else 0.08)
            if allow_insert_palm and not palm_first_only and palm_min_dist < 0.012:
                insert_grip = max(insert_grip, 0.30)
            if corridor["inside"] > 0.5 and self._object_palm_frame_metrics()["seated"] > 0.5:
                insert_grip = max(insert_grip, 0.24)
            insert_contact_summary = self._right_finger_contact_summary()
            insert_geom_finger_count = self._right_finger_contact_count(insert_contact_summary)
            insert_support_count = self._right_finger_contact_count(insert_contact_summary, include_thumb=False)
            if palm_first_only:
                self._apply_right_hand_grip_profile(
                    grip_ratio=insert_grip,
                    nonthumb_ratio=insert_grip,
                    thumb_ratio=0.0,
                    thumb_abd_ratio=0.0,
                )
            elif palm_frame["seated"] > 0.5 and insert_support_count < 2:
                self._apply_right_hand_grip_profile(
                    grip_ratio=insert_grip,
                    nonthumb_ratio=max(insert_grip, 0.32),
                    thumb_ratio=0.05 if insert_support_count == 0 else 0.09,
                    thumb_abd_ratio=0.06 if insert_support_count == 0 else 0.12,
                )
            else:
                self._apply_right_hand_grip(insert_grip)
            self._enforce_hand_above_table(
                min_clearance=max(self.cfg.direct_pick_table_safe_margin, 0.032),
                safe_pose=self.direct_insert_pose,
                assist_step=0.006,
            )
            contact_hits = self._hand_object_contact_hits()
            object_in_palm = self._direct_insert_capture_ready(
                contact_hits=contact_hits,
                tip_contact_hits=tip_contact_hits,
                tip_min_dist=tip_min_dist,
                allow_insert_palm=allow_insert_palm,
            )
            close_alignment_ready = bool(
                palm_frame["seated"] > 0.5
                or (
                    palm_frame["near_seated"] > 0.5
                    and (palm_contact_hits > 0 or palm_min_dist < 0.008)
                    and abs(float(palm_frame["err_y"])) < 0.045
                    and abs(float(palm_frame["err_z"])) < 0.045
                    and insert_hand_min_dist < 0.012
                )
            )
            close_support_ready = bool(
                insert_support_count >= 2
                or (insert_support_count >= 1 and tip_contact_hits >= 1 and contact_hits >= 1)
                or (
                    insert_geom_finger_count >= 1
                    and contact_hits >= 1
                    and tip_min_dist < 0.018
                    and palm_min_dist < 0.016
                    and insert_hand_min_dist < 0.014
                )
                or (
                    corridor["inside"] > 0.5
                    and palm_contact_hits > 0
                    and (tip_contact_hits > 0 or contact_hits >= 3)
                )
            )
            wrap_contact_close_ready = bool(
                contact_hits >= 1
                and insert_support_count >= 1
                and tip_min_dist < 0.016
                and palm_min_dist < 0.014
                and insert_hand_min_dist < 0.012
                and abs(float(palm_frame["err_y"])) < 0.060
                and abs(float(palm_frame["err_z"])) < 0.050
                and self._state_elapsed() > 0.16
            )
            palm_capture_alignment_ready = bool(
                (
                    palm_contact_hits > 0
                    or palm_min_dist < 0.0045
                    or insert_hand_min_dist < 0.006
                )
                and abs(float(palm_frame["err_x"])) < 0.055
                and abs(float(palm_frame["err_y"])) < 0.080
                and abs(float(palm_frame["err_z"])) < 0.070
            )
            palm_capture_real = bool(
                palm_contact_hits > 0
                or (
                    palm_min_dist < 0.0028
                    and insert_hand_min_dist < 0.0032
                    and abs(float(palm_frame["err_y"])) < 0.050
                    and abs(float(palm_frame["err_z"])) < 0.045
                )
            )
            palm_capture_close_ready = bool(
                allow_insert_palm
                and palm_capture_alignment_ready
                and palm_capture_real
                and insert_support_count == 0
                and insert_geom_finger_count == 0
                and tip_contact_hits == 0
                and tip_min_dist > 0.024
                and (
                    self._state_elapsed() > 0.28
                    or palm_min_dist < 0.0024
                    or insert_hand_min_dist < 0.0028
                )
            )
            full_close_ready = bool(
                (
                    object_in_palm
                    and close_alignment_ready
                    and close_support_ready
                )
                or wrap_contact_close_ready
            )
            if full_close_ready:
                close_ready_frames_needed = 2 if wrap_contact_close_ready and not object_in_palm else 1
            elif palm_capture_close_ready:
                close_ready_frames_needed = 4 if (palm_contact_hits == 0 and tip_contact_hits == 0) else 2
            else:
                close_ready_frames_needed = 2
            if full_close_ready or palm_capture_close_ready:
                self.direct_insert_ready_frames += 1
            else:
                self.direct_insert_ready_frames = 0
            if self.direct_insert_ready_frames >= close_ready_frames_needed:
                self.direct_close_palm_capture_latched = bool(palm_capture_close_ready and not full_close_ready)
                if wrap_contact_close_ready and not object_in_palm:
                    transition_reason = "contact wrap ready"
                else:
                    transition_reason = "object seated in palm" if full_close_ready else "palm capture ready"
                self._transition_direct_pick_state("direct_close", transition_reason)
            elif self._state_elapsed() > max(3.0, 0.50 * self.cfg.direct_pick_fail_timeout_sec):
                self._transition_direct_pick_state("direct_descend", "insert realign")

        elif self.state == "direct_close":
            self._command_direct_pick_base_stop()
            self.direct_close_counter += 1
            close_elapsed = float(self._state_elapsed())
            grip_t = float(np.clip(max(0.0, close_elapsed - 0.08) / 0.85, 0.0, 1.0))
            grip_ratio = float(
                np.clip(
                    self.cfg.direct_pick_close_entry_grip
                    + (1.0 - self.cfg.direct_pick_close_entry_grip) * grip_t,
                    0.0,
                    1.0,
                )
            )
            touch = self._right_touch_summary()
            close_palm_frame = self._object_palm_frame_metrics()
            close_corridor = self._thumb_index_middle_corridor_metrics(
                np.asarray(self.data.xpos[self.object_body_id], dtype=np.float64)
            )
            close_palm_min_dist = self._direct_pick_palm_distance(distmax=0.05)
            close_tip_min_dist = self._direct_pick_tip_distance(distmax=0.08)
            close_palm_hits = self._direct_pick_palm_hits()
            close_approach_dir_xy = self._direct_pick_approach_dir_xy(obj_pos_w)
            close_entry_site_pos = np.asarray(self.direct_close_entry_site_pos_w, dtype=np.float64)
            close_entry_tip_min_dist = float(self.direct_close_entry_tip_min_dist)
            close_entry_palm_min_dist = float(self.direct_close_entry_palm_min_dist)
            finger_contact_summary = self._right_finger_contact_summary()
            geom_finger_count = self._right_finger_contact_count(finger_contact_summary)
            support_finger_count = self._right_finger_contact_count(finger_contact_summary, include_thumb=False)
            thumb_engaged = bool(float(touch["thumb"]) > 1e-5 or finger_contact_summary["thumb"] > 0)
            full_wrap_ready = bool(close_palm_frame["seated"] > 0.5 and support_finger_count >= 2 and thumb_engaged)
            palm_capture_only = bool(
                (
                    (
                        close_palm_hits > 0
                        or close_palm_min_dist < 0.010
                    )
                    or (
                        self.direct_close_palm_capture_latched
                        and close_elapsed < 1.35
                        and close_tip_min_dist > 0.020
                    )
                )
                and support_finger_count == 0
                and geom_finger_count == 0
                and close_tip_min_dist > 0.024
            )
            capture_hold_mode = bool(
                not full_wrap_ready
                and support_finger_count == 0
                and (
                    close_tip_min_dist < 0.040
                    or close_palm_min_dist < 0.030
                    or (close_tip_min_dist < 0.050 and close_palm_min_dist < 0.040)
                )
            )
            single_finger_capture_mode = bool(
                not full_wrap_ready
                and support_finger_count <= 1
                and geom_finger_count >= 1
                and close_tip_min_dist < 0.020
                and close_palm_min_dist < 0.020
            )
            close_contact_search_mode = bool(
                not full_wrap_ready
                and support_finger_count == 0
                and geom_finger_count == 0
                and (
                    close_palm_min_dist < 0.045
                    or close_tip_min_dist < 0.060
                    or (
                        close_palm_min_dist < (close_entry_palm_min_dist + 0.010)
                        and close_tip_min_dist < (close_entry_tip_min_dist + 0.016)
                    )
                )
            )
            close_cap_window = (
                1.60 if single_finger_capture_mode else (1.45 if capture_hold_mode else (1.10 if palm_capture_only else 0.70))
            )
            if close_elapsed <= close_cap_window and not full_wrap_ready:
                grip_cap = max(float(self.cfg.direct_pick_close_entry_grip), 0.28)
                if palm_capture_only:
                    grip_cap = 0.26 if close_palm_min_dist < 0.004 else 0.30
                if capture_hold_mode:
                    grip_cap = max(grip_cap, 0.36 if close_tip_min_dist < 0.032 else 0.32)
                if single_finger_capture_mode:
                    grip_cap = min(grip_cap, 0.42 if close_tip_min_dist < 0.014 else 0.48)
                grip_ratio = min(grip_ratio, grip_cap)
                self._set_direct_insert_contact_gate(True, palm_only=False)
                if single_finger_capture_mode or (close_palm_hits > 0 and close_tip_min_dist < 0.020):
                    self._set_grasp_contact_mode(enabled=True)
            else:
                self._set_grasp_contact_mode(enabled=True)
                self._set_pregrasp_guard_mode("full")
                self._set_direct_approach_collision_mode(enabled=True)
            close_pose = np.array(self.direct_close_pose, copy=True)
            if not full_wrap_ready:
                current_close_pos = np.asarray(self._get_right_ee_world_pos(), dtype=np.float64)
                close_target_pos = np.array(self.data.site_xpos[self.grasp_site_id], dtype=np.float64)
                capture_anchor_mode = bool(
                    (palm_capture_only or capture_hold_mode or single_finger_capture_mode or self.direct_close_palm_capture_latched)
                    and close_elapsed < (1.85 if single_finger_capture_mode else 1.60)
                )
                corridor_gain = 0.70
                palm_gain = 0.32
                correction_z_gain = 0.22
                if palm_capture_only:
                    corridor_gain = 0.82
                    palm_gain = 0.55
                    correction_z_gain = 0.28
                if capture_hold_mode:
                    corridor_gain = min(corridor_gain, 0.30)
                    palm_gain = min(palm_gain, 0.18)
                    correction_z_gain = min(correction_z_gain, 0.14)
                close_target_pos[:2] = close_target_pos[:2] + corridor_gain * np.array(
                    [
                        float(close_corridor["correction_x"]),
                        float(close_corridor["correction_y"]),
                    ],
                    dtype=np.float64,
                )
                close_target_pos[:2] = close_target_pos[:2] + palm_gain * np.array(
                    [
                        float(close_palm_frame["correction_x"]),
                        float(close_palm_frame["correction_y"]),
                    ],
                    dtype=np.float64,
                )
                close_target_pos[2] = float(close_target_pos[2] + correction_z_gain * float(close_palm_frame["correction_z"]))
                if capture_anchor_mode:
                    anchor_mix = 0.84 if single_finger_capture_mode else (0.60 if capture_hold_mode else 0.78)
                    close_target_pos = (1.0 - anchor_mix) * close_target_pos + anchor_mix * close_entry_site_pos
                    if single_finger_capture_mode:
                        close_target_pos = 0.70 * current_close_pos + 0.30 * close_target_pos
                    capture_drifted = bool(
                        close_palm_min_dist > (close_entry_palm_min_dist + 0.015)
                        or close_tip_min_dist > (close_entry_tip_min_dist + 0.018)
                    )
                    if capture_drifted:
                        drift_push_xy = 0.010
                        drift_drop_z = 0.004
                        if single_finger_capture_mode:
                            drift_push_xy = 0.004
                            drift_drop_z = 0.001
                        close_target_pos[:2] = close_target_pos[:2] + drift_push_xy * close_approach_dir_xy
                        close_target_pos[2] = float(close_target_pos[2] - drift_drop_z)
                if support_finger_count == 0 and close_palm_min_dist < 0.012:
                    advance_xy = 0.014
                    drop_z = 0.006
                    if palm_capture_only:
                        advance_xy = 0.020 if close_tip_min_dist > 0.040 else 0.014
                        drop_z = 0.010
                    close_target_pos[:2] = close_target_pos[:2] + advance_xy * close_approach_dir_xy
                    close_target_pos[2] = float(close_target_pos[2] - drop_z)
                if capture_hold_mode:
                    close_target_pos = 0.88 * current_close_pos + 0.12 * close_target_pos
                    close_target_pos[:2] = close_target_pos[:2] + (
                        0.010 if close_tip_min_dist < 0.035 else 0.006
                    ) * close_approach_dir_xy
                    close_target_pos[2] = float(
                        close_target_pos[2] - (0.010 if close_palm_min_dist < 0.022 else 0.006)
                    )
                if close_contact_search_mode:
                    search_push_xy = 0.012
                    search_drop_z = 0.006
                    if close_palm_min_dist < 0.030 or close_tip_min_dist < 0.045:
                        search_push_xy = 0.018
                        search_drop_z = 0.010
                    if capture_hold_mode or palm_capture_only:
                        search_push_xy += 0.006
                        search_drop_z += 0.002
                    if single_finger_capture_mode:
                        search_push_xy = min(search_push_xy, 0.008)
                        search_drop_z = min(search_drop_z, 0.004)
                    close_target_pos[:2] = close_target_pos[:2] + search_push_xy * close_approach_dir_xy
                    close_target_pos[2] = float(close_target_pos[2] - search_drop_z)
                close_pose_target = self._solve_arm_pose_to_target(
                    close_target_pos,
                    target_rot_w=np.asarray(grasp_rot_w, dtype=np.float64),
                    seeds=[self._current_right_arm_qpos(), self.direct_close_pose, self.direct_insert_pose],
                    max_iters=20 if capture_hold_mode else (18 if palm_capture_only else 14),
                    regularization=0.024,
                    min_palm_clearance=max(
                        self.cfg.direct_pick_table_safe_margin,
                        0.024 if close_contact_search_mode else (0.026 if capture_hold_mode else 0.030),
                    ),
                    pos_weight=1.0,
                    rot_weight=0.04 if capture_hold_mode else (0.05 if palm_capture_only else 0.08),
                )
                close_wrist_blend = 0.16 if capture_hold_mode else (0.12 if palm_capture_only else 0.06)
                close_pose = self._stabilize_right_wrist_pose(close_pose_target, self.direct_close_pose, wrist_blend=close_wrist_blend)
                pose_follow = 0.08 if capture_hold_mode else (0.10 if palm_capture_only else 0.10)
                self.direct_close_pose = (1.0 - pose_follow) * self.direct_close_pose + pose_follow * close_pose
            self._apply_right_arm_pose(close_pose)
            self._apply_left_arm_pose(self.left_counter_pose)
            if palm_capture_only:
                phase = float(np.clip(close_elapsed / (0.95 if capture_hold_mode else 0.80), 0.0, 1.0))
                nonthumb_ratio = max(grip_ratio, 0.26 + 0.22 * phase)
                thumb_ratio = 0.0 if close_tip_min_dist > 0.030 else 0.04 + 0.10 * phase
                thumb_abd_ratio = 0.0 if close_tip_min_dist > 0.030 else 0.06 + 0.12 * phase
                if capture_hold_mode:
                    nonthumb_ratio = max(nonthumb_ratio, 0.46 + 0.20 * phase)
                    if close_tip_min_dist < 0.045 or close_palm_min_dist < 0.026:
                        thumb_ratio = max(thumb_ratio, 0.08 + 0.16 * phase)
                        thumb_abd_ratio = max(thumb_abd_ratio, 0.10 + 0.18 * phase)
                if close_tip_min_dist < 0.060:
                    nonthumb_ratio = max(nonthumb_ratio, 0.46 + 0.18 * phase)
                if close_tip_min_dist < 0.050:
                    thumb_ratio = max(thumb_ratio, 0.04 + 0.08 * phase)
                    thumb_abd_ratio = max(thumb_abd_ratio, 0.06 + 0.10 * phase)
            elif close_elapsed <= 0.22:
                nonthumb_ratio = max(min(grip_ratio, 0.48), 0.42)
                thumb_ratio = 0.02
                thumb_abd_ratio = 0.02
            elif close_elapsed <= 0.58:
                phase = float(np.clip((close_elapsed - 0.22) / 0.36, 0.0, 1.0))
                nonthumb_ratio = max(grip_ratio, 0.48 + 0.34 * phase)
                thumb_ratio = 0.04 + 0.28 * phase
                thumb_abd_ratio = 0.04 + 0.24 * phase
            else:
                phase = float(np.clip((close_elapsed - 0.58) / 0.42, 0.0, 1.0))
                nonthumb_ratio = max(grip_ratio, 0.76 + 0.20 * phase)
                thumb_ratio = min(1.0, 0.36 + 0.58 * phase)
                thumb_abd_ratio = min(1.0, 0.32 + 0.56 * phase)
            if single_finger_capture_mode:
                nonthumb_ratio = min(max(nonthumb_ratio, 0.34), 0.48)
                thumb_ratio = min(thumb_ratio, 0.08)
                thumb_abd_ratio = min(thumb_abd_ratio, 0.08)
                if close_tip_min_dist < 0.016 and close_palm_min_dist < 0.014:
                    nonthumb_ratio = min(max(nonthumb_ratio, 0.38), 0.54)
                    thumb_ratio = min(thumb_ratio, 0.12)
                    thumb_abd_ratio = min(thumb_abd_ratio, 0.12)
            if close_palm_frame["seated"] <= 0.5 and support_finger_count < 2:
                thumb_ratio = min(thumb_ratio, 0.18)
                thumb_abd_ratio = min(thumb_abd_ratio, 0.18)
            elif close_palm_frame["seated"] > 0.5 and support_finger_count >= 2 and not thumb_engaged:
                thumb_ratio = max(thumb_ratio, 0.58)
                thumb_abd_ratio = max(thumb_abd_ratio, 0.68)
            elif close_palm_frame["seated"] > 0.5 and support_finger_count >= 1:
                nonthumb_ratio = max(nonthumb_ratio, 0.72)
                thumb_ratio = max(thumb_ratio, 0.26)
                thumb_abd_ratio = max(thumb_abd_ratio, 0.34)
            self._apply_right_hand_grip_profile(
                grip_ratio=grip_ratio,
                nonthumb_ratio=nonthumb_ratio,
                thumb_ratio=thumb_ratio,
                thumb_abd_ratio=thumb_abd_ratio,
            )
            touch = self._right_touch_summary()
            finger_touch_count = max(self._right_finger_touch_count(touch), geom_finger_count)
            tip_contact_hits = self._object_contact_hits(self.right_direct_tip_geom_ids)
            contact_hits = self._hand_object_contact_hits()
            min_dist = self._direct_pick_proximity_distance(distmax=0.08)
            close_wrap_progress = bool(
                (palm_capture_only or capture_hold_mode)
                and (
                    close_palm_min_dist < 0.016
                    or min_dist < 0.032
                    or close_tip_min_dist < 0.038
                )
            )
            close_contact_grace = bool(
                (palm_capture_only or capture_hold_mode)
                and close_elapsed < (2.10 if capture_hold_mode else 1.80)
                and (
                    close_palm_min_dist < 0.018
                    or min_dist < 0.034
                    or close_tip_min_dist < 0.045
                )
            )
            multifinger_ready = self._direct_multifinger_grasp_ready(
                touch=touch,
                contact_hits=contact_hits,
                tip_contact_hits=tip_contact_hits,
            )
            tip_wrap_ready = bool(
                tip_contact_hits >= 4
                and contact_hits >= 8
                and min_dist < 0.003
                and self._grasp_site_xy_dist() < 0.092
                and self._grasp_site_dist3() < 0.118
            )
            if (tip_contact_hits >= 2 or geom_finger_count >= 3) and finger_touch_count >= 2:
                current_pose = self._current_right_arm_qpos()
                self.direct_close_pose[:4] = self._blend(self.direct_close_pose[:4], current_pose[:4], 0.18)
            hold_ok = self._physical_hold_ok(min_lift=0.012)
            grasp_contact_ready = bool(
                self._direct_object_in_palm(contact_hits)
                and (finger_touch_count >= 2 or tip_contact_hits >= 2 or geom_finger_count >= 3)
            )
            lift_contact_ready = bool(
                (multifinger_ready or tip_wrap_ready)
                and self.direct_close_counter >= 2
                and (
                    contact_hits >= 10
                    or tip_contact_hits >= 2
                    or finger_touch_count >= 3
                    or geom_finger_count >= 3
                )
            )
            if (
                close_elapsed >= 1.25
                and contact_hits == 0
                and tip_contact_hits == 0
                and close_palm_frame["seated"] <= 0.5
                and min_dist > 0.025
                and not close_wrap_progress
                and not close_contact_grace
                and (
                self._grasp_site_dist3() > 0.11 or self._grasp_site_xy_dist() > 0.09
                )
            ):
                self._transition_direct_pick_state("direct_insert", "close lost contact")
                return self._finish_step(False)
            if (
                lift_contact_ready
                and (
                    hold_ok
                    or (
                        self.direct_close_counter >= max(24, int(0.35 * self.cfg.direct_pick_close_steps))
                        and grasp_contact_ready
                    )
                )
            ):
                self.direct_lift_counter = 0
                self.lift_start_pose = self._current_right_arm_qpos()
                self._transition_direct_pick_state("direct_lift", "grasp secured")
            elif self._state_elapsed() > max(4.0 if (close_wrap_progress or close_contact_grace) else 2.5, self.cfg.direct_pick_fail_timeout_sec):
                if contact_hits > 0 or finger_touch_count > 0:
                    self._transition_direct_pick_state("direct_insert", "close needs deeper wrap")
                    return self._finish_step(False)
                return self._fallback_to_legacy_pick("direct_close_timeout")

        elif self.state == "direct_lift":
            self._command_direct_pick_base_stop()
            lift_settle_time = 0.18
            if self._state_elapsed() <= lift_settle_time:
                lift_alpha = 0.0
            else:
                lift_alpha = float(np.clip((self._state_elapsed() - lift_settle_time) / 0.52, 0.0, 1.0))
            lift_pose = self._blend(self.lift_start_pose, self.direct_lift_pose, lift_alpha)
            self._apply_right_arm_pose(lift_pose)
            self._apply_left_arm_pose(self.left_counter_pose)
            self._apply_right_hand_grip(1.0)
            if self._physical_hold_ok(min_lift=0.020):
                self.attached = True
                self.attached_contact_loss_frames = 0
            if self._object_lifted_enough(min_lift=max(0.04, 0.5 * self.cfg.direct_pick_lift_z)) and self._physical_hold_ok(min_lift=0.020):
                self.direct_lift_counter += 1
            else:
                self.direct_lift_counter = max(0, self.direct_lift_counter - 1)
            if self.direct_lift_counter >= self.cfg.direct_pick_lift_confirm_steps:
                self._transition_direct_pick_state("direct_hold", "lift confirmed")
            elif self._state_elapsed() > max(2.6, self.cfg.lift_time):
                return self._fallback_to_legacy_pick("direct_lift_timeout")

        elif self.state == "direct_hold":
            self._command_direct_pick_base_stop()
            self._apply_right_arm_pose(self.direct_lift_pose)
            self._apply_left_arm_pose(self.left_counter_pose)
            self._apply_right_hand_grip(1.0)
            if self._state_elapsed() >= 0.80:
                done = True

        else:
            init_state = (
                "observe_target"
                if self.cfg.vision_backend != "sim_state" and not self.observe_target_locked
                else "direct_orient"
            )
            self._transition_direct_pick_state(init_state, "initialize direct_pick")

        debug_payload = {
            "pick_state": self.state,
            "base_err_xy": round(base_err_xy, 4),
            "base_err_yaw": round(base_err_yaw, 4),
            "camera_visible": round(float(self.direct_cam_debug.get("visible", 0.0)), 3),
            "camera_center_error": round(float(self.direct_cam_debug.get("center_error", 1.0)), 3),
            "contact_hits": self._hand_object_contact_hits(),
            "tip_contact_hits": self._object_contact_hits(self.right_direct_tip_geom_ids),
            "palm_contact_hits": self._direct_pick_palm_hits(),
            "finger_touches": self._right_finger_touch_count(),
            "min_hand_obj_dist": round(float(self._direct_pick_proximity_distance(distmax=0.08)), 4),
            "tip_min_dist": round(float(self._direct_pick_tip_distance(distmax=0.08)), 4),
            "palm_min_dist": round(float(self._direct_pick_palm_distance(distmax=0.08)), 4),
            "vision_source": str(self._best_camera_object_stats().get("source", self.cfg.vision_backend)),
            "vision_cam": str(self._best_camera_object_stats().get("camera_name", "")),
            "vision_class": str(self.direct_cam_debug.get("class_name", "")),
            "vision_score": round(float(self.direct_cam_debug.get("score", 0.0)), 3),
            "vision_world_z": round(float(self.direct_cam_debug.get("world_z", obj_pos_w[2])), 3),
            "vision_bbox": (
                str(self._best_camera_object_stats().get("bbox_xyxy", []))
                if self._best_camera_object_stats().get("bbox_xyxy") is not None
                else "[]"
            ),
            "vision_bbox_px": f"{int(self._best_camera_object_stats().get('bbox_w_px', 0))}x{int(self._best_camera_object_stats().get('bbox_h_px', 0))}",
            "observe_locked": int(self.observe_target_locked),
            "observe_frames": int(self.observe_target_frames),
            "observe_conf": round(float(self.observe_target_confidence), 3),
            "observe_xy": f"[{self.vision_object_xy[0]:.3f},{self.vision_object_xy[1]:.3f}]",
            "observe_z": round(float(self.vision_object_z), 3),
            "observe_src": str(self.observe_target_locked_stats.get("source", self.observe_target_source)),
            "insert_palm": int(self.direct_insert_palm_enabled),
            "insert_palm_only": int(self.direct_insert_palm_only),
            "grip_cmd": round(
                float(self.last_right_grip_cmd),
                3,
            ),
        }
        finger_contact_dbg = self._right_finger_contact_summary()
        debug_payload["finger_geom"] = self._right_finger_contact_count(finger_contact_dbg)
        debug_payload["thumb_c"] = int(finger_contact_dbg["thumb"])
        debug_payload["index_c"] = int(finger_contact_dbg["index"])
        debug_payload["middle_c"] = int(finger_contact_dbg["middle"])
        debug_payload["ring_c"] = int(finger_contact_dbg["ring"])
        debug_payload["pinky_c"] = int(finger_contact_dbg["pinky"])
        corridor_dbg = self._thumb_index_middle_corridor_metrics(obj_pos_w)
        palm_dbg = self._object_palm_frame_metrics()
        debug_payload["corridor_in"] = int(corridor_dbg["inside"] > 0.5)
        debug_payload["corridor_bal"] = round(float(corridor_dbg["balance_err"]), 4)
        debug_payload["corridor_dep"] = round(float(corridor_dbg["depth_err"]), 4)
        debug_payload["corridor_th"] = round(float(corridor_dbg["thumb_dist"]), 4)
        debug_payload["corridor_im"] = round(float(corridor_dbg["im_dist"]), 4)
        debug_payload["palm_seated"] = int(palm_dbg["seated"] > 0.5)
        debug_payload["palm_lx"] = round(float(palm_dbg["local_x"]), 4)
        debug_payload["palm_ly"] = round(float(palm_dbg["local_y"]), 4)
        debug_payload["palm_lz"] = round(float(palm_dbg["local_z"]), 4)
        debug_payload["palm_ex"] = round(float(palm_dbg["err_x"]), 4)
        debug_payload["palm_ey"] = round(float(palm_dbg["err_y"]), 4)
        debug_payload["palm_ez"] = round(float(palm_dbg["err_z"]), 4)
        closest_pair = self._min_geom_set_object_pair(self.right_direct_proximity_geom_ids, distmax=0.08)
        if closest_pair is not None:
            debug_payload["closest_pair"] = f"{closest_pair[0]}->{closest_pair[1]}@{closest_pair[2]:.4f}"
        closest_tip_pair = self._min_geom_set_object_pair(self.right_direct_tip_geom_ids, distmax=0.08)
        if closest_tip_pair is not None:
            debug_payload["closest_tip_pair"] = f"{closest_tip_pair[0]}->{closest_tip_pair[1]}@{closest_tip_pair[2]:.4f}"
        closest_palm_pair = self._min_geom_set_object_pair(set(self.palm_pad_geom_ids), distmax=0.08)
        if closest_palm_pair is not None:
            debug_payload["closest_palm_pair"] = f"{closest_palm_pair[0]}->{closest_palm_pair[1]}@{closest_palm_pair[2]:.4f}"
        contact_pair = self._contact_geom_set_object_pair(self.right_grasp_geom_ids)
        if contact_pair is not None:
            debug_payload["contact_pair"] = f"{contact_pair[0]}->{contact_pair[1]}@{contact_pair[2]:.4f}"
        tip_contact_pair = self._contact_geom_set_object_pair(self.right_direct_tip_geom_ids)
        if tip_contact_pair is not None:
            debug_payload["tip_contact_pair"] = f"{tip_contact_pair[0]}->{tip_contact_pair[1]}@{tip_contact_pair[2]:.4f}"
        palm_contact_pair = self._contact_geom_set_object_pair(set(self.palm_pad_geom_ids))
        if palm_contact_pair is not None:
            debug_payload["palm_contact_pair"] = f"{palm_contact_pair[0]}->{palm_contact_pair[1]}@{palm_contact_pair[2]:.4f}"
        debug_payload.update({f"grasp_{k}": round(v, 4) for k, v in grasp_meta.items()})
        self._maybe_log_direct_status(debug_payload)
        return self._finish_step(done)

    def step(self) -> bool:
        # Returns True when task is complete.
        done = False
        self._stabilize_object_pregrasp()
        if self.pick_mode in ("direct_pick", "policy_pick"):
            return self._step_direct_pick()

        if self.state == "turn_to_table":
            vx, wz = self._policy_turn_command(self.manip_anchor_yaw_target, forward_vx=0.10, yaw_gain=2.0, max_wz=1.2)
            self.runner.policy_step(vx, 0.0, wz)
            self._apply_right_arm_pose(self.carry_pose)
            self._apply_left_arm_pose(self.left_arm_default)
            self._apply_right_hand_grip(self.hover_open_grip)
            yaw = yaw_from_quat(self.data.qpos[3:7])
            yaw_err = abs(wrap_to_pi(self.manip_anchor_yaw_target - yaw))
            if yaw_err < 0.12:
                self._set_state("navigate")

        elif self.state == "navigate":
            # Use large avoidance margin (25cm) during general navigation to avoid clipping corners
            # FIX: Only lock orientation when VERY close (< 0.2m) to prevent walking away/strafing errors.
            vx, vy, wz, dist, _, _ = self._navigate_command(
                max_vx=1.44,
                max_vy=0.44,
                avoidance_margin=0.12,
                target_yaw=self.manip_anchor_yaw_target,
            )
            vy += self._check_arm_collision_force()
            self.runner.policy_step(vx, vy, wz)
            phase = 2.0 * math.pi * 0.7 * self.data.time
            nav_pose = self._natural_reach_cycle(self.carry_pose, phase, amp=0.35)
            raise_blend = float(np.clip((0.44 - dist) / 0.20, 0.0, 1.0))
            if dist < 0.38:
                nav_pose = self._blend(self.carry_pose, self.raise_reach_pose, raise_blend)
            else:
                nav_pose = self._blend(nav_pose, self.raise_reach_pose, raise_blend)
            self._apply_right_arm_pose(nav_pose)
            self._apply_left_arm_pose(self.left_arm_default)
            self._apply_right_hand_grip(self.hover_open_grip)
            if dist < 0.40:
                self._enforce_hand_above_table(min_clearance=0.18, safe_pose=self.raise_reach_pose, assist_step=0.022)
            yaw = yaw_from_quat(self.data.qpos[3:7])
            yaw_err = abs(wrap_to_pi(self.manip_anchor_yaw_target - yaw))
            standoff_x_ok = abs(float(self.data.qpos[0]) - float(self.standoff_xy[0])) < 0.10
            standoff_y_ok = abs(float(self.data.qpos[1]) - float(self.standoff_xy[1])) < 0.12
            if dist < 0.12 and yaw_err < 0.24 and standoff_x_ok and standoff_y_ok:
                self._set_state("raise_hand")

        elif self.state == "raise_hand":
            # Stand still and lift the arm BEFORE approaching the table.
            # This prevents the "hitting table while walking" issue.
            # FIX: Lùi nhẹ (-0.05) để trọng tâm ngả về sau, chống lại sức nặng của cánh tay đưa ra trước
            self._apply_body_stand()
            self._damp_base_motion()
            self._soft_lock_manip_anchor(max_xy_step=0.0, max_yaw_step=0.006)
            self._refresh_pick_targets()
            
            # FIX: Thêm chuyển động mượt (interpolation) để tránh "teleport" gây ngã
            # Blend từ từ tư thế đi bộ (default) sang tư thế giơ tay (hover) trong 1.5 giây
            raise_duration = 0.26
            t = self._state_elapsed() / raise_duration
            raise_target = self.raise_reach_pose
            pose = self._blend(self.carry_pose, raise_target, t)
            self._apply_right_arm_pose(pose)
            self._assist_right_arm_pose(pose, max_step=0.024)
            self._apply_left_arm_pose(self.left_counter_pose)
            self._apply_right_hand_grip(self.hover_open_grip)
            self._enforce_hand_above_table(min_clearance=0.135, safe_pose=raise_target, assist_step=0.020)
            vision = self._camera_pick_gate()
            if (
                self._state_elapsed() >= raise_duration
                and self._right_arm_pose_error(raise_target) < 0.34
                and self._min_hand_clearance_z() > (self.table_top_z + 0.110)
                and float(self.data.site_xpos[self.reach_site_id][2]) > (self.table_top_z + 0.138)
                and bool(vision["head"]["visible"] > 0.5)
                and float(vision["head"]["cy"]) > 0.40
            ):
                self._set_state("turn_to_pick")

        elif self.state == "step_in_close":
            self._damp_base_motion(linear_scale=0.92, yaw_scale=0.72)
            self._refresh_pick_targets()
            vision = self._camera_pick_gate()
            self._apply_camera_guided_approach(vision)
            reach_z = float(self.data.site_xpos[self.reach_site_id][2])
            hand_min_z = self._min_hand_clearance_z()
            edge_cleared = self._reach_site_past_table_edge(margin=0.0)
            vx, vy, wz, nav_dist, _, _ = self._navigate_command(
                max_vx=1.10,
                max_vy=0.0,
                avoidance_margin=0.00,
                target_yaw=self.manip_anchor_yaw_target,
            )
            yaw = yaw_from_quat(self.data.qpos[3:7])
            yaw_err = abs(wrap_to_pi(self.manip_anchor_yaw_target - yaw))
            if yaw_err > 0.18:
                vx = 0.0
                vy = 0.0
                wz = float(np.clip(2.0 * wrap_to_pi(self.manip_anchor_yaw_target - yaw), -1.0, 1.0))
            elif yaw_err > 0.10:
                vy = 0.0
                wz = float(np.clip(1.8 * wrap_to_pi(self.manip_anchor_yaw_target - yaw), -0.9, 0.9))
                vx = max(0.12, 0.65 * float(np.clip(vx, 0.0, 1.10)))
            if self._state_elapsed() > 0.16 and nav_dist < 0.18:
                self._update_object_centric_approach(xy_gain=0.52)
            if nav_dist > 0.030:
                forward_vx = 0.0 if abs(wz) > 0.75 else float(max(0.22, vx))
                self.runner.policy_step(forward_vx, 0.0, wz)
            else:
                self._apply_body_stand()
            hover_pose = self.raise_reach_pose
            self._apply_right_arm_pose(hover_pose)
            self._assist_right_arm_pose(hover_pose, max_step=0.010)
            self._apply_left_arm_pose(self.left_counter_pose)
            self._apply_right_hand_grip(self.hover_guard_grip)
            self._enforce_hand_above_table(
                min_clearance=0.24 if nav_dist > 0.14 else 0.20,
                safe_pose=self.raise_reach_pose,
                assist_step=0.020,
            )
            reach_z = float(self.data.site_xpos[self.reach_site_id][2])
            hand_min_z = self._min_hand_clearance_z()
            early_contact_hits = self._hand_object_contact_hits()
            if early_contact_hits > 0 and self._state_elapsed() > 0.20:
                hand_obj_geom_dist = self._min_hand_object_geom_distance(distmax=0.10)
                site_dist3 = self._grasp_site_dist3()
                site_xy_dist = self._grasp_site_xy_dist()
                close_contact_ok = bool(
                    hand_min_z > (self.table_top_z + 0.09)
                    and reach_z > (self.table_top_z + 0.11)
                    and hand_obj_geom_dist < 0.012
                    and site_xy_dist < 0.13
                    and site_dist3 < 0.18
                )
                if close_contact_ok and site_xy_dist < 0.085 and site_dist3 < 0.14:
                    if self.cfg.verbose:
                        print(f"[INFO] Early contact on '{self.cfg.object_name}' is aligned, entering grasp.")
                    self._set_state("grasp")
                    return False
                if close_contact_ok:
                    if self.cfg.verbose:
                        print(f"[INFO] Early contact on '{self.cfg.object_name}' is usable, entering descend.")
                    self._set_state("descend_to_grasp")
                    return False
                if hand_obj_geom_dist < -0.008 or site_xy_dist > 0.18 or site_dist3 > 0.22:
                    if self.cfg.verbose:
                        print(f"[WARN] Hand contacted '{self.cfg.object_name}' before descend phase, backing off.")
                    self._set_state("retry_recover")
                    return False
            site_dist3 = self._grasp_site_dist3()
            site_xy_dist = self._grasp_site_xy_dist()
            camera_ready = bool(vision["ready"])
            camera_alignment = self._camera_alignment_score(vision)
            camera_centered = bool(
                (vision["hand"]["visible"] > 0.5 and vision["hand"]["center_error"] < 0.20)
                or (vision["head"]["visible"] > 0.5 and vision["head"]["center_error"] < 0.18)
            )
            if camera_ready and nav_dist < 0.18:
                self._update_object_centric_approach(xy_gain=0.44)
            geometry_ready = bool(
                nav_dist < 0.20
                and yaw_err < 0.14
                and hand_min_z > (self.table_top_z + 0.16)
                and reach_z > (self.table_top_z + 0.20)
                and site_dist3 < 0.30
                and site_xy_dist < 0.18
                and self._state_elapsed() > 0.45
            )
            ready_for_descend = (
                (edge_cleared or geometry_ready)
                and ((camera_ready and camera_alignment < 0.28) or geometry_ready)
                and ((camera_centered and camera_ready) or site_xy_dist < 0.18)
                and (nav_dist < 0.10 or geometry_ready)
                and yaw_err < 0.20
                and hand_min_z > (self.table_top_z + 0.14)
                and reach_z > (self.table_top_z + 0.18)
                and site_dist3 < 0.30
                and site_xy_dist < 0.18
                and self._state_elapsed() > 0.18
            )
            if ready_for_descend:
                self._set_state("descend_to_grasp")

        elif self.state == "descend_to_grasp":
            self._apply_body_stand()
            self._damp_base_motion(linear_scale=0.12, yaw_scale=0.20)
            self._refresh_pick_targets()
            vision = self._camera_pick_gate()
            camera_alignment = self._camera_alignment_score(vision)
            current_pose = self._current_right_arm_qpos()
            descend_goal_pose = np.array(self.active_reach_pose, dtype=np.float32)
            descend_t = float(np.clip(self._state_elapsed() / 0.40, 0.0, 1.0))
            pose = self._blend(self.descend_start_pose, descend_goal_pose, descend_t)
            hand_obj_contacts = self._hand_object_contact_hits()
            hand_obj_geom_dist = self._min_hand_object_geom_distance(distmax=0.10)
            site_dist3 = self._grasp_site_dist3()
            site_xy_dist = self._grasp_site_xy_dist()
            site = np.array(self.data.site_xpos[self.grasp_site_id], dtype=np.float64)
            obj = np.array(self.data.xpos[self.object_body_id], dtype=np.float64)
            z_gap = abs(float(site[2] - obj[2]))
            hand_min_z = self._min_hand_clearance_z()
            edge_cleared = self._reach_site_past_table_edge(margin=0.0)
            if hand_obj_geom_dist < -0.004 and hand_obj_contacts == 0:
                self._set_state("retry_recover")
                return False
            contact_hold_pose = bool(
                hand_obj_contacts >= 2
                or hand_obj_geom_dist < 0.0025
                or site_xy_dist < 0.050
            )
            if contact_hold_pose:
                pose = current_pose
            elif hand_obj_contacts > 0 or hand_obj_geom_dist < 0.006:
                pose = self._blend(current_pose, pose, 0.28)
            self._apply_right_arm_pose(pose)
            self._apply_left_arm_pose(self.left_counter_pose)
            self._apply_right_hand_grip(self.pregrasp_grip)
            self._enforce_hand_above_table(min_clearance=0.095, safe_pose=self.hover_reach_pose, assist_step=0.012)
            if hand_min_z < (self.table_top_z + 0.080) or not edge_cleared:
                self._set_state("retry_recover")
                return False
            descend_ready = bool(descend_t > 0.82 or site_xy_dist < 0.080)
            contact_ready = bool(
                hand_obj_contacts >= 1
                and hand_obj_geom_dist < 0.010
                and site_xy_dist < 0.080
                and z_gap < 0.14
                and camera_alignment < 0.34
            )
            dense_contact_ready = bool(
                hand_obj_contacts >= 2
                and hand_obj_geom_dist < 0.006
                and site_xy_dist < 0.16
                and z_gap < 0.14
            )
            proximity_ready = bool(
                hand_obj_contacts == 0
                and site_xy_dist < 0.090
                and site_dist3 < 0.13
                and z_gap < 0.12
                and self._state_elapsed() > 0.45
            )
            if (contact_ready and descend_ready) or dense_contact_ready or (proximity_ready and descend_ready):
                self._set_state("grasp")
            elif self._state_elapsed() > 0.70 and hand_obj_contacts >= 1 and hand_obj_geom_dist < 0.012 and site_xy_dist < 0.090:
                self._set_state("grasp")
            elif self._state_elapsed() > 1.00 and site_xy_dist < 0.14 and site_dist3 < 0.18:
                self._set_state("grasp")
            elif self._state_elapsed() > 1.20:
                self._set_state("retry_recover")

        elif self.state == "retry_recover":
            self._apply_body_stand()
            self._damp_base_motion()
            self._soft_lock_manip_anchor(max_xy_step=0.0, max_yaw_step=0.006)
            self._refresh_pick_targets()
            self._apply_right_arm_pose(self.hover_reach_pose)
            self._apply_left_arm_pose(self.left_counter_pose)
            self._apply_right_hand_grip(self.hover_open_grip)
            self._enforce_hand_above_table(min_clearance=0.135, safe_pose=self.hover_reach_pose, assist_step=0.020)
            if self._state_elapsed() >= 0.45:
                self._set_state("step_in_close")

        elif self.state == "turn_to_pick":
            self._apply_body_stand()
            self._damp_base_motion(linear_scale=0.10, yaw_scale=0.25)
            self._refresh_pick_targets()
            pick_yaw = self.manip_anchor_yaw_target
            vx, wz = self._policy_turn_command(pick_yaw, forward_vx=0.0, yaw_gain=2.0, max_wz=1.0)
            self.runner.policy_step(vx, 0.0, wz)
            self._soft_lock_manip_anchor(max_xy_step=0.0, max_yaw_step=0.024)
            self._apply_right_arm_pose(self.raise_reach_pose)
            self._apply_left_arm_pose(self.left_counter_pose)
            self._apply_right_hand_grip(self.hover_open_grip)
            self._enforce_hand_above_table(min_clearance=0.155, safe_pose=self.raise_reach_pose, assist_step=0.020)
            yaw = yaw_from_quat(self.data.qpos[3:7])
            yaw_err = wrap_to_pi(pick_yaw - yaw)
            if abs(yaw_err) < 0.30 or self._state_elapsed() > 0.30:
                self._set_state("step_in_close")

        elif self.state == "approach_object":
            # Use small avoidance margin (8cm) during final approach to prevent sticking but allow closeness
            # Reduced to 0.05 to ensure robot can get close enough (10cm gap) without repulsion fighting back.
            # Always face the table during final approach
            vx, vy, wz, dist, _, _ = self._navigate_command(
                max_vx=0.34,
                max_vy=0.03,
                avoidance_margin=0.00,
                target_yaw=self.manip_anchor_yaw_target,
            )
            vy += self._check_arm_collision_force()
            self.runner.policy_step(vx, vy, wz)
            pre_t = float(np.clip(self._state_elapsed() / 1.2, 0.0, 1.0))
            pre_pose = self._blend(self.reach_hover_pose, self.reach_pose, pre_t)
            phase = 2.0 * math.pi * 0.55 * self._state_elapsed()
            pre_pose = self._natural_reach_cycle(pre_pose, phase, amp=(1.0 - 0.6 * pre_t))
            self._apply_right_arm_pose(pre_pose)
            self._apply_left_arm_pose(self.left_counter_pose)
            self._apply_right_hand_grip(0.0)
            self._enforce_hand_above_table(min_clearance=0.04)
            
            yaw = yaw_from_quat(self.data.qpos[3:7])
            yaw_err = abs(wrap_to_pi(self.manip_anchor_yaw_target - yaw))
            if dist < 0.09 and yaw_err < 0.12:
                self._set_state("grasp")

        elif self.state == "grasp":
            # Continue commanding a slight backward lean for stability.
            self._apply_body_stand()
            self._damp_base_motion()
            self._soft_lock_manip_anchor(max_xy_step=0.0008, max_yaw_step=0.006)
            self._refresh_pick_targets()
            self._set_grasp_contact_mode(enabled=True)
            self._set_pregrasp_guard_mode("full")
            settle_hold = 0.22
            reach_t = float(np.clip((self._state_elapsed() - settle_hold) / max(0.75, self.cfg.grasp_time - settle_hold), 0.0, 1.0))
            touch = self._right_touch_summary()
            finger_sum = touch["index"] + touch["middle"] + touch["ring"] + touch["pinky"]
            touch_count = sum(v > 1e-6 for v in touch.values())
            finger_touch_count = self._right_finger_touch_count(touch)
            vision = self._camera_pick_gate()
            camera_alignment = self._camera_alignment_score(vision)
            hand_obj_contacts = self._hand_object_contact_hits()
            hand_obj_geom_dist = self._min_hand_object_geom_distance(distmax=0.12)
            hand_min_z = self._min_hand_clearance_z()
            edge_cleared = self._reach_site_past_table_edge(margin=0.028)
            site_dist3 = self._grasp_site_dist3()
            site_xy_dist = self._grasp_site_xy_dist()
            site = np.array(self.data.site_xpos[self.grasp_site_id], dtype=np.float64)
            obj = np.array(self.data.xpos[self.object_body_id], dtype=np.float64)
            z_gap = abs(float(site[2] - obj[2]))
            if hand_min_z < (self.table_top_z + 0.055) or not edge_cleared:
                self._apply_right_arm_pose(self.hover_reach_pose)
                self._apply_right_hand_grip(0.0)
                self._set_state("retry_recover")
                return False
            if self._state_elapsed() > 0.18 and hand_obj_geom_dist < -0.012 and hand_obj_contacts == 0 and touch_count == 0:
                self._apply_right_arm_pose(self.hover_reach_pose)
                self._apply_right_hand_grip(0.0)
                self._set_state("retry_recover")
                return False
            palm_alignment_ok = self._palm_alignment_ok(xy_tol=0.100, z_tol=0.065)
            current_pose = self._current_right_arm_qpos()
            grasp_goal_pose = self._blend(self.close_reach_pose, self.active_reach_pose, 0.28)
            contact_window_open = bool(
                (palm_alignment_ok or site_xy_dist < 0.095)
                and hand_min_z > (self.table_top_z + 0.100)
                and site_xy_dist < 0.090
                and hand_obj_geom_dist < 0.010
            )
            hold_pose_on_contact = bool(
                finger_touch_count >= 1
                or hand_obj_contacts >= 1
                or (touch["palm"] > 1e-5 and hand_obj_geom_dist < 0.004)
            )
            deep_penetration = bool(hand_obj_contacts >= 1 and hand_obj_geom_dist < -0.004)
            near_surface_no_contact = bool(hand_obj_contacts == 0 and hand_obj_geom_dist < 0.0045)
            if deep_penetration:
                self._apply_right_arm_pose(self.hover_reach_pose)
                self._apply_right_hand_grip(0.0)
                self._set_state("retry_recover")
                return False
            elif hold_pose_on_contact:
                pose = current_pose
            elif near_surface_no_contact:
                pose = current_pose
            elif not contact_window_open:
                pose = self._blend(current_pose, grasp_goal_pose, 0.08)
            else:
                pose = current_pose if self._state_elapsed() < settle_hold else self._blend(current_pose, grasp_goal_pose, 0.05)
            self._apply_right_arm_pose(pose)
            self._apply_left_arm_pose(self.left_counter_pose)
            near_contact_ready = bool(
                contact_window_open
                and hand_obj_geom_dist < 0.0055
                and site_xy_dist < 0.035
                and hand_min_z > (self.table_top_z + 0.095)
            )
            grip_enabled = bool(
                (
                    camera_alignment < 0.18
                    and hand_obj_geom_dist < 0.012
                    and site_xy_dist < 0.100
                    and hand_min_z > (self.table_top_z + 0.10)
                )
                or (touch["palm"] > 1e-5 and (finger_touch_count >= 1 or hand_obj_contacts >= 1))
                or (
                    (palm_alignment_ok or site_xy_dist < 0.030)
                    and hand_obj_contacts >= 1
                    and hand_obj_geom_dist < 0.006
                    and site_xy_dist < 0.035
                )
                or near_contact_ready
            ) and not deep_penetration
            grip_phase_t = float(np.clip((self._state_elapsed() - 0.10) / max(0.55, self.cfg.grasp_time - 0.10), 0.0, 1.0))
            contact_grip_boost = 0.0
            if hand_obj_contacts >= 3 and hand_obj_geom_dist < 0.0045 and site_xy_dist < 0.10:
                contact_grip_boost = 0.70
            elif hand_obj_contacts >= 2 and hand_obj_geom_dist < 0.0055 and site_xy_dist < 0.12:
                contact_grip_boost = 0.45
            grip_t = max(grip_phase_t if grip_enabled else 0.0, contact_grip_boost)
            self._apply_right_hand_grip(grip_t)
            self._enforce_hand_above_table(min_clearance=0.105, safe_pose=self.hover_reach_pose, assist_step=0.014)
            obj_speed = float(np.linalg.norm(self.data.qvel[self.object_vadr : self.object_vadr + 3]))
            arm_ready = self._right_arm_pose_error(grasp_goal_pose) < 0.18
            palm_touch_ok = (touch["palm"] > 1e-5) or (
                (palm_alignment_ok or site_xy_dist < 0.030)
                and hand_obj_contacts >= 1
                and hand_obj_geom_dist < 0.0052
                and site_xy_dist < 0.035
            ) or near_contact_ready or (
                hand_obj_contacts >= 3
                and hand_obj_geom_dist < 0.0055
                and site_xy_dist < 0.14
                and z_gap < 0.12
            )
            pinch_touch_ok = (
                (touch["thumb"] > 1e-5 and finger_touch_count >= 2)
                or finger_touch_count >= 3
                or (hand_obj_contacts >= 2 and hand_obj_geom_dist < 0.0052 and site_xy_dist < 0.12)
            )
            contact_attach_ok = (
                hand_obj_contacts >= 1
                and hand_obj_geom_dist < 0.0052
                and site_xy_dist < 0.12
                and (palm_alignment_ok or site_xy_dist < 0.12)
                and palm_touch_ok
                and camera_alignment < 0.26
                and grip_t > 0.15
                and obj_speed < 0.35
            )
            strict_proximity_ok = (
                self.attach_confirm_frames > 0
                and grip_t > 0.12
                and hand_obj_geom_dist < 0.0052
                and site_xy_dist < 0.12
                and (palm_alignment_ok or site_xy_dist < 0.12)
                and palm_touch_ok
                and arm_ready
            )
            if contact_attach_ok:
                self.attach_confirm_frames += 2
            elif strict_proximity_ok:
                self.attach_confirm_frames += 1
            else:
                self.attach_confirm_frames = max(0, self.attach_confirm_frames - 1)
            stable_contact_ok = (
                self.attach_confirm_frames >= 2
                and grip_t > 0.08
                and palm_touch_ok
                and hand_obj_contacts >= 1
                and hand_obj_geom_dist < 0.0085
                and site_xy_dist < 0.14
            )
            fast_lift_ok = bool(
                hand_obj_contacts >= 3
                and hand_obj_geom_dist < 0.0045
                and site_xy_dist < 0.16
                and z_gap < 0.12
                and grip_t > 0.20
                and self._state_elapsed() >= 0.15
            )
            direct_contact_lift_ok = bool(
                hand_obj_contacts >= 4
                and hand_obj_geom_dist < 0.0035
                and site_xy_dist < 0.14
                and z_gap < 0.12
                and grip_t > 0.65
                and self._state_elapsed() >= 0.30
            )
            if (stable_contact_ok or fast_lift_ok) and self._state_elapsed() >= max(0.35, 0.22 * self.cfg.grasp_time):
                self._set_state("lift")
            elif direct_contact_lift_ok:
                self._set_state("lift")
            elif self._state_elapsed() >= (2.2 * self.cfg.grasp_time):
                if self.cfg.verbose:
                    print(f"[WARN] Grasp missed for '{self.cfg.object_name}', retrying locally.")
                self._set_state("retry_recover")

        elif self.state == "lift":
            # FIX: Lùi nhẹ để giữ thăng bằng khi nâng vật nặng
            self._apply_body_stand()
            self._damp_base_motion()
            self._soft_lock_manip_anchor(max_xy_step=0.0008, max_yaw_step=0.006)
            settle = 0.30
            if self._state_elapsed() < settle:
                pose = self.lift_start_pose
            else:
                t = float(np.clip((self._state_elapsed() - settle) / max(0.70, self.cfg.lift_time - settle), 0.0, 1.0))
                t = t * t * (3.0 - 2.0 * t)
                pose = self._blend(self.lift_start_pose, self.lift_pose, t)
            self._apply_right_arm_pose(pose)
            self._assist_right_arm_pose(pose, max_step=0.004)
            self._apply_left_arm_pose(self.left_counter_pose)
            self._apply_right_hand_grip(1.0)
            object_clear_of_table = (
                float(self.data.xpos[self.object_body_id][2]) > (self.table_top_z + 0.035)
                and self._object_contact_hits({self.table_top_geom_id, self.drop_table_top_geom_id}) == 0
            )
            if self._physical_hold_ok(min_lift=0.030):
                if not self.attached:
                    if self.cfg.verbose:
                        print(f"[INFO] Physical hold established on '{self.cfg.object_name}'.")
                self.attached = True
                self.attached_contact_loss_frames = 0
            if self.attached and object_clear_of_table and self._state_elapsed() >= 0.45:
                self._set_state("hold")
            elif self._state_elapsed() >= self.cfg.lift_time and (not self.attached or not object_clear_of_table):
                if self.cfg.verbose:
                    print(f"[WARN] Lift failed for '{self.cfg.object_name}', no physical hold.")
                self._set_state("retry_recover")

        elif self.state == "hold":
            self._apply_body_stand()
            self._damp_base_motion()
            self._soft_lock_manip_anchor(max_xy_step=0.0008, max_yaw_step=0.006)
            settle = 0.35
            if self._state_elapsed() < settle:
                hold_pose = self.hold_start_pose
            else:
                t = float(np.clip((self._state_elapsed() - settle) / 0.70, 0.0, 1.0))
                t = t * t * (3.0 - 2.0 * t)
                hold_pose = self._blend(self.hold_start_pose, self.lift_pose, t)
            self._apply_right_arm_pose(hold_pose)
            self._assist_right_arm_pose(hold_pose, max_step=0.004)
            self._apply_left_arm_pose(self.left_counter_pose)
            self._apply_right_hand_grip(1.0)
            if self._state_elapsed() >= 0.55:
                self._set_state("turn_to_drop")

        elif self.state == "turn_to_drop":
            vx, wz = self._policy_turn_command(self.drop_yaw_target, forward_vx=0.05, yaw_gain=1.8, max_wz=0.9)
            self.runner.policy_step(vx, 0.0, wz)
            turn_t = float(np.clip(self._state_elapsed() / 0.60, 0.0, 1.0))
            turn_pose = self._blend(self.lift_pose, self.transport_pose, turn_t)
            self._apply_right_arm_pose(turn_pose)
            self._assist_right_arm_pose(turn_pose, max_step=0.004)
            self._apply_left_arm_pose(self.left_counter_pose)
            self._apply_right_hand_grip(1.0)
            yaw = yaw_from_quat(self.data.qpos[3:7])
            yaw_err = abs(wrap_to_pi(self.drop_yaw_target - yaw))
            if yaw_err < 0.18:
                self._set_state("carry_to_drop")

        elif self.state == "carry_to_drop":
            self.approach_xy = self.drop_standoff_xy
            vx, vy, wz, dist, _, _ = self._navigate_command(
                max_vx=0.58,
                max_vy=0.28,
                avoidance_margin=0.12,
                target_yaw=self.drop_yaw_target,
            )
            vy += 0.25 * self._check_arm_collision_force()
            self.runner.policy_step(vx, vy, wz)
            self._apply_right_arm_pose(self.transport_pose)
            self._assist_right_arm_pose(self.transport_pose, max_step=0.004)
            self._apply_left_arm_pose(self.left_counter_pose)
            self._apply_right_hand_grip(1.0)
            yaw = yaw_from_quat(self.data.qpos[3:7])
            yaw_err = abs(wrap_to_pi(self.drop_yaw_target - yaw))
            if dist < 0.26 and yaw_err < 0.55:
                self._set_state("approach_drop")

        elif self.state == "approach_drop":
            self.approach_xy = self.drop_final_xy
            vx, vy, wz, dist, _, _ = self._navigate_command(
                max_vx=0.32,
                max_vy=0.24,
                avoidance_margin=0.00,
                target_yaw=self.drop_yaw_target,
            )
            self.runner.policy_step(vx, vy, wz)
            self._apply_right_arm_pose(self.transport_pose)
            self._assist_right_arm_pose(self.transport_pose, max_step=0.004)
            self._apply_left_arm_pose(self.left_counter_pose)
            self._apply_right_hand_grip(1.0)
            yaw = yaw_from_quat(self.data.qpos[3:7])
            yaw_err = abs(wrap_to_pi(self.drop_yaw_target - yaw))
            if dist < 0.22 and yaw_err < 0.30:
                self._set_state("place")

        elif self.state == "place":
            self._apply_body_stand()
            self._damp_base_motion()
            self._soft_lock_manip_anchor(max_xy_step=0.0008, max_yaw_step=0.006)
            t = float(np.clip(self._state_elapsed() / self.cfg.place_time, 0.0, 1.0))
            pose = self._blend(self.transport_pose, self.reach_pose, t)
            self._apply_right_arm_pose(pose)
            self._assist_right_arm_pose(pose, max_step=0.008)
            self._apply_left_arm_pose(self.left_counter_pose)
            self._apply_right_hand_grip(max(0.45, 1.0 - 0.15 * t))
            self._enforce_hand_above_table(min_clearance=0.03, table_top_z=self.drop_table_top_z, table_xy=self.drop_table_xy)
            if self._state_elapsed() >= self.cfg.place_time:
                self._set_state("release")

        elif self.state == "release":
            self._apply_body_stand()
            self._damp_base_motion()
            self._soft_lock_manip_anchor(max_xy_step=0.0008, max_yaw_step=0.006)
            self._apply_right_arm_pose(self.reach_pose)
            self._assist_right_arm_pose(self.reach_pose, max_step=0.008)
            self._apply_left_arm_pose(self.left_counter_pose)
            self._apply_right_hand_grip(0.0)
            self.attached = False
            self.attached_contact_loss_frames = 0
            if self._object_contact_hits(self.drop_table_geoms) > 0:
                self.drop_completed = True
            if (self.drop_completed and self._state_elapsed() >= 0.7) or self._state_elapsed() >= 1.5:
                done = True

        return self._finish_step(done)

    def _shutdown_vision_bridges(self) -> None:
        for bridge in list(self._yolo_ros_bridges.values()):
            try:
                bridge.shutdown()
            except Exception:
                pass
        self._yolo_ros_bridges.clear()

    def run_headless(self) -> None:
        t_end = float(self.cfg.max_time)
        done = False
        try:
            while self.data.time < t_end:
                done = self.step()
                if done:
                    break
        finally:
            self._shutdown_vision_bridges()
        self._print_summary(done)

    def camera_names(self) -> List[str]:
        out: List[str] = []
        for cam_id in range(self.model.ncam):
            name = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_CAMERA, cam_id)
            if name:
                out.append(name)
        return out

    def _set_viewer_camera(self, viewer, camera_name: str) -> None:
        if not camera_name:
            return
        cam_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_CAMERA, camera_name)
        if cam_id < 0:
            if self.cfg.verbose:
                print(f"[WARN] Unknown camera: {camera_name}")
                print("[INFO] Available cameras:", ", ".join(self.camera_names()))
            return
        viewer.cam.type = mujoco.mjtCamera.mjCAMERA_FIXED
        viewer.cam.fixedcamid = int(cam_id)

    def run_viewer(self, camera_name: str = "") -> None:
        try:
            with mujoco.viewer.launch_passive(self.model, self.data) as viewer:
                self._set_viewer_camera(viewer, camera_name)
                last = time.time()
                done = False
                while viewer.is_running() and self.data.time < self.cfg.max_time:
                    done = self.step()
                    if done:
                        break
                    now = time.time()
                    dt = now - last
                    target = float(self.model.opt.timestep)
                    if dt < target:
                        time.sleep(target - dt)
                    last = time.time()
                    viewer.sync()
        finally:
            self._shutdown_vision_bridges()
        self._print_summary(done)

    def _print_summary(self, done: bool) -> None:
        z_now = float(self.data.xpos[self.object_body_id][2])
        lifted = z_now - self.object_start_z
        site = np.array(self.data.site_xpos[self.grasp_site_id], dtype=np.float64)
        obj = np.array(self.data.xpos[self.object_body_id], dtype=np.float64)
        hand_obj_dist3 = float(np.linalg.norm(site - obj))
        hand_obj_dist_xy = float(np.linalg.norm(site[:2] - obj[:2]))
        base_xy = self.data.qpos[:2]
        if self.cfg.verbose:
            print("=== Pick Demo Summary ===")
            print("object:", self.cfg.object_name, "| pick_table:", self.table_name, "| drop_table:", self.drop_table_name)
            print("done:", done, "| final_state:", self.state)
            print("base_xy:", np.array2string(base_xy, precision=3))
            print(
                "object_z_start:",
                f"{self.object_start_z:.3f}",
                "| object_z_end:",
                f"{z_now:.3f}",
                "| object_z_peak:",
                f"{self.max_object_z:.3f}",
                "| delta_z:",
                f"{lifted:.3f}",
            )
            print("attached:", self.attached)
            print("drop_completed:", self.drop_completed)
            print("hand_to_object: dist3=%.3f dist_xy=%.3f" % (hand_obj_dist3, hand_obj_dist_xy))


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Demo: walk to table object, grasp, and lift.")
    p.add_argument("--scene", default=DEFAULT_SCENE)
    p.add_argument("--onnx", default=DEFAULT_ONNX)
    p.add_argument("--ref-scene", default=REFERENCE_SCENE)
    p.add_argument("--object", default="can", choices=["can", "milk", "bread", "lemon"])
    p.add_argument("--max-time", type=float, default=45.0)
    p.add_argument("--reach-time", type=float, default=2.0)
    p.add_argument("--grasp-time", type=float, default=2.4)
    p.add_argument("--lift-time", type=float, default=2.6)
    p.add_argument("--place-time", type=float, default=2.2)
    p.add_argument("--pick-mode", default="legacy", help="End-to-end demo modes: legacy or policy_pick")
    p.add_argument("--local-policy-checkpoint", default="", help="Path to a trained local grasp checkpoint (.pt).")
    p.add_argument("--local-policy-device", default="cpu")
    p.add_argument("--vision-backend", default="segmentation", choices=["sim_state", "color", "segmentation", "yolo", "yolo_ros"])
    p.add_argument("--vision-yolo-model", default="yolov8n.pt")
    p.add_argument("--vision-yolo-device", default="cpu")
    p.add_argument("--vision-yolo-conf", type=float, default=0.25)
    p.add_argument("--vision-target-classes", default="", help="Comma-separated YOLO class names to prefer, e.g. can,bottle")
    p.add_argument("--vision-yolo-ros-head-image-topic", default="/mujoco/head/image_raw")
    p.add_argument("--vision-yolo-ros-head-depth-topic", default="/mujoco/head/depth/image_raw")
    p.add_argument("--vision-yolo-ros-head-camera-info-topic", default="/mujoco/head/camera_info")
    p.add_argument("--vision-yolo-ros-head-detections-topic", default="/mujoco_head/detections")
    p.add_argument("--vision-yolo-ros-head-detections-3d-topic", default="/mujoco_head/detections_3d")
    p.add_argument("--vision-yolo-ros-hand-image-topic", default="/mujoco/hand/image_raw")
    p.add_argument("--vision-yolo-ros-hand-depth-topic", default="/mujoco/hand/depth/image_raw")
    p.add_argument("--vision-yolo-ros-hand-camera-info-topic", default="/mujoco/hand/camera_info")
    p.add_argument("--vision-yolo-ros-hand-detections-topic", default="/mujoco_hand/detections")
    p.add_argument("--vision-yolo-ros-hand-detections-3d-topic", default="/mujoco_hand/detections_3d")
    p.add_argument("--vision-yolo-ros-encoding", default="bgr8")
    p.add_argument("--vision-yolo-ros-timeout", type=float, default=0.75)
    p.add_argument("--vision-head-camera", default="robot_over_shoulder_right")
    p.add_argument("--vision-hand-camera", default="robot_right_hand_pick_zoom")
    p.add_argument("--vision-render-height", type=int, default=720)
    p.add_argument("--vision-render-width", type=int, default=960)
    p.add_argument("--vision-camera-hz", type=float, default=15.0)
    p.add_argument("--vision-yolo-imgsz", type=int, default=640)
    p.add_argument("--vision-debug-dir", default="", help="Optional directory to dump camera frames and detection metadata.")
    p.add_argument("--vision-debug-every-sec", type=float, default=0.75)
    p.add_argument("--enable-env-contacts", action="store_true", default=True, help="Enable robot/furniture/object contacts.")
    p.add_argument("--disable-env-contacts", action="store_false", dest="enable_env_contacts")
    p.add_argument("--headless", action="store_true")
    p.add_argument("--camera", default="", help="Start viewer from a named MuJoCo camera.")
    p.add_argument("--list-cameras", action="store_true", help="Print available camera names and continue.")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    pick_mode = str(args.pick_mode).strip().lower()
    if pick_mode == "direct_pick":
        raise SystemExit(
            "--pick-mode direct_pick is disabled for the end-to-end demo because base locomotion is unstable there. "
            "Use the default legacy flow, or use policy_pick/local tabletop training scripts instead."
        )
    if pick_mode not in ("legacy", "policy_pick"):
        raise SystemExit(f"Unsupported --pick-mode '{args.pick_mode}'. Supported values: legacy, policy_pick.")
    cfg = PickConfig(
        object_name=args.object,
        max_time=args.max_time,
        reach_time=args.reach_time,
        grasp_time=args.grasp_time,
        lift_time=args.lift_time,
        place_time=args.place_time,
        pick_mode=pick_mode,
        local_policy_checkpoint=args.local_policy_checkpoint,
        local_policy_device=args.local_policy_device,
        vision_backend=args.vision_backend,
        vision_yolo_model=args.vision_yolo_model,
        vision_yolo_device=args.vision_yolo_device,
        vision_yolo_conf=args.vision_yolo_conf,
        vision_target_classes=args.vision_target_classes,
        vision_yolo_ros_head_image_topic=args.vision_yolo_ros_head_image_topic,
        vision_yolo_ros_head_depth_topic=args.vision_yolo_ros_head_depth_topic,
        vision_yolo_ros_head_camera_info_topic=args.vision_yolo_ros_head_camera_info_topic,
        vision_yolo_ros_head_detections_topic=args.vision_yolo_ros_head_detections_topic,
        vision_yolo_ros_head_detections_3d_topic=args.vision_yolo_ros_head_detections_3d_topic,
        vision_yolo_ros_hand_image_topic=args.vision_yolo_ros_hand_image_topic,
        vision_yolo_ros_hand_depth_topic=args.vision_yolo_ros_hand_depth_topic,
        vision_yolo_ros_hand_camera_info_topic=args.vision_yolo_ros_hand_camera_info_topic,
        vision_yolo_ros_hand_detections_topic=args.vision_yolo_ros_hand_detections_topic,
        vision_yolo_ros_hand_detections_3d_topic=args.vision_yolo_ros_hand_detections_3d_topic,
        vision_yolo_ros_encoding=args.vision_yolo_ros_encoding,
        vision_yolo_ros_timeout=args.vision_yolo_ros_timeout,
        vision_head_camera_name=args.vision_head_camera,
        vision_hand_camera_name=args.vision_hand_camera,
        vision_render_height=args.vision_render_height,
        vision_render_width=args.vision_render_width,
        vision_camera_hz=args.vision_camera_hz,
        vision_yolo_imgsz=args.vision_yolo_imgsz,
        vision_debug_dir=args.vision_debug_dir,
        vision_debug_every_sec=args.vision_debug_every_sec,
    )
    demo = PickAndLiftDemo(
        args.scene,
        args.onnx,
        args.ref_scene,
        cfg,
        enable_env_contacts=args.enable_env_contacts,
    )
    if args.list_cameras:
        print("[INFO] Available cameras:", ", ".join(demo.camera_names()))
        return
    print("[INFO] Starting pick demo for object:", args.object)
    if args.headless:
        demo.run_headless()
    else:
        demo.run_viewer(camera_name=args.camera)


if __name__ == "__main__":
    main()
