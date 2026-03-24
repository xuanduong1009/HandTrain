import argparse
import importlib.util
import json
import math
import os
import sys
import time
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple

import mujoco
import mujoco.viewer
import numpy as np

try:
    import cv2
except Exception as exc:  # pragma: no cover - environment-specific
    raise SystemExit("Missing dependency: opencv-python. Install `pip install opencv-python`.") from exc


SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.dirname(SCRIPT_DIR)
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)
DEFAULT_SCENE = os.path.join(ROOT_DIR, "assets", "scene_aero_pretrained_scan.xml")

from core.play_g1_aero_pretrained import AeroPretrainedRunner, DEFAULT_ONNX, REFERENCE_SCENE
from core.custom_env_realism_test import build_sets, enable_environment_contacts


def list_camera_names(scene_path: str) -> List[str]:
    model = mujoco.MjModel.from_xml_path(scene_path)
    names: List[str] = []
    for cam_id in range(model.ncam):
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_CAMERA, cam_id)
        if name:
            names.append(name)
    return names


def yaw_from_quat(q: np.ndarray) -> float:
    w, x, y, z = [float(v) for v in q]
    siny_cosp = 2.0 * (w * z + x * y)
    cosy_cosp = 1.0 - 2.0 * (y * y + z * z)
    return float(np.arctan2(siny_cosp, cosy_cosp))


def wrap_to_pi(angle: float) -> float:
    return float((angle + np.pi) % (2.0 * np.pi) - np.pi)


def canonical_object_label(name: str) -> str:
    label = str(name).strip().lower()
    if label.startswith("scan_"):
        label = label[len("scan_") :]
    if "cereal" in label:
        return "cereal"
    if "bottle" in label:
        return "bottle"
    if "milk" in label:
        return "milk"
    if "bread" in label:
        return "bread"
    if "lemon" in label:
        return "lemon"
    if "can" in label:
        return "can"
    return label or "object"


def table_display_name(name: str) -> str:
    name = str(name).strip().lower()
    if name.startswith("table_"):
        name = name[len("table_") :]
    return name.replace("_", " ") or "table"


def stack_h(frames: Iterable[np.ndarray], gap: int = 8, bg: int = 18) -> np.ndarray:
    panels = [np.ascontiguousarray(frame) for frame in frames if frame is not None and frame.size > 0]
    if not panels:
        return np.full((64, 64, 3), bg, dtype=np.uint8)
    height = max(int(panel.shape[0]) for panel in panels)
    width = sum(int(panel.shape[1]) for panel in panels) + gap * max(0, len(panels) - 1)
    canvas = np.full((height, width, 3), bg, dtype=np.uint8)
    x = 0
    for panel in panels:
        y = (height - int(panel.shape[0])) // 2
        canvas[y : y + panel.shape[0], x : x + panel.shape[1]] = panel
        x += int(panel.shape[1]) + gap
    return canvas


def stack_v(frames: Iterable[np.ndarray], gap: int = 8, bg: int = 18) -> np.ndarray:
    panels = [np.ascontiguousarray(frame) for frame in frames if frame is not None and frame.size > 0]
    if not panels:
        return np.full((64, 64, 3), bg, dtype=np.uint8)
    height = sum(int(panel.shape[0]) for panel in panels) + gap * max(0, len(panels) - 1)
    width = max(int(panel.shape[1]) for panel in panels)
    canvas = np.full((height, width, 3), bg, dtype=np.uint8)
    y = 0
    for panel in panels:
        x = (width - int(panel.shape[1])) // 2
        canvas[y : y + panel.shape[0], x : x + panel.shape[1]] = panel
        y += int(panel.shape[0]) + gap
    return canvas


def tile_grid(frames: List[np.ndarray], cols: int, gap: int = 8, bg: int = 18) -> np.ndarray:
    panels = [np.ascontiguousarray(frame) for frame in frames if frame is not None and frame.size > 0]
    if not panels:
        return np.full((64, 64, 3), bg, dtype=np.uint8)
    cols = max(1, int(cols))
    rows = int(math.ceil(len(panels) / cols))
    cell_h = max(int(panel.shape[0]) for panel in panels)
    cell_w = max(int(panel.shape[1]) for panel in panels)
    canvas = np.full(
        (rows * cell_h + max(0, rows - 1) * gap, cols * cell_w + max(0, cols - 1) * gap, 3),
        bg,
        dtype=np.uint8,
    )
    for idx, panel in enumerate(panels):
        row = idx // cols
        col = idx % cols
        x0 = col * (cell_w + gap)
        y0 = row * (cell_h + gap)
        y = y0 + (cell_h - int(panel.shape[0])) // 2
        x = x0 + (cell_w - int(panel.shape[1])) // 2
        canvas[y : y + panel.shape[0], x : x + panel.shape[1]] = panel
    return canvas


class RobotCameraViewer:
    def __init__(
        self,
        scene_path: str,
        onnx_path: str,
        ref_scene_path: str,
        head_camera: str,
        hand_camera: str,
        left_hand_camera: str,
        rear_camera: str,
        stereo_left_camera: str,
        stereo_right_camera: str,
        render_height: int,
        render_width: int,
        detector: str,
        yolo_model: str,
        yolo_device: str,
        yolo_conf: float,
        yolo_imgsz: int,
        target_classes: str,
        max_detections: int,
        motion: str,
        vx: float,
        vy: float,
        wz: float,
        sensor_profile: str,
        blur_sigma: float,
        noise_std: float,
        gamma: float,
        vignette_strength: float,
        jpeg_quality: int,
        aux_streams: str,
        record_dir: str,
        record_video: bool,
        record_json: bool,
        save_frames: bool,
        record_every_n: int,
    ):
        self.runner = AeroPretrainedRunner(
            scene_path=scene_path,
            onnx_path=onnx_path,
            ref_scene_path=ref_scene_path,
            action_scale=0.5,
            ctrl_dt=0.02,
            hand_wave=False,
        )
        self.runner.reset()
        self.model = self.runner.model
        self.data = self.runner.data
        sets = build_sets(self.model)
        self.object_geoms: Set[int] = {int(gid) for gid in sets["object_geoms"]}
        self.geom_body_lookup: Dict[int, int] = {
            int(gid): int(self.model.geom_bodyid[int(gid)]) for gid in self.object_geoms
        }
        self.body_label_lookup: Dict[int, str] = {}
        for bid in sorted(set(self.geom_body_lookup.values())):
            body_name = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_BODY, bid) or ""
            self.body_label_lookup[int(bid)] = canonical_object_label(body_name)
        enable_environment_contacts(
            self.model,
            robot_contact_geoms=sets["robot_contact_geoms"],
            furniture_geoms=sets["furniture_geoms"],
            object_geoms=sets["object_geoms"],
            floor_geom=list(sets["floor_geom"])[0],
        )
        mujoco.mj_forward(self.model, self.data)
        self.head_camera = str(head_camera)
        self.hand_camera = str(hand_camera)
        self.left_hand_camera = str(left_hand_camera)
        self.rear_camera = str(rear_camera)
        self.stereo_left_camera = str(stereo_left_camera)
        self.stereo_right_camera = str(stereo_right_camera)
        self.render_height = int(max(48, render_height))
        self.render_width = int(max(48, render_width))
        self.detector = str(detector).strip().lower()
        self.yolo_model = str(yolo_model)
        self.yolo_device = str(yolo_device)
        self.yolo_conf = float(yolo_conf)
        self.yolo_imgsz = int(max(64, yolo_imgsz))
        self.target_classes = self._parse_target_classes(target_classes)
        self.max_detections = int(max(1, max_detections))
        self.motion = str(motion).strip().lower()
        self.fixed_command = np.array([float(vx), float(vy), float(wz)], dtype=np.float32)
        self.current_command = np.array(self.fixed_command, copy=True)
        self.sensor_profile = str(sensor_profile).strip().lower()
        self.blur_sigma = float(max(0.0, blur_sigma))
        self.noise_std = float(max(0.0, noise_std))
        self.gamma = float(max(0.1, gamma))
        self.vignette_strength = float(np.clip(vignette_strength, 0.0, 1.0))
        self.jpeg_quality = int(np.clip(jpeg_quality, 5, 100))
        self.aux_streams = self._parse_target_classes(aux_streams)
        self.record_dir = str(record_dir).strip()
        self.record_video = bool(record_video)
        self.record_json = bool(record_json)
        self.save_frames = bool(save_frames)
        self.record_every_n = int(max(1, record_every_n))
        self.renderer: Optional[mujoco.Renderer] = None
        self.yolo_detector = None
        self.yolo_ready = True
        self.seen_labels: List[str] = []
        self.last_detections_by_camera: Dict[str, List[Dict[str, object]]] = {}
        self.table_centers = self._collect_table_centers()
        self.object_memory: Dict[int, Dict[str, object]] = {}
        self._tour_waypoints = self._build_tour_waypoints()
        self._tour_index = 0
        self._tour_hold_until = 0.0
        self._frame_index = 0
        self._video_writer = None
        self._record_events: List[Dict[str, Any]] = []

        if self.sensor_profile == "realistic":
            self.blur_sigma = max(self.blur_sigma, 1.15)
            self.noise_std = max(self.noise_std, 7.0)
            self.gamma = min(self.gamma, 0.92)
            self.vignette_strength = max(self.vignette_strength, 0.18)
            self.jpeg_quality = min(self.jpeg_quality, 78)
        elif self.sensor_profile == "harsh":
            self.blur_sigma = max(self.blur_sigma, 1.9)
            self.noise_std = max(self.noise_std, 14.0)
            self.gamma = min(self.gamma, 0.82)
            self.vignette_strength = max(self.vignette_strength, 0.30)
            self.jpeg_quality = min(self.jpeg_quality, 55)

    @staticmethod
    def _parse_target_classes(raw: str) -> List[str]:
        out: List[str] = []
        for item in str(raw).split(","):
            label = item.strip().lower()
            if label and label not in out:
                out.append(label)
        return out

    def _collect_table_centers(self) -> Dict[str, np.ndarray]:
        centers: Dict[str, np.ndarray] = {}
        for body_id in range(self.model.nbody):
            body_name = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_BODY, body_id) or ""
            if not body_name.startswith("table_"):
                continue
            centers[body_name] = np.asarray(self.model.body_pos[body_id][:2], dtype=np.float64)
        return centers

    def _build_tour_waypoints(self) -> List[Dict[str, object]]:
        return [
            {"xy": np.array([0.0, -1.35], dtype=np.float64), "yaw": 0.0, "hold": 0.35, "focus": "table_south"},
            {"xy": np.array([1.40, -1.10], dtype=np.float64), "yaw": 1.05, "hold": 0.20, "focus": "table_south"},
            {"xy": np.array([1.55, 0.0], dtype=np.float64), "yaw": 1.57, "hold": 0.35, "focus": "table_east"},
            {"xy": np.array([1.20, 1.30], dtype=np.float64), "yaw": 2.35, "hold": 0.20, "focus": "table_north"},
            {"xy": np.array([0.0, 1.45], dtype=np.float64), "yaw": 3.14, "hold": 0.35, "focus": "table_north"},
            {"xy": np.array([-1.30, 1.20], dtype=np.float64), "yaw": -2.35, "hold": 0.20, "focus": "table_north"},
            {"xy": np.array([-1.55, 0.0], dtype=np.float64), "yaw": -1.57, "hold": 0.35, "focus": "table_west"},
            {"xy": np.array([-1.20, -1.25], dtype=np.float64), "yaw": -0.75, "hold": 0.20, "focus": "table_south"},
        ]

    def _nearest_table_name(self, xy: np.ndarray) -> str:
        if not self.table_centers:
            return "unknown"
        best_name = "unknown"
        best_dist = float("inf")
        for name, center in self.table_centers.items():
            dist = float(np.linalg.norm(np.asarray(xy, dtype=np.float64) - center))
            if dist < best_dist:
                best_dist = dist
                best_name = name
        return best_name

    @staticmethod
    def _normalize_to_u8(values: np.ndarray) -> np.ndarray:
        arr = np.asarray(values, dtype=np.float32)
        finite = arr[np.isfinite(arr)]
        if finite.size == 0:
            return np.zeros(arr.shape, dtype=np.uint8)
        lo = float(np.percentile(finite, 5.0))
        hi = float(np.percentile(finite, 95.0))
        if hi <= lo + 1e-6:
            hi = lo + 1.0
        out = np.clip((arr - lo) / (hi - lo), 0.0, 1.0)
        return np.asarray(np.round(out * 255.0), dtype=np.uint8)

    def _apply_sensor_profile(self, rgb: np.ndarray) -> np.ndarray:
        frame = np.asarray(rgb, dtype=np.uint8)
        if self.blur_sigma > 1e-6:
            frame = cv2.GaussianBlur(frame, (0, 0), sigmaX=self.blur_sigma, sigmaY=self.blur_sigma)
        if self.gamma != 1.0:
            lut = np.arange(256, dtype=np.float32) / 255.0
            lut = np.clip(np.power(lut, self.gamma), 0.0, 1.0)
            lut = np.asarray(np.round(lut * 255.0), dtype=np.uint8)
            frame = cv2.LUT(frame, lut)
        if self.noise_std > 1e-6:
            noise = np.random.normal(0.0, self.noise_std, frame.shape).astype(np.float32)
            frame = np.asarray(np.clip(frame.astype(np.float32) + noise, 0.0, 255.0), dtype=np.uint8)
        if self.vignette_strength > 1e-6:
            h, w = frame.shape[:2]
            yy, xx = np.indices((h, w), dtype=np.float32)
            xx = (xx - 0.5 * max(1, w)) / max(1.0, 0.5 * w)
            yy = (yy - 0.5 * max(1, h)) / max(1.0, 0.5 * h)
            radius = np.sqrt(xx * xx + yy * yy)
            mask = 1.0 - self.vignette_strength * np.clip(radius, 0.0, 1.5) ** 2
            frame = np.asarray(np.clip(frame.astype(np.float32) * mask[:, :, None], 0.0, 255.0), dtype=np.uint8)
        if self.jpeg_quality < 100:
            ok, enc = cv2.imencode(".jpg", frame[:, :, ::-1], [int(cv2.IMWRITE_JPEG_QUALITY), int(self.jpeg_quality)])
            if ok:
                dec = cv2.imdecode(enc, cv2.IMREAD_COLOR)
                if dec is not None:
                    frame = dec[:, :, ::-1]
        return np.asarray(frame, dtype=np.uint8)

    @staticmethod
    def _panel_title(frame: np.ndarray, title: str) -> np.ndarray:
        canvas = np.ascontiguousarray(frame)
        cv2.rectangle(canvas, (0, 0), (canvas.shape[1], 24), (18, 18, 18), -1)
        cv2.putText(canvas, title, (8, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (235, 235, 235), 1, cv2.LINE_AA)
        return canvas

    def close(self) -> None:
        if self._video_writer is not None:
            try:
                self._video_writer.release()
            except Exception:
                pass
            self._video_writer = None
        if self.renderer is not None:
            try:
                self.renderer.close()
            except Exception:
                pass
            self.renderer = None
        try:
            cv2.destroyAllWindows()
            cv2.waitKey(1)
        except Exception:
            pass

    def camera_names(self) -> List[str]:
        names: List[str] = []
        for cam_id in range(self.model.ncam):
            name = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_CAMERA, cam_id)
            if name:
                names.append(name)
        return names

    def _camera_exists(self, camera_name: str) -> bool:
        return mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_CAMERA, camera_name) >= 0

    def _ensure_renderer(self) -> None:
        if self.renderer is not None:
            return
        self.renderer = mujoco.Renderer(
            self.model,
            height=self.render_height,
            width=self.render_width,
        )

    def _render_rgb(self, camera_name: str) -> np.ndarray:
        self._ensure_renderer()
        assert self.renderer is not None
        self.renderer.disable_depth_rendering()
        self.renderer.disable_segmentation_rendering()
        self.renderer.update_scene(self.data, camera=camera_name)
        return np.asarray(self.renderer.render(), dtype=np.uint8)

    def _render_depth(self, camera_name: str) -> np.ndarray:
        self._ensure_renderer()
        assert self.renderer is not None
        self.renderer.enable_depth_rendering()
        self.renderer.disable_segmentation_rendering()
        self.renderer.update_scene(self.data, camera=camera_name)
        depth = np.asarray(self.renderer.render(), dtype=np.float32)
        self.renderer.disable_depth_rendering()
        return depth

    def _render_segmentation(self, camera_name: str) -> np.ndarray:
        self._ensure_renderer()
        assert self.renderer is not None
        self.renderer.disable_depth_rendering()
        self.renderer.enable_segmentation_rendering()
        self.renderer.update_scene(self.data, camera=camera_name)
        seg = np.asarray(self.renderer.render(), dtype=np.int32)
        self.renderer.disable_segmentation_rendering()
        return seg

    def _ensure_yolo(self) -> bool:
        if self.detector != "yolo":
            return False
        if not self.yolo_ready:
            return False
        if self.yolo_detector is not None:
            return True
        if importlib.util.find_spec("ultralytics") is None:
            print("[WARN] ultralytics is not installed; falling back to raw camera frames.")
            self.yolo_ready = False
            return False
        try:
            from ultralytics import YOLO

            self.yolo_detector = YOLO(self.yolo_model)
            return True
        except Exception as exc:
            print(f"[WARN] Failed to load YOLO model: {exc}")
            self.yolo_ready = False
            return False

    def _detect_scene_boxes(self, camera_name: str) -> List[Dict[str, object]]:
        seg = self._render_segmentation(camera_name)
        obj_ids = np.asarray(seg[:, :, 0], dtype=np.int32)
        obj_types = np.asarray(seg[:, :, 1], dtype=np.int32)
        geom_type = int(mujoco.mjtObj.mjOBJ_GEOM)
        body_boxes: Dict[int, Dict[str, object]] = {}
        for gid in np.unique(obj_ids[obj_types == geom_type]):
            gid = int(gid)
            if gid < 0 or gid not in self.object_geoms:
                continue
            mask = (obj_types == geom_type) & (obj_ids == gid)
            pixels = int(np.count_nonzero(mask))
            if pixels < 12:
                continue
            ys, xs = np.nonzero(mask)
            bid = int(self.geom_body_lookup.get(gid, -1))
            if bid < 0:
                continue
            label = self.body_label_lookup.get(bid, "object")
            if self.target_classes and label not in self.target_classes:
                continue
            x1 = int(xs.min())
            y1 = int(ys.min())
            x2 = int(xs.max())
            y2 = int(ys.max())
            existing = body_boxes.get(bid)
            if existing is None:
                body_boxes[bid] = {
                    "label": label,
                    "conf": 1.0,
                    "xyxy": [x1, y1, x2, y2],
                    "pixels": pixels,
                    "source": "scene",
                    "body_id": bid,
                    "body_name": mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_BODY, bid) or f"body_{bid}",
                }
                continue
            ex1, ey1, ex2, ey2 = [int(v) for v in existing["xyxy"]]
            existing["xyxy"] = [min(ex1, x1), min(ey1, y1), max(ex2, x2), max(ey2, y2)]
            existing["pixels"] = int(existing["pixels"]) + pixels

        detections = list(body_boxes.values())
        detections.sort(key=lambda item: int(item["pixels"]), reverse=True)
        return detections[: self.max_detections]

    def _detect_boxes(self, camera_name: str, rgb: np.ndarray) -> List[Dict[str, object]]:
        if self.detector == "scene":
            return self._detect_scene_boxes(camera_name)
        if not self._ensure_yolo():
            return []
        try:
            results = self.yolo_detector.predict(
                source=rgb,
                verbose=False,
                device=self.yolo_device,
                conf=self.yolo_conf,
                imgsz=self.yolo_imgsz,
            )
        except Exception as exc:
            print(f"[WARN] YOLO inference failed: {exc}")
            self.yolo_ready = False
            return []
        if not results:
            return []
        result = results[0]
        boxes = getattr(result, "boxes", None)
        if boxes is None or len(boxes) == 0:
            return []
        names = getattr(result, "names", {}) or {}
        detections: List[Tuple[Tuple[int, float, float], Dict[str, object]]] = []
        for idx in range(len(boxes)):
            cls_id = int(boxes.cls[idx].item()) if hasattr(boxes, "cls") else -1
            conf = float(boxes.conf[idx].item()) if hasattr(boxes, "conf") else 0.0
            label = str(names.get(cls_id, cls_id)).strip().lower()
            xyxy = boxes.xyxy[idx].detach().cpu().numpy().astype(np.float64)
            x1, y1, x2, y2 = [float(v) for v in xyxy]
            area = max(0.0, x2 - x1) * max(0.0, y2 - y1)
            if self.target_classes and label not in self.target_classes:
                continue
            detections.append(
                (
                    (1, conf, area),
                    {
                        "label": label,
                        "conf": conf,
                        "xyxy": [int(round(x1)), int(round(y1)), int(round(x2)), int(round(y2))],
                        "source": "yolo",
                    },
                )
            )
        detections.sort(key=lambda item: item[0], reverse=True)
        return [item[1] for item in detections[: self.max_detections]]

    def _remember_seen_labels(self, detections: List[Dict[str, object]]) -> None:
        for detection in detections:
            label = str(detection.get("label", "")).strip().lower()
            if label and label not in self.seen_labels:
                self.seen_labels.append(label)
            body_id = int(detection.get("body_id", -1))
            if body_id < 0:
                continue
            body_name = str(detection.get("body_name", f"body_{body_id}"))
            pos_xy = np.asarray(self.data.xpos[body_id][:2], dtype=np.float64)
            table_name = self._nearest_table_name(pos_xy)
            current = self.object_memory.get(body_id)
            event = {
                "body_name": body_name,
                "label": label or "object",
                "table": table_name,
                "xy": [float(pos_xy[0]), float(pos_xy[1])],
                "last_seen": float(self.data.time),
                "camera": str(detection.get("camera_name", "")),
                "count": 1,
            }
            if current is not None:
                event["count"] = int(current.get("count", 0)) + 1
                event["first_seen"] = float(current.get("first_seen", float(self.data.time)))
            else:
                event["first_seen"] = float(self.data.time)
            self.object_memory[body_id] = event

    @staticmethod
    def _label_text(detection: Dict[str, object]) -> str:
        label = str(detection.get("label", "object"))
        if str(detection.get("source", "")) == "scene":
            return label
        return f"{label} {float(detection.get('conf', 0.0)):.2f}"

    def _caption_text(self, detections: List[Dict[str, object]]) -> str:
        if detections:
            parts: List[str] = []
            for det in detections[:3]:
                label = str(det.get("label", "object"))
                if str(det.get("source", "")) == "scene":
                    parts.append(label)
                else:
                    parts.append(f"{label}:{float(det.get('conf', 0.0)):.2f}")
            return ", ".join(parts)
        if self.detector == "scene":
            return "no scene object"
        if self.detector == "yolo":
            return "no detection"
        return "raw frame"

    def _active_command(self) -> np.ndarray:
        if self.motion == "fixed":
            return np.array(self.fixed_command, copy=True)
        if self.motion == "tour":
            pos_xy = np.asarray(self.data.qpos[:2], dtype=np.float64)
            yaw = yaw_from_quat(np.asarray(self.data.qpos[3:7], dtype=np.float64))
            waypoint = self._tour_waypoints[self._tour_index]
            target_xy = np.asarray(waypoint["xy"], dtype=np.float64)
            focus_name = str(waypoint.get("focus", ""))
            focus_xy = self.table_centers.get(focus_name, target_xy)
            target_yaw = float(np.arctan2(float(focus_xy[1] - pos_xy[1]), float(focus_xy[0] - pos_xy[0])))
            pos_err = target_xy - pos_xy
            dist = float(np.linalg.norm(pos_err))
            if dist < 0.18:
                if self._tour_hold_until <= 0.0:
                    self._tour_hold_until = float(self.data.time + float(waypoint.get("hold", 0.2)))
                elif float(self.data.time) >= float(self._tour_hold_until):
                    self._tour_index = (self._tour_index + 1) % len(self._tour_waypoints)
                    self._tour_hold_until = 0.0
                return np.zeros(3, dtype=np.float32)

            desired_world = 0.42 * pos_err
            norm = float(np.linalg.norm(desired_world))
            if norm > 0.34:
                desired_world *= 0.34 / max(1e-6, norm)
            cy = float(np.cos(yaw))
            sy = float(np.sin(yaw))
            vx_body = cy * float(desired_world[0]) + sy * float(desired_world[1])
            vy_body = -sy * float(desired_world[0]) + cy * float(desired_world[1])
            yaw_err = wrap_to_pi(target_yaw - yaw)
            wz = float(np.clip(1.4 * yaw_err, -0.75, 0.75))
            return np.array(
                [
                    float(np.clip(vx_body, -0.10, 0.34)),
                    float(np.clip(vy_body, -0.20, 0.20)),
                    wz,
                ],
                dtype=np.float32,
            )

        pos_xy = np.asarray(self.data.qpos[:2], dtype=np.float64)
        yaw = yaw_from_quat(np.asarray(self.data.qpos[3:7], dtype=np.float64))

        orbit_radius = 1.20
        orbit_rate = 0.16
        tangent_speed = 0.34
        radial_gain = 0.85
        theta = float(orbit_rate * self.data.time)
        target_xy = orbit_radius * np.array([np.cos(theta), np.sin(theta)], dtype=np.float64)
        tangent_world = np.array([-np.sin(theta), np.cos(theta)], dtype=np.float64)
        pos_err = target_xy - pos_xy
        desired_world = tangent_speed * tangent_world + radial_gain * pos_err
        desired_norm = float(np.linalg.norm(desired_world))
        if desired_norm > 0.38:
            desired_world *= 0.38 / max(1e-6, desired_norm)

        cy = float(np.cos(yaw))
        sy = float(np.sin(yaw))
        vx_body = cy * float(desired_world[0]) + sy * float(desired_world[1])
        vy_body = -sy * float(desired_world[0]) + cy * float(desired_world[1])

        target_yaw = float(np.arctan2(tangent_world[1], tangent_world[0]))
        yaw_err = wrap_to_pi(target_yaw - yaw)
        wz = float(np.clip(1.2 * yaw_err, -0.60, 0.60))

        return np.array(
            [
                float(np.clip(vx_body, -0.05, 0.38)),
                float(np.clip(vy_body, -0.18, 0.18)),
                wz,
            ],
            dtype=np.float32,
        )

    @staticmethod
    def _draw_text(frame: np.ndarray, lines: List[str]) -> None:
        h, w = frame.shape[:2]
        font_scale = float(np.clip(min(w / 900.0, h / 700.0) * 0.72, 0.32, 0.52))
        text_thickness = 1
        outline_thickness = 2
        margin = max(8, int(round(0.018 * min(w, h))))
        line_gap = max(16, int(round(20 * font_scale / 0.42)))
        max_chars = max(18, int((w - 2 * margin) / max(7.0, 16.0 * font_scale)))
        safe_lines = [str(line)[:max_chars] for line in lines]

        box_width = 0
        for line in safe_lines:
            (tw, th), _ = cv2.getTextSize(line, cv2.FONT_HERSHEY_SIMPLEX, font_scale, text_thickness)
            box_width = max(box_width, tw)
        box_height = margin * 2 + line_gap * len(safe_lines)

        overlay = frame.copy()
        cv2.rectangle(
            overlay,
            (margin // 2, margin // 2),
            (min(w - margin // 2, margin + box_width + margin), min(h - margin // 2, box_height)),
            (18, 18, 18),
            -1,
        )
        cv2.addWeighted(overlay, 0.58, frame, 0.42, 0.0, frame)

        x0 = margin
        y0 = margin + line_gap - 4
        for idx, line in enumerate(safe_lines):
            y = y0 + idx * line_gap
            cv2.putText(
                frame,
                line,
                (x0, y),
                cv2.FONT_HERSHEY_SIMPLEX,
                font_scale,
                (0, 0, 0),
                outline_thickness,
                cv2.LINE_AA,
            )
            cv2.putText(
                frame,
                line,
                (x0, y),
                cv2.FONT_HERSHEY_SIMPLEX,
                font_scale,
                (235, 235, 235),
                text_thickness,
                cv2.LINE_AA,
            )

    def _select_auto_camera(self) -> str:
        head_rgb = self._apply_sensor_profile(self._render_rgb(self.head_camera))
        head_dets = self._detect_boxes(self.head_camera, head_rgb)
        for det in head_dets:
            det["camera_name"] = self.head_camera
        self.last_detections_by_camera[self.head_camera] = head_dets
        score = 0.0
        for det in head_dets:
            x1, y1, x2, y2 = [int(v) for v in det["xyxy"]]
            area = max(0, x2 - x1) * max(0, y2 - y1)
            score = max(score, float(area) / max(1.0, self.render_width * self.render_height))
        table_name = self._nearest_table_name(np.asarray(self.data.qpos[:2], dtype=np.float64))
        near_table = any(
            table_name == name and np.linalg.norm(np.asarray(self.data.qpos[:2], dtype=np.float64) - center) < 1.6
            for name, center in self.table_centers.items()
        )
        if score > 0.12 or near_table:
            return self.hand_camera
        return self.head_camera

    def _colorize_depth(self, camera_name: str) -> np.ndarray:
        depth = self._render_depth(camera_name)
        depth_u8 = self._normalize_to_u8(depth)
        depth_bgr = cv2.applyColorMap(255 - depth_u8, cv2.COLORMAP_TURBO)
        return self._panel_title(depth_bgr, f"{camera_name} depth")

    def _colorize_segmentation_rgb(self, camera_name: str) -> np.ndarray:
        seg = self._render_segmentation(camera_name)
        obj_ids = np.asarray(seg[:, :, 0], dtype=np.int32)
        obj_types = np.asarray(seg[:, :, 1], dtype=np.int32)
        canvas = np.full((obj_ids.shape[0], obj_ids.shape[1], 3), 28, dtype=np.uint8)
        geom_type = int(mujoco.mjtObj.mjOBJ_GEOM)
        mask = obj_types == geom_type
        valid_ids = np.unique(obj_ids[mask])
        for gid in valid_ids:
            gid = int(gid)
            if gid < 0:
                continue
            color = (
                int((37 * gid) % 255),
                int((97 * gid) % 255),
                int((173 * gid) % 255),
            )
            canvas[(mask) & (obj_ids == gid)] = color
        return self._panel_title(canvas, f"{camera_name} seg")

    def _build_minimap_panel(self, width: int = 280, height: int = 280) -> np.ndarray:
        panel = np.full((height, width, 3), 24, dtype=np.uint8)
        cv2.rectangle(panel, (0, 0), (width - 1, height - 1), (56, 56, 56), 1)
        cv2.putText(panel, "memory map", (12, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (235, 235, 235), 1, cv2.LINE_AA)
        world_min = np.array([-3.2, -3.2], dtype=np.float64)
        world_max = np.array([3.2, 3.2], dtype=np.float64)

        def world_to_px(xy: np.ndarray) -> Tuple[int, int]:
            norm = (np.asarray(xy, dtype=np.float64) - world_min) / (world_max - world_min)
            norm = np.clip(norm, 0.0, 1.0)
            x = int(round(18 + norm[0] * (width - 36)))
            y = int(round(height - 18 - norm[1] * (height - 36)))
            return x, y

        for table_name, center in self.table_centers.items():
            x, y = world_to_px(center)
            cv2.rectangle(panel, (x - 22, y - 22), (x + 22, y + 22), (172, 172, 182), 1)
            cv2.putText(panel, table_display_name(table_name), (x - 28, y - 28), cv2.FONT_HERSHEY_SIMPLEX, 0.34, (210, 210, 220), 1, cv2.LINE_AA)
        for item in self.object_memory.values():
            x, y = world_to_px(np.asarray(item.get("xy", [0.0, 0.0]), dtype=np.float64))
            cv2.circle(panel, (x, y), 5, (72, 190, 255), -1)
            cv2.putText(panel, str(item.get("label", "obj")), (x + 7, y - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.34, (235, 235, 235), 1, cv2.LINE_AA)
        robot_xy = np.asarray(self.data.qpos[:2], dtype=np.float64)
        robot_yaw = yaw_from_quat(np.asarray(self.data.qpos[3:7], dtype=np.float64))
        rx, ry = world_to_px(robot_xy)
        tip = (
            int(round(rx + 15 * np.cos(robot_yaw))),
            int(round(ry - 15 * np.sin(robot_yaw))),
        )
        cv2.circle(panel, (rx, ry), 6, (90, 255, 120), -1)
        cv2.line(panel, (rx, ry), tip, (90, 255, 120), 2)
        return panel

    def _build_status_panel(self, active_camera: str, mode: str, width: int = 280) -> np.ndarray:
        lines = [
            f"mode: {mode}",
            f"active: {active_camera}",
            f"detector: {self.detector}",
            f"sensor: {self.sensor_profile}",
            "cmd=(%.2f, %.2f, %.2f)" % (
                float(self.current_command[0]),
                float(self.current_command[1]),
                float(self.current_command[2]),
            ),
            "base=(%.2f, %.2f) yaw=%.2f" % (
                float(self.data.qpos[0]),
                float(self.data.qpos[1]),
                float(yaw_from_quat(np.asarray(self.data.qpos[3:7], dtype=np.float64))),
            ),
            f"t={float(self.data.time):.1f}s",
            "seen: " + (", ".join(self.seen_labels[:8]) if self.seen_labels else "-"),
        ]
        h = 28 + 24 * len(lines)
        panel = np.full((h, width, 3), 24, dtype=np.uint8)
        cv2.rectangle(panel, (0, 0), (width - 1, h - 1), (56, 56, 56), 1)
        for idx, line in enumerate(lines):
            cv2.putText(panel, line, (12, 24 + idx * 22), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (235, 235, 235), 1, cv2.LINE_AA)
        return panel

    def _annotate(self, camera_name: str, rgb: np.ndarray) -> np.ndarray:
        frame = np.ascontiguousarray(rgb[:, :, ::-1])
        detections = self._detect_boxes(camera_name, rgb)
        for detection in detections:
            detection["camera_name"] = camera_name
        self.last_detections_by_camera[camera_name] = detections
        self._remember_seen_labels(detections)
        palette = [
            (48, 96, 255),
            (40, 210, 110),
            (255, 196, 60),
            (215, 95, 255),
            (100, 220, 255),
            (255, 140, 140),
        ]
        for idx, detection in enumerate(detections):
            x1, y1, x2, y2 = [int(v) for v in detection["xyxy"]]
            color = palette[idx % len(palette)]
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            label_text = self._label_text(detection)
            label_scale = float(np.clip(min(frame.shape[1] / 900.0, frame.shape[0] / 700.0) * 0.72, 0.32, 0.50))
            cv2.putText(
                frame,
                label_text,
                (x1, max(18, y1 - 6)),
                cv2.FONT_HERSHEY_SIMPLEX,
                label_scale,
                (0, 0, 0),
                2,
                cv2.LINE_AA,
            )
            cv2.putText(
                frame,
                label_text,
                (x1, max(18, y1 - 6)),
                cv2.FONT_HERSHEY_SIMPLEX,
                label_scale,
                color,
                1,
                cv2.LINE_AA,
            )
        base_xy = np.asarray(self.data.qpos[:2], dtype=np.float64)
        base_yaw = yaw_from_quat(np.asarray(self.data.qpos[3:7], dtype=np.float64))
        caption = self._caption_text(detections)
        seen_line = "seen=" + (", ".join(self.seen_labels[:6]) if self.seen_labels else "-")
        self._draw_text(
            frame,
            [
                camera_name,
                f"det={self.detector} motion={self.motion} dets={len(detections)}",
                caption,
                "cmd=(%.2f, %.2f, %.2f) base=(%.2f, %.2f)"
                % (
                    float(self.current_command[0]),
                    float(self.current_command[1]),
                    float(self.current_command[2]),
                    float(base_xy[0]),
                    float(base_xy[1]),
                ),
                "yaw=%.2f t=%.1f" % (float(base_yaw), float(self.data.time)),
                seen_line,
            ],
        )
        return frame

    def _camera_names_for_mode(self, mode: str) -> List[str]:
        mode = str(mode).strip().lower()
        if mode == "head":
            return [self.head_camera]
        if mode == "hand":
            return [self.hand_camera]
        if mode == "both":
            out: List[str] = []
            for name in (self.head_camera, self.hand_camera):
                if name and name not in out:
                    out.append(name)
            return out
        if mode == "auto":
            active = self._select_auto_camera()
            alternate = self.hand_camera if active == self.head_camera else self.head_camera
            return [active, alternate]
        if mode == "wall":
            ordered = [
                self.head_camera,
                "robot_head_front",
                self.stereo_left_camera,
                self.stereo_right_camera,
                self.hand_camera,
                self.left_hand_camera,
                self.rear_camera,
            ]
            out = []
            for name in ordered:
                if name and self._camera_exists(name) and name not in out:
                    out.append(name)
            return out
        raise ValueError(f"Unsupported camera mode: {mode}")

    def _compose_single_camera_panel(self, camera_name: str, include_aux: bool) -> np.ndarray:
        sensor_rgb = self._apply_sensor_profile(self._render_rgb(camera_name))
        main = self._annotate(camera_name, sensor_rgb)
        panels = [main]
        if include_aux:
            aux_panels: List[np.ndarray] = []
            if "depth" in self.aux_streams:
                aux_panels.append(self._colorize_depth(camera_name))
            if "seg" in self.aux_streams:
                aux_panels.append(self._colorize_segmentation_rgb(camera_name))
            if aux_panels:
                thumb_h = max(80, main.shape[0] // 3)
                resized = [
                    cv2.resize(panel, (int(round(panel.shape[1] * thumb_h / panel.shape[0])), thumb_h), interpolation=cv2.INTER_AREA)
                    for panel in aux_panels
                ]
                panels.append(stack_h(resized, gap=6, bg=14))
        return stack_v(panels, gap=6, bg=14)

    def _write_record(self, frame: np.ndarray, active_camera: str, mode: str) -> None:
        if not self.record_dir:
            return
        self._frame_index += 1
        if (self._frame_index - 1) % self.record_every_n != 0:
            return
        os.makedirs(self.record_dir, exist_ok=True)
        frame_bgr = np.ascontiguousarray(frame)
        if self.record_video:
            if self._video_writer is None:
                video_path = os.path.join(self.record_dir, "camera_demo.mp4")
                fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                self._video_writer = cv2.VideoWriter(video_path, fourcc, 10.0, (frame_bgr.shape[1], frame_bgr.shape[0]))
            if self._video_writer is not None:
                self._video_writer.write(frame_bgr)
        if self.save_frames:
            frame_path = os.path.join(self.record_dir, f"frame_{self._frame_index:05d}.png")
            cv2.imwrite(frame_path, frame_bgr)
        if self.record_json:
            event = {
                "frame": self._frame_index,
                "time": float(self.data.time),
                "mode": mode,
                "active_camera": active_camera,
                "base_xy": [float(self.data.qpos[0]), float(self.data.qpos[1])],
                "yaw": float(yaw_from_quat(np.asarray(self.data.qpos[3:7], dtype=np.float64))),
                "command": [float(v) for v in self.current_command],
                "seen_labels": list(self.seen_labels),
                "detections": self.last_detections_by_camera,
                "memory": list(self.object_memory.values()),
            }
            self._record_events.append(event)
            json_path = os.path.join(self.record_dir, "camera_demo.jsonl")
            with open(json_path, "a", encoding="utf-8") as fh:
                fh.write(json.dumps(event, ensure_ascii=True) + "\n")

    def _compose_camera_frame(self, mode: str, scale: float) -> np.ndarray:
        camera_names = self._camera_names_for_mode(mode)
        if not camera_names:
            raise RuntimeError("No camera panels selected.")

        active_camera = camera_names[0]
        include_aux = bool(self.aux_streams)
        camera_panels = [self._compose_single_camera_panel(name, include_aux=(include_aux and idx == 0)) for idx, name in enumerate(camera_names)]

        if mode == "wall":
            main_stack = tile_grid(camera_panels, cols=3, gap=8, bg=12)
        elif mode == "auto":
            focus = camera_panels[0]
            others = [cv2.resize(panel, (max(1, panel.shape[1] // 2), max(1, panel.shape[0] // 2)), interpolation=cv2.INTER_AREA) for panel in camera_panels[1:]]
            main_stack = focus if not others else stack_v([focus, stack_h(others, gap=6, bg=12)], gap=6, bg=12)
        elif len(camera_panels) == 1:
            main_stack = camera_panels[0]
        else:
            main_stack = stack_h(camera_panels, gap=8, bg=12)

        sidebar = stack_v(
            [
                self._build_status_panel(active_camera=active_camera, mode=mode),
                self._build_minimap_panel(width=280, height=max(220, main_stack.shape[0] - 180)),
            ],
            gap=8,
            bg=12,
        )
        canvas = stack_h([main_stack, sidebar], gap=10, bg=12)

        scale = float(max(0.10, min(3.0, scale)))
        if abs(scale - 1.0) > 1e-6:
            canvas = cv2.resize(
                canvas,
                (
                    max(1, int(round(canvas.shape[1] * scale))),
                    max(1, int(round(canvas.shape[0] * scale))),
                ),
                interpolation=cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR,
            )
        self._write_record(canvas, active_camera=active_camera, mode=mode)
        return canvas

    def _set_viewer_camera(self, viewer, camera_name: str) -> None:
        if not camera_name:
            return
        cam_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_CAMERA, camera_name)
        if cam_id < 0:
            print(f"[WARN] Unknown viewer camera: {camera_name}")
            print("[INFO] Available cameras:", ", ".join(self.camera_names()))
            return
        viewer.cam.type = mujoco.mjtCamera.mjCAMERA_FIXED
        viewer.cam.fixedcamid = int(cam_id)

    def _step_once(self) -> None:
        self.current_command = self._active_command()
        self.runner.policy_step(
            float(self.current_command[0]),
            float(self.current_command[1]),
            float(self.current_command[2]),
        )
        mujoco.mj_step(self.model, self.data)

    def run(
        self,
        camera_mode: str,
        viewer_camera: str,
        window_name: str,
        window_scale: float,
        with_viewer: bool,
        window_fps: float,
        sim_steps_per_frame: int,
        seconds: float,
    ) -> None:
        refresh_hz = float(max(1.0, window_fps))
        refresh_interval = 1.0 / refresh_hz
        sim_steps_per_frame = int(max(1, sim_steps_per_frame))
        last_present = time.time()

        def update_window(force: bool = False) -> bool:
            nonlocal last_present
            now = time.time()
            if (not force) and (now - last_present) < refresh_interval:
                return True
            frame = self._compose_camera_frame(camera_mode, window_scale)
            cv2.imshow(window_name, frame)
            key = int(cv2.waitKey(1) & 0xFF)
            last_present = now
            if key in (27, ord("q"), ord("Q")):
                return False
            try:
                if cv2.getWindowProperty(window_name, cv2.WND_PROP_VISIBLE) < 1.0:
                    return False
            except Exception:
                pass
            return True

        cv2.namedWindow(window_name, cv2.WINDOW_AUTOSIZE)
        try:
            if with_viewer:
                with mujoco.viewer.launch_passive(self.model, self.data) as viewer:
                    self._set_viewer_camera(viewer, viewer_camera)
                    if not update_window(force=True):
                        return
                    while viewer.is_running():
                        for _ in range(sim_steps_per_frame):
                            self._step_once()
                        if not update_window(force=False):
                            break
                        viewer.sync()
            else:
                t_end = float(self.data.time + max(0.01, seconds))
                if not update_window(force=True):
                    return
                while self.data.time < t_end:
                    for _ in range(sim_steps_per_frame):
                        self._step_once()
                    if not update_window(force=False):
                        break
        finally:
            self.close()


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Minimal camera-only tester for mounted G1 robot cameras.")
    p.add_argument("--scene", default=DEFAULT_SCENE)
    p.add_argument("--onnx", default=DEFAULT_ONNX)
    p.add_argument("--ref-scene", default=REFERENCE_SCENE)
    p.add_argument("--list-cameras", action="store_true", help="Print MuJoCo camera names from the scene and exit.")
    p.add_argument("--head-camera", default="robot_head_pick_zoom")
    p.add_argument("--hand-camera", default="robot_right_hand_pick_zoom")
    p.add_argument("--left-hand-camera", default="robot_left_hand_pick_zoom")
    p.add_argument("--rear-camera", default="robot_head_rear")
    p.add_argument("--stereo-left-camera", default="robot_head_stereo_left")
    p.add_argument("--stereo-right-camera", default="robot_head_stereo_right")
    p.add_argument("--camera-mode", default="head", choices=["head", "hand", "both", "wall", "auto"])
    p.add_argument("--viewer-camera", default="overview", help="Optional MuJoCo fixed camera for the 3D viewer.")
    p.add_argument("--headless", action="store_true", help="Run without the MuJoCo 3D viewer. Camera window still opens.")
    p.add_argument("--seconds", type=float, default=30.0, help="Used only with --headless.")
    p.add_argument("--render-height", type=int, default=360)
    p.add_argument("--render-width", type=int, default=480)
    p.add_argument("--window-name", default="Robot Camera Test")
    p.add_argument("--window-scale", type=float, default=1.0)
    p.add_argument("--window-fps", type=float, default=6.0)
    p.add_argument("--sim-steps-per-frame", type=int, default=96, help="Advance this many MuJoCo steps before each displayed frame.")
    p.add_argument("--detector", default="scene", choices=["none", "scene", "yolo"])
    p.add_argument("--yolo-model", default="yolov8n.pt")
    p.add_argument("--yolo-device", default="cpu")
    p.add_argument("--yolo-conf", type=float, default=0.25)
    p.add_argument("--yolo-imgsz", type=int, default=416)
    p.add_argument(
        "--target-classes",
        default="",
        help="Optional comma-separated filter. Applies to both scene and YOLO detectors.",
    )
    p.add_argument("--max-detections", type=int, default=6)
    p.add_argument("--motion", default="patrol", choices=["fixed", "patrol", "tour"])
    p.add_argument("--vx", type=float, default=0.25)
    p.add_argument("--vy", type=float, default=0.0)
    p.add_argument("--wz", type=float, default=0.0)
    p.add_argument("--sensor-profile", default="clean", choices=["clean", "realistic", "harsh"])
    p.add_argument("--blur-sigma", type=float, default=0.0)
    p.add_argument("--noise-std", type=float, default=0.0)
    p.add_argument("--gamma", type=float, default=1.0)
    p.add_argument("--vignette-strength", type=float, default=0.0)
    p.add_argument("--jpeg-quality", type=int, default=100)
    p.add_argument(
        "--aux-streams",
        default="depth,seg",
        help="Optional comma-separated helper panels: depth, seg",
    )
    p.add_argument("--record-dir", default="", help="Optional output folder for video/json/frame capture.")
    p.add_argument("--record-video", action="store_true")
    p.add_argument("--record-json", action="store_true")
    p.add_argument("--save-frames", action="store_true")
    p.add_argument("--record-every-n", type=int, default=1)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    if not os.path.exists(args.scene):
        raise FileNotFoundError(f"Scene not found: {args.scene}")
    if args.list_cameras:
        print("[INFO] Available cameras:", ", ".join(list_camera_names(args.scene)))
        return
    if not os.path.exists(args.onnx):
        raise FileNotFoundError(f"ONNX not found: {args.onnx}")
    if not os.path.exists(args.ref_scene):
        raise FileNotFoundError(f"Reference scene not found: {args.ref_scene}")

    viewer = RobotCameraViewer(
        scene_path=args.scene,
        onnx_path=args.onnx,
        ref_scene_path=args.ref_scene,
        head_camera=args.head_camera,
        hand_camera=args.hand_camera,
        left_hand_camera=args.left_hand_camera,
        rear_camera=args.rear_camera,
        stereo_left_camera=args.stereo_left_camera,
        stereo_right_camera=args.stereo_right_camera,
        render_height=args.render_height,
        render_width=args.render_width,
        detector=args.detector,
        yolo_model=args.yolo_model,
        yolo_device=args.yolo_device,
        yolo_conf=args.yolo_conf,
        yolo_imgsz=args.yolo_imgsz,
        target_classes=args.target_classes,
        max_detections=args.max_detections,
        motion=args.motion,
        vx=args.vx,
        vy=args.vy,
        wz=args.wz,
        sensor_profile=args.sensor_profile,
        blur_sigma=args.blur_sigma,
        noise_std=args.noise_std,
        gamma=args.gamma,
        vignette_strength=args.vignette_strength,
        jpeg_quality=args.jpeg_quality,
        aux_streams=args.aux_streams,
        record_dir=args.record_dir,
        record_video=args.record_video,
        record_json=args.record_json,
        save_frames=args.save_frames,
        record_every_n=args.record_every_n,
    )
    print("[INFO] head_camera:", args.head_camera)
    print("[INFO] hand_camera:", args.hand_camera)
    print("[INFO] left_hand_camera:", args.left_hand_camera)
    print("[INFO] rear_camera:", args.rear_camera)
    print("[INFO] detector:", args.detector)
    print("[INFO] motion:", args.motion)
    print("[INFO] sensor_profile:", args.sensor_profile)
    print("[INFO] aux_streams:", args.aux_streams)
    viewer.run(
        camera_mode=args.camera_mode,
        viewer_camera=args.viewer_camera,
        window_name=args.window_name,
        window_scale=args.window_scale,
        with_viewer=not args.headless,
        window_fps=args.window_fps,
        sim_steps_per_frame=args.sim_steps_per_frame,
        seconds=args.seconds,
    )


if __name__ == "__main__":
    main()
