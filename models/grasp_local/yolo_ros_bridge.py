from __future__ import annotations

import importlib
import threading
import time
from dataclasses import dataclass
from typing import List, Optional

import numpy as np


class YoloRosUnavailable(RuntimeError):
    pass


@dataclass
class YoloRosDetection:
    class_id: int
    class_name: str
    score: float
    center_x: float
    center_y: float
    size_x: float
    size_y: float
    stamp_sec: float


@dataclass
class YoloRosDetection3D:
    class_id: int
    class_name: str
    score: float
    center_x: float
    center_y: float
    center_z: float
    size_x: float
    size_y: float
    size_z: float
    frame_id: str
    stamp_sec: float


class YoloRosBridge:
    def __init__(
        self,
        node_name: str,
        image_topic: str,
        detections_topic: str,
        depth_topic: Optional[str] = None,
        camera_info_topic: Optional[str] = None,
        detections_3d_topic: Optional[str] = None,
        image_encoding: str = "bgr8",
    ) -> None:
        try:
            self._rclpy = importlib.import_module("rclpy")
            qos_mod = importlib.import_module("rclpy.qos")
            executors_mod = importlib.import_module("rclpy.executors")
            node_mod = importlib.import_module("rclpy.node")
            image_mod = importlib.import_module("sensor_msgs.msg")
            camera_info_mod = importlib.import_module("sensor_msgs.msg")
            yolo_mod = importlib.import_module("yolo_msgs.msg")
        except Exception as exc:
            raise YoloRosUnavailable(str(exc)) from exc

        self._Node = node_mod.Node
        self._Image = image_mod.Image
        self._CameraInfo = camera_info_mod.CameraInfo
        self._DetectionArray = yolo_mod.DetectionArray
        self._QoSProfile = qos_mod.QoSProfile
        self._Reliability = qos_mod.QoSReliabilityPolicy
        self._History = qos_mod.QoSHistoryPolicy
        self._Executor = executors_mod.SingleThreadedExecutor

        if not self._rclpy.ok():
            self._rclpy.init(args=None)

        qos = self._QoSProfile(
            history=self._History.KEEP_LAST,
            depth=1,
            reliability=self._Reliability.BEST_EFFORT,
        )

        self.node = self._Node(node_name)
        self.publisher = self.node.create_publisher(self._Image, image_topic, qos)
        self.depth_publisher = self.node.create_publisher(self._Image, depth_topic, qos) if depth_topic else None
        self.camera_info_publisher = (
            self.node.create_publisher(self._CameraInfo, camera_info_topic, qos) if camera_info_topic else None
        )
        self.subscription = self.node.create_subscription(
            self._DetectionArray,
            detections_topic,
            self._detections_cb,
            qos,
        )
        self.subscription_3d = (
            self.node.create_subscription(self._DetectionArray, detections_3d_topic, self._detections_3d_cb, qos)
            if detections_3d_topic
            else None
        )
        self.executor = self._Executor()
        self.executor.add_node(self.node)
        self.image_topic = str(image_topic)
        self.detections_topic = str(detections_topic)
        self.depth_topic = str(depth_topic or "")
        self.camera_info_topic = str(camera_info_topic or "")
        self.detections_3d_topic = str(detections_3d_topic or "")
        self.image_encoding = str(image_encoding)
        self._lock = threading.Lock()
        self._latest_detections: List[YoloRosDetection] = []
        self._latest_detections_3d: List[YoloRosDetection3D] = []
        self._latest_stamp_sec = -1.0
        self._latest_stamp_3d_sec = -1.0
        self._running = True
        self._spin_thread = threading.Thread(target=self._spin_loop, name=node_name, daemon=True)
        self._spin_thread.start()

    def _spin_loop(self) -> None:
        while self._running:
            try:
                self.executor.spin_once(timeout_sec=0.05)
            except Exception:
                time.sleep(0.05)

    def _detections_cb(self, msg) -> None:
        stamp_sec = 0.0
        if hasattr(msg, "header") and hasattr(msg.header, "stamp"):
            stamp_sec = float(msg.header.stamp.sec) + 1e-9 * float(msg.header.stamp.nanosec)
        detections: List[YoloRosDetection] = []
        for det in getattr(msg, "detections", []):
            bbox = getattr(det, "bbox", None)
            center = getattr(bbox, "center", None)
            center_pos = getattr(center, "position", None)
            size = getattr(bbox, "size", None)
            detections.append(
                YoloRosDetection(
                    class_id=int(getattr(det, "class_id", -1)),
                    class_name=str(getattr(det, "class_name", "")),
                    score=float(getattr(det, "score", 0.0)),
                    center_x=float(getattr(center_pos, "x", 0.0)),
                    center_y=float(getattr(center_pos, "y", 0.0)),
                    size_x=float(getattr(size, "x", 0.0)),
                    size_y=float(getattr(size, "y", 0.0)),
                    stamp_sec=stamp_sec,
                )
            )
        with self._lock:
            self._latest_detections = detections
            self._latest_stamp_sec = stamp_sec if stamp_sec > 0.0 else time.time()

    def _detections_3d_cb(self, msg) -> None:
        stamp_sec = 0.0
        if hasattr(msg, "header") and hasattr(msg.header, "stamp"):
            stamp_sec = float(msg.header.stamp.sec) + 1e-9 * float(msg.header.stamp.nanosec)
        detections: List[YoloRosDetection3D] = []
        for det in getattr(msg, "detections", []):
            bbox3d = getattr(det, "bbox3d", None)
            center = getattr(bbox3d, "center", None)
            center_pos = getattr(center, "position", None)
            size = getattr(bbox3d, "size", None)
            detections.append(
                YoloRosDetection3D(
                    class_id=int(getattr(det, "class_id", -1)),
                    class_name=str(getattr(det, "class_name", "")),
                    score=float(getattr(det, "score", 0.0)),
                    center_x=float(getattr(center_pos, "x", 0.0)),
                    center_y=float(getattr(center_pos, "y", 0.0)),
                    center_z=float(getattr(center_pos, "z", 0.0)),
                    size_x=float(getattr(size, "x", 0.0)),
                    size_y=float(getattr(size, "y", 0.0)),
                    size_z=float(getattr(size, "z", 0.0)),
                    frame_id=str(getattr(bbox3d, "frame_id", "")),
                    stamp_sec=stamp_sec,
                )
            )
        with self._lock:
            self._latest_detections_3d = detections
            self._latest_stamp_3d_sec = stamp_sec if stamp_sec > 0.0 else time.time()

    def publish_rgb(self, rgb: np.ndarray, frame_id: str = "camera") -> None:
        arr = np.asarray(rgb)
        if arr.ndim != 3 or arr.shape[2] != 3:
            raise ValueError("Expected HxWx3 image")
        if arr.dtype != np.uint8:
            arr = np.clip(arr, 0, 255).astype(np.uint8)
        if self.image_encoding == "bgr8":
            arr = np.ascontiguousarray(arr[:, :, ::-1])
        else:
            arr = np.ascontiguousarray(arr)

        msg = self._Image()
        msg.header.stamp = self.node.get_clock().now().to_msg()
        msg.header.frame_id = str(frame_id)
        msg.height = int(arr.shape[0])
        msg.width = int(arr.shape[1])
        msg.encoding = self.image_encoding
        msg.is_bigendian = False
        msg.step = int(arr.shape[1] * arr.shape[2])
        msg.data = arr.tobytes()
        self.publisher.publish(msg)

    def publish_depth(self, depth_m: np.ndarray, frame_id: str = "camera", encoding: str = "32FC1") -> None:
        if self.depth_publisher is None:
            return
        arr = np.asarray(depth_m)
        if arr.ndim != 2:
            raise ValueError("Expected HxW depth image")
        if encoding == "32FC1":
            arr = np.ascontiguousarray(arr.astype(np.float32, copy=False))
            step = int(arr.shape[1] * 4)
        elif encoding == "16UC1":
            arr = np.ascontiguousarray(np.clip(np.round(arr * 1000.0), 0, 65535).astype(np.uint16))
            step = int(arr.shape[1] * 2)
        else:
            raise ValueError(f"Unsupported depth encoding: {encoding}")

        msg = self._Image()
        msg.header.stamp = self.node.get_clock().now().to_msg()
        msg.header.frame_id = str(frame_id)
        msg.height = int(arr.shape[0])
        msg.width = int(arr.shape[1])
        msg.encoding = encoding
        msg.is_bigendian = False
        msg.step = step
        msg.data = arr.tobytes()
        self.depth_publisher.publish(msg)

    def publish_camera_info(
        self,
        width: int,
        height: int,
        fx: float,
        fy: float,
        cx: float,
        cy: float,
        frame_id: str = "camera",
    ) -> None:
        if self.camera_info_publisher is None:
            return
        msg = self._CameraInfo()
        msg.header.stamp = self.node.get_clock().now().to_msg()
        msg.header.frame_id = str(frame_id)
        msg.width = int(width)
        msg.height = int(height)
        msg.distortion_model = "plumb_bob"
        msg.d = [0.0, 0.0, 0.0, 0.0, 0.0]
        msg.k = [float(fx), 0.0, float(cx), 0.0, float(fy), float(cy), 0.0, 0.0, 1.0]
        msg.r = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]
        msg.p = [float(fx), 0.0, float(cx), 0.0, 0.0, float(fy), float(cy), 0.0, 0.0, 0.0, 1.0, 0.0]
        self.camera_info_publisher.publish(msg)

    def latest_detections(self, max_age_sec: float = 0.75) -> List[YoloRosDetection]:
        with self._lock:
            if self._latest_stamp_sec <= 0.0:
                return []
            if (time.time() - self._latest_stamp_sec) > float(max_age_sec):
                return []
            return list(self._latest_detections)

    def latest_detections_3d(self, max_age_sec: float = 0.75) -> List[YoloRosDetection3D]:
        with self._lock:
            if self._latest_stamp_3d_sec <= 0.0:
                return []
            if (time.time() - self._latest_stamp_3d_sec) > float(max_age_sec):
                return []
            return list(self._latest_detections_3d)

    def shutdown(self) -> None:
        if not self._running:
            return
        self._running = False
        try:
            self.executor.shutdown()
        except Exception:
            pass
        try:
            self.node.destroy_subscription(self.subscription)
        except Exception:
            pass
        if self.subscription_3d is not None:
            try:
                self.node.destroy_subscription(self.subscription_3d)
            except Exception:
                pass
        try:
            self.node.destroy_publisher(self.publisher)
        except Exception:
            pass
        if self.depth_publisher is not None:
            try:
                self.node.destroy_publisher(self.depth_publisher)
            except Exception:
                pass
        if self.camera_info_publisher is not None:
            try:
                self.node.destroy_publisher(self.camera_info_publisher)
            except Exception:
                pass
        try:
            self.node.destroy_node()
        except Exception:
            pass
