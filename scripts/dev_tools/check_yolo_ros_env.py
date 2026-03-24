import importlib.util
import os
from pathlib import Path


ROOT_DIR = Path(__file__).resolve().parents[1]
YOLO_REPO = Path(os.environ.get("YOLO_ROS_REPO", str(ROOT_DIR / "third_party" / "yolo_ros")))


def has_module(name: str) -> bool:
    return importlib.util.find_spec(name) is not None


def main() -> None:
    print("=== YOLO ROS Environment Check ===")
    print("repo:", ROOT_DIR)
    print("yolo_ros_repo:", YOLO_REPO)
    print("rclpy:", has_module("rclpy"))
    print("sensor_msgs:", has_module("sensor_msgs"))
    print("yolo_msgs:", has_module("yolo_msgs"))
    print("cv_bridge:", has_module("cv_bridge"))
    print("ultralytics:", has_module("ultralytics"))
    print("yolo_repo_exists:", YOLO_REPO.exists())
    print()
    print("Head launch:")
    print("ros2 launch yolo_bringup yolo.launch.py namespace:=mujoco_head input_image_topic:=/mujoco/head/image_raw input_depth_topic:=/mujoco/head/depth/image_raw input_depth_info_topic:=/mujoco/head/camera_info use_tracking:=False use_3d:=True target_frame:=robot_head_down depth_image_units_divisor:=1 use_debug:=False device:=cpu")
    print()
    print("Hand launch:")
    print("ros2 launch yolo_bringup yolo.launch.py namespace:=mujoco_hand input_image_topic:=/mujoco/hand/image_raw input_depth_topic:=/mujoco/hand/depth/image_raw input_depth_info_topic:=/mujoco/hand/camera_info use_tracking:=False use_3d:=True target_frame:=robot_right_hand_pick depth_image_units_divisor:=1 use_debug:=False device:=cpu")
    print()
    print("MuJoCo demo:")
    print("python demo_pick_table_object.py --object can --vision-backend yolo_ros --vision-target-classes can,bottle --camera overview")


if __name__ == "__main__":
    main()
