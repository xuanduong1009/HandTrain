import argparse
import time
from pathlib import Path

import mujoco
import mujoco.viewer


ROOT_DIR = Path(__file__).resolve().parent.parent
DEFAULT_SCENE = ROOT_DIR / "assets" / "scene_aero_pretrained_custom.xml"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Open the current custom lab scene without policy control.")
    parser.add_argument("--scene", type=Path, default=DEFAULT_SCENE)
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--seconds", type=float, default=3.0)
    parser.add_argument("--camera", default="", help="Start viewer from a named MuJoCo camera.")
    parser.add_argument("--list-cameras", action="store_true", help="Print available camera names.")
    return parser.parse_args()


def camera_names(model: mujoco.MjModel) -> list[str]:
    out: list[str] = []
    for cam_id in range(model.ncam):
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_CAMERA, cam_id)
        if name:
            out.append(name)
    return out


def set_viewer_camera(model: mujoco.MjModel, viewer, camera_name: str) -> None:
    if not camera_name:
        return
    cam_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, camera_name)
    if cam_id < 0:
        print(f"[WARN] Unknown camera: {camera_name}")
        print("[INFO] Available cameras:", ", ".join(camera_names(model)))
        return
    viewer.cam.type = mujoco.mjtCamera.mjCAMERA_FIXED
    viewer.cam.fixedcamid = int(cam_id)


def main() -> None:
    args = parse_args()
    scene_path = args.scene.resolve()
    print(f"Loading: {scene_path}")

    model = mujoco.MjModel.from_xml_path(str(scene_path))
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    if args.list_cameras:
        print("Available cameras:", ", ".join(camera_names(model)))
        return

    if args.headless:
        steps = max(1, int(args.seconds / model.opt.timestep))
        for _ in range(steps):
            mujoco.mj_step(model, data)
        print(f"Headless settle complete: {args.seconds:.2f}s")
        return

    with mujoco.viewer.launch_passive(model, data) as viewer:
        if args.camera:
            set_viewer_camera(model, viewer, args.camera)
        else:
            viewer.cam.azimuth = 200
            viewer.cam.elevation = -52
            viewer.cam.distance = 7.2
            viewer.cam.lookat[:] = [0.0, 0.0, 0.55]
        print("Viewer launched. Close window to exit.")
        while viewer.is_running():
            step_start = time.perf_counter()
            mujoco.mj_step(model, data)
            viewer.sync()
            elapsed = time.perf_counter() - step_start
            time.sleep(max(0.0, model.opt.timestep - elapsed))


if __name__ == "__main__":
    main()
