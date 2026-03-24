import argparse
import os
import time

import mujoco
import mujoco.viewer
import numpy as np
import onnxruntime as ort


SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.dirname(SCRIPT_DIR)
UNITREE_DIR = os.path.join(ROOT_DIR, "assets", "unitree_g1_playground")
ASSETS_DIR = os.path.join(UNITREE_DIR, "assets")
SCENE_PATH = os.path.join(UNITREE_DIR, "scene_mjx.xml")
ONNX_PATH = os.path.join(ROOT_DIR, "onnx", "g1_policy_custom.onnx")


def build_assets_map_bytes(assets_dir: str) -> dict:
    assets = {}
    for root, _, files in os.walk(assets_dir):
        for fn in files:
            full = os.path.join(root, fn)
            with open(full, "rb") as f:
                assets[fn] = f.read()
    return assets


def make_policy(model: mujoco.MjModel, onnx_path: str, vx: float, vy: float, wz: float):
    sess = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
    input_name = sess.get_inputs()[0].name
    output_name = sess.get_outputs()[0].name

    try:
        default_angles = np.array(model.keyframe("knees_bent").qpos[7:], dtype=np.float32)
    except Exception:
        default_angles = np.zeros(model.nu, dtype=np.float32)
    last_action = np.zeros_like(default_angles, dtype=np.float32)

    ctrl_dt = 0.02
    sim_dt = float(model.opt.timestep)
    n_substeps = max(1, int(round(ctrl_dt / sim_dt)))
    action_scale = 0.5

    phase = np.array([0.0, np.pi], dtype=np.float32)
    gait_freq = 1.5
    phase_dt = np.float32(2.0 * np.pi * gait_freq * ctrl_dt)
    command = np.array([vx, vy, wz], dtype=np.float32)

    def safe_sensor(data: mujoco.MjData, name: str, size: int = 3):
        try:
            return data.sensor(name).data.astype(np.float32)
        except Exception:
            return np.zeros(size, dtype=np.float32)

    def get_obs(data: mujoco.MjData):
        nonlocal last_action, phase
        linvel = safe_sensor(data, "local_linvel_pelvis", 3)
        gyro = safe_sensor(data, "gyro_pelvis", 3)

        try:
            imu_site_id = model.site("imu_in_pelvis").id
            imu_xmat = data.site_xmat[imu_site_id].reshape(3, 3).astype(np.float32)
            gravity = (imu_xmat.T @ np.array([0.0, 0.0, -1.0], dtype=np.float32)).astype(np.float32)
        except Exception:
            gravity = np.zeros(3, dtype=np.float32)

        joint_angles = data.qpos[7:].astype(np.float32) - default_angles
        joint_vel = data.qvel[6:].astype(np.float32)
        phase_feat = np.concatenate([np.cos(phase), np.sin(phase)]).astype(np.float32)

        obs = np.hstack(
            [
                linvel,
                gyro,
                gravity,
                command,
                joint_angles,
                joint_vel,
                last_action,
                phase_feat,
            ]
        ).astype(np.float32)
        return obs

    def control_step(data: mujoco.MjData):
        nonlocal last_action, phase
        obs = get_obs(data)
        pred = sess.run([output_name], {input_name: obs.reshape(1, -1)})[0][0].astype(np.float32)
        last_action = pred.copy()
        data.ctrl[:] = pred * action_scale + default_angles
        phase = np.fmod(phase + phase_dt + np.pi, 2.0 * np.pi) - np.pi
        return n_substeps

    return control_step


def reset_data(model: mujoco.MjModel, data: mujoco.MjData) -> None:
    try:
        mujoco.mj_resetDataKeyframe(model, data, 1)
    except Exception:
        try:
            mujoco.mj_resetDataKeyframe(model, data, 0)
        except Exception:
            mujoco.mj_resetData(model, data)


def run_headless(model: mujoco.MjModel, data: mujoco.MjData, policy, seconds: float) -> None:
    t_end = float(seconds)
    while data.time < t_end:
        nsub = policy(data)
        for _ in range(nsub):
            mujoco.mj_step(model, data)
    print(f"Headless done. t={data.time:.3f}, base_pos={data.qpos[:3]}")


def run_viewer(model: mujoco.MjModel, data: mujoco.MjData, policy) -> None:
    with mujoco.viewer.launch_passive(model, data) as viewer:
        try:
            cam_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, "track")
            if cam_id != -1:
                viewer.cam.type = mujoco.mjtCamera.mjCAMERA_FIXED
                viewer.cam.fixedcamid = cam_id
        except Exception:
            pass

        last = time.time()
        while viewer.is_running():
            nsub = policy(data)
            for _ in range(nsub):
                mujoco.mj_step(model, data)

            now = time.time()
            dt_sim = model.opt.timestep * nsub
            dt_wall = now - last
            if dt_wall < dt_sim:
                time.sleep(dt_sim - dt_wall)
            last = time.time()
            viewer.sync()


def main() -> None:
    p = argparse.ArgumentParser(description="Run pretrained G1 ONNX on copied MuJoCo Playground scene.")
    p.add_argument("--scene", default=SCENE_PATH)
    p.add_argument("--onnx", default=ONNX_PATH)
    p.add_argument("--vx", type=float, default=0.6)
    p.add_argument("--vy", type=float, default=0.0)
    p.add_argument("--wz", type=float, default=0.0)
    p.add_argument("--headless", action="store_true")
    p.add_argument("--seconds", type=float, default=3.0)
    args = p.parse_args()

    if not os.path.exists(args.scene):
        raise FileNotFoundError(f"Scene not found: {args.scene}")
    if not os.path.exists(args.onnx):
        raise FileNotFoundError(f"ONNX not found: {args.onnx}")
    if not os.path.isdir(ASSETS_DIR):
        raise FileNotFoundError(f"Assets dir not found: {ASSETS_DIR}")

    assets_map = build_assets_map_bytes(ASSETS_DIR)
    model = mujoco.MjModel.from_xml_path(args.scene, assets=assets_map)
    data = mujoco.MjData(model)
    reset_data(model, data)
    mujoco.mj_forward(model, data)

    policy = make_policy(model, args.onnx, args.vx, args.vy, args.wz)

    print("Loaded scene:", args.scene)
    print("Loaded onnx:", args.onnx)
    print("model.nu:", model.nu, "nq:", model.nq)

    if args.headless:
        run_headless(model, data, policy, args.seconds)
    else:
        run_viewer(model, data, policy)


if __name__ == "__main__":
    main()
