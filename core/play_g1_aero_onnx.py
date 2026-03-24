import argparse
import math
import os
import time

import mujoco
import mujoco.viewer
import numpy as np

try:
    import onnxruntime as ort
except ImportError as exc:
    raise SystemExit(
        "Missing dependency: onnxruntime. Install with `pip install onnxruntime` in this environment."
    ) from exc


SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.dirname(SCRIPT_DIR)
DEFAULT_XML_PATH = os.path.join(ROOT_DIR, "assets", "scene.xml")


def resolve_default_onnx() -> str:
    candidates = [
        os.path.join(ROOT_DIR, "onnx", "g1_policy_custom.onnx"),
        os.path.join(ROOT_DIR, "onnx", "g1_policy.onnx"),
        os.path.abspath(
            os.path.join(
                ROOT_DIR,
                "..",
                "mujoco_playground",
                "mujoco_playground",
                "experimental",
                "sim2sim",
                "onnx",
                "g1_policy.onnx",
            )
        ),
    ]
    for p in candidates:
        if os.path.exists(p):
            return p
    return candidates[0]


def safe_sensor(data: mujoco.MjData, name: str, size: int = 3) -> np.ndarray:
    try:
        return data.sensor(name).data.astype(np.float32)
    except Exception:
        return np.zeros(size, dtype=np.float32)


def load_default_qpos(model: mujoco.MjModel) -> np.ndarray:
    # Prefer the named reference pose; fallback to the first keyframe.
    qpos = None
    try:
        qpos = np.array(model.keyframe("knees_bent").qpos, dtype=np.float32)
    except Exception:
        pass
    if qpos is None and model.nkey > 0:
        qpos = np.array(model.key_qpos[0], dtype=np.float32)
    if qpos is None:
        return np.zeros(model.nu, dtype=np.float32)
    if qpos.size >= 7 + model.nu:
        return qpos[7 : 7 + model.nu].copy()
    return np.zeros(model.nu, dtype=np.float32)


class OnnxG1Controller:
    def __init__(
        self,
        model: mujoco.MjModel,
        onnx_path: str,
        ctrl_dt: float = 0.02,
        action_scale: float = 0.5,
    ):
        self.sess = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
        self.input_name = self.sess.get_inputs()[0].name
        self.output_name = self.sess.get_outputs()[0].name

        in_shape = self.sess.get_inputs()[0].shape
        out_shape = self.sess.get_outputs()[0].shape
        self.input_dim = in_shape[1] if len(in_shape) > 1 else None
        self.action_dim = out_shape[-1] if out_shape and isinstance(out_shape[-1], int) else model.nu
        self.action_dim = int(self.action_dim)

        if self.action_dim > model.nu:
            raise ValueError(
                f"ONNX action_dim={self.action_dim} exceeds model.nu={model.nu}. "
                "Use a matching ONNX policy."
            )

        self.default_ctrl = load_default_qpos(model)
        self.body_default = self.default_ctrl[: self.action_dim].copy()
        self.last_action = np.zeros(self.action_dim, dtype=np.float32)
        self.command = np.array([0.30, 0.0, 0.0], dtype=np.float32)
        self.action_scale = float(action_scale)

        sim_dt = float(model.opt.timestep)
        self.ctrl_dt = float(ctrl_dt)
        self.n_substeps = max(1, int(round(self.ctrl_dt / sim_dt)))
        self.counter = 0

        self.phase = np.array([0.0, np.pi], dtype=np.float32)
        gait_freq = 1.5
        self.phase_dt = np.float32(2.0 * np.pi * gait_freq * self.ctrl_dt)

    def _build_obs(self, model: mujoco.MjModel, data: mujoco.MjData) -> np.ndarray:
        linvel = safe_sensor(data, "local_linvel_pelvis", 3)
        gyro = safe_sensor(data, "gyro_pelvis", 3)

        try:
            imu_site_id = model.site("imu_in_pelvis").id
            imu_xmat = data.site_xmat[imu_site_id].reshape(3, 3).astype(np.float32)
            gravity = (imu_xmat.T @ np.array([0.0, 0.0, -1.0], dtype=np.float32)).astype(np.float32)
        except Exception:
            gravity = np.zeros(3, dtype=np.float32)

        n = self.action_dim
        if data.qpos.size >= 7 + n:
            joint_angles = data.qpos[7 : 7 + n].astype(np.float32) - self.body_default
        else:
            joint_angles = np.zeros(n, dtype=np.float32)
        if data.qvel.size >= 6 + n:
            joint_vel = data.qvel[6 : 6 + n].astype(np.float32)
        else:
            joint_vel = np.zeros(n, dtype=np.float32)

        phase_feat = np.concatenate([np.cos(self.phase), np.sin(self.phase)]).astype(np.float32)

        obs = np.hstack(
            [
                linvel,
                gyro,
                gravity,
                self.command,
                joint_angles,
                joint_vel,
                self.last_action,
                phase_feat,
            ]
        ).astype(np.float32)

        if isinstance(self.input_dim, int) and obs.size != self.input_dim:
            if obs.size > self.input_dim:
                obs = obs[: self.input_dim]
            else:
                pad = np.zeros(self.input_dim - obs.size, dtype=np.float32)
                obs = np.hstack([obs, pad]).astype(np.float32)
        return obs

    def step_control(self, model: mujoco.MjModel, data: mujoco.MjData, vx: float, vy: float, wz: float) -> None:
        self.command[:] = np.array([vx, vy, wz], dtype=np.float32)
        self.counter += 1

        if (self.counter % self.n_substeps) == 0:
            obs = self._build_obs(model, data)
            pred = self.sess.run([self.output_name], {self.input_name: obs.reshape(1, -1)})[0][0]
            pred = np.asarray(pred, dtype=np.float32).reshape(-1)
            if pred.size != self.action_dim:
                if pred.size > self.action_dim:
                    pred = pred[: self.action_dim]
                else:
                    pred = np.pad(pred, (0, self.action_dim - pred.size), mode="constant")
            self.last_action = pred
            self.phase = np.fmod(self.phase + self.phase_dt + np.pi, 2.0 * np.pi) - np.pi

        # Keep all controls at default first, then override locomotion controls from policy.
        data.ctrl[:] = self.default_ctrl
        data.ctrl[: self.action_dim] = self.last_action * self.action_scale + self.body_default


def reset_model_data(model: mujoco.MjModel, data: mujoco.MjData) -> None:
    if model.nkey > 0:
        mujoco.mj_resetDataKeyframe(model, data, 0)
    else:
        mujoco.mj_resetData(model, data)
    mujoco.mj_forward(model, data)


def run_headless(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    controller: OnnxG1Controller,
    seconds: float,
    vx: float,
    vy: float,
    wz: float,
) -> None:
    nsteps = int(max(1.0, seconds / model.opt.timestep))
    for _ in range(nsteps):
        controller.step_control(model, data, vx, vy, wz)
        mujoco.mj_step(model, data)
    print(f"Headless run finished. sim_time={data.time:.3f}s qpos0={data.qpos[0]:.4f}")


def run_viewer(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    controller: OnnxG1Controller,
    vx: float,
    vy: float,
    wz: float,
) -> None:
    with mujoco.viewer.launch_passive(model, data) as viewer:
        last_wall = time.time()
        while viewer.is_running():
            controller.step_control(model, data, vx, vy, wz)
            mujoco.mj_step(model, data)

            # Approximate real-time pacing.
            now = time.time()
            dt = now - last_wall
            target = model.opt.timestep
            if dt < target:
                time.sleep(target - dt)
            last_wall = time.time()
            viewer.sync()


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run ONNX policy on G1+hands XML scene.")
    p.add_argument("--xml", default=DEFAULT_XML_PATH, help="Path to MuJoCo XML.")
    p.add_argument("--onnx", default=resolve_default_onnx(), help="Path to ONNX policy model.")
    p.add_argument("--vx", type=float, default=0.30, help="Command forward speed.")
    p.add_argument("--vy", type=float, default=0.0, help="Command lateral speed.")
    p.add_argument("--wz", type=float, default=0.0, help="Command yaw rate.")
    p.add_argument("--ctrl-dt", type=float, default=0.02, help="Policy control dt.")
    p.add_argument("--action-scale", type=float, default=0.5, help="Scale for policy action.")
    p.add_argument("--seconds", type=float, default=5.0, help="Headless duration.")
    p.add_argument("--headless", action="store_true", help="Run without viewer.")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    if not os.path.exists(args.xml):
        raise FileNotFoundError(f"XML not found: {args.xml}")
    if not os.path.exists(args.onnx):
        raise FileNotFoundError(f"ONNX not found: {args.onnx}")

    model = mujoco.MjModel.from_xml_path(args.xml)
    data = mujoco.MjData(model)
    reset_model_data(model, data)

    controller = OnnxG1Controller(
        model=model,
        onnx_path=args.onnx,
        ctrl_dt=args.ctrl_dt,
        action_scale=args.action_scale,
    )

    print("Loaded XML:", args.xml)
    print("Loaded ONNX:", args.onnx)
    
    print("model.nu:", model.nu, "onnx_action_dim:", controller.action_dim, "onnx_input_dim:", controller.input_dim)
    print("Tip: this policy mainly controls first 29 body actuators; hand actuators are held at default.")

    if args.headless:
        run_headless(model, data, controller, args.seconds, args.vx, args.vy, args.wz)
    else:
        run_viewer(model, data, controller, args.vx, args.vy, args.wz)


if __name__ == "__main__":
    main()
