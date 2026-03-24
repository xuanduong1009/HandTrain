import argparse
import os
import time

import mujoco
import mujoco.viewer
import numpy as np
import onnxruntime as ort


SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.dirname(SCRIPT_DIR) # Go up from core/ to root
DEFAULT_SCENE = os.path.join(ROOT_DIR, "assets", "scene_aero_pretrained.xml")
DEFAULT_ONNX = os.path.join(ROOT_DIR, "onnx", "g1_policy_custom.onnx")
REFERENCE_SCENE = os.path.join(ROOT_DIR, "assets", "unitree_g1_playground", "scene_mjx.xml")


class AeroPretrainedRunner:
    def __init__(
        self,
        scene_path: str,
        onnx_path: str,
        ref_scene_path: str,
        action_scale: float = 0.5,
        ctrl_dt: float = 0.02,
        hand_wave: bool = True,
        hand_freq: float = 1.2,
        hand_strength: float = 0.65,
    ):
        self.model = mujoco.MjModel.from_xml_path(scene_path)
        self.data = mujoco.MjData(self.model)

        self.ref_model = mujoco.MjModel.from_xml_path(ref_scene_path)
        self.ref_default = np.array(self.ref_model.keyframe("knees_bent").qpos[7:], dtype=np.float32)
        if self.ref_default.size != 29:
            raise ValueError(f"Expected 29 default joints from reference, got {self.ref_default.size}")

        self.sess = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
        self.input_name = self.sess.get_inputs()[0].name
        self.output_name = self.sess.get_outputs()[0].name
        input_shape = self.sess.get_inputs()[0].shape
        self.obs_dim = int(input_shape[1]) if len(input_shape) > 1 and isinstance(input_shape[1], int) else 103

        self.action_scale = float(action_scale)
        self.ctrl_dt = float(ctrl_dt)
        self.n_substeps = max(1, int(round(self.ctrl_dt / float(self.model.opt.timestep))))
        self.hand_wave = bool(hand_wave)
        self.hand_freq = float(hand_freq)
        self.hand_strength = float(np.clip(hand_strength, 0.0, 1.0))

        self.phase = np.array([0.0, np.pi], dtype=np.float32)
        self.phase_dt = np.float32(2 * np.pi * 1.5 * self.ctrl_dt)
        self.last_action = np.zeros(29, dtype=np.float32)
        self.counter = 0

        self.body_joint_qadr = []
        self.body_joint_vadr = []
        self.hand_tendon_ids = []
        self._build_joint_map()
        self._build_hand_map()
        self.default_ctrl = self._build_default_ctrl()

    def _build_joint_map(self) -> None:
        if self.model.nu < 29:
            raise ValueError(f"Model has nu={self.model.nu}, expected >=29")
        for i in range(29):
            name_aero = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, i)
            name_ref = mujoco.mj_id2name(self.ref_model, mujoco.mjtObj.mjOBJ_ACTUATOR, i)
            if name_aero != name_ref:
                raise ValueError(f"Actuator mismatch at {i}: {name_aero} vs {name_ref}")
            jid = int(self.model.actuator_trnid[i, 0])
            self.body_joint_qadr.append(int(self.model.jnt_qposadr[jid]))
            self.body_joint_vadr.append(int(self.model.jnt_dofadr[jid]))

    def _build_default_ctrl(self) -> np.ndarray:
        ctrl = np.zeros(self.model.nu, dtype=np.float32)
        ctrl[:29] = self.ref_default
        for i in range(29, self.model.nu):
            lo, hi = self.model.actuator_ctrlrange[i]
            ctrl[i] = 0.5 * (lo + hi)
        return ctrl

    def _build_hand_map(self) -> None:
        # Use tendon actuators for finger open/close. Thumb abduction stays at neutral for stability.
        self.hand_tendon_ids = []
        for i in range(29, self.model.nu):
            name = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, i) or ""
            if name.endswith("_A_tendon"):
                self.hand_tendon_ids.append(i)

    def reset(self) -> None:
        mujoco.mj_resetData(self.model, self.data)

        # Reset floating base near reference pose.
        self.data.qpos[0:3] = np.array([0.0, 0.0, 0.755], dtype=np.float64)
        self.data.qpos[3:7] = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
        for i in range(29):
            self.data.qpos[self.body_joint_qadr[i]] = float(self.ref_default[i])
        self.data.qvel[:] = 0.0
        self.data.ctrl[:] = self.default_ctrl

        self.phase[:] = np.array([0.0, np.pi], dtype=np.float32)
        self.last_action[:] = 0.0
        self.counter = 0
        mujoco.mj_forward(self.model, self.data)

    @staticmethod
    def _safe_sensor(data: mujoco.MjData, name: str, size: int = 3) -> np.ndarray:
        try:
            return data.sensor(name).data.astype(np.float32)
        except Exception:
            return np.zeros(size, dtype=np.float32)

    def _build_obs(self, vx: float, vy: float, wz: float) -> np.ndarray:
        linvel = self._safe_sensor(self.data, "local_linvel_pelvis", 3)
        gyro = self._safe_sensor(self.data, "gyro_pelvis", 3)

        try:
            sid = self.model.site("imu_in_pelvis").id
            imu_xmat = self.data.site_xmat[sid].reshape(3, 3).astype(np.float32)
            gravity = (imu_xmat.T @ np.array([0.0, 0.0, -1.0], dtype=np.float32)).astype(np.float32)
        except Exception:
            gravity = np.zeros(3, dtype=np.float32)

        joint_angles = np.array([self.data.qpos[a] for a in self.body_joint_qadr], dtype=np.float32) - self.ref_default
        joint_vel = np.array([self.data.qvel[a] for a in self.body_joint_vadr], dtype=np.float32)
        phase_feat = np.concatenate([np.cos(self.phase), np.sin(self.phase)]).astype(np.float32)

        obs = np.hstack(
            [
                linvel,
                gyro,
                gravity,
                np.array([vx, vy, wz], dtype=np.float32),
                joint_angles,
                joint_vel,
                self.last_action,
                phase_feat,
            ]
        ).astype(np.float32)

        if obs.size > self.obs_dim:
            obs = obs[: self.obs_dim]
        elif obs.size < self.obs_dim:
            obs = np.pad(obs, (0, self.obs_dim - obs.size))
        return obs.astype(np.float32)

    def policy_step(self, vx: float, vy: float, wz: float) -> None:
        self.counter += 1
        if (self.counter % self.n_substeps) == 0:
            obs = self._build_obs(vx, vy, wz)
            pred = self.sess.run([self.output_name], {self.input_name: obs.reshape(1, -1)})[0][0].astype(np.float32)
            self.last_action = pred[:29].copy()
            self.phase = np.fmod(self.phase + self.phase_dt + np.pi, 2 * np.pi) - np.pi

        self.data.ctrl[:] = self.default_ctrl
        self.data.ctrl[:29] = self.last_action * self.action_scale + self.ref_default
        self._apply_hand_wave()

    def _apply_hand_wave(self) -> None:
        if not self.hand_wave or not self.hand_tendon_ids:
            return
        # 0..1 grip cycle for simultaneous close/open.
        close_ratio = 0.5 * (1.0 + np.sin(2.0 * np.pi * self.hand_freq * float(self.data.time)))
        for aid in self.hand_tendon_ids:
            lo, hi = self.model.actuator_ctrlrange[aid]
            neutral = self.default_ctrl[aid]
            target = lo + close_ratio * (hi - lo)
            # Interpolate from neutral to target to preserve walk stability.
            self.data.ctrl[aid] = neutral + self.hand_strength * (target - neutral)

    def run_headless(self, seconds: float, vx: float, vy: float, wz: float) -> None:
        t_end = float(seconds)
        while self.data.time < t_end:
            self.policy_step(vx, vy, wz)
            mujoco.mj_step(self.model, self.data)
        print(f"Headless done. t={self.data.time:.3f}, base={self.data.qpos[:3]}")

    def run_viewer(self, vx: float, vy: float, wz: float) -> None:
        with mujoco.viewer.launch_passive(self.model, self.data) as viewer:
            last = time.time()
            while viewer.is_running():
                self.policy_step(vx, vy, wz)
                mujoco.mj_step(self.model, self.data)
                now = time.time()
                dt_sim = self.model.opt.timestep
                dt_wall = now - last
                if dt_wall < dt_sim:
                    time.sleep(dt_sim - dt_wall)
                last = time.time()
                viewer.sync()


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run pretrained G1 ONNX on Aero-hand model with stable mapping.")
    p.add_argument("--scene", default=DEFAULT_SCENE)
    p.add_argument("--onnx", default=DEFAULT_ONNX)
    p.add_argument("--ref-scene", default=REFERENCE_SCENE)
    p.add_argument("--vx", type=float, default=0.35)
    p.add_argument("--vy", type=float, default=0.0)
    p.add_argument("--wz", type=float, default=0.0)
    p.add_argument("--action-scale", type=float, default=0.5)
    p.add_argument("--ctrl-dt", type=float, default=0.02)
    p.add_argument("--hand-wave", action="store_true", default=True)
    p.add_argument("--no-hand-wave", action="store_false", dest="hand_wave")
    p.add_argument("--hand-freq", type=float, default=1.2, help="Finger close/open frequency (Hz).")
    p.add_argument("--hand-strength", type=float, default=0.65, help="Finger motion intensity [0..1].")
    p.add_argument("--headless", action="store_true")
    p.add_argument("--seconds", type=float, default=6.0)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    if not os.path.exists(args.scene):
        raise FileNotFoundError(args.scene)
    if not os.path.exists(args.onnx):
        raise FileNotFoundError(args.onnx)
    if not os.path.exists(args.ref_scene):
        raise FileNotFoundError(args.ref_scene)

    runner = AeroPretrainedRunner(
        scene_path=args.scene,
        onnx_path=args.onnx,
        ref_scene_path=args.ref_scene,
        action_scale=args.action_scale,
        ctrl_dt=args.ctrl_dt,
        hand_wave=args.hand_wave,
        hand_freq=args.hand_freq,
        hand_strength=args.hand_strength,
    )
    runner.reset()

    print("Loaded scene:", args.scene)
    print("Loaded onnx:", args.onnx)
    print("model.nu:", runner.model.nu, "nq:", runner.model.nq, "obs_dim:", runner.obs_dim)
    print(
        "Body actuators (ONNX): 29 | hand wave:",
        runner.hand_wave,
        "| hand tendon actuators:",
        len(runner.hand_tendon_ids),
    )

    if args.headless:
        runner.run_headless(args.seconds, args.vx, args.vy, args.wz)
    else:
        runner.run_viewer(args.vx, args.vy, args.wz)


if __name__ == "__main__":
    main()
