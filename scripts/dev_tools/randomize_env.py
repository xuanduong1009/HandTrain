import argparse
import time
from pathlib import Path

import mujoco
import mujoco.viewer
import numpy as np


ROOT_DIR = Path(__file__).resolve().parent.parent
DEFAULT_SCENE = ROOT_DIR / "assets" / "scene_aero_pretrained_custom.xml"
DEFAULT_TABLE_OBJECTS = {
    "table1": ("can", "milk", "bottle"),
    "table2": ("bread", "lemon", "cereal"),
}
MIN_SEPARATION = 0.14


def body_id(model: mujoco.MjModel, name: str) -> int:
    bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name)
    if bid < 0:
        raise KeyError(f"Body not found: {name}")
    return int(bid)


def geom_id(model: mujoco.MjModel, name: str) -> int:
    gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, name)
    if gid < 0:
        raise KeyError(f"Geom not found: {name}")
    return int(gid)


def free_joint_qadr(model: mujoco.MjModel, body_id_value: int) -> int:
    for j in range(model.njnt):
        if int(model.jnt_bodyid[j]) == body_id_value and int(model.jnt_type[j]) == int(mujoco.mjtJoint.mjJNT_FREE):
            return int(model.jnt_qposadr[j])
    raise RuntimeError(f"Free joint not found for body id {body_id_value}")


def free_joint_dadr(model: mujoco.MjModel, body_id_value: int) -> int:
    for j in range(model.njnt):
        if int(model.jnt_bodyid[j]) == body_id_value and int(model.jnt_type[j]) == int(mujoco.mjtJoint.mjJNT_FREE):
            return int(model.jnt_dofadr[j])
    raise RuntimeError(f"Free joint dof not found for body id {body_id_value}")


def existing_table_objects(model: mujoco.MjModel) -> dict[str, list[str]]:
    tables: dict[str, list[str]] = {}
    for table_name, names in DEFAULT_TABLE_OBJECTS.items():
        valid = []
        for name in names:
            if mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name) >= 0:
                valid.append(name)
        tables[table_name] = valid
    return tables


def table_spawn_ranges(model: mujoco.MjModel, data: mujoco.MjData, table_name: str) -> tuple[tuple[float, float], tuple[float, float]]:
    table_bid = body_id(model, table_name)
    table_xy = np.array(data.xpos[table_bid][:2], dtype=np.float64)
    half_x = 0.28
    half_y = 0.28
    return (
        (float(table_xy[0] - half_x), float(table_xy[0] + half_x)),
        (float(table_xy[1] - half_y), float(table_xy[1] + half_y)),
    )


def sample_no_overlap(
    n: int,
    x_range: tuple[float, float],
    y_range: tuple[float, float],
    min_sep: float,
    rng: np.random.Generator,
    max_tries: int = 400,
) -> list[tuple[float, float]]:
    placed: list[tuple[float, float]] = []
    for _ in range(n):
        for _ in range(max_tries):
            x = float(rng.uniform(*x_range))
            y = float(rng.uniform(*y_range))
            if all(np.hypot(x - px, y - py) >= min_sep for px, py in placed):
                placed.append((x, y))
                break
        else:
            raise RuntimeError("Could not place objects without overlap on the table.")
    return placed


def randomize_lab_env(
    scene_path: Path,
    *,
    randomize_fraction: float = 1.0,
    randomize_yaw: bool = True,
    seed: int | None = None,
    verbose: bool = True,
) -> tuple[mujoco.MjModel, mujoco.MjData]:
    rng = np.random.default_rng(seed)
    model = mujoco.MjModel.from_xml_path(str(scene_path.resolve()))
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)

    tables = existing_table_objects(model)
    if verbose:
        print(f"Loaded scene: {scene_path.resolve()}")
        print(f"RNG seed: {seed}")

    for table_name, object_names in tables.items():
        if not object_names:
            continue
        n_to_move = max(1, round(len(object_names) * float(np.clip(randomize_fraction, 0.0, 1.0))))
        chosen = rng.choice(object_names, size=n_to_move, replace=False).tolist()
        x_range, y_range = table_spawn_ranges(model, data, table_name)
        positions = sample_no_overlap(n_to_move, x_range, y_range, MIN_SEPARATION, rng)

        for object_name, (new_x, new_y) in zip(chosen, positions):
            bid = body_id(model, object_name)
            qadr = free_joint_qadr(model, bid)
            dadr = free_joint_dadr(model, bid)
            z = float(data.xpos[bid][2])
            data.qpos[qadr : qadr + 3] = np.array([new_x, new_y, z], dtype=np.float64)
            if randomize_yaw:
                yaw = float(rng.uniform(0.0, 2.0 * np.pi))
                half = 0.5 * yaw
                data.qpos[qadr + 3 : qadr + 7] = np.array([np.cos(half), 0.0, 0.0, np.sin(half)], dtype=np.float64)
            data.qvel[dadr : dadr + 6] = 0.0
            if verbose:
                print(f"[{table_name}] {object_name:8s} -> pos=({new_x:+.3f}, {new_y:+.3f}, {z:.3f})")

    mujoco.mj_forward(model, data)
    return model, data


def apply_knockoff(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    names: list[str],
    *,
    speed: float = 1.8,
    spin: float = 6.0,
    rng: np.random.Generator | None = None,
) -> None:
    if rng is None:
        rng = np.random.default_rng()

    for name in names:
        bid = body_id(model, name)
        dadr = free_joint_dadr(model, bid)
        angle = float(rng.uniform(0.0, 2.0 * np.pi))
        vx = speed * np.cos(angle)
        vy = speed * np.sin(angle)
        vz = float(rng.uniform(0.1, 0.35))
        data.qvel[dadr : dadr + 3] = [vx, vy, vz]
        data.qvel[dadr + 3 : dadr + 6] = rng.uniform(-spin, spin, 3)
        print(f"knockoff -> {name:8s} vel=({vx:+.2f}, {vy:+.2f}, {vz:.2f})")


def view_env(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    *,
    settle_steps: int = 400,
    knockoff_n: int = 0,
    knockoff_speed: float = 1.8,
    knockoff_seed: int | None = None,
) -> None:
    rng = np.random.default_rng(knockoff_seed)
    all_objects = [name for names in existing_table_objects(model).values() for name in names]

    with mujoco.viewer.launch_passive(model, data) as viewer:
        viewer.cam.azimuth = 200
        viewer.cam.elevation = -52
        viewer.cam.distance = 7.2
        viewer.cam.lookat[:] = [0.0, 0.0, 0.55]

        if knockoff_n > 0 and all_objects:
            targets = rng.choice(all_objects, size=min(knockoff_n, len(all_objects)), replace=False).tolist()
            print(f"Knocking off: {targets}")
            apply_knockoff(model, data, targets, speed=knockoff_speed, rng=rng)

        print(f"Viewer open - settling for {settle_steps} steps.")
        for _ in range(settle_steps):
            step_start = time.perf_counter()
            mujoco.mj_step(model, data)
            viewer.sync()
            elapsed = time.perf_counter() - step_start
            time.sleep(max(0.0, model.opt.timestep - elapsed))

        while viewer.is_running():
            step_start = time.perf_counter()
            mujoco.mj_step(model, data)
            viewer.sync()
            elapsed = time.perf_counter() - step_start
            time.sleep(max(0.0, model.opt.timestep - elapsed))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Randomize object placement on the current custom lab scene.")
    parser.add_argument("seed", nargs="?", type=int, default=None)
    parser.add_argument("--scene", type=Path, default=DEFAULT_SCENE)
    parser.add_argument("--fraction", type=float, default=1.0)
    parser.add_argument("--no-yaw", action="store_true")
    parser.add_argument("--viewer", action="store_true")
    parser.add_argument("--steps", type=int, default=400)
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--seconds", type=float, default=2.0)
    parser.add_argument("--knockoff", type=int, default=0)
    parser.add_argument("--knockoff-speed", type=float, default=1.8)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    model, data = randomize_lab_env(
        args.scene,
        randomize_fraction=args.fraction,
        randomize_yaw=not args.no_yaw,
        seed=args.seed,
        verbose=True,
    )

    if args.viewer and not args.headless:
        view_env(
            model,
            data,
            settle_steps=args.steps,
            knockoff_n=args.knockoff,
            knockoff_speed=args.knockoff_speed,
            knockoff_seed=args.seed,
        )
        return

    if args.knockoff > 0:
        rng = np.random.default_rng(args.seed)
        all_objects = [name for names in existing_table_objects(model).values() for name in names]
        targets = rng.choice(all_objects, size=min(args.knockoff, len(all_objects)), replace=False).tolist()
        apply_knockoff(model, data, targets, speed=args.knockoff_speed, rng=rng)

    steps = max(1, int(args.seconds / model.opt.timestep))
    for _ in range(steps):
        mujoco.mj_step(model, data)

    print("Final object positions:")
    for names in existing_table_objects(model).values():
        for name in names:
            bid = body_id(model, name)
            pos = np.array(data.xpos[bid], dtype=np.float64)
            print(f"  {name:8s}: [{pos[0]:+.3f}, {pos[1]:+.3f}, {pos[2]:.3f}]")


if __name__ == "__main__":
    main()
