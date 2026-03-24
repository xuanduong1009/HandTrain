import argparse
import sys
import time
from pathlib import Path

import mujoco

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from core.custom_env_realism_test import build_sets, enable_environment_contacts


DEFAULT_SCENE = ROOT_DIR / "assets" / "scene_aero_pretrained_custom.xml"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Check MuJoCo contact stability and arena usage for a scene.")
    parser.add_argument("--model", type=Path, default=DEFAULT_SCENE)
    parser.add_argument("--seconds", type=float, default=10.0)
    parser.add_argument("--body", default="", help="Optional body name to report minimum Z for.")
    parser.add_argument("--enable-env-contacts", action="store_true", default=True)
    parser.add_argument("--disable-env-contacts", action="store_false", dest="enable_env_contacts")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    model_path = args.model.resolve()
    model = mujoco.MjModel.from_xml_path(str(model_path))
    data = mujoco.MjData(model)

    if args.enable_env_contacts:
        sets = build_sets(model)
        enable_environment_contacts(
            model,
            robot_contact_geoms=sets["robot_contact_geoms"],
            furniture_geoms=sets["furniture_geoms"],
            object_geoms=sets["object_geoms"],
            floor_geom=list(sets["floor_geom"])[0],
        )
        mujoco.mj_forward(model, data)

    body_id = -1
    if args.body:
        body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, args.body)
        if body_id < 0:
            raise KeyError(f"Unknown body: {args.body}")

    steps = max(1, int(args.seconds / float(model.opt.timestep)))
    peak_ncon = 0
    peak_arena = 0
    min_body_z = float("inf")
    start = time.perf_counter()

    for _ in range(steps):
        mujoco.mj_step(model, data)
        peak_ncon = max(peak_ncon, int(data.ncon))
        peak_arena = max(peak_arena, int(getattr(data, "maxuse_arena", 0)))
        if body_id >= 0:
            min_body_z = min(min_body_z, float(data.xpos[body_id][2]))

    elapsed = time.perf_counter() - start
    narena = int(getattr(model, "narena", 0))
    arena_ratio = (float(peak_arena) / float(narena)) if narena > 0 else 0.0

    print("=== Contact Stability Report ===")
    print("model:", model_path)
    print("simulated_seconds:", f"{args.seconds:.3f}")
    print("wall_time_seconds:", f"{elapsed:.3f}")
    print("timestep:", f"{model.opt.timestep:.6f}")
    print("peak_contacts:", peak_ncon)
    print("peak_arena_bytes:", peak_arena)
    print("arena_capacity_bytes:", narena)
    print("arena_ratio:", f"{arena_ratio:.3f}")
    if body_id >= 0:
        print("body:", args.body, "| min_z:", f"{min_body_z:.6f}")
    if arena_ratio > 0.8:
        print("WARN: arena usage is high; increase <size memory=.../> or reduce contact spam.")
    else:
        print("OK: arena headroom looks reasonable.")


if __name__ == "__main__":
    main()
