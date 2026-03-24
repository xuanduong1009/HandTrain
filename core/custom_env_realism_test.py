import argparse
import json
import math
import os
import sys
from typing import Dict, Iterable, List, Set, Tuple

import mujoco
import numpy as np

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.dirname(SCRIPT_DIR)
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from core.play_g1_aero_pretrained import AeroPretrainedRunner, DEFAULT_ONNX, REFERENCE_SCENE

DEFAULT_SCENE = os.path.join(ROOT_DIR, "assets", "scene_aero_pretrained_custom.xml")


def yaw_to_quat(yaw: float) -> np.ndarray:
    h = 0.5 * yaw
    return np.array([math.cos(h), 0.0, 0.0, math.sin(h)], dtype=np.float64)


def quat_tilt_deg(qwxyz: np.ndarray) -> float:
    w, x, y, z = [float(v) for v in qwxyz]
    # World up (z axis) projected from body frame quaternion.
    up_z = 1.0 - 2.0 * (x * x + y * y)
    up_z = max(-1.0, min(1.0, up_z))
    return math.degrees(math.acos(up_z))


def build_children(model: mujoco.MjModel) -> Dict[int, List[int]]:
    children: Dict[int, List[int]] = {i: [] for i in range(model.nbody)}
    for b in range(1, model.nbody):
        p = int(model.body_parentid[b])
        if p >= 0:
            children[p].append(b)
    return children


def subtree_bodies(children: Dict[int, List[int]], root: int) -> Set[int]:
    out = set()
    stack = [root]
    while stack:
        b = stack.pop()
        if b in out:
            continue
        out.add(b)
        stack.extend(children.get(b, []))
    return out


def geoms_for_bodies(model: mujoco.MjModel, body_ids: Iterable[int]) -> Set[int]:
    bset = set(int(b) for b in body_ids)
    out = set()
    for gid in range(model.ngeom):
        if int(model.geom_bodyid[gid]) in bset:
            out.add(gid)
    return out


def contact_count_between(data: mujoco.MjData, a: Set[int], b: Set[int]) -> int:
    cnt = 0
    for i in range(data.ncon):
        c = data.contact[i]
        g1 = int(c.geom1)
        g2 = int(c.geom2)
        if (g1 in a and g2 in b) or (g1 in b and g2 in a):
            cnt += 1
    return cnt


def geom_ids_by_name_prefix(model: mujoco.MjModel, prefixes: Tuple[str, ...]) -> Set[int]:
    out = set()
    for gid in range(model.ngeom):
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, gid) or ""
        if any(name.startswith(p) for p in prefixes):
            out.add(gid)
    return out


def find_body_id(model: mujoco.MjModel, name: str) -> int:
    bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name)
    return int(bid)


def set_robot_base_pose(runner: AeroPretrainedRunner, x: float, y: float, z: float, yaw: float) -> None:
    runner.reset()
    runner.data.qpos[0:3] = np.array([x, y, z], dtype=np.float64)
    runner.data.qpos[3:7] = yaw_to_quat(yaw)
    runner.data.qvel[:] = 0.0
    mujoco.mj_forward(runner.model, runner.data)


def run_steps(runner: AeroPretrainedRunner, vx: float, vy: float, wz: float, duration: float) -> Dict[str, float]:
    t_end = runner.data.time + float(duration)
    min_z = float("inf")
    max_tilt = 0.0
    while runner.data.time < t_end:
        runner.policy_step(vx, vy, wz)
        mujoco.mj_step(runner.model, runner.data)
        min_z = min(min_z, float(runner.data.qpos[2]))
        max_tilt = max(max_tilt, quat_tilt_deg(runner.data.qpos[3:7]))
    return {"min_base_z": min_z, "max_tilt_deg": max_tilt, "time": float(runner.data.time)}


def enable_environment_contacts(
    model: mujoco.MjModel,
    robot_contact_geoms: Set[int],
    furniture_geoms: Set[int],
    object_geoms: Set[int],
    floor_geom: int,
) -> None:
    # Define collision groups to avoid self-collisions and improve stability.
    robot_contype = 1
    furniture_contype = 2
    object_contype = 4
    floor_contype = 8

    # Define affinities: with which groups should each group collide?
    robot_conaffinity = furniture_contype | object_contype | floor_contype
    furniture_conaffinity = robot_contype | object_contype
    object_conaffinity = robot_contype | furniture_contype | floor_contype
    floor_conaffinity = robot_contype | object_contype

    # Assign contype and conaffinity to the geoms in each group.
    for gid in robot_contact_geoms:
        model.geom_contype[gid] = robot_contype
        model.geom_conaffinity[gid] = robot_conaffinity
    for gid in furniture_geoms:
        model.geom_contype[gid] = furniture_contype
        model.geom_conaffinity[gid] = furniture_conaffinity
    for gid in object_geoms:
        model.geom_contype[gid] = object_contype
        model.geom_conaffinity[gid] = object_conaffinity
    model.geom_contype[floor_geom] = floor_contype
    model.geom_conaffinity[floor_geom] = floor_conaffinity

    object_geom_set = set(int(gid) for gid in object_geoms)
    furniture_geom_set = set(int(gid) for gid in furniture_geoms)
    robot_geom_set = set(int(gid) for gid in robot_contact_geoms)
    floor_geom = int(floor_geom)
    pad_geom_names = {
        "l_if_tip",
        "l_mf_tip",
        "l_rf_tip",
        "l_pf_tip",
        "l_th_tip",
        "r_if_tip",
        "r_mf_tip",
        "r_rf_tip",
        "r_pf_tip",
        "r_th_tip",
        "l_palm_collision_6",
        "l_palm_collision_7",
        "l_palm_collision_8",
        "l_palm_collision_9",
        "r_palm_collision_6",
        "r_palm_collision_7",
        "r_palm_collision_8",
        "r_palm_collision_9",
    }

    def tighten_solref(gid: int, timeconst: float, dampratio: float = 1.0) -> None:
        current_time = float(model.geom_solref[gid, 0])
        model.geom_solref[gid, 0] = float(timeconst if current_time <= 0.0 else min(current_time, timeconst))
        model.geom_solref[gid, 1] = max(float(model.geom_solref[gid, 1]), float(dampratio))

    def harden_solimp(gid: int, imp0: float, imp1: float, imp2: float) -> None:
        model.geom_solimp[gid, 0] = max(float(model.geom_solimp[gid, 0]), float(imp0))
        model.geom_solimp[gid, 1] = max(float(model.geom_solimp[gid, 1]), float(imp1))
        current_imp2 = float(model.geom_solimp[gid, 2])
        model.geom_solimp[gid, 2] = float(imp2 if current_imp2 <= 0.0 else min(current_imp2, float(imp2)))

    # Apply contact properties by geom role instead of softening everything equally.
    target = robot_geom_set | furniture_geom_set | object_geom_set | {floor_geom}
    for gid in target:
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, gid) or ""
        is_pad = name in pad_geom_names
        is_object = gid in object_geom_set
        is_floor = gid == floor_geom
        is_furniture = gid in furniture_geom_set

        if is_pad:
            model.geom_condim[gid] = max(int(model.geom_condim[gid]), 4)
            model.geom_margin[gid] = max(float(model.geom_margin[gid]), 0.0010)
            model.geom_gap[gid] = max(float(model.geom_gap[gid]), 0.00015)
            model.geom_friction[gid, 0] = max(float(model.geom_friction[gid, 0]), 1.35)
            model.geom_friction[gid, 1] = max(float(model.geom_friction[gid, 1]), 0.03)
            model.geom_friction[gid, 2] = max(float(model.geom_friction[gid, 2]), 0.004)
            tighten_solref(gid, timeconst=0.0035, dampratio=1.0)
            harden_solimp(gid, imp0=0.97, imp1=0.996, imp2=0.0007)
        elif is_object:
            model.geom_condim[gid] = max(int(model.geom_condim[gid]), 4)
            model.geom_margin[gid] = max(float(model.geom_margin[gid]), 0.0012)
            model.geom_gap[gid] = max(float(model.geom_gap[gid]), 0.0002)
            model.geom_friction[gid, 0] = max(float(model.geom_friction[gid, 0]), 1.2)
            model.geom_friction[gid, 1] = max(float(model.geom_friction[gid, 1]), 0.03)
            model.geom_friction[gid, 2] = max(float(model.geom_friction[gid, 2]), 0.003)
            tighten_solref(gid, timeconst=0.0045, dampratio=1.0)
            harden_solimp(gid, imp0=0.96, imp1=0.995, imp2=0.0008)
        elif gid in robot_geom_set:
            model.geom_condim[gid] = max(int(model.geom_condim[gid]), 3)
            model.geom_margin[gid] = max(float(model.geom_margin[gid]), 0.0012)
            model.geom_gap[gid] = max(float(model.geom_gap[gid]), 0.0002)
            if "foot" in name:
                model.geom_friction[gid, 0] = max(float(model.geom_friction[gid, 0]), 1.05)
                model.geom_friction[gid, 1] = max(float(model.geom_friction[gid, 1]), 0.02)
                model.geom_friction[gid, 2] = max(float(model.geom_friction[gid, 2]), 0.002)
            else:
                model.geom_friction[gid, 0] = max(float(model.geom_friction[gid, 0]), 0.70)
                model.geom_friction[gid, 1] = max(float(model.geom_friction[gid, 1]), 0.02)
                model.geom_friction[gid, 2] = max(float(model.geom_friction[gid, 2]), 0.002)
            tighten_solref(gid, timeconst=0.0050, dampratio=1.0)
            harden_solimp(gid, imp0=0.96, imp1=0.995, imp2=0.0009)
        elif is_floor or is_furniture:
            if is_floor:
                model.geom_condim[gid] = max(int(model.geom_condim[gid]), 4)
                model.geom_friction[gid, 0] = max(float(model.geom_friction[gid, 0]), 1.0)
                model.geom_friction[gid, 1] = max(float(model.geom_friction[gid, 1]), 0.02)
                model.geom_friction[gid, 2] = max(float(model.geom_friction[gid, 2]), 0.002)
            else:
                model.geom_condim[gid] = max(int(model.geom_condim[gid]), 3)
                model.geom_friction[gid, 0] = max(float(model.geom_friction[gid, 0]), 0.8)
                model.geom_friction[gid, 1] = max(float(model.geom_friction[gid, 1]), 0.01)
                model.geom_friction[gid, 2] = max(float(model.geom_friction[gid, 2]), 0.001)
            model.geom_margin[gid] = max(float(model.geom_margin[gid]), 0.0015)
            model.geom_gap[gid] = max(float(model.geom_gap[gid]), 0.0002)
            tighten_solref(gid, timeconst=0.006, dampratio=1.0)
            harden_solimp(gid, imp0=0.96, imp1=0.995, imp2=0.0010)

    # Global solver hardening for contact-heavy scenes (table/chair interactions).
    model.opt.iterations = max(int(model.opt.iterations), 120)
    model.opt.ls_iterations = max(int(model.opt.ls_iterations), 60)
    if hasattr(model.opt, "tolerance"):
        model.opt.tolerance = min(float(model.opt.tolerance), 1e-10)
    if hasattr(model.opt, "impratio"):
        model.opt.impratio = max(float(model.opt.impratio), 10.0)
    if hasattr(model.opt, "noslip_iterations"):
        model.opt.noslip_iterations = max(int(model.opt.noslip_iterations), 6)
    if hasattr(model.opt, "noslip_tolerance"):
        model.opt.noslip_tolerance = min(float(model.opt.noslip_tolerance), 1e-8)
    if hasattr(model.opt, "ccd_iterations"):
        model.opt.ccd_iterations = max(int(model.opt.ccd_iterations), 120)
    if hasattr(model.opt, "ccd_tolerance"):
        model.opt.ccd_tolerance = min(float(model.opt.ccd_tolerance), 1e-8)


def build_sets(model: mujoco.MjModel) -> Dict[str, Set[int]]:
    children = build_children(model)

    pelvis_id = find_body_id(model, "pelvis")
    robot_bodies = subtree_bodies(children, pelvis_id)
    robot_geoms_all = geoms_for_bodies(model, robot_bodies)

    # Keep only collision-like geoms for interaction checks.
    robot_contact_geoms: Set[int] = set()
    for gid in robot_geoms_all:
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, gid) or ""
        if "_collision" in name or name.endswith("_tip") or "foot" in name:
            robot_contact_geoms.add(gid)

    floor_geom = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "floor")
    if floor_geom < 0:
        raise RuntimeError("Could not find geom named 'floor'.")

    furniture_prefixes = ("table1_", "table2_", "chair1_", "chair2_", "wall_")
    furniture_geoms = set()
    for gid in geom_ids_by_name_prefix(model, furniture_prefixes):
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, gid) or ""
        if name.endswith("_approach_shield") or name.endswith("_edge_shield"):
            continue
        furniture_geoms.add(int(gid))

    object_body_names = ("can", "milk", "bread", "lemon")
    object_body_ids = [find_body_id(model, n) for n in object_body_names]
    object_geoms = geoms_for_bodies(model, object_body_ids)

    return {
        "robot_contact_geoms": robot_contact_geoms,
        "robot_geoms_all": robot_geoms_all,
        "furniture_geoms": furniture_geoms,
        "object_geoms": object_geoms,
        "floor_geom": {int(floor_geom)},
    }


def main() -> None:
    p = argparse.ArgumentParser(description="Custom realism test for Aero-hand G1 environment.")
    p.add_argument("--scene", default=DEFAULT_SCENE)
    p.add_argument("--onnx", default=DEFAULT_ONNX)
    p.add_argument("--ref-scene", default=REFERENCE_SCENE)
    p.add_argument("--seconds", type=float, default=10.0)
    p.add_argument("--enable-env-contacts", action="store_true", help="Enable broad-phase contacts for furniture/objects.")
    p.add_argument("--json", action="store_true", help="Print final summary as JSON.")
    args = p.parse_args()

    runner = AeroPretrainedRunner(
        scene_path=args.scene,
        onnx_path=args.onnx,
        ref_scene_path=args.ref_scene,
        action_scale=0.5,
        ctrl_dt=0.02,
        hand_wave=True,
    )
    runner.reset()

    sets = build_sets(runner.model)
    robot_contact = sets["robot_contact_geoms"]
    furniture = sets["furniture_geoms"]
    objects = sets["object_geoms"]
    floor = sets["floor_geom"]

    if args.enable_env_contacts:
        enable_environment_contacts(
            runner.model,
            robot_contact_geoms=robot_contact,
            furniture_geoms=furniture,
            object_geoms=objects,
            floor_geom=list(floor)[0],
        )
        mujoco.mj_forward(runner.model, runner.data)

    # 1) Base locomotion health check.
    runner.reset()
    walk_metrics = run_steps(runner, vx=0.35, vy=0.0, wz=0.0, duration=args.seconds)
    locomotion_ok = walk_metrics["min_base_z"] > 0.45 and walk_metrics["max_tilt_deg"] < 65.0

    # 2) Collision counts while walking.
    floor_contacts = 0
    furniture_contacts = 0
    object_contacts = 0
    t_end = runner.data.time + args.seconds
    while runner.data.time < t_end:
        runner.policy_step(0.35, 0.0, 0.0)
        mujoco.mj_step(runner.model, runner.data)
        floor_contacts += contact_count_between(runner.data, robot_contact, floor)
        furniture_contacts += contact_count_between(runner.data, robot_contact, furniture)
        object_contacts += contact_count_between(runner.data, robot_contact, objects)

    # 3) Directed furniture probes.
    probes = [
        ("table1", (-1.1, -1.5, 0.755, 0.0), (0.55, 0.0, 0.0), 4.0, "table1_"),
        ("table2", (-1.1, 1.5, 0.755, 0.0), (0.55, 0.0, 0.0), 4.0, "table2_"),
    ]
    probe_results = {}
    for name, start, cmd, dur, target_prefix in probes:
        target_geoms = geom_ids_by_name_prefix(runner.model, (target_prefix,))
        set_robot_base_pose(runner, *start)
        hits = 0
        t_probe_end = runner.data.time + dur
        while runner.data.time < t_probe_end:
            runner.policy_step(*cmd)
            mujoco.mj_step(runner.model, runner.data)
            hits += contact_count_between(runner.data, robot_contact, target_geoms)
        probe_results[name] = {"contact_hits": int(hits), "pass": bool(hits > 0)}

    # 4) Chair forced-push probes (more reliable than policy-path probes).
    chair_probe_results = {}
    pelvis_id = find_body_id(runner.model, "pelvis")
    for cname, cy, cprefix in [("chair1", -1.5, "chair1_"), ("chair2", 1.5, "chair2_")]:
        target_geoms = geom_ids_by_name_prefix(runner.model, (cprefix,))
        if not args.enable_env_contacts:
            chair_probe_results[cname] = {
                "contact_hits": 0,
                "pass": False,
                "note": "requires --enable-env-contacts",
            }
            continue

        # Start from the left side and push torso toward the chair.
        set_robot_base_pose(runner, -1.9, cy, 0.755, 0.0)
        runner.data.ctrl[:] = runner.default_ctrl
        hits = 0
        for _ in range(int(4.0 / runner.model.opt.timestep)):
            runner.data.xfrc_applied[pelvis_id, 0] = 120.0
            mujoco.mj_step(runner.model, runner.data)
            hits += contact_count_between(runner.data, robot_contact, target_geoms)
        runner.data.xfrc_applied[pelvis_id, :] = 0.0
        chair_probe_results[cname] = {
            "contact_hits": int(hits),
            "pass": bool(hits > 0),
            "note": "forced-push probe",
        }

    # 5) Object nudge check (physics responsiveness).
    object_bodies = {}
    for body_name in ("can", "milk", "bread", "lemon"):
        bid = find_body_id(runner.model, body_name)
        object_bodies[body_name] = bid
    object_nudge = {}
    for name, bid in object_bodies.items():
        runner.reset()
        pos0 = runner.data.xpos[bid].copy()
        # Gentle nudge for 0.1s: enough to test responsiveness without launching objects.
        for _ in range(int(0.1 / runner.model.opt.timestep)):
            runner.data.xfrc_applied[bid, 0] = 2.0
            runner.policy_step(0.0, 0.0, 0.0)
            mujoco.mj_step(runner.model, runner.data)
        runner.data.xfrc_applied[bid, :] = 0.0
        for _ in range(int(1.0 / runner.model.opt.timestep)):
            runner.policy_step(0.0, 0.0, 0.0)
            mujoco.mj_step(runner.model, runner.data)
        pos1 = runner.data.xpos[bid].copy()
        disp = float(np.linalg.norm(pos1[:2] - pos0[:2]))
        # "Realistic enough" gate: should move a bit, but not explode unrealistically far.
        object_nudge[name] = {"xy_displacement": disp, "pass": bool(0.002 < disp < 1.0)}

    summary = {
        "scene": args.scene,
        "env_contacts_enabled": bool(args.enable_env_contacts),
        "locomotion": {
            "pass": bool(locomotion_ok),
            **walk_metrics,
        },
        "collision_counts_during_walk": {
            "robot_floor": int(floor_contacts),
            "robot_furniture": int(furniture_contacts),
            "robot_objects": int(object_contacts),
        },
        "furniture_probes": probe_results,
        "chair_forced_probes": chair_probe_results,
        "object_nudge": object_nudge,
    }

    if args.json:
        print(json.dumps(summary, indent=2))
        return

    print("=== Custom Environment Realism Test ===")
    print("Scene:", summary["scene"])
    print("Env contacts enabled:", summary["env_contacts_enabled"])
    print(
        "Locomotion:",
        "PASS" if summary["locomotion"]["pass"] else "FAIL",
        "| min_base_z=%.3f max_tilt_deg=%.1f"
        % (summary["locomotion"]["min_base_z"], summary["locomotion"]["max_tilt_deg"]),
    )
    print(
        "Collision counts (walk):",
        summary["collision_counts_during_walk"],
    )
    print("Furniture probes:")
    for k, v in summary["furniture_probes"].items():
        print(" -", k, "PASS" if v["pass"] else "FAIL", "| contact_hits=", v["contact_hits"])
    print("Chair forced probes:")
    for k, v in summary["chair_forced_probes"].items():
        status = "PASS" if v["pass"] else "FAIL"
        note = v.get("note", "")
        print(" -", k, status, "| contact_hits=", v["contact_hits"], "|", note)
    print("Object nudge:")
    for k, v in summary["object_nudge"].items():
        print(" -", k, "PASS" if v["pass"] else "FAIL", "| xy_displacement=%.4f" % v["xy_displacement"])


if __name__ == "__main__":
    main()
