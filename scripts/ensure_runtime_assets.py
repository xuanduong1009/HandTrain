from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("OMP_NUM_THREADS", "1")

ROOT = Path(__file__).resolve().parents[1]
YOLO_PATH = ROOT / "yolov8n.pt"
STRONG_DIR = ROOT / "outputs" / "grasp_ppo" / "camera_grasp_strong"
STRONG_LATEST = STRONG_DIR / "latest.pt"
STRONG_BEST = STRONG_DIR / "best_eval.pt"
STRONG_CONFIG = ROOT / "configs" / "grasp" / "ppo_camera_grasp_strong.json"


def ensure_yolo_model() -> None:
    if YOLO_PATH.exists():
        print(f"[OK] YOLO model present: {YOLO_PATH}")
        return
    from ultralytics import YOLO

    old_cwd = Path.cwd()
    try:
        os.chdir(ROOT)
        model = YOLO("yolov8n.pt")
        ckpt_path = Path(getattr(model, "ckpt_path", "yolov8n.pt")).resolve()
        if not YOLO_PATH.exists() and ckpt_path.exists() and ckpt_path != YOLO_PATH:
            shutil.copy2(ckpt_path, YOLO_PATH)
    finally:
        os.chdir(old_cwd)
    if not YOLO_PATH.exists():
        raise FileNotFoundError(f"Failed to materialize yolov8n.pt under {ROOT}")
    print(f"[OK] YOLO model ready: {YOLO_PATH}")


def ensure_strong_checkpoint(device: str, updates: int) -> None:
    STRONG_DIR.mkdir(parents=True, exist_ok=True)
    if STRONG_LATEST.exists():
        if not STRONG_BEST.exists():
            shutil.copy2(STRONG_LATEST, STRONG_BEST)
        print(f"[OK] Strong checkpoint present: {STRONG_LATEST}")
        return
    cmd = [
        sys.executable,
        "scripts/train_local_grasp_ppo.py",
        "--config",
        str(STRONG_CONFIG),
        "--output-dir",
        str(STRONG_DIR),
        "--device",
        str(device),
        "--updates",
        str(max(1, int(updates))),
    ]
    print("[RUN]", " ".join(cmd))
    subprocess.run(cmd, cwd=str(ROOT), check=True)
    if STRONG_LATEST.exists() and not STRONG_BEST.exists():
        shutil.copy2(STRONG_LATEST, STRONG_BEST)
    if not STRONG_LATEST.exists():
        raise FileNotFoundError(f"Failed to create bootstrap checkpoint at {STRONG_LATEST}")
    print(f"[OK] Strong checkpoint ready: {STRONG_LATEST}")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Ensure local runtime assets exist for camera and grasp demos.")
    p.add_argument("--skip-yolo", action="store_true")
    p.add_argument("--skip-strong-checkpoint", action="store_true")
    p.add_argument("--device", default="cpu", help="Device used only when bootstrapping the strong checkpoint.")
    p.add_argument("--bootstrap-updates", type=int, default=1, help="Train this many PPO updates when no strong checkpoint exists.")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    if not args.skip_yolo:
        ensure_yolo_model()
    if not args.skip_strong_checkpoint:
        ensure_strong_checkpoint(device=args.device, updates=args.bootstrap_updates)
    print("[DONE] Runtime assets are ready.")


if __name__ == "__main__":
    main()
