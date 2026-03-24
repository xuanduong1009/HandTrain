# Camera-Only G1 Scan Workspace

This repository is a focused MuJoCo workspace for one task:

- run a pretrained G1 ONNX locomotion policy
- move the robot around a scan scene
- render cameras mounted on the robot
- inspect what those cameras see
- optionally overlay `scene` or `yolo` detections

It is not a grasping repo anymore. The camera runtime is the main product here.

## Main Runtime Path

```text
demo_scan_environment.py
-> core/test_robot_camera_viewer.py
-> core/play_g1_aero_pretrained.py
-> core/custom_env_realism_test.py
-> assets/scene_aero_pretrained_scan.xml
   -> assets/unitree_g1/g1_final_fixed.xml
   -> assets/custom_env_scan.xml
-> onnx/g1_policy_custom.onnx
```

## Quick Start

```powershell
cd C:\Users\ADMIN\Downloads\CustomEnvHand-2
$env:KMP_DUPLICATE_LIB_OK='TRUE'
python demo_scan_environment.py --camera-mode wall --motion tour --detector scene --sensor-profile realistic
```

## Common Commands

```powershell
python scripts\ensure_runtime_assets.py --device cpu
python demo_scan_environment.py --list-cameras
python demo_scan_environment.py --camera-mode auto --motion tour --detector scene
python demo_scan_environment.py --camera-mode both --motion patrol --detector scene --aux-streams depth,seg
python demo_scan_environment.py --motion patrol --detector yolo --yolo-model yolov8n.pt
```

## Safe To Delete

These are documentation or generated artifacts only:

- `outputs/`
- `docs/camera_code_walkthrough.ipynb`
- `docs/CAMERA_WORKSPACE_GUIDE.md`
- `docs/CAMERA_STATUS_REPORT_2026-03-24.md`

Do not delete these if you still want the camera demo to run:

- `demo_scan_environment.py`
- `core/test_robot_camera_viewer.py`
- `core/play_g1_aero_pretrained.py`
- `core/custom_env_realism_test.py`
- `assets/scene_aero_pretrained_scan.xml`
- `assets/custom_env_scan.xml`
- `assets/unitree_g1/g1_final_fixed.xml`
- `onnx/g1_policy_custom.onnx`

Optional but important:

- `yolov8n.pt`
  safe to delete only if you do not use `--detector yolo`

# HandTrain
