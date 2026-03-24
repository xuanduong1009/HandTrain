# Camera Status Report - 2026-03-24

## 1. Executive Summary

This report summarizes the current state of the camera-focused G1 MuJoCo workspace.

Bottom line:

- The repository has been refocused from local grasp experiments to a camera and perception workspace.
- The runtime now supports a stronger onboard camera rig, richer visualization, active scan motion, and capture/logging tools.
- The robot can walk the scan environment using the pretrained ONNX locomotion policy while rendering multiple mounted cameras in real time.
- The workspace now supports both stable simulator-based detection and learned RGB detection.

Current status in one sentence:

- The camera stack is now usable as a research/demo platform for onboard robot vision, multi-camera inspection, sensor realism experiments, and scan logging.

## 2. Project Objective

The current objective is:

1. Run the pretrained G1 locomotion policy inside MuJoCo.
2. Move the robot around a multi-table scan environment.
3. Render cameras attached directly to the robot model.
4. Study what those cameras see under different detector and sensor settings.
5. Record outputs for later analysis.

This branch is no longer centered on grasp policy learning.

## 3. Main Runtime Path

Main execution path:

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

Key files:

- `demo_scan_environment.py`
- `core/test_robot_camera_viewer.py`
- `core/play_g1_aero_pretrained.py`
- `assets/unitree_g1/g1_final_fixed.xml`
- `assets/custom_env_scan.xml`

## 4. Major Upgrades Completed

### 4.1. Camera Rig Expansion

The robot camera set was expanded beyond the original head and right-hand cameras.

Added cameras:

- `robot_head_stereo_left`
- `robot_head_stereo_right`
- `robot_head_rear`
- `robot_left_hand_pick`
- `robot_left_hand_pick_zoom`

Result:

- the runtime can now show richer onboard coverage
- wall mode can compare multiple mounted views at once

### 4.2. Stronger Camera Modes

The runtime previously focused on simple single-camera views.

It now supports:

- `head`
- `hand`
- `both`
- `wall`
- `auto`

Meaning:

- `wall` shows a multi-camera dashboard
- `auto` switches emphasis between head and hand view for inspection

### 4.3. Sensor Realism Controls

The camera renderer now supports controllable image degradation:

- blur
- RGB noise
- gamma shift
- vignette
- JPEG compression artifacts

Presets:

- `clean`
- `realistic`
- `harsh`

Purpose:

- study domain gap between clean simulator images and more realistic perception inputs

### 4.4. Motion Upgrade

Motion modes now include:

- `fixed`
- `patrol`
- `tour`

`tour` is the new inspection-oriented mode:

- moves the robot through table-facing waypoints
- pauses near inspection points
- works better for scan demos than a simple orbit

### 4.5. Perception And Memory Upgrade

Detection modes remain:

- `scene`
- `yolo`
- `none`

But the runtime now also keeps:

- seen-label memory
- body-to-label mapping
- table association for detected objects
- minimap-style memory panel in the UI

Meaning:

- the system does not only draw current-frame detections
- it also accumulates a small world-memory view during the scan

### 4.6. Logging And Capture Upgrade

The runtime now supports:

- MP4 recording
- JSONL event logging
- optional per-frame PNG export

This is useful for:

- demo generation
- offline review
- dataset-style inspection
- comparing detector behavior across runs

### 4.7. UI Upgrade

The OpenCV camera window is now more than a raw image.

It includes:

- wall/dashboard mode
- status panel
- object-memory minimap
- optional depth helper panel
- optional segmentation helper panel

## 5. Scene Upgrade

The scan room still uses four tables:

- south
- north
- east
- west

Additional objects were added so the scan is less sparse and multi-table inspection is more meaningful.

New distributed objects include extra variants on east, west, and south tables.

## 6. Current Capabilities

The current system can:

- run the pretrained ONNX walking policy
- render multiple cameras mounted on the robot
- compare multiple onboard views in one dashboard
- switch between clean and degraded sensor appearance
- run simulator-backed `scene` detection
- run RGB-based `yolo` detection
- track remembered objects in a minimap panel
- record video and structured logs

## 7. Verification Performed

The upgraded runtime was checked with:

- `python -m py_compile core\test_robot_camera_viewer.py demo_scan_environment.py`
- `python demo_scan_environment.py --help`
- `python demo_scan_environment.py --list-cameras`
- headless smoke run with:
  - `wall`
  - `tour`
  - `scene`
  - `realistic`
- headless smoke run with:
  - `auto`
  - `tour`
  - logging enabled
- headless smoke run with:
  - `yolo`

Observed result:

- the runtime starts correctly
- new cameras are visible in the camera list
- logging outputs are created
- the upgraded CLI is active

## 8. Current Limitations

The workspace is now strong for camera research, but some limits remain:

- `scene` detection is still simulator-ground-truth, not learned perception
- YOLO remains a generic model and may miss custom MuJoCo objects
- the runtime is still a scripted scan system, not a learned exploration policy
- realism effects are image-level approximations, not a full physical sensor model

## 9. Recommended Demo Commands

### Maximum camera demo

```powershell
python demo_scan_environment.py --camera-mode wall --motion tour --detector scene --sensor-profile realistic --record-dir outputs\max_demo --record-video --record-json
```

### Active camera handoff demo

```powershell
python demo_scan_environment.py --camera-mode auto --motion tour --detector scene
```

### Multi-panel helper view

```powershell
python demo_scan_environment.py --camera-mode both --motion patrol --detector scene --aux-streams depth,seg
```

### YOLO stress test

```powershell
python demo_scan_environment.py --camera-mode head --motion fixed --vx 0.18 --detector yolo --sensor-profile harsh
```

## 10. Conclusion

The project has successfully transitioned into a camera-centered MuJoCo workspace.

The important outcome is not just that the robot can show a camera feed, but that the workspace now supports:

- richer onboard camera placement
- multi-view inspection
- perception comparison
- sensor realism experiments
- object-memory visualization
- logging for later analysis

This makes the branch suitable for further work on:

- multi-camera fusion
- depth/segmentation research
- learned perception comparison
- visual inspection and scan demonstrations
