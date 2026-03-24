# Vision Grasp Training Implementation Brief

This document is the concrete training plan for this repo.
It assumes:

- base walking to the table already works
- the robot already has onboard cameras
- the learning target is only local tabletop manipulation near the table

This is intentionally scoped to:

`observe -> pregrasp align -> descend -> close -> lift -> hold`

It does not retrain global locomotion.

## 1. System Split

Keep the system split into two layers:

### Layer A: base approach

Keep existing base locomotion unchanged:

- `core/play_g1_aero_onnx.py`
- `core/play_g1_aero_pretrained.py`

Responsibility:

- move from spawn to a stable pre-manipulation pose in front of the table
- stop with a usable view and reachable arm workspace

Do not train this again at the first stage.

### Layer B: local grasp policy

Train only the local manipulation skill after the base has reached the table.

Responsibility:

- see object with onboard cameras
- align palm and fingers
- descend
- close hand
- lift and hold

## 2. Why This Scope

This scope matches the main lessons from the robomimic study:

- history-dependent imitation models work well on manipulation skills
- wrist camera matters a lot for can-style tasks
- rollout success is a better selector than validation loss alone
- offline RL is not the first thing to try for mixed human-style demos

For this repo, the main bottleneck is not walking.
It is local perception + hand shaping + contact timing.

## 3. Observation Design

Use a two-camera policy.

### Required observations

- `rgb_head`
  - camera: `robot_over_shoulder_right`
  - role: coarse tabletop context
- `rgb_wrist`
  - camera: `robot_right_hand_pick_zoom`
  - role: precise final alignment and closure timing
- `joint_pos_right_arm`
- `joint_vel_right_arm`
- `eef_pos_world`
- `eef_quat_world`
- `finger_qpos`
- `grasp_progress`
- `object_visible`

### Optional observations

- `depth_head`
- `depth_wrist`
- projected object mask or detection center
- local palm-frame object estimate

### What is canonical in this repo now

The canonical I/O schema is defined in:

- `models/grasp_local/policy_io.py`

Use that file as the source of truth for future training code.

## 4. Action Design

Do not start with raw torque prediction.

Start with structured end-effector actions:

- `delta_eef_pos` = 3
- `delta_eef_rot` = 3
- `grasp_progress_cmd` = 1

This action space is easier to learn and easier to bridge into the current runtime stack.

Only after baseline success should you consider splitting the hand command further into:

- thumb opposition
- thumb close
- index-middle close
- ring-pinky close

## 5. Dataset Boundary

Each trajectory should begin only after:

- the base is already parked in front of the table
- the object is already on the table
- the robot is in a stable pre-manipulation posture

This avoids wasting policy capacity on walking.

Each episode should cover:

1. observe
2. align
3. descend
4. close
5. lift
6. hold

## 6. Dataset Contents

At every timestep record:

- `obs/rgb_head`
- `obs/rgb_wrist`
- optional `obs/depth_head`
- optional `obs/depth_wrist`
- `obs/joint_pos_right_arm`
- `obs/joint_vel_right_arm`
- `obs/eef_pos_world`
- `obs/eef_quat_world`
- `obs/finger_qpos`
- `obs/grasp_progress`
- `obs/object_visible`
- `actions`
- `rewards` or `stage_progress`
- `dones`
- `success`
- `env_metadata`

Recommended metadata:

- object type
- object start pose
- table id
- camera names
- image size
- sim randomization seed

## 7. Dataset Scale

Start with:

- `50-80` clean local demos for proof of concept

Scale to:

- `150-300` demos for a robust single-object tabletop grasp policy

If simulation data generation becomes cheap, expand pose coverage with scripted variation or MimicGen-style augmentation.

## 8. Training Order

Use this order and do not skip ahead too early.

### Phase A: oracle low-dim sanity check

Purpose:

- verify environment reset
- verify action scaling
- verify success logic
- verify grasp horizon

Use privileged state only for this sanity check.

Do not deploy this.

### Phase B: visual BC-RNN baseline

First real baseline:

- observations: `rgb_head + rgb_wrist + proprio`
- actions: `delta_eef_pos + delta_eef_rot + grasp_progress_cmd`
- algorithm: `BC-RNN`

This is the safest first benchmark for the current repo.

### Phase C: BC-Transformer

Use only if BC-RNN is good but still misses longer temporal dependencies.

Typical reason to move up:

- close timing still drifts
- policy needs more context across the insert and wrap phases

### Phase D: ACT

Use if:

- dataset is relatively small
- behavior is contact-rich
- BC-RNN works but still looks jerky or closes too early

ACT is a strong next step for fine-grained manipulation.

### Phase E: Diffusion Policy

Use if:

- multiple valid grasp approaches exist
- you want stronger multimodal behavior
- you have compute budget

### Phase F: DP3

Use only if you actually expose depth or point-cloud-like information.

This is the best candidate once RGB-D is stable.

## 9. RL Fine-Tuning Rule

Do not start with RL.

Only move to RL fine-tuning after imitation can already:

- reach the correct side of the object reliably
- descend to a good contact zone
- close at the right time
- lift `5-10 cm`
- hold the object for multiple control steps

Practical trigger:

- imitation success above `60-70%` on randomized sim rollouts
- remaining failures are mostly slip / retention failures

If failures are still mostly:

- wrong target
- wrong pregrasp side
- wrong descend timing
- missing object visually

then the problem is still imitation / dataset / observation design, not RL.

## 10. File-By-File Implementation Plan

### Keep as-is

- `core/play_g1_aero_onnx.py`
- `core/play_g1_aero_pretrained.py`

These remain the upstream approach-to-table modules.

### Extend existing runtime

- `models/grasp_local/runtime.py`

Add:

- policy inference mode beside heuristic mode
- takeover condition after base reaches pre-manipulation pose
- action adapter from policy output to current EE / hand controller

Do not delete the heuristic controller yet.

### Add new modules

- `models/grasp_local/env_local_tabletop.py`
  - local manipulation environment wrapper
  - reset only to pre-manipulation states
- `models/grasp_local/obs_builder.py`
  - builds synchronized observation dict from cameras + proprio
- `models/grasp_local/action_adapter.py`
  - maps policy output to current controller commands
- `models/grasp_local/record_local_demos.py`
  - records demonstrations into a raw local dataset
- `models/grasp_local/export_robomimic_hdf5.py`
  - converts raw local dataset into robomimic HDF5
- `models/grasp_local/eval_rollouts.py`
  - runs rollout evaluation and success metrics
- `models/grasp_local/policy_runner.py`
  - loads trained checkpoint / ONNX and runs inference in runtime

### Add configs

- `configs/grasp/bc_rnn.json`
- `configs/grasp/bc_transformer.json`
- `configs/grasp/act.yaml`

### Add training entrypoints

- `scripts/train_grasp_bc_rnn.py`
- `scripts/train_grasp_bc_transformer.py`
- `scripts/train_grasp_act.py`
- `scripts/export_grasp_onnx.py`

## 11. Suggested Dataset Schema

Use a raw dataset layout first:

```text
datasets/local_grasp_raw/
  episode_000001/
    meta.json
    obs/
      rgb_head/
      rgb_wrist/
      depth_head/
      depth_wrist/
    proprio.npz
    actions.npz
    dones.npy
    success.json
```

Then export to robomimic-compatible HDF5:

```text
data/
  demo_000001/
    actions
    rewards
    dones
    obs/
      rgb_head
      rgb_wrist
      joint_pos_right_arm
      joint_vel_right_arm
      eef_pos_world
      eef_quat_world
      finger_qpos
      grasp_progress
      object_visible
    next_obs/
      ...
```

## 12. Evaluation Metrics

Use rollout metrics, not only loss.

Track at least:

- success rate
- first-contact correctness
- close timing correctness
- lift height achieved
- hold duration
- failure mode breakdown

Failure mode breakdown should include:

- missed object
- wrong-side pregrasp
- premature close
- palm touch but no wrap
- wrap but slip on lift

## 13. Minimum Command Set To Add

After implementing the training stack, these are the commands the repo should support:

```powershell
python models/grasp_local/record_local_demos.py --object can --episodes 50 --out datasets/local_grasp_raw/can_poc
```

```powershell
python models/grasp_local/export_robomimic_hdf5.py --src datasets/local_grasp_raw/can_poc --dst datasets/local_grasp_hdf5/can_poc.hdf5
```

```powershell
python scripts/train_grasp_bc_rnn.py --config configs/grasp/bc_rnn.json --dataset datasets/local_grasp_hdf5/can_poc.hdf5
```

```powershell
python scripts/train_grasp_act.py --config configs/grasp/act.yaml --dataset datasets/local_grasp_hdf5/can_poc.hdf5
```

```powershell
python models/grasp_local/eval_rollouts.py --checkpoint outputs/grasp_bc_rnn/best.pth --episodes 50
```

```powershell
python scripts/export_grasp_onnx.py --checkpoint outputs/grasp_act/best.pth --out onnx/grasp_local_act.onnx
```

## 14. Recommended Initial Hyperparameters

### BC-RNN

Start with:

- image size: `128 x 128` or `160 x 160` crops after raw capture
- raw capture: `640 x 480`
- sequence length: `10-20`
- batch size: `16-32`
- learning rate: `1e-4` to `3e-4`
- action horizon: `1`

### ACT

Start with:

- chunk length: `20-40`
- batch size according to GPU memory
- same observations as BC-RNN
- keep the exact same dataset and metrics for fair comparison

## 15. Data Collection Priority

Record these tasks first:

1. single can on one table
2. same can with wider pose randomization
3. milk / box object
4. mixed object training

Do not start with many object categories at once.

## 16. Source-Backed Decisions

These choices are backed by:

- robomimic study and docs
  - https://robomimic.github.io/study/
  - https://robomimic.github.io/docs/
- robomimic dataset workflow
  - HDF5 conversion and post-processing
  - dataset inspection and playback
- LeRobot policy guidance for ACT
  - https://huggingface.co/docs/lerobot
- Diffusion Policy project page
  - https://diffusion-policy.cs.columbia.edu/
- DP3 project page
  - https://3d-diffusion-policy.github.io/

## 17. Final Recommendation

For this repo, the shortest practical path is:

1. keep base walking unchanged
2. build a local-grasp dataset recorder
3. train `BC-RNN` first
4. train `ACT` on the same dataset second
5. use `Diffusion` or `DP3` only after the baseline works
6. use RL only after imitation is already competent

That is the correct path from:

`robot can walk to the table`

to:

`robot sees the object with onboard cameras and grasps it reliably`
