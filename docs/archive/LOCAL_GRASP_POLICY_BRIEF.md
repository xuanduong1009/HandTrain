# Local Grasp Policy Brief

This repo already has:

- base locomotion from ONNX in `core/play_g1_aero_onnx.py` and `core/play_g1_aero_pretrained.py`
- a heuristic local grasp controller in `models/grasp_local/runtime.py`
- onboard simulated cameras in the MuJoCo scene

The next step is not to train a monolithic policy from spawn to grasp.
The correct scope is a local tabletop manipulation policy that starts after the base has already reached a stable table-view pose.

## Skill Horizon

Train only this short-horizon skill:

`observe -> pregrasp align -> descend -> close -> lift -> hold`

Navigation to the table remains a separate upstream module.

## Recommended Observation Design

Primary policy inputs:

- `rgb_head`: coarse tabletop context from `robot_over_shoulder_right`
- `rgb_wrist`: precise alignment from `robot_right_hand_pick_zoom`
- optional `depth_head`
- optional `depth_wrist`
- `joint_pos_right_arm`
- `joint_vel_right_arm`
- `eef_pos_world`
- `eef_rot`
- `finger_state`
- `gripper_progress`

Recommended camera capture:

- render raw frames at `640x480` for baseline
- test `1280x720` when object pixels are still too small
- keep wrist camera mandatory for training

## Recommended Action Design

Phase 1 action space:

- `delta_eef_pos`: 3
- `delta_eef_rot`: 3
- `grasp_progress`: 1

This is the safest first policy interface because it fits the current controller stack and avoids raw torque learning.

Phase 2 hand action upgrade, only if needed after baseline:

- `delta_eef_pos`: 3
- `delta_eef_rot`: 3
- `thumb_opposition`: 1
- `thumb_close`: 1
- `index_middle_close`: 1
- `ring_pinky_close`: 1

Do not start with full tendon-level torque or all finger joints independently.

## Data Collection Target

Collect only local manipulation episodes.

Each episode should start when:

- the base is already stopped in a valid table-view pose
- the object is already on the table
- the policy only needs to solve local reach and grasp

Per step record:

- synchronized `rgb_head`
- synchronized `rgb_wrist`
- optional depth
- proprio state
- action
- done
- success
- metadata for object type and table pose

Recommended data scale:

- `50-80` clean demos for proof of concept
- `150-300` demos for a robust single-object tabletop grasp policy

Use scripted or privileged demonstrations first if teleoperation is limited.

## Algorithm Order

Try in this order:

1. low-dim oracle sanity check
2. visual `BC-RNN`
3. `ACT`
4. `Diffusion Policy`
5. `DP3` if depth or point clouds are available

Do not start with offline RL.

## When RL Fine-Tune Is Worth It

Only fine-tune with RL after imitation can already:

- reach the correct side of the object reliably
- close at the right time
- lift the object at least `5-10 cm`
- hold it stably for several steps

Use RL only when failures are mostly contact robustness failures, not perception failures.

Good practical trigger:

- imitation success rate above `60-70%` in randomized sim rollouts
- first-contact correctness above `80%`
- most remaining failures are slip or weak retention

## Repo Implementation Plan

Add these files:

- `models/grasp_local/env_local_tabletop.py`
- `models/grasp_local/policy_io.py`
- `models/grasp_local/record_local_demos.py`
- `models/grasp_local/export_robomimic_hdf5.py`
- `models/grasp_local/eval_rollouts.py`
- `models/grasp_local/policy_runner.py`
- `scripts/train_grasp_bc_rnn.py`
- `scripts/train_grasp_act.py`
- `scripts/export_grasp_onnx.py`
- `configs/grasp/bc_rnn.json`
- `configs/grasp/act.yaml`

Modify these existing files:

- `models/grasp_local/runtime.py`: add policy inference mode next to heuristic mode
- `demo_pick_table_object.py`: add dataset collection and policy-eval CLI flags
- `core/play_g1_aero_onnx.py`: keep unchanged as upstream locomotion

## Recommended Execution Phases

Phase A:

- build dataset recorder
- record and replay local demos
- verify camera sync and action scaling

Phase B:

- train low-dim sanity policy
- confirm env reset, success metric, and lift reward logic

Phase C:

- train visual `BC-RNN` with head + wrist + proprio
- export best checkpoint by rollout success, not only validation loss

Phase D:

- train `ACT` on the same dataset
- compare first-contact timing, lift stability, and hold success

Phase E:

- only after a working imitation baseline, try `Diffusion` or `DP3`
- only after that, consider RL fine-tune for grasp retention

## Deployment Target

Final deployment should look like this:

- ONNX walking policy brings the robot to the table
- local grasp policy takes over near the table
- policy consumes camera + proprio only
- policy outputs end-effector deltas and hand closure commands
- best trained policy is exported to ONNX for runtime use
