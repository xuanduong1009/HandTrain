# Grasp Local Runtime

This package isolates local tabletop manipulation from the locomotion stack.

## Fixed components

- `core/play_g1_aero_pretrained.py`: ONNX locomotion controller
- `assets/scene_aero_pretrained_custom.xml`: lab scene
- `assets/unitree_g1/g1_final_fixed.xml`: robot + hand model

## Main modules

- `runtime.py`: scripted pick runtime and robot handoff logic
- `env_local_tabletop.py`: local tabletop manipulation env for data collection and policy rollout
- `obs_builder.py`: policy and privileged observations
- `domain_randomization.py`: physics randomization and observation noise
- `policy_runner.py`: load and run the local grasp policy

## Training direction

This repo now follows a `mujoco_playground`-style split:

- keep global locomotion separate
- train a short-horizon local manipulation skill
- reuse the local policy in `policy_pick` mode after the robot reaches the table

## Commands

```powershell
python demo_pick_table_object.py --object can
python demo_pick_table_object.py --object can --list-cameras
python demo_pick_table_object.py --object can --camera robot_right_hand_pick
powershell -ExecutionPolicy Bypass -File .\scripts\run_local_aero_close_lift_rl_pipeline.ps1 -Object can -Device cpu -ResetPhase direct_close -Config configs\grasp\ppo_close_lift_fast_cpu.json -Updates 10
powershell -ExecutionPolicy Bypass -File .\scripts\run_local_aero_close_lift_vision_rl_pipeline.ps1 -Objects can,milk,bread,lemon -Device cuda -ResetPhase direct_close -Updates 30
powershell -ExecutionPolicy Bypass -File .\scripts\run_local_aero_camera_grasp_strong_pipeline.ps1 -Objects can,milk,bread,lemon -Device cuda
powershell -ExecutionPolicy Bypass -File .\scripts\run_end_to_end_camera_policy_pick_demo.ps1 -Checkpoint outputs\grasp_ppo\camera_grasp_strong\best_eval.pt -Object can -LocalPolicyDevice cpu
```

`python demo_pick_table_object.py --object can` now defaults to `pick_mode=legacy`, so base locomotion stays on the older stable path and camera-guided behavior only takes over near the table during local grasp.

The new vision PPO path keeps the same local tabletop env but switches the actor to camera observations (`rgb_head`, `rgb_wrist`) with a privileged critic, closer to the asymmetric setup used in MuJoCo Playground.

## Strong camera grasp stack

The strongest practical path in this repo is now:

- keep base locomotion on the stable ONNX stack
- train a local `policy_pick` handoff policy
- use `rgb_head + rgb_wrist + depth_head + depth_wrist`
- use the new 9D local action space:
  wrist position delta, wrist rotation delta, non-thumb close, thumb close, thumb abduction

See [docs/CAMERA_GRASP_STRONG_SETUP_VI.md](../../docs/CAMERA_GRASP_STRONG_SETUP_VI.md) for the full Vietnamese setup notes and commands.
