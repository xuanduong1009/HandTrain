# MuJoCo Playground Training Report

Date: 2026-03-21

## 1. Executive Summary

This report summarizes how `mujoco_playground` structures robotic manipulation training and what lessons are directly relevant to our main project.

The main conclusion is:

- `mujoco_playground` does not primarily train an end-to-end policy that walks to a table and picks an object.
- It trains isolated manipulation skills in cleaner, smaller environments first.
- For hand tasks, the strongest public pattern is dexterous local manipulation with a dedicated hand environment, not full-body mobile manipulation.
- For tabletop grasping, the reward and curriculum patterns are clearest in the Panda pick tasks.
- For our project, the correct takeaway is to copy the training method, not to switch away from the Aero hand hardware model used in this repo.

In practical terms, `mujoco_playground` is best understood as a reference for:

- how to define a local manipulation environment
- how to structure observations and rewards
- how to train PPO at scale
- how to use domain randomization and privileged critic inputs
- how to integrate a learned local manipulation skill into a larger system later

## 2. What `mujoco_playground` Actually Trains

The manipulation registry in `mujoco_playground/_src/manipulation/__init__.py` shows the main manipulation environments currently available in the local clone:

- `AlohaHandOver`
- `AlohaSinglePegInsertion`
- `PandaPickCube`
- `PandaPickCubeOrientation`
- `PandaPickCubeCartesian`
- `PandaOpenCabinet`
- `PandaRobotiqPushCube`
- `LeapCubeReorient`
- `LeapCubeRotateZAxis`
- `AeroCubeRotateZAxis`
- `LeapHandGraspLiftCube`

The important interpretation is:

- Panda tasks represent table-based arm manipulation and pick-place style shaping.
- Leap Hand tasks represent dexterous in-hand control.
- Aero Hand in the current local clone is represented by `AeroCubeRotateZAxis`, which is still an in-hand dexterity task rather than a tabletop approach-and-grasp task.
- `LeapHandGraspLiftCube` exists in the local clone as an added experimental grasp-lift environment, but it should be treated as an extension, not the original public core benchmark.

Therefore, the official pattern is not "train the whole robot to walk to the table and pick."
The official pattern is "train a tightly scoped manipulation skill in a stable environment."

## 3. Core Training Architecture

`mujoco_playground` exposes two main RL entrypoints under `learning/`:

- `train_jax_ppo.py`
- `train_rsl_rl.py`

The primary manipulation training path is JAX/Brax PPO.

Key characteristics of `train_jax_ppo.py`:

- environment chosen by `--env_name`
- PPO config loaded automatically from the env registry
- optional `--vision`
- optional `--domain_randomization`
- optional checkpoint resume with `--load_checkpoint_path`
- logs and checkpoints saved under `logs/`

Typical commands shown by the repo:

```bash
python train_jax_ppo.py --env_name=LeapCubeReorient
python train_jax_ppo.py --env_name=CartpoleBalance --vision
python train_rsl_rl.py --env_name=LeapCubeReorient
```

This confirms that the repo is built around reusable training infrastructure rather than a single monolithic robotics stack.

## 4. Policy Structure and Observation Design

One of the strongest design patterns in `mujoco_playground` is asymmetric actor-critic.

For Leap Hand tasks, PPO config uses:

- actor observation key: `state`
- critic observation key: `privileged_state`

This is important because:

- the policy receives observations that are realistic enough for deployment
- the critic receives extra state information that improves training stability

In the Leap Hand reorientation setup, the environment builds observations from:

- noisy joint position signals
- object pose errors
- orientation errors
- action history

The privileged critic side can additionally include:

- cleaner internal states
- fingertip positions
- object velocities
- perturbation information

This is a strong reference design for our project because it separates "what the policy is allowed to see" from "what the trainer can use to shape learning."

## 5. Manipulation Task Design Patterns

### 5.1 Leap Hand Pattern

`LeapCubeReorient` is a clean example of dexterous hand training:

- `ctrl_dt=0.05`
- `sim_dt=0.01`
- `action_scale=0.5`
- `episode_length=1000`
- observation noise on joints and cube state
- multi-term reward
- optional perturbation
- domain randomization support

Its reset logic randomizes:

- goal orientation
- hand pose
- cube position
- cube orientation
- perturbation schedule

This means the hand is trained to solve a dense contact manipulation skill under diverse starts, rather than memorize a single trajectory.

### 5.2 Panda Pick Pattern

`PandaPickCubeCartesian` is the clearest reference for grasp-and-lift style shaping.

Its reward design separates the task into phases:

- gripper to box
- box to target
- lifted reward
- success reward
- collision penalties

It also uses a progress-style reward:

- total shaped reward is computed
- the actual per-step reward is the positive improvement over the previous reward

This is a strong lesson for our project because reach, grasp, lift, and hold are easier to learn when progress is rewarded explicitly.

The Panda task also includes an exploration aid:

- on a small fraction of resets, the state is swapped to a guide or near-picked pose

This helps the policy reach sparse success signals earlier.

## 6. Hyperparameters Used by `mujoco_playground`

The tuned PPO settings in `mujoco_playground/config/manipulation_params.py` show that manipulation training is not small scale.

Representative examples:

### LeapCubeReorient

- `num_timesteps = 200_000_000`
- `num_evals = 20`
- `num_envs = 8192`
- `unroll_length = 40`
- `num_minibatches = 32`
- `num_updates_per_batch = 4`
- `discounting = 0.99`
- `learning_rate = 3e-4`
- `entropy_cost = 1e-2`
- actor/critic hidden layers: `(512, 256, 128)`

### LeapCubeRotateZAxis

- `num_timesteps = 100_000_000`
- `num_envs = 8192`
- `unroll_length = 40`
- `discounting = 0.97`
- `learning_rate = 3e-4`
- `entropy_cost = 1e-2`
- actor/critic hidden layers: `(512, 256, 128)`

### PandaPickCubeCartesian

- `num_timesteps = 5_000_000`
- `num_envs = 1024`
- `unroll_length = 10`
- `num_minibatches = 8`
- `num_updates_per_batch = 8`
- `discounting = 0.97`
- `learning_rate = 5e-4`
- `entropy_cost = 7.5e-3`
- reward scaling reduced to `0.1`

The management takeaway is that dexterous hand training in `mujoco_playground` is treated as a high-budget RL problem, not a quick fine-tune.

## 7. Domain Randomization and Robustness

Leap Hand tasks apply meaningful domain randomization directly in the physics model.

Examples taken from the hand task randomizers include:

- fingertip friction sampled in `U(0.5, 1.0)`
- cube mass scaled by `U(0.8, 1.2)`
- cube center-of-mass offset sampled within `+/-5e-3`
- hand joint friction loss scaled by `U(0.5, 2.0)`
- hand armature scaled by `U(1.0, 1.05)`
- hand link masses scaled by `U(0.9, 1.1)`
- actuator stiffness scaled by `U(0.8, 1.2)`
- joint damping scaled by `U(0.8, 1.2)`

Leap Hand tasks also support perturbations on the object.

This is important because the repo is designed for robustness from the start.
It does not assume the simulator will remain perfectly clean or deterministic.

## 8. Vision and Pixel Training

`mujoco_playground` supports vision-based training, but it does so selectively.

For example, `PandaPickCubeCartesian` includes:

- optional `vision=True`
- a dedicated vision config
- a rendered camera observation path
- image brightness noise

This shows that the repo supports vision as part of a manipulation pipeline, but vision is still integrated into a scoped local task, not a whole-body mobile manipulation stack.

This aligns well with our project direction:

- keep base locomotion separate
- train local tabletop manipulation from onboard cameras
- hand off control to a local policy once the robot is already in a stable table-view pose

## 9. What This Means for Our Project

The most important management-level conclusion is:

- `mujoco_playground` gives us the right training methodology
- it does not give us a ready-made end-to-end solution for our exact G1 + Aero hand table-pick task

What we should copy from `mujoco_playground`:

- isolate the local manipulation skill
- define a short-horizon task
- use structured rewards by phase
- use actor/critic observation separation when possible
- use domain randomization
- use large-scale PPO only after the teacher/controller behavior is stable enough

What we should not copy blindly:

- switching the project to Leap Hand just because Leap has more public examples
- assuming a dexterous in-hand benchmark is equivalent to tabletop grasping
- trying to train whole-body approach plus grasp plus lift as one first-stage policy

## 10. Recommended Application to `CustomEnvHand-2`

For `CustomEnvHand-2`, the correct interpretation is:

- keep the G1 base approach policy separate
- keep the Aero hand hardware model
- build or refine a local tabletop manipulation environment around the Aero hand
- train the local hand skill in a scoped setting first
- integrate the learned local policy back into runtime after base alignment

This is exactly why our current direction is:

- fix contact and lift stability in the local grasp pipeline first
- collect cleaner short-horizon local episodes
- train a local Aero hand policy
- hand off from locomotion to the learned hand policy near the table

## 11. Final Conclusion

`mujoco_playground` should be treated as a reference architecture for training methodology, not as a drop-in solution for our final task.

Its strongest lessons are:

- split the task
- train locally first
- use phase-shaped rewards
- use asymmetric actor-critic where possible
- randomize aggressively
- scale PPO training appropriately

For our project, the strategic decision remains:

- train like `mujoco_playground`
- but train the local skill on our Aero hand stack
- then integrate that policy back into the main robot behavior
