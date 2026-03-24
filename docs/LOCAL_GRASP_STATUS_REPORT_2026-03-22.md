# Local Grasp Status Report - 2026-03-22

## 1. Executive Summary

This report summarizes the current state of the local tabletop grasp work for the can object in the custom MuJoCo environment.

Bottom line:

- The original path `weak demo collection -> BC training` was tested and is not delivering a usable policy.
- The project has already pivoted to a local PPO skill for the close/lift phase.
- The PPO pipeline is now technically functional after fixing a control-timing bug and aligning evaluation with training.
- The current PPO policy still does **not** successfully grasp and lift the can.
- The current active branch is a `direct_close` local PPO run, with a lighter CPU config added because the original `direct_close` setup was too slow on CPU.

Current status in one sentence:

- The system can now run scripted approach plus local RL infrastructure correctly, but the learned local grasp policy is still failing before reliable contact / attachment.

## 2. Original Objective

The working objective of this branch is:

1. Use the existing scripted controller to bring the hand near the object.
2. Learn only the hard local phase near contact:
   - `direct_insert`
   - `direct_close`
   - `direct_hold`
   - lift / attach / success
3. Avoid retraining the full reaching behavior from scratch.

This is why most recent work focuses on "local grasp skill" rather than full-table approach motion.

## 3. Important Repo Paths

Main local grasp code:

- `models/grasp_local/env_local_tabletop.py`
- `models/grasp_local/action_adapter.py`
- `models/grasp_local/obs_builder.py`
- `models/grasp_local/runtime.py`
- `models/grasp_local/policy_runner.py`
- `models/grasp_local/eval_rollouts.py`
- `models/grasp_local/ppo_policy.py`
- `scripts/train_local_grasp_ppo.py`
- `scripts/view_local_grasp_policy.py`
- `scripts/run_local_aero_close_lift_rl_pipeline.ps1`

Key configs:

- `configs/grasp/ppo_close_lift_lowdim.json`
- `configs/grasp/ppo_close_lift_fast_cpu.json`
- `configs/grasp/bc_rnn_lowdim_smoke.json`

Key outputs kept:

- `outputs/grasp_ppo/can_close_lift_direct_insert`
- `outputs/grasp_ppo/can_close_lift_direct_close`

## 4. Chronology Of Work

### 4.1. Demo Collection / BC Phase

We first tested a local dataset collection path around the can object, then trained a low-dimensional BC RNN smoke model to see whether behavior cloning could learn anything useful.

Dataset summary for `datasets/local_grasp_raw/can_local_train_v2`:

- `episodes: 8`
- `success_count: 0`
- `success_rate: 0.0`
- `final_states: {"direct_close": 4, "direct_insert": 4}`
- `avg_best_tip_min_dist: 0.0`
- `avg_best_palm_min_dist: 0.0`
- `avg_max_tip_hits: 1.875`
- `avg_max_palm_hits: 1.375`
- `avg_max_state_rank: 4.5`

Interpretation:

- The teacher/controller could occasionally reach `direct_close`, but the demonstrations were weak and inconsistent.
- The dataset quality was not strong enough to support reliable imitation learning.

BC smoke train result from `outputs/grasp_bc_rnn/can_local_train_v2_lowdim_smoke/history.jsonl`:

- Epoch 1:
  - `train_loss: 0.01650`
  - `val_loss: 0.001662`
- Epoch 3:
  - `train_loss: 0.000639`
  - `val_loss: 0.001104` (best)

Interpretation:

- Offline supervised fitting worked.
- But rollout did not transfer into actual grasp behavior.

Conclusion of BC phase:

- The model could fit the dataset distribution.
- The dataset itself was too weak.
- That path was stopped.

### 4.2. Pivot To Local PPO

After BC failed in rollout, the project pivoted to local RL:

- Keep scripted approach for early motion.
- Learn only the close/lift skill locally.
- Use low-dimensional observations first.
- Avoid image-heavy training on CPU.

New RL-specific components were added:

- PPO actor-critic implementation
- PPO training loop
- checkpoint loader shared across BC and PPO
- local viewer for inspecting warm-start behavior

### 4.3. Major PPO Timing Bug Discovered And Fixed

During early PPO smoke runs, the logs showed suspicious patterns:

- `avg_episode_return_20 = 0`
- `avg_episode_len_20 = 0`
- `avg_success_20 = 0`

Root cause:

- Each PPO action advanced MuJoCo by only one physics tick, not by the controller substep interval.
- This made simulated time progress too slowly and produced misleading training statistics.

Fix applied:

- `models/grasp_local/action_adapter.py` now advances each action by `runner.n_substeps`.
- PPO logging was extended in `scripts/train_local_grasp_ppo.py` to include:
  - `episodes_completed`
  - `open_episode_return`
  - `open_episode_len`

Result after fix:

- PPO episode accounting became meaningful.
- Rollout statistics started to reflect real episode progress.

### 4.4. Evaluation Mismatch Discovered And Fixed

Another issue was found after PPO timing was fixed:

- Quick eval after training was not fully aligned with the same env configuration used during training.
- This created confusing cases where `eval_avg_return` and terminal metrics were hard to interpret.

Fix applied:

- `models/grasp_local/eval_rollouts.py` now accepts the same config path used for training.
- Eval now reports:
  - `avg_return`
  - `avg_terminal_reward`
  - `avg_episode_len`

Pipeline update:

- `scripts/run_local_aero_close_lift_rl_pipeline.ps1` was updated to pass the config into eval and reuse `env.max_time`.

Result:

- Eval numbers are now more trustworthy and easier to compare with training logs.

### 4.5. Reward / Termination Patch

The initial local PPO reward encouraged motion but still allowed long, unproductive episodes.

`models/grasp_local/env_local_tabletop.py` was updated to:

- weight `attach`, `lift`, `hold`, and `success` much more strongly
- weaken dense reach-only rewards
- add time penalty
- add timeout penalty
- add regression penalty
- optionally terminate on phase regression below the reset phase

Config updates in `configs/grasp/ppo_close_lift_lowdim.json`:

- `max_time: 2.0`
- `reset_phase: "direct_insert"`
- `warmstart_max_time: 1.5`
- `terminate_on_phase_regression: true`
- `regression_grace_time: 0.2`
- lower randomization and no physics randomization

Goal of this patch:

- kill bad episodes faster
- reduce wasted CPU time
- focus the learner on attach/lift rather than hovering

## 5. Quantitative Results

### 5.1. PPO `direct_insert` Smoke, Fixed-Timing Version

After the timing fix, a short PPO smoke run for `direct_insert` showed:

- episodes completed correctly
- episode length was nonzero and meaningful
- return moved, but success remained zero

Representative result:

- `avg_episode_return_20` around `48 -> 36`
- `avg_episode_len_20 = 123.0`
- `avg_success_20 = 0.0`
- eval:
  - `success_rate = 0.0`
  - `hold_rate = 0.0`

Interpretation:

- Infrastructure worked.
- Policy still did not solve the task.

### 5.2. PPO `direct_insert` Longer Run, Old Reward Shape

A longer `direct_insert` run reached 40 updates.

Important observations:

- `avg_success_20` briefly reached `0.05` around updates `18-27`
- but eval stayed:
  - `eval_success_rate = 0.0`
  - `eval_hold_rate = 0.0`
- by updates `28-40`, `avg_success_20` fell back to `0.0`

Key points from updates `30`, `35`, `40`:

- Update 30:
  - `avg_episode_return_20: 38.73`
  - `avg_success_20: 0.0`
  - `eval_success_rate: 0.0`
  - `eval_hold_rate: 0.0`
- Update 35:
  - `avg_episode_return_20: 50.81`
  - `avg_success_20: 0.0`
  - `eval_success_rate: 0.0`
  - `eval_hold_rate: 0.0`
- Update 40:
  - `avg_episode_return_20: 77.42`
  - `avg_success_20: 0.0`
  - `eval_success_rate: 0.0`
  - `eval_hold_rate: 0.0`

Interpretation:

- Return increased because the reward was being exploited locally.
- The policy still did not learn real grasp/hold success.

### 5.3. PPO `direct_insert` After Reward / Regression Patch

Run:

- `outputs/grasp_ppo/can_close_lift_direct_insert/history.jsonl`

At update 10:

- `avg_episode_return_20: 0.2611`
- `avg_episode_len_20: 29.95`
- `avg_success_20: 0.0`
- `eval_success_rate: 0.0`
- `eval_hold_rate: 0.0`
- `eval_avg_return: 2.1224`

Quick rollout eval:

- `success_rate: 0.0`
- `hold_rate: 0.0`
- `avg_return: 2.13597`
- `avg_terminal_reward: -0.99525`
- `avg_episode_len: 99.0`

Interpretation:

- The stricter environment did shorten the effective useful behavior.
- But `direct_insert` still failed before reliable contact/attach.

Conclusion:

- `direct_insert` is not the right stage to continue on CPU under the current curriculum.

### 5.4. PPO `direct_close` Standard Config

User then switched to `direct_close` to shorten the horizon.

Observed issue:

- It became extremely slow on CPU.
- The reason is not only network inference:
  - each short episode completes quickly
  - this causes many warm-start resets per update
  - warm-starting to `direct_close` is expensive in MuJoCo on CPU

Representative early metrics:

- Update 1:
  - `avg_episode_return_20: -1.67`
  - `avg_episode_len_20: 10.5`
  - `episodes_completed: 24`
- Update 2:
  - `avg_episode_return_20: -1.64`
  - `avg_episode_len_20: 10.3`
  - `episodes_completed: 25`

Interpretation:

- The run is not hanging.
- It is expensive because each update contains many resets.

### 5.5. Fast CPU Config Added

To reduce wasted CPU time, a lighter config was added:

- `configs/grasp/ppo_close_lift_fast_cpu.json`

Main differences:

- `max_time: 1.2`
- `reset_phase: "direct_close"`
- `warmstart_max_time: 1.0`
- reduced jitter
- smaller MLPs:
  - `[128, 128]`
- fewer rollout steps:
  - `96`
- fewer update epochs:
  - `2`
- eval only every 10 updates
- eval only 1 episode inside train

Latest observed flushed metric from the active `direct_close` run:

- Update 1:
  - `avg_episode_return_20: -1.7028`
  - `avg_episode_len_20: 8.545`
  - `avg_success_20: 0.0`
  - `episodes_completed: 11`

Interpretation:

- The stricter `direct_close` setting is terminating very quickly, as intended.
- It is still too early to claim improvement.

## 6. Viewer / Visual Inspection Findings

A local viewer script was added:

- `scripts/view_local_grasp_policy.py`

This allows direct inspection of local warm-start behavior in MuJoCo.

What visual inspection showed for the current `direct_insert` checkpoint:

- The hand starts already near the can because this is a local skill viewer, not the full scripted approach.
- The policy makes only very small motions.
- It does not establish contact with the can.
- It times out in `direct_insert`.

Observed eval summary from viewer use:

- `state: "direct_insert"`
- `success: false`
- `attached: false`
- `contact_hits: 0`
- `tip_contact_hits: 0`
- `palm_contact_hits: 0`
- `timeout: true`

Interpretation:

- The viewer is correct.
- The checkpoint is not actually grasping; it is only producing small ineffective local actions.

## 7. Technical Conclusions

### What is confirmed working

The following are now in good technical shape:

- local PPO training loop
- PPO checkpoint saving/loading
- shared runtime/policy runner for BC and PPO
- config-driven local eval
- warm-start local viewer
- control timing / substep stepping
- reward and regression termination hooks

### What is not solved

The unsolved problem is still the core one:

- the local learned policy does not yet achieve stable contact -> attach -> hold -> lift

More specifically:

- BC failed because the collected teacher data was weak
- PPO `direct_insert` failed because it hovered/exploited reward without grasping
- PPO `direct_close` is the correct simplification, but on CPU it is still slow and has not yet shown positive grasp metrics

### Most likely root causes now

1. The warm-start state is still not easy enough or not stable enough.
2. Reward shaping still does not yet create a smooth enough path toward actual attachment.
3. CPU-only experimentation is slowing down iteration speed and making curriculum tuning expensive.

## 8. Recommended Next Actions

### Immediate action for the current branch

Let the current `direct_close` fast-CPU run show a few updates, but gate it aggressively:

- continue only if:
  - `avg_success_20 > 0`
  - or eval starts showing nonzero `hold_rate` / `success_rate`
- stop if after a short budget it stays:
  - `avg_success_20 = 0`
  - `eval_success_rate = 0`
  - `eval_hold_rate = 0`

### If current `direct_close` run still fails

Recommended next pivot:

1. Make the curriculum even easier:
   - reset closer to valid palm-seat / pre-attach states
2. Reduce the action space for the very first successful skill:
   - e.g. prioritize grip + short lift before full free-form 7D motion
3. Add explicit attach proxy conditions into reward / termination
4. Only after getting nonzero local grasp success, reconnect that skill back into the full robot pipeline

### What should not be done next

Do **not** return to:

- weak local demo collection
- more BC training on the same dead dataset
- long CPU PPO runs without strict go/no-go gates

## 9. Cleanup Performed

During this cleanup pass, the following generated / redundant items were removed or are scheduled for removal because they are not part of the active path:

- Python cache folders
- dead PPO debug output
- empty failed local close-lift dataset folder
- dead BC smoke artifacts and exported HDF5 from the abandoned BC branch

Items intentionally kept:

- `outputs/grasp_ppo/can_close_lift_direct_insert`
  - useful as a reference for the failed `direct_insert` PPO branch
- `outputs/grasp_ppo/can_close_lift_direct_close`
  - active branch
- source files for BC
  - some shared runtime / loader utilities still rely on them, so source was not blindly removed

## 10. One-Paragraph Boss Summary

We tested two local-grasp learning strategies for the can task. The first path, imitation learning from locally collected demos, failed because the scripted teacher could not generate strong enough demonstrations; the model fit the dataset offline but never produced real grasping in rollout. We then pivoted to a local PPO reinforcement learning skill focused only on the close/lift phase, fixed a major timing bug in the control loop, aligned evaluation with training, and tightened reward / termination logic. The RL stack is now technically functioning, but the learned policy still does not make stable contact and attach to the can. The current active direction is a simplified `direct_close` PPO curriculum with a lighter CPU config to reduce training cost; this is the correct next branch to judge, and if it still shows zero hold/success after a short run budget, the next step is to simplify the curriculum again rather than continue long brute-force training.
