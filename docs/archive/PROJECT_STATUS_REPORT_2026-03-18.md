# Project Status Report - 2026-03-18

## Summary

The project is currently in a transition phase from a purely heuristic local grasp controller to a hybrid workflow:

- base locomotion remains pretrained and fixed
- local tabletop manipulation remains heuristic for now
- a dataset and training stack now exist so the local heuristic can later be replaced by a learned visual policy

The most important conclusion at this time is:

- the remaining blocker is not global navigation
- the remaining blocker is not camera attachment
- the remaining blocker is the final local palm insertion and stable five-finger closure on the tabletop object

## Scope of Work

The intended task boundary is:

1. walk from start pose to the table using the existing base controller
2. observe the object using onboard cameras
3. perform local manipulation near the table
4. align the hand
5. descend
6. insert object into palm corridor
7. close fingers
8. lift and hold

The project explicitly does not retrain the global walking policy at this stage.

## Main Technical Work Completed

### Camera and perception path

The runtime now supports:

- shoulder/head view for coarse object observation
- wrist zoom view for near-object manipulation
- camera debug dumping
- segmentation-based object localization
- depth-aware segmentation path
- YOLO ROS bridge hooks for future deployment

### Heuristic local grasp debugging

Major fixes already made:

- collision geometry mismatch was reduced
- premature palm/object interaction was reduced
- false object movement before visible contact was reduced
- local state machine now logs:
  - camera source
  - bbox size
  - palm and tip distances
  - contact counts
  - closest geometry pairs
  - palm frame error terms

### Dataset and training stack

The repo now contains:

- local observation builder
- local teacher rollout wrapper
- raw dataset recorder
- raw dataset inspector
- HDF5 exporter
- BC-RNN sequence dataset loader
- BC-RNN baseline policy
- training script
- rollout evaluator

This is enough to start a real imitation-learning loop once teacher quality is acceptable.

## Current Blocker

The heuristic teacher still does not generate clean local grasp demonstrations consistently enough.

Recent runtime probing shows:

- the hand can reach local pregrasp
- the hand can descend close to the can
- false middle-link contacts have been removed from early local states
- a fingertip can now touch briefly
- false transitions into `direct_close` have been reduced

But the final local problem is still:

- after a near-tip probe, the hand does not yet keep the object moving deeper into the palm pocket
- instead, the insert phase still tends to drift away
- that makes the current teacher unfit for large-scale dataset collection

## Why This Matters

If large-scale demonstration recording starts too early:

- the BC dataset will contain many failed local insert behaviors
- the learned policy will imitate failure modes
- training time will be wasted on poor supervision

Therefore the project should continue to prioritize heuristic teacher quality until:

- palm seating is real
- finger wrap is real
- local close is triggered only from real support

## Training Direction

Once the teacher becomes clean enough, the training path should be:

1. collect local demos after the base has already parked in front of the table
2. inspect raw episodes
3. export HDF5
4. train BC-RNN
5. evaluate by rollout success, not only loss
6. upgrade later to ACT or Diffusion if needed

## Recommendation

Do not scale data collection yet.

Continue runtime work on:

- `direct_insert`
- palm pocket approach
- keeping the hand open during first tip probe
- palm-first seating before five-finger closure

Only after that should the project resume large demonstration recording.
