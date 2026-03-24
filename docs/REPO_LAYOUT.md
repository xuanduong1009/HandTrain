# Repo Layout

This repo is currently organized around one active path:

- G1/Aero wrappers at the repo root
- shared locomotion and base runners in `core/`
- local grasp logic in `models/grasp_local/`
- train and pipeline configs in `configs/grasp/` and `scripts/`

## Use These

- `demo_pick_table_object.py`
  - main launcher for the local grasp runtime
- `play_g1_aero_pretrained.py`
- `play_g1_aero_onnx.py`
- `play_g1_playground_pretrained.py`
  - thin wrappers that forward to `core/`
- `core/`
  - base runners and locomotion integration
- `models/grasp_local/`
  - local grasp environment, dataset tools, BC policy, runtime
- `configs/grasp/`
  - BC-RNN configs, including low-dim smoke and close-lift configs
- `scripts/`
  - end-to-end pipeline entrypoints

## Generated During Experiments

- `datasets/`
  - raw demos and exported HDF5 datasets
- `outputs/`
  - checkpoints and training history

These are experiment artifacts, not source-of-truth code.

## Keep In Mind

- If a run is still active, do not manually delete its target folder in `datasets/` or `outputs/`.
- The current local grasp work is centered on `models/grasp_local/`, not on old playground-import experiments.
