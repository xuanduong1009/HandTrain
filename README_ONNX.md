# README_ONNX

This document explains the ONNX locomotion layer used in this repo.

Main point:
- ONNX in this workspace is for locomotion
- the pick demo layers scripted local manipulation on top of that locomotion runner

## 1. Main ONNX Files

- [onnx/g1_policy.onnx](c:/Users/admin/Downloads/CustomEnvHand-EnvSetup/onnx/g1_policy.onnx)
- [onnx/g1_policy_custom.onnx](c:/Users/admin/Downloads/CustomEnvHand-EnvSetup/onnx/g1_policy_custom.onnx)

## 2. Main ONNX Runners

- [core/play_g1_aero_pretrained.py](c:/Users/admin/Downloads/CustomEnvHand-EnvSetup/core/play_g1_aero_pretrained.py)
  Main locomotion runner used by the custom demo runtime.

- [core/play_g1_playground_pretrained.py](c:/Users/admin/Downloads/CustomEnvHand-EnvSetup/core/play_g1_playground_pretrained.py)
  Playground-aligned runner.

- [core/play_g1_aero_onnx.py](c:/Users/admin/Downloads/CustomEnvHand-EnvSetup/core/play_g1_aero_onnx.py)
  Alternative ONNX entry.

## 3. Recommended Commands

Main locomotion check:

```powershell
python play_g1_aero_pretrained.py
python play_g1_aero_pretrained.py --headless --seconds 12
python play_g1_aero_pretrained.py --scene assets/scene_aero_pretrained_custom.xml
```

Playground-aligned check:

```powershell
python play_g1_playground_pretrained.py
python play_g1_playground_pretrained.py --headless --seconds 8
```

Alternative ONNX entry:

```powershell
python play_g1_aero_onnx.py
python play_g1_aero_onnx.py --headless --seconds 3
```

## 4. How ONNX Relates To The Pick Demo

The main pick demo does not replace locomotion.

It uses this stack:

```text
demo_pick_table_object.py
-> models/grasp_local/runtime.py
-> core/play_g1_aero_pretrained.py
-> ONNX locomotion output for body movement
-> scripted right-arm / right-hand manipulation on top
```

Meaning:
- walking is still ONNX-driven
- approach and grasp phases are implemented in the local runtime

## 5. Important Notes

- If locomotion breaks, debug `core/` first.
- If grasping breaks near the table or object, debug `models/grasp_local/runtime.py` and the XML assets.
- ONNX is not the current bottleneck for the can-lift issue; physical hold in the hand is.
