# Setup Camera Grasp Manh Nhat Hien Co

## 1. Muc tieu

Setup nay danh cho bai toan:

- giu locomotion ONNX cua base on dinh
- camera chi dong vai tro quan sat va dan local grasp
- local policy dieu khien co tay va ban tay phai de om, kep, nhac vat
- contact/physics duoc siet lai de giam xuyen ban, xuyen vat, va giam truot khi close

Day khong phai la dexterous hand hoan toan giong tay that ngoai doi, nhung la cau hinh manh nhat va thuc dung nhat hien co trong repo nay ma khong pha vo stack di bo.

## 2. Nhung gi da nang cap

### 2.1. Policy local grasp khong con chi co 1 scalar grip

Truoc day local PPO chi co:

- `delta_eef_pos` (3)
- `delta_eef_rot` (3)
- `grasp_progress` (1)

Tong cong `7D`.

Bay gio policy strong co the dung `9D`:

- `delta_eef_pos` (3)
- `delta_eef_rot` (3)
- `nonthumb_close_cmd` (1)
- `thumb_close_cmd` (1)
- `thumb_abd_cmd` (1)

Nghia la policy co the dieu khien:

- nhom 4 ngon con lai
- do cuon ngon cai
- do dang/khép ngon cai

Nhu vay ban tay khong con bi khoa vao mot thanh truot dong/mo don gian nua.

### 2.2. Quan sat camera manh hon

Config strong bat:

- `rgb_head`
- `rgb_wrist`
- `depth_head`
- `depth_wrist`

Actor nhan ca RGB va depth, critic van dung privileged state de hoc nhanh hon trong simulator.

### 2.3. Physics/contact duoc siet lai

`enable_environment_contacts()` da duoc dung de:

- tach nhom collision cho robot, furniture, object, floor
- siet `solref`, `solimp`, `margin`, `gap`
- tang solver iterations, noslip, CCD
- harden them ca robot collision geoms, khong chi fingertip/palm

Muc tieu la giam toi da:

- robot xuyen ban
- tay xuyen qua vat
- object bi bat ra vi contact qua mem

## 3. File chinh cua setup nay

- `configs/grasp/ppo_camera_grasp_strong.json`
  Cau hinh train manh nhat hien co cho local camera grasp.

- `scripts/run_local_aero_camera_grasp_strong_pipeline.ps1`
  Pipeline chinh de train theo auto-curriculum.

- `scripts/run_end_to_end_camera_policy_pick_demo.ps1`
  Chay demo end-to-end voi `pick_mode=policy_pick`, base van di bang ONNX, local handoff cho policy grasp.

- `models/grasp_local/ppo_policy.py`
  Mapping action 7D/9D.

- `models/grasp_local/action_adapter.py`
  Noi action cua policy vao co tay + ban tay that su.

- `models/grasp_local/env_local_tabletop.py`
  Local env dung cho train/eval/view.

- `core/custom_env_realism_test.py`
  Noi dang siet physics/contact.

## 4. Cach chay

### 4.1. Train setup strong

```powershell
powershell -ExecutionPolicy Bypass -File .\scripts\run_local_aero_camera_grasp_strong_pipeline.ps1 -Objects can,milk,bread,lemon -Device cuda
```

Neu muon resume:

```powershell
powershell -ExecutionPolicy Bypass -File .\scripts\run_local_aero_camera_grasp_strong_pipeline.ps1 -Objects can,milk,bread,lemon -Device cuda -KeepExisting
```

Script nay se:

1. train phase `direct_close`
2. train phase `direct_insert`
3. train phase `direct_orient`
4. lay checkpoint tot nhat
5. in ra lenh view/eval/demo

### 4.2. Xem rollout cua checkpoint

```powershell
python scripts\view_local_grasp_policy.py --checkpoint outputs\grasp_ppo\camera_grasp_strong\best_eval.pt --config configs\grasp\ppo_camera_grasp_strong.json --reset-phase direct_orient --device cpu --camera robot_right_hand_pick_zoom --print-obs
```

### 4.3. Evaluate rollout so luong lon hon

```powershell
python models\grasp_local\eval_rollouts.py --checkpoint outputs\grasp_ppo\camera_grasp_strong\best_eval.pt --config configs\grasp\ppo_camera_grasp_strong.json --episodes 16 --reset-phase direct_orient --device cpu
```

### 4.4. Chay end-to-end demo

```powershell
powershell -ExecutionPolicy Bypass -File .\scripts\run_end_to_end_camera_policy_pick_demo.ps1 -Checkpoint outputs\grasp_ppo\camera_grasp_strong\best_eval.pt -Object can -LocalPolicyDevice cpu
```

Lenh tren se:

- giu locomotion ONNX cho base
- dung `pick_mode=policy_pick`
- handoff sang local camera grasp policy khi da vao workspace

Neu chi muon in command ma chua chay:

```powershell
powershell -ExecutionPolicy Bypass -File .\scripts\run_end_to_end_camera_policy_pick_demo.ps1 -PrintOnly
```

## 5. Vi sao setup nay la huong dung nhat cho repo nay

Neu de camera lai ca base, stack se mat on dinh. Runtime cua repo nay da cho thay:

- locomotion ONNX manh o phan di bo
- local grasp policy manh o phan ban tay/co tay gan vat

Vi vay cach dung nhat la tach:

- `base`: ONNX locomotion
- `local grasp`: camera + PPO local policy

Do la ly do `policy_pick` la mode nen dung, con `direct_pick` end-to-end bi khoa lai trong demo tong.

## 6. Gioi han can noi that

- Khong the bao dam `khong bao gio` xuyen vat the. MuJoCo la mo phong so, khong phai physics engine vo han.
- Setup nay da duoc siet de giam toi da xuyen, rung, truot, nhung van la gan thuc te hon chu khong phai ban sao hoan hao cua the gioi that.
- Policy local hien van dieu khien nhom ngon, ngon cai cuon, ngon cai dang/khep. Day manh hon truoc nhieu, nhung chua phai dieu khien doc lap tung khop tung ngon.

## 7. Neu muon nang tiep sau setup nay

Thu tu hop ly:

1. train manh local 9D cho on dinh
2. do success/hold rate tren nhieu object
3. doi `vision_backend` tu `segmentation` sang setup perception kho hon
4. them tactile/contact observation that su
5. neu can moi mo them action doc lap cho tung ngon

## 8. Ket luan

Neu muc tieu la:

- camera quan sat
- khong pha base locomotion
- local hand pickup manh hon
- physics/contact duoc siet lai

thi setup nay la duong manh nhat hien co trong repo nay ma van hop ly de train va demo.
