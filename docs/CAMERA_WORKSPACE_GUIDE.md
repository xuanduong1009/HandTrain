# Hướng Dẫn Workspace Camera G1

Tài liệu này là bản giải thích chi tiết cho workspace camera của robot G1 trong MuJoCo.

Mục tiêu của file này là để người đọc:

- hiểu ý tưởng đồ án đang làm
- hiểu source chạy theo luồng nào
- biết camera được gắn vào robot ra sao
- biết từng file chính có nhiệm vụ gì
- biết phải đọc code theo thứ tự nào
- biết chạy demo như thế nào

Tài liệu này ban đầu tập trung vào camera, perception, scan, và demo quan sát.

Tuy nhiên, workspace hiện tại đã được nối thêm một nhánh `camera-guided local grasp` mạnh hơn để phục vụ bài toán:

- giữ locomotion ONNX của base ổn định
- dùng camera để quan sát vật
- handoff sang local policy để điều khiển cổ tay và bàn tay phải
- siết contact/physics để giảm xuyên bàn, xuyên vật, và giảm trượt khi grasp

## 1. Ý Tưởng Đồ Án Hiện Tại

Ý tưởng chính của đồ án ở giai đoạn này là:

1. dùng một policy ONNX locomotion đã train sẵn cho robot G1 đi lại trong môi trường MuJoCo
2. gắn nhiều camera trực tiếp lên robot
3. để robot di chuyển và quét môi trường
4. hiển thị những gì camera nhìn thấy
5. thử nhiều cách nhận biết vật thể và nhiều kiểu camera khác nhau

Nói ngắn gọn:

- robot không còn tập trung vào gắp vật nữa
- mục tiêu hiện tại là nghiên cứu camera onboard, perception, scan môi trường, và logging dữ liệu

## 2. Mục Tiêu Kỹ Thuật Của Workspace

Workspace này được xây để phục vụ các việc sau:

- test nhiều camera gắn trên robot
- so sánh góc nhìn giữa camera đầu, camera tay, camera sau, stereo
- cho robot đi quét môi trường bằng locomotion policy
- hiển thị detection theo `scene` hoặc `yolo`
- thêm nhiễu và hiệu ứng để giả lập cảm biến thật hơn
- lưu video, frame, log JSON để phân tích về sau

Những gì workspace này vẫn chưa nhắm tới ở thời điểm hiện tại:

- end-to-end camera điều khiển luôn cả base locomotion
- dexterous hand điều khiển độc lập từng khớp từng ngón như tay thật ngoài đời
- ROS manipulation runtime hoàn chỉnh
- bảo đảm vật lý đúng 100% như môi trường thật

## 3. Luồng Runtime Chính

Luồng chạy chính của repo:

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

Giải thích:

- `demo_scan_environment.py`
  là file launcher ngắn, chỉ để lệnh chạy gọn và ổn định
- `core/test_robot_camera_viewer.py`
  là runtime chính của toàn bộ hệ camera
- `core/play_g1_aero_pretrained.py`
  là cầu nối giữa MuJoCo và ONNX locomotion policy
- `core/custom_env_realism_test.py`
  chứa helper liên quan tới contact/collision để robot không xuyên bàn và tương tác môi trường hợp lý hơn
- `assets/scene_aero_pretrained_scan.xml`
  là scene tổng, nơi robot và môi trường được ghép lại
- `assets/unitree_g1/g1_final_fixed.xml`
  chứa model robot và các camera gắn trên robot
- `assets/custom_env_scan.xml`
  chứa bàn, vật thể, tường, floor, camera `overview`
- `onnx/g1_policy_custom.onnx`
  là policy locomotion đã train sẵn

## 4. Từng File Chính Làm Gì

### `demo_scan_environment.py`

File này rất nhỏ.

Nó chỉ làm một việc:

- gọi `main()` từ `core/test_robot_camera_viewer.py`

Lý do giữ file này:

- chạy nhanh bằng một lệnh ngắn
- người dùng không cần nhớ tên file runtime dài

### `core/play_g1_aero_pretrained.py`

Đây là file điều khiển locomotion bằng ONNX.

Nó chịu trách nhiệm:

- load scene MuJoCo hiện tại
- load reference scene để lấy pose khởi tạo hợp lệ cho G1
- load model ONNX
- xây observation vector cho policy
- chạy inference
- map output của policy ra actuator control
- step mô phỏng

Điểm quan trọng:

- file này không train gì cả
- nó chỉ chạy inference của policy locomotion đã có sẵn

### `core/custom_env_realism_test.py`

File này hỗ trợ phần contact và collision.

Vai trò của nó:

- phân loại geom nào là robot
- geom nào là floor
- geom nào là furniture
- geom nào là object
- bật collision đúng giữa robot và môi trường

Nếu bỏ phần này:

- robot có thể xuyên bàn
- collision có thể sai
- demo scan nhìn sẽ rất giả

### `core/test_robot_camera_viewer.py`

Đây là file quan trọng nhất của workspace.

Nó chịu trách nhiệm gần như toàn bộ logic camera:

- tạo `AeroPretrainedRunner`
- render ảnh từ camera gắn trên robot
- render depth và segmentation
- chạy detector `scene` hoặc `yolo`
- vẽ bounding box, text, HUD
- quản lý wall mode, auto mode, both mode
- quản lý minimap memory
- quản lý log video / frame / JSON
- mở cửa sổ OpenCV
- đồng bộ với MuJoCo viewer 3D

Nếu bạn chỉ có thời gian đọc một file để hiểu project, hãy đọc file này trước.

## 5. Camera Được Gắn Vào Robot Như Thế Nào

Đây là điểm quan trọng nhất dễ bị hiểu nhầm.

Camera trong project này không phải:

- crop từ cửa sổ viewer
- đổi góc nhìn ngoài cho đẹp
- webcam thật

Camera ở đây là camera MuJoCo được khai báo trực tiếp trong XML của robot.

Nghĩa là:

- camera nằm trên một body cụ thể của robot
- body quay thì camera quay theo
- body dịch chuyển thì camera dịch chuyển theo

Ví dụ:

- camera đầu được gắn trong phần torso/head của robot
- camera tay được gắn trong body cổ tay

Khai báo camera nằm chủ yếu ở:

- `assets/unitree_g1/g1_final_fixed.xml`

Ví dụ camera:

```xml
<camera name="robot_head_pick_zoom" pos="0.005 0.000 0.385" xyaxes="0 -1 0 0.45 0 0.893" fovy="58" />
<camera name="robot_right_hand_pick_zoom" pos="0.132 -0.010 0.046" xyaxes="0 -1 0 0.79 0 0.613" fovy="52" />
```

Cách đọc:

- `name`
  tên camera dùng trong CLI
- `pos`
  vị trí camera trong local frame của body chứa nó
- `xyaxes`
  hướng camera trong cách biểu diễn của MuJoCo
- `fovy`
  độ mở góc nhìn theo phương dọc, ảnh hưởng trực tiếp tới cảm giác zoom/wide

## 6. Danh Sách Camera Hiện Có

Camera hiện tại của workspace gồm:

- `overview`
- `track`
- `robot_head_front`
- `robot_head_stereo_left`
- `robot_head_stereo_right`
- `robot_head_down`
- `robot_head_pick_zoom`
- `robot_chest_wide`
- `robot_over_shoulder_right`
- `robot_head_rear`
- `robot_left_hand_pick`
- `robot_left_hand_pick_zoom`
- `robot_right_hand_pick`
- `robot_right_hand_pick_zoom`

Ý nghĩa từng nhóm:

### Camera ngoài robot

- `overview`
  camera toàn cảnh môi trường
- `track`
  camera ngoài dùng để nhìn robot từ bên ngoài

### Camera đầu / thân trên

- `robot_head_front`
  góc nhìn thẳng phía trước
- `robot_head_stereo_left`
  mắt trái trong cặp stereo
- `robot_head_stereo_right`
  mắt phải trong cặp stereo
- `robot_head_down`
  góc nhìn chúc xuống
- `robot_head_pick_zoom`
  góc đầu zoom hơn để nhìn vật
- `robot_chest_wide`
  góc ngực rộng
- `robot_over_shoulder_right`
  góc vai phải nhìn chéo xuống
- `robot_head_rear`
  camera phía sau đầu

### Camera tay

- `robot_left_hand_pick`
  camera tay trái góc rộng
- `robot_left_hand_pick_zoom`
  camera tay trái zoom
- `robot_right_hand_pick`
  camera tay phải góc rộng
- `robot_right_hand_pick_zoom`
  camera tay phải zoom

Muốn xác nhận camera hiện có trong scene đang chạy, luôn có thể dùng:

```powershell
python demo_scan_environment.py --list-cameras
```

## 7. Môi Trường Scan Được Bố Trí Ra Sao

Môi trường scan nằm trong:

- `assets/custom_env_scan.xml`

Nó chứa:

- floor
- tường bao
- bốn bàn:
  - south
  - north
  - east
  - west
- nhiều vật thể đặt trên các bàn
- camera `overview`

Các loại vật chính:

- can
- bottle
- cereal
- milk
- bread
- lemon

Ngoài ra còn có thêm một số bản duplicate để scene đỡ nghèo và để demo scan có giá trị hơn.

Ý đồ của scene này là:

- robot phải đi nhiều vị trí mới nhìn được các bàn khác nhau
- mỗi camera sẽ có ưu/nhược điểm riêng
- perception sẽ có sự thay đổi theo vị trí, góc nhìn và loại detector

## 8. Các Chế Độ Camera Chính

Runtime hiện hỗ trợ:

- `head`
- `hand`
- `both`
- `wall`
- `auto`

### `head`

- chỉ hiển thị camera đầu đang được chọn

### `hand`

- chỉ hiển thị camera tay đang được chọn

### `both`

- hiển thị head và hand cùng lúc

### `wall`

- hiển thị nhiều camera cùng lúc theo kiểu dashboard
- hợp để so sánh nhiều góc nhìn

### `auto`

- runtime tự ưu tiên head hoặc hand tùy tình huống scan
- hợp để demo kiểu “handoff” giữa camera đầu và camera tay

## 9. Detector Modes

Runtime hỗ trợ 3 detector mode:

- `scene`
- `yolo`
- `none`

### `scene`

Đây là mode ổn định nhất trong simulator.

Cách hoạt động:

- render segmentation từ MuJoCo
- tìm object geom đang hiện trong ảnh
- gom pixel visible thành bounding box
- map tên object trong simulator sang label chuẩn như `can`, `bottle`, `milk`

Ưu điểm:

- rất ổn định
- tốt để debug camera
- tốt để nghiên cứu scan trong simulator

Nhược điểm:

- không phải model học thật
- mang tính “oracle” của simulator

### `yolo`

Đây là mode gần perception học máy hơn.

Cách hoạt động:

- render RGB
- đưa ảnh vào Ultralytics YOLO
- lấy box và class từ model

Ưu điểm:

- gần bài toán thị giác thực hơn

Nhược điểm:

- có thể bỏ sót vật custom trong scene MuJoCo
- phụ thuộc model `yolov8n.pt` hoặc model khác bạn cung cấp

### `none`

- chỉ hiện ảnh camera
- không chạy detector

Mode này phù hợp khi:

- chỉ muốn xem góc nhìn camera
- muốn giảm overhead
- muốn test mount camera trước

## 10. Motion Modes

Runtime hỗ trợ:

- `fixed`
- `patrol`
- `tour`

### `fixed`

- dùng trực tiếp các giá trị `vx`, `vy`, `wz` từ CLI
- hợp để test lệnh điều khiển đơn giản

### `patrol`

- robot đi theo quỹ đạo quét quanh tâm phòng
- hợp để demo scan liên tục

### `tour`

- robot đi theo waypoint inspection quanh các bàn
- dừng ngắn ở các điểm quan sát
- đây là mode hợp nhất cho demo scan nhiều bàn

## 11. Sensor Realism

Một phần quan trọng của workspace là nâng ảnh camera từ “sim quá sạch” sang gần cảm biến hơn.

Runtime hiện có:

- `clean`
- `realistic`
- `harsh`

Ngoài preset, còn có thể chỉnh tay:

- blur
- noise
- gamma
- vignette
- JPEG quality

Mục tiêu:

- nghiên cứu domain gap
- xem detector thay đổi ra sao khi chất lượng ảnh xấu đi
- tạo demo gần thực tế hơn

## 12. Memory, Logging, UI

### Object memory

Runtime không chỉ hiển thị detection của frame hiện tại.

Nó còn lưu:

- label đã thấy
- object body tương ứng
- object gần bàn nào
- object xuất hiện lúc nào

### Logging

Có thể lưu:

- video MP4
- từng frame PNG
- JSONL log

### UI

Cửa sổ camera hiện có thể gồm:

- panel camera chính
- wall dashboard
- status panel
- minimap
- depth helper panel
- segmentation helper panel

## 13. Các Lệnh Nên Dùng

### Lệnh mạnh nhất để demo toàn bộ stack

```powershell
python demo_scan_environment.py --camera-mode wall --motion tour --detector scene --sensor-profile realistic --record-dir outputs\max_demo --record-video --record-json
```

### Demo handoff head sang hand

```powershell
python demo_scan_environment.py --camera-mode auto --motion tour --detector scene
```

### Xem head và hand cùng lúc kèm depth/seg

```powershell
python demo_scan_environment.py --camera-mode both --motion patrol --detector scene --aux-streams depth,seg
```

### Test YOLO với cảm biến xấu

```powershell
python demo_scan_environment.py --camera-mode head --motion fixed --vx 0.18 --detector yolo --sensor-profile harsh
```

### Chạy nhẹ cho máy yếu hơn

```powershell
python demo_scan_environment.py --motion patrol --detector scene --render-width 320 --render-height 240 --window-fps 6 --camera-mode head --aux-streams ""
```

## 14. Nên Đọc Source Theo Thứ Tự Nào

Nếu bạn muốn nắm project nhanh, nên đọc theo thứ tự này:

1. `README.md`
2. `demo_scan_environment.py`
3. `core/test_robot_camera_viewer.py`
4. `core/play_g1_aero_pretrained.py`
5. `core/custom_env_realism_test.py`
6. `assets/scene_aero_pretrained_scan.xml`
7. `assets/custom_env_scan.xml`
8. `assets/unitree_g1/g1_final_fixed.xml`

Lý do:

- đọc `demo_scan_environment.py` để biết entry point
- đọc `test_robot_camera_viewer.py` để biết runtime chính
- đọc `play_g1_aero_pretrained.py` để biết locomotion ONNX chạy thế nào
- đọc XML để hiểu camera và scene được gắn ra sao

Nếu muốn hiểu code sâu hơn:

- dùng thêm `docs/camera_code_walkthrough.ipynb`

## 15. Notebook Dùng Để Làm Gì

Notebook chính:

- `docs/camera_code_walkthrough.ipynb`

Notebook này dùng để:

- giải thích luồng code
- probe từng phần nhỏ
- render ảnh tĩnh
- render GIF ngắn
- cho người đọc hiểu code mà không cần chạy full demo ngay

Nó không thay thế runtime thật.

Demo runtime thật vẫn nên chạy bằng PowerShell.

## 16. Những File Nào Có Thể Xóa

Nếu mục tiêu chỉ là giữ runtime camera hoạt động, các file sau có thể xóa:

- `outputs/`
- `docs/camera_code_walkthrough.ipynb`
- `docs/CAMERA_STATUS_REPORT_2026-03-24.md`

Không nên xóa:

- `demo_scan_environment.py`
- `core/test_robot_camera_viewer.py`
- `core/play_g1_aero_pretrained.py`
- `core/custom_env_realism_test.py`
- `assets/scene_aero_pretrained_scan.xml`
- `assets/custom_env_scan.xml`
- `assets/unitree_g1/g1_final_fixed.xml`
- `onnx/g1_policy_custom.onnx`

Riêng:

- `yolov8n.pt`
  chỉ xóa nếu chắc chắn không dùng `--detector yolo`

## 17. Lỗi Thường Gặp

### `No module named mujoco`

Nguyên nhân:

- sai Python environment

Cách xử lý:

- chọn lại kernel/env đúng
- hoặc cài `mujoco` vào env đang dùng

### `No module named core`

Nguyên nhân:

- mở notebook sai thư mục
- chưa chạy cell setup
- đang dùng repo copy khác

Cách xử lý:

- mở đúng repo
- chạy setup cell trước
- kiểm tra repo root trong notebook

### `scene` chạy được nhưng `yolo` lỗi

Thường là:

- thiếu `ultralytics`
- thiếu file `yolov8n.pt`
- model path sai

### Ảnh camera nhìn quá nét

Điều này là bình thường.

Nguyên nhân:

- ảnh hiện tại là render simulator
- chưa phải cảm biến thật

Muốn gần thật hơn:

- dùng `--sensor-profile realistic`
- hoặc `--sensor-profile harsh`

## 18. Kết Luận

Workspace này hiện là một nhánh nghiên cứu camera/perception cho robot G1 trong MuJoCo.

Giá trị chính của source hiện tại là:

- có locomotion ONNX chạy được
- có nhiều camera onboard thật trong XML
- có nhiều mode hiển thị camera
- có detector `scene` và `yolo`
- có motion scan để robot đi quét môi trường
- có logging để lưu dữ liệu
- có UI để nhìn và phân tích kết quả dễ hơn

Nếu bạn cần hiểu project để làm đồ án, hãy xem nó như một hệ gồm 4 lớp:

1. locomotion
2. scene + camera mounting
3. render + perception
4. dashboard + logging

Đọc theo 4 lớp đó sẽ nắm source nhanh nhất.

## Phụ Lục A. Setup Local Camera Grasp Mạnh Để Chạy Buổi Tối

Phần này là bổ sung mới cho workspace hiện tại.

Mục tiêu của nhánh này không phải thay thế locomotion hiện có, mà là:

- giữ base đi đứng bằng ONNX như cũ
- dùng camera để quan sát vật
- khi robot đã vào vùng thao tác thì handoff sang local grasp policy
- local policy điều khiển cổ tay và bàn tay phải để ôm, kẹp, nhấc vật

Nói ngắn gọn:

- `base locomotion` vẫn là phần ổn định sẵn có
- `camera + local grasp policy` chỉ xử lý đoạn cuối gần vật

### A.1. Những gì đã được nâng cấp

Nhánh strong mới đã thêm mấy điểm quan trọng sau:

- action local grasp không còn chỉ là `7D`
- policy mới hỗ trợ `9D`

Cụ thể `9D` gồm:

- `delta_eef_pos` 3 chiều
- `delta_eef_rot` 3 chiều
- `nonthumb_close_cmd`
- `thumb_close_cmd`
- `thumb_abd_cmd`

Điều này có nghĩa là policy không còn chỉ bóp bàn tay bằng một thanh `grasp_progress` chung nữa, mà đã có thể:

- điều khiển nhóm 4 ngón còn lại
- điều khiển độ cuộn của ngón cái
- điều khiển độ dạng/khép của ngón cái

Về perception, config mạnh hiện tại bật:

- `rgb_head`
- `rgb_wrist`
- `depth_head`
- `depth_wrist`

Về physics/contact, contact helper đã được siết thêm cho:

- fingertip
- palm
- object
- furniture
- floor
- robot collision geoms

Mục tiêu là giảm tối đa:

- robot xuyên bàn
- tay xuyên vật
- vật bật ra vì tiếp xúc quá mềm

### A.2. File chính của setup mạnh

Các file bạn cần nhớ:

- [ppo_camera_grasp_strong.json](C:/Users/ADMIN/Downloads/CustomEnvHand-2/configs/grasp/ppo_camera_grasp_strong.json)
  Đây là config train mạnh nhất hiện tại cho local camera grasp.

- [run_local_aero_camera_grasp_strong_pipeline.ps1](C:/Users/ADMIN/Downloads/CustomEnvHand-2/scripts/run_local_aero_camera_grasp_strong_pipeline.ps1)
  Đây là pipeline chính để train theo auto-curriculum.

- [run_end_to_end_camera_policy_pick_demo.ps1](C:/Users/ADMIN/Downloads/CustomEnvHand-2/scripts/run_end_to_end_camera_policy_pick_demo.ps1)
  Đây là script để chạy demo end-to-end sau khi đã có checkpoint.

- [ppo_policy.py](C:/Users/ADMIN/Downloads/CustomEnvHand-2/models/grasp_local/ppo_policy.py)
  Đây là nơi map action `7D/9D`.

- [action_adapter.py](C:/Users/ADMIN/Downloads/CustomEnvHand-2/models/grasp_local/action_adapter.py)
  Đây là nơi nối output của policy vào cổ tay và bàn tay thật trong runtime.

- [env_local_tabletop.py](C:/Users/ADMIN/Downloads/CustomEnvHand-2/models/grasp_local/env_local_tabletop.py)
  Đây là env local dùng cho train, eval, và rollout viewer.

- [custom_env_realism_test.py](C:/Users/ADMIN/Downloads/CustomEnvHand-2/core/custom_env_realism_test.py)
  Đây là nơi đang siết physics/contact.

### A.3. Lệnh nên chạy tối nay

Nếu muốn bootstrap mọi thứ còn thiếu trước:

```powershell
python scripts\ensure_runtime_assets.py --device cpu
```

Lệnh này sẽ:

- đảm bảo `yolov8n.pt` có sẵn trong repo
- đảm bảo `outputs/grasp_ppo/camera_grasp_strong/latest.pt` tồn tại
- nếu thiếu checkpoint strong thì tự train ra một checkpoint bootstrap tối thiểu

Sau đó mới tới các lệnh train/view/eval/demo bên dưới.

Nếu mục tiêu là train nhánh mạnh:

```powershell
powershell -ExecutionPolicy Bypass -File .\scripts\run_local_aero_camera_grasp_strong_pipeline.ps1 -Objects can,milk,bread,lemon -Device cuda
```

Nếu muốn resume:

```powershell
powershell -ExecutionPolicy Bypass -File .\scripts\run_local_aero_camera_grasp_strong_pipeline.ps1 -Objects can,milk,bread,lemon -Device cuda -KeepExisting
```

Script trên sẽ tự đi theo curriculum:

1. `direct_close`
2. `direct_insert`
3. `direct_orient`

Sau đó nó sẽ in ra:

- checkpoint tốt nhất
- lệnh view rollout
- lệnh eval
- lệnh demo end-to-end

Nếu bạn đã có checkpoint và chỉ muốn xem rollout:

```powershell
python scripts\view_local_grasp_policy.py --checkpoint outputs\grasp_ppo\camera_grasp_strong\best_eval.pt --config configs\grasp\ppo_camera_grasp_strong.json --reset-phase direct_orient --device cpu --camera robot_right_hand_pick_zoom --print-obs
```

Nếu muốn evaluate kỹ hơn:

```powershell
python models\grasp_local\eval_rollouts.py --checkpoint outputs\grasp_ppo\camera_grasp_strong\best_eval.pt --config configs\grasp\ppo_camera_grasp_strong.json --episodes 16 --reset-phase direct_orient --device cpu
```

Nếu muốn chạy demo end-to-end mà vẫn giữ base locomotion ổn:

```powershell
powershell -ExecutionPolicy Bypass -File .\scripts\run_end_to_end_camera_policy_pick_demo.ps1 -Checkpoint outputs\grasp_ppo\camera_grasp_strong\best_eval.pt -Object can -LocalPolicyDevice cpu
```

Lệnh trên sẽ:

- cho base đi bằng ONNX
- dùng `pick_mode=policy_pick`
- handoff sang local grasp policy khi đã vào vùng thao tác

### A.4. Tại sao đây là hướng đúng nhất cho source hiện tại

Nếu để camera lái luôn cả base, runtime sẽ mất ổn định nhanh.

Source hiện tại cho thấy rõ:

- locomotion ONNX mạnh ở phần đi bộ
- local grasp policy mạnh ở phần gần vật

Vì vậy cách dùng hợp lý nhất là tách 2 tầng:

- tầng 1: base locomotion
- tầng 2: local camera grasp

Đó cũng là lý do `policy_pick` là mode nên dùng cho demo mạnh, còn `direct_pick` end-to-end vẫn không nên mở lại cho đường chạy chính.

### A.5. Giới hạn cần nói thẳng trong báo cáo

Phần này cần ghi rõ khi trình bày:

- không thể cam kết `không bao giờ xuyên vật thể` theo nghĩa tuyệt đối
- MuJoCo vẫn là mô phỏng số
- setup hiện tại đã được siết mạnh để giảm xuyên, giảm trượt, tăng bám contact
- local hand hiện đã mạnh hơn trước nhiều nhưng vẫn chưa phải điều khiển độc lập mọi khớp của 5 ngón

Nói đúng nhất là:

- đã nâng lên mức rất mạnh và thực dụng trong phạm vi source hiện có
- đủ tốt để train local camera grasp nghiêm túc
- chưa phải bài toán dexterous hand hoàn hảo như ngoài đời thật
