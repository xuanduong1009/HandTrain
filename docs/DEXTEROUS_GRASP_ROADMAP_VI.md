# Roadmap Gắp Vật 5 Ngón Từ Camera

Tài liệu này trả lời câu hỏi:

- từ source hiện tại có thể đi tới gắp vật 5 ngón được không
- đang có sẵn những gì
- còn thiếu những gì
- nên làm theo thứ tự nào để không bị quá sức

Mục tiêu của roadmap này không phải nói theo kiểu lý thuyết chung chung, mà là bám đúng vào repo hiện tại.

## 1. Đánh Giá Nhanh Hiện Trạng

Với source hiện tại:

- cho scan và perception: khá ổn
- cho pick đơn giản 2 ngón kiểu oracle: có thể phát triển tiếp
- cho dexterous 5-finger grasp chỉ bằng camera: chưa đủ

Lý do:

- camera runtime hiện tại mạnh ở phần nhìn, quét, lưu log, và hiển thị
- locomotion ONNX hiện tại chỉ lo cho phần base/body đi lại
- phần hand 5 ngón, local grasp, và contact refinement đã có dấu vết trong repo cũ nhưng chưa được nối lại thành một pipeline “gần bài toán thật”

## 2. Repo Hiện Có Sẵn Những Gì

### 2.1. Camera và scan runtime

Đã có:

- `demo_scan_environment.py`
- `core/test_robot_camera_viewer.py`
- `core/play_g1_aero_pretrained.py`
- `assets/scene_aero_pretrained_scan.xml`
- `assets/custom_env_scan.xml`
- `assets/unitree_g1/g1_final_fixed.xml`

Nhóm này cho phép:

- robot đi quét môi trường
- render camera đầu, tay, rear, stereo
- render depth/seg helper panel
- chạy `scene` hoặc `yolo`
- log video/JSON/frame

### 2.2. Grasp runtime cục bộ

Repo vẫn còn phần grasp cũ:

- `demo_pick_table_object.py`
- `models/grasp_local/runtime.py`
- `models/grasp_local/env_local_tabletop.py`
- `models/grasp_local/obs_builder.py`
- `models/grasp_local/policy_runner.py`
- `scripts/train_local_grasp_ppo.py`

Điểm quan trọng:

- trong `models/grasp_local/runtime.py` đã có rất nhiều logic liên quan tới:
  - `direct_pick`
  - `policy_pick`
  - palm contact
  - fingertip distance
  - hand-object distance
  - lift / hold / contact checks
- tức là repo không hề thiếu hoàn toàn phần local grasp

### 2.3. Contact và bàn tay

Hiện repo đã có:

- contact helper trong `core/custom_env_realism_test.py`
- nhiều contact pair trong `assets/scene_aero_pretrained_custom.xml`
- hand model `tetheria_aero_hand_open`

Điều này rất quan trọng vì:

- muốn gắp 5 ngón thì contact configuration phải rất ổn
- repo hiện tại đã có nền móng tốt hơn tôi tưởng ban đầu

## 3. Còn Thiếu Gì Để “Gần Bài Toán Thật”

Nếu muốn đi theo hướng gần thực tế hơn, tối thiểu còn thiếu 4 lớp:

### 3.1. Depth hoặc 6D pose estimation

Hiện đã có:

- depth render trong camera runtime
- segmentation trong simulator

Nhưng chưa có:

- bộ ước lượng pose 6D thật cho vật
- pipeline biến detection thành pose cầm nắm ổn định

### 3.2. Arm IK hoặc motion planning

Hiện đã có:

- các pose/script trong grasp runtime

Nhưng chưa có đầy đủ:

- IK solver rõ ràng cho target pose bất kỳ từ camera
- planner để đưa tay từ nhìn thấy vật tới pre-grasp pose một cách tổng quát

### 3.3. Local grasp controller cho hand 5 ngón

Hiện đã có:

- local env
- PPO configs
- local runtime
- scripted grasp states

Nhưng chưa có:

- một policy local đã chứng minh gắp tốt trên nhiều vật
- một pipeline sạch nối camera perception vào local hand controller

### 3.4. Tactile hoặc contact-based refinement

Hiện repo có:

- contact checks
- palm/tip hit logic
- nhiều tín hiệu hình học/contact trong `models/grasp_local/runtime.py`

Nhưng chưa có:

- tactile sensor đúng nghĩa
- controller đóng vòng dùng contact để sửa grasp tinh vi theo thời gian thực

## 4. Roadmap Theo 3 Mức

Đây là roadmap thực dụng nhất với repo hiện tại.

### Mức 1: Camera + Oracle Pose + Script Grasp

Đây là mức nên làm trước.

Ý tưởng:

1. camera phát hiện vật
2. không dùng pose estimation học máy thật
3. lấy pose object trực tiếp từ MuJoCo simulator
4. dùng pose đó làm “oracle target”
5. đưa arm tới pre-grasp
6. dùng scripted grasp/local runtime để đóng ngón và lift

Ưu điểm:

- dễ làm nhất
- tận dụng được rất nhiều source đã có
- cho phép kiểm tra câu hỏi quan trọng:
  - robot có thể đi tới vật không
  - arm có đưa tới đúng không
  - hand 5 ngón có contact đúng không
  - object có lift được không

Nguồn tận dụng trong repo:

- perception/scan: `core/test_robot_camera_viewer.py`
- object location oracle: MuJoCo body pose / site pose
- grasp state machine: `models/grasp_local/runtime.py`
- collision/contact: `core/custom_env_realism_test.py`

Đây là mức tôi khuyên nên làm thật nếu muốn “setup thử”.

### Mức 2: Camera + 6D Pose + Local Grasp Policy

Ý tưởng:

1. camera phát hiện vật
2. dùng depth hoặc vision model để suy pose 3D/6D
3. arm đi tới pre-grasp pose bằng IK/planning
4. local grasp policy xử lý đoạn cục bộ cuối
5. contact logic xác nhận hold/lift

Khó hơn mức 1 ở:

- perception bắt đầu phải “thật hơn”
- sai số pose làm arm dễ lệch
- local controller cần chịu được sai số perception

Nguồn tận dụng trong repo:

- depth render hiện có
- local env PPO hiện có
- runtime grasp cục bộ hiện có

Cần bổ sung:

- module pose estimation
- bridge từ pose estimation sang target arm pose

### Mức 3: Camera + Tactile + Dexterous Closed-Loop Grasp

Đây mới là mức gần bài toán thật nhất.

Ý tưởng:

1. camera nhìn và ước lượng vật
2. arm tiếp cận
3. hand 5 ngón đóng lại
4. tactile/contact feedback liên tục sửa ngón
5. controller giữ object ổn định khi object xoay, trượt, hoặc lệch

Đây là mức khó nhất vì:

- không chỉ cần thấy vật
- mà còn cần kiểm được micro-adjustment của từng ngón
- cần perception + contact + hand control cùng chạy vòng kín

Mức này chưa nên làm ngay nếu mức 1 còn chưa đứng vững.

## 5. Tôi Khuyên Nên Đi Theo Hướng Nào

Nếu làm đồ án thực dụng và muốn ra kết quả nhìn được:

1. làm mức 1 trước
2. sau khi mức 1 chạy ổn, mới nâng dần lên mức 2
3. chỉ nghĩ tới mức 3 khi đã có local grasp khá vững

Lý do:

- mức 1 cho bạn kết quả nhanh nhất
- mức 1 cũng giúp bóc tách lỗi rõ nhất
- nếu mức 1 còn không lift được thì nhảy lên 6D/tactile là quá sớm

## 6. Setup Mức 1 Cụ Thể Với Repo Này

### 6.1. Giữ camera runtime cho scan và quan sát

Dùng:

- `demo_scan_environment.py`
- `core/test_robot_camera_viewer.py`

Mục tiêu:

- xác nhận camera nào nhìn vật tốt nhất
- xác nhận base có thể tới vùng bàn tốt không
- chọn camera chính cho grasp, thường là head zoom hoặc hand zoom

### 6.2. Dùng object pose oracle từ simulator

Thay vì đoán pose thật từ ảnh ngay:

- đọc trực tiếp pose của object body trong MuJoCo
- dùng pose này làm target cho pre-grasp

Điều này là “ăn gian”, nhưng rất có ích ở giai đoạn setup.

### 6.3. Nối qua grasp runtime cũ

Khối đáng tận dụng:

- `models/grasp_local/runtime.py`

Ở đó đã có:

- state machine cho tiếp cận
- grip progression
- palm/tip contact checks
- lift/hold conditions

Nói cách khác:

- pipeline hand không cần viết lại từ đầu
- chỉ cần nối perception/oracle target vào cho sạch hơn

### 6.4. Dùng contact như pseudo-tactile trước

Trước khi có tactile thật:

- dùng palm contact
- fingertip contact
- hand-object distance
- object lift condition

Những tín hiệu này đã xuất hiện rất nhiều trong `models/grasp_local/runtime.py`.

Đây là cách thực dụng nhất để giả lập tactile refinement bước đầu.

## 7. Setup Mức 2 Cần Thêm Gì

Sau khi mức 1 ổn, mới thêm:

- object pose estimation từ RGB-D
- 6D pose solver hoặc object-centric estimator
- bridge từ pose estimator sang arm target
- robustness trước sai số pose

Ở mức này, depth panel hiện có trong scan runtime sẽ bắt đầu thực sự có ích.

## 8. Setup Mức 3 Cần Thêm Gì

Muốn đi tiếp mức 3, tối thiểu phải có:

- tactile sensors hoặc tactile proxy mạnh hơn
- closed-loop finger controller
- local dexterous grasp policy tốt hơn scripted grip
- object stabilization strategy

Đây là phần khó nhất và cũng là phần lâu nhất.

## 9. Kết Luận Thực Dụng

Nếu hỏi “camera hiện tại có đủ thông minh để điều khiển hand 5 ngón lấy vật không” thì câu trả lời là:

- chưa, nếu đòi bài toán thật ngay
- nhưng repo hiện tại đã đủ nền để setup mức 1 rất nghiêm túc

Nói chính xác hơn:

- scan/perception runtime: đã khá mạnh
- locomotion ONNX: đã có
- hand/contact/grasp local runtime: cũng đã có khá nhiều
- thiếu nhất hiện tại là cầu nối perception -> target pose -> local hand control

Vì vậy hướng hợp lý nhất là:

- làm `mức 1: camera + oracle pose + script/local grasp`

Đây là mức có xác suất thành công cao nhất nếu muốn “setup thử” trong repo hiện tại.

## 10. Nếu Làm Tiếp Thì Nên Sửa File Nào

Nếu đi mức 1, file nên xem đầu tiên:

1. `core/test_robot_camera_viewer.py`
2. `models/grasp_local/runtime.py`
3. `core/custom_env_realism_test.py`
4. `assets/scene_aero_pretrained_custom.xml`
5. `demo_pick_table_object.py`

Vai trò:

- `core/test_robot_camera_viewer.py`
  phần camera/perception/scan
- `models/grasp_local/runtime.py`
  phần hand, grasp state machine, lift logic
- `core/custom_env_realism_test.py`
  phần contact/collision support
- `assets/scene_aero_pretrained_custom.xml`
  phần scene contact pairs cho object và fingertip
- `demo_pick_table_object.py`
  entry point để tận dụng grasp runtime cũ
