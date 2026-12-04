# Cẩm nang Thuyết trình, Phản biện YOLO26 & Rà soát Báo cáo Đồ án CS331

> **Đối tượng sử dụng:** Người trình bày phần **Object Detection (YOLO26)**, giao thức bàn giao sang **Multi-Object Tracking (DeepSORT / OC-SORT / UCMCTrack)** và **Demo Hugging Face ZeroGPU** trên bộ dữ liệu **UA-DETRAC**.  
> **Nguyên tắc biên soạn:** Mọi con số, siêu tham số, đường dẫn biểu đồ và phân tích dưới đây đều đối chiếu trực tiếp từ mã nguồn, checkpoint `best.pt`, báo cáo thực nghiệm `bao_cao_detector_yolo26.md` và kết quả test `test_eval_run_02_e10_v2`.

---

## PHẦN 1. RÀ SOÁT CÁC ĐIỂM CHƯA HỢP LÝ TRONG `Vehicle_Detection_Tracking_Content`

Tài liệu `Vehicle_Detection_Tracking_Content.docx` *(bản lưu cũ ngày 26/11/2026)* được soạn từ ngày **26/11/2026** (trước khi nhóm chốt `E10`, tune lại cả 3 tracker và nâng cấp Evaluator lên Protocol v2). Nếu dùng nguyên văn bản cũ để báo cáo hoặc chiếu slide, hội đồng sẽ bắt bẻ ngay ở **9 điểm lệch nghiêm trọng** sau:

| STT | Vị trí trong tài liệu cũ | Nội dung cũ đang ghi sai / lỗi thời | Thực tế đã làm trong code & thực nghiệm cuối | Mức độ |
| :---: | :--- | :--- | :--- | :---: |
| **1** | **Mục 5.4 — Fine-tuning (`lr0`, `batch`, `epochs`)** | Ghi `Epochs/batch size: 50, 16` và `MuSGD, lr0=0.004`. | Sai **10×** learning rate và sai batch ở mô hình chốt `E10`: thực tế là **`lr0 = 0.0004`** (vì Muon có hệ số `3×` tạo peak LR `~0.001195`; nếu để `0.004` hoặc `0.01` thì model sập ngay Epoch 2–3 như `E4/E5`), **`batch = 12`** (chỉ `E5–E9` chạy `16`, `E1–E4` chạy `32`), và dù đặt `epochs=50`, `E10` dừng sớm ở **Epoch 16** (`patience=10`) với **`best.pt` tại Epoch 6**. | **Nghiêm trọng** |
| **2** | **Mục 5.4 — Augmentation** | Chỉ ghi chung chung: *"Mặc định YOLO26"*. | Bỏ sót hoàn toàn các quyết định cốt lõi làm nên nhảy vọt của `E10`: tăng **`scale = 0.9`**, tắt **`mixup = 0.0`** (so với `0.05` ở `E6–E9`), giữ mặc định HSV/Mosaic/Translate/FlipLR của YOLO, đồng thời kết hợp **Train-only Ignore-Region Masking `(114, 114, 114)`** và **Targeted RFS (`others 3×`, `night van 2×`)**. | **Nghiêm trọng** |
| **3** | **Mục 5.4 — `Confidence / IoU threshold: 0.5, 0.7`** | Gộp chung thành một cặp `0.5, 0.7` không rõ ngữ cảnh. | Hệ thống có 3 ngưỡng riêng cho 3 giai đoạn:<br>• **Chấm Detector (`Lean Eval`):** `infer_conf=0.001` (vẽ P–R tính mAP), `eval_conf_thresh=0.25`, `op_iou_thresh=0.70`, `ignore_mode='post_match'`.<br>• **Xuất CSV Handoff cho Tracking:** `conf_threshold=0.05`, `class_agnostic_nms=True`, `nms_iou_threshold=0.70`, `min_box_wh=2.0`, `FP16`.<br>• **Demo `demo_hf/`:** mặc định `conf=0.40`, `iou=0.70` (riêng OC-SORT frozen mới dùng `det_thresh=0.50`). | **Nghiêm trọng** |
| **4** | **Mục 5.4 — `Hardware: T4, L4`** | Ghi chung `T4, L4` không tách giai đoạn. | Detector `E10` được train và chấm trên **NVIDIA L4** (`ultralytics==8.4.220`, PyTorch `2.14.1+cu130`). Lượt tracking `run_01` chạy trên **Tesla T4**; lượt `test_eval_run_02_e10_v2` chạy **CPU** (tái sử dụng kết quả DeepSORT/OC-SORT đã kiểm chứng SHA-256 từ `run_01` + chạy mới UCMCTrack E10 trên CPU). | **Trung bình** |
| **5** | **Mục 6.1.5 & 6.1.6 — Tham số DeepSORT** | Ghi `max_cosine_distance=0.2`, `max_iou_distance=0.7`, `embedder_gpu=False` và liệt kê hạn chế *"chạy CPU"*. | Đây là cấu hình **baseline cũ**. Bản **Frozen Val-12** đã chốt của nhóm là: `max_cosine_distance = 0.5`, `max_iou_distance = 0.8`, **`min_confidence = 0.4`**, **`embedder_gpu = True`** (MobileNetV2 chạy GPU FP32 với `half=False`, `nn_budget=100`). | **Nghiêm trọng** |
| **6** | **Mục 6.2.5 — Tham số OC-SORT** | Ghi `Det_thresh=0.05`, `Max_age=30`, `min_hits=3`, `Iou_threshold=0.3`, `Delta_t=3`, `Inertia=0.2` (thiếu `asso_func`). | Đây là **baseline cũ**. Bản **Frozen Val-12** đã chốt là: `det_thresh = 0.5`, `max_age = 25`, `min_hits = 2`, `iou_threshold = 0.4`, `delta_t = 1`, **`asso_func = 'diou'`**, `inertia = 0.1`, `use_byte = False`. | **Nghiêm trọng** |
| **7** | **Mục 6.3 & 9.3 — UCMCTrack & Calibration** | Còn để cảnh báo *"nếu chưa có calibration đáng tin cậy..."*, chưa có cấu hình chốt. | Đã hoàn tất bộ **100/100 camera reviewed** (`registry_reviewed_h100_4f0dde18.json`, `SHA-256: 4f0dde18...`), khóa `allow_unreviewed_draft_cameras = False` (40/40 test đều reviewed), và chốt cấu hình E10 `a7e561399cb53469` (`conf=0.40`, `high_score=0.6`, `a1=a2=40.0`, `wx=wy=10.0`, `vmax=15.0`, `max_age=30`, `hp=True`, `cmc=True`, `boundary_sigma=10.0`, `fix_coasting=True`, `class_mode='shared_vote'`). | **Nghiêm trọng** |
| **8** | **Mục 7.4 & 8.1.5 — Protocol đánh giá & đối chiếu paper** | Chỉ nêu chung "không tự ý xóa prediction gần vùng ignore", chưa nêu quy tắc lọc đối xứng GT và ngưỡng IoU. | Đã nâng cấp lên **Evaluation Protocol v2**: lọc đối xứng cả **GT và prediction** rơi vào `ignored_regions` (≥50% visible union, loại 49,689 GT ignore: `675,774 → 626,085`), vá `CLEAR.eval_sequence` reset trạng thái ở frame rỗng, tổng hợp toàn tập bằng `TrackEval.combine_sequences` trên compact `evaluated_frames` (`CLEAR/Identity IoU=0.7`, `class_agnostic`). Đồng thời phải ghi chú **không so sánh 1–1** với PR-MOTA `IoU=0.5` của các bài báo UA-DETRAC truyền thống. | **Quan trọng** |
| **9** | **Mục 3.1, 3.4, 8.x, Demo & Phụ lục A** | Hàng loạt ô `[CẦN ĐIỀN]`; trộn lẫn số liệu paper gốc (`>140k frame / ~1.21M bbox`) với số liệu thực tế; chưa có phần **Demo `demo_hf/`**; Phụ lục A chỉ dành **1 slide** cho YOLO26. | Cần điền đầy đủ số split (`Train 48 / 13,376 ảnh / 98,446 GT`, `Val 12 / 15,274 ảnh / 124,562 GT`, `Test 40 / 56,167 ảnh / 675,774 GT gốc`), điền đủ bảng kết quả `E10` và `test_eval_run_02_e10_v2`, bổ sung kiến trúc Demo ZeroGPU (`UCMCTrack / OC-SORT / DeepSORT`) và dành **ít nhất 3 slide riêng** cho YOLO26 + E10. | **Quan trọng** |

---

## PHẦN 2. KIẾN THỨC CỐT LÕI NGƯỜI THUYẾT TRÌNH YOLO26 PHẢI NẮM VỮNG

### 2.1. Hiểu sâu về kiến trúc YOLO26 đang dùng trong `E10 (best.pt)`

Kiểm tra trực tiếp trọng số chốt `demo_hf/weights/best.pt` cho thấy thông số kỹ thuật xác thực:
- **Biến thể:** `YOLO26l` (`yolo26l.yaml`, `scale = 'l'`, depth `1.0`, width `1.0`, max channels `512`).
- **Quy mô tính toán:** **392 layers**, **26,182,512 tham số (~26.18M params)**, **93.5 GFLOPs**; file checkpoint `best.pt` FP16 nặng **50.54 MB** (`SHA-256: 8c5bd98d...`).
- **Số lớp (`nc = 4`):** `{0: 'car', 1: 'bus', 2: 'van', 3: 'others'}`.

#### Luồng kiến trúc thực tế từ `best.pt`:
1. **Backbone (Trích xuất đặc trưng đa tỷ lệ):**
   - Chuỗi `Conv (k=3, s=2)` kết hợp block **`C3k2`** (block bottleneck CSP tối ưu hóa tốc độ/gradient flow) qua các tầng `64 → 128 → 256 → 512` kênh *(YAML khai báo 1024 ở tầng sâu nhưng được giới hạn bởi `max_channels = 512` của `scale = 'l'`)*.
   - Cuối Backbone có **`SPPF`** (Spatial Pyramid Pooling Fast — gộp ngữ cảnh đa trường nhìn với kernel 5) và **`C2PSA`** (Cross-Stage Partial with Pyramid Squeeze Attention — cơ chế attention không gian-kênh tại độ phân giải thấp P5 giúp tập trung vào xe bị che khuất hoặc nền phức tạp).
2. **Neck (Hợp nhất đặc trưng PAN-FPN 3 mức):**
   - **Top-down FPN (`nn.Upsample` + `Concat`):** đưa ngữ cảnh ngữ nghĩa cao từ P5 xuống P4 (`stride 16`) và P3 (`stride 8`, tương ứng lưới `120×120` khi `imgsz=960` — **tuyến sống bắt xe nhỏ ở xa** trong UA-DETRAC).
   - **Bottom-up PAN (`Conv s=2` + `Concat`):** đưa độ chính xác vị trí (localization) từ P3 ngược lên P4 và P5 (kết hợp `C3k2` tăng cường dung lượng cho `bus` và xe gần camera).
3. **Head & 4 Cải tiến đặc trưng của họ YOLO26 (phát hành 01/2026):**
   - **DFL-free Box Regression (`reg_max = 1` trong YAML):** Các đời YOLOv8–v11 dùng Distribution Focal Loss (`reg_max = 16`) dự đoán phân bố 16 bin cho mỗi cạnh box → cồng kềnh đầu head và chậm export. YOLO26 quay lại **hồi quy trực tiếp tọa độ (`reg_max = 1`)**, giữ Head gọn nhẹ, ít chi phí suy luận và xuất FP16 rất mượt mà vẫn giữ độ ôm box cực chặt.
   - **Dual-Head (`end2end: True` tùy chọn `nms=False` vs `nms=True`):** YOLO26 hỗ trợ nhánh `one-to-one` (NMS-free khi `nms=False`) và nhánh `one-to-many` dùng NMS (`nms=True`). Trên UA-DETRAC, nhóm đã làm **ablation kiểm chứng thực tế** và chốt `nms=True` vì thu hồi xe mật độ dày tốt hơn hẳn.
   - **ProgLoss + STAL (*Small-Target-Aware Label Assignment*):** Điều chỉnh trọng số mất mát theo tiến trình học và ưu tiên gán nhãn cho đối tượng kích thước nhỏ (xe ở làn xa trong UA-DETRAC).
   - **Bộ tối ưu `MuSGD`:** Kết hợp trực giao hóa ma trận cập nhật (ý tưởng của **Muon**) trên các lớp trọng số ma trận với **SGD có momentum**, giúp hội tụ sắc nét và ít buffer bộ nhớ hơn `AdamW`.

---

### 2.2. Chuỗi tiến hóa thực nghiệm `E1 → E10` (Câu chuyện kỹ thuật để kể trước Hội đồng)

Thay vì nói "nhóm thử rồi thấy tốt", bạn phải kể theo **mạch khoa học 5 giai đoạn** (dựa trên [bao_cao_detector_yolo26.md](./bao_cao_detector_yolo26.md) — tất cả E1–E10 đã quy chuẩn về cùng Lean Eval `nms=True`, `post_match`, `eval_conf=0.25`, `IoU=0.70`):

1. **Giai đoạn 1 — Khảo sát Data Scaling & Phát hiện "Cái bẫy `optimizer=auto`" (`E1 → E4` trên `yolo26s`, `batch=32`):**
   - `E1 (n500)` → `E2 (n1000)`: tăng gấp đôi ảnh giúp `mAP@0.5` vọt `79.13% → 84.11% (+4.98%)`, `others AP@0.5` tăng `44.97% → 63.27%`.
   - **Nghịch lý `E3 (n5000)`:** tụt mạnh `-9.10% mAP@0.5` (còn `75.01%`) vì chạy linear decay đủ 50 epoch với `~7,850` iters làm overfit 3 lớp lớn, đẩy `others AP@0.5` sập xuống **`25.36%`**.
   - **`E4 (full 13,376 ảnh)` sập ở Epoch 3:** Khi tổng iters vượt **10,000** (`20,900` iters), `optimizer=auto` của Ultralytics tự chuyển ngầm sang `MuSGD`, giữ nguyên `lr0 = 0.01` nhân với hệ số `3×` của Muon → **peak LR `0.02879`** (cao gấp `24×` mức an toàn), làm `mAP@0.5:0.95` rơi từ `66.52%` (Ep 2) xuống `56.40%` (Ep 3).
2. **Giai đoạn 2 — Model Scaling thô (`E5`: `yolo26l` + `optimizer=auto`, `batch=16`):**
   - Dù sập ngay sau Epoch 1 vì cùng cái bẫy `peak LR 0.02880`, riêng trọng số Epoch 1 đã đạt **`85.97% mAP@0.5 / 68.04% mAP@0.5:0.95`** (vượt `E4` `+2.97%`). Bài học: *phải làm chủ Optimizer và Dữ liệu trên `yolo26s` trước, rồi mới quay lại `yolo26l`.*
3. **Giai đoạn 3 — Đối chứng Optimizer có kiểm soát (`E6 MuSGD` vs `E7 AdamW` trên `yolo26s`):**
   - Hạ chủ động `lr0 = 0.0004` (`MuSGD` peak `~0.0012`) + `cos_lr=True` + `patience=10` + `scale=0.9` + `mixup=0.05`.
   - **`E6 (MuSGD)` thắng toàn diện `E7 (AdamW)`:** `86.39%` vs `81.37%` `mAP@0.5` (**+5.02%**), `69.98%` vs `64.64%` `mAP@0.5:0.95` (**+5.34%**), `others` hơn **+14.13%**, giảm **4.65×** ca dự đoán trùng `car+van` trong mưa (`384` vs `1,787`), checkpoint đầy đủ nhẹ hơn **1.66×** (`57.46 MB` vs `95.65 MB`).
4. **Giai đoạn 4 — Ma trận đối chứng dữ liệu `2×2` (**Masking × RFS**: `E6 / E8a / E9 / E8b`):**
   - `E8a` (Chỉ Mask Train `(114, 114, 114)`): Recall tăng `80.48% → 81.96%`, nhưng không có cân bằng lớp nên `others` tụt `65.99% → 59.72%`.
   - `E9` (Chỉ RFS trên ảnh thô không Mask): **Thất bại nặng** (`84.48% mAP@0.5 / 79.83% Recall`, kéo dài `239.3 phút`) vì lặp `3×` khung hình hiếm đồng thời **khuếch đại `3×` nhiễu nền giả trong vùng ignore**.
   - **`E8b` (Mask + Targeted RFS `others 3×, night van 2×`):** Cộng hưởng mạnh mẽ — nhảy lên **`87.32% mAP@0.5 / 70.14% mAP@0.5:0.95`**, Recall `83.74%`, `others` nhảy lên `71.32%`, chỉ cần **`105.3 phút`** (`Ep 4/14`).
   - Trên `E8b`, quét `best.pt vs last.pt vs Model Soup` và `nms=True vs nms=False` chốt được `best.pt + nms=True`.
5. **Giai đoạn 5 — Chốt mô hình cuối cùng `E10-yolo26l-full-masked-rfs`:**
   - Đem toàn bộ công thức thắng lợi (`Mask + RFS + MuSGD + scale=0.9 + cos_lr`) nâng lên **`yolo26l`**, hạ **`batch=12`** (vừa VRAM `960×960` + tăng `1.33×` bước cập nhật/epoch), và **tắt `mixup=0.0`** (tránh mờ cạnh xe nhỏ/hiếm).
   - **Kết quả Validation (`12 seq`, `124,562 GT`):** **`mAP@0.5 = 91.64%`**, **`mAP@0.5:0.95 = 74.18%`**, **`Precision = 81.88%`**, **`Recall = 90.10%`**, `others` bật lên **`82.95% AP@0.5`**.
   - **Kiểm chứng 1 lần Official Test (`40 seq`, `675,774 GT`):** **`mAP@0.5 = 84.18%`**, **`mAP@0.5:0.95 = 65.98%`**, **`Precision = 80.90%`**, **`Recall = 83.19%`**, riêng `vehicle_AP@0.7` (nền định vị cho Tracking) đạt **`89.07%`** (gần như không giảm so với Val `89.54%`).

---

### 2.3. Bảng tổng hợp Lý do Chọn Tham số (Mọi con số đều có cơ sở)

| Nhóm | Tham số chốt (`E10`) | Giá trị | Lý do lựa chọn & Bằng chứng thực nghiệm |
| :--- | :--- | :---: | :--- |
| **Data Split** | `train / val / test` | `48 / 12 / 40` chuỗi | Tách theo **sequence**, chống rò rỉ khung hình liền kề (`25 FPS` giống >95%). |
| **Sampling** | `train / val / test stride` | `5 / 1 / 1` | Train lấy `5 FPS` (`13,376` ảnh) giảm 5× trùng lặp & thời gian; Val/Test bắt buộc `1` (`25 FPS`) cho Kalman/`max_age` của Tracking. |
| **Input** | `imgsz` / `rect` | `960` / `False` | Bảo toàn trọn vẹn bề ngang gốc `960×540` UA-DETRAC, chia hết stride 32; `rect=False` chạy Mosaic vuông đồng batch. |
| **Ignore Mask** | `fill_color` / scope | `(114,114,114)` / Train-only | Triệt tiêu mâu thuẫn gradient xe thật không gán nhãn; xám letterbox tránh tạo cạnh giả gắt; giữ nguyên Val/Test thực tế. |
| **Re-sampling** | Targeted RFS | `others 3×`, `night van 2×` | Kéo lớp hiếm `0.61%` (`others`) lên `82.95%` Val / `73.52%` Test; chỉ hiệu quả khi đi sau Masking (`E8b/E10` vs `E9`). |
| **Augment mặc định** | `hsv_h/s/v`, `translate`, `fliplr`, `mosaic` | `0.015/0.7/0.4`, `0.1`, `0.5`, `1.0` | Không cần khai báo vẫn chạy tự động trong `v8_transforms`, giúp chịu sáng/tối/mật độ; tắt `degrees/flipud` vì camera cố định. |
| **Augment tinh chỉnh** | `scale`, `mixup`, `(erasing)` | `0.9`, `0.0`, `(0.0)` | `scale=0.9` phủ kích thước xe gần (>250px) và xa (~20px); tắt `mixup=0.0` tránh nhòe cạnh xe nhỏ trên `26l`; `erasing` thực tế không chạy ở `detect`. |
| **Optimizer** | `optimizer`, `lr0`, `lrf`, `cos_lr` | `MuSGD`, `0.0004`, `0.05`, `True` | Tránh bẫy `auto` (`0.0288`), vượt `AdamW` `+5.02% mAP@0.5`; hệ số `3×` Muon đưa peak LR về `0.0012`; Cosine decay giữ tinh chỉnh mịn. |
| **Regularization** | `momentum`, `weight_decay`, `warmup_bias_lr` | `0.9475`, `0.0003`, `0.057` | Mượt hóa batch=12, giảm phạt co trọng số bảo vệ lớp `others`, ổn định nhanh bias 4 lớp trong 3 ep đầu. |
| **Schedule** | `batch`, `nbs`, `epochs`, `patience`, `amp`, `seed` | `12`, `64`, `50`, `10`, `True`, `42` | `batch=12` vừa VRAM `26l@960` + tăng `1.33×` số iters/ep (`nbs=64` tự tích lũy gradient); cắt đúng Ep 16 khi peak ở Ep 6. |
| **Inference Eval** | `nms`, `eval_conf`, `op_iou`, `ignore` | `True`, `0.25`, `0.70`, `post_match` | `nms=True` hơn `nms=False` **+5.91% Recall** (`E8b`); chấm P/R tại `IoU=0.70` khớp chuẩn tracking/UA-DETRAC. |
| **Handoff CSV** | `conf`, `agnostic_nms`, `iou`, `min_box_wh`, `q` | `0.05`, `True`, `0.70`, `2.0`, `FP16` | Giữ tail `conf>=0.05` để cả 3 tracker tự chọn `det_thresh` tối ưu (`0.40`/`0.50`); khử box trùng đa lớp trước khi tracking 1-class; lọc box <2px chống lỗi Kalman/MobileNetV2. |

---

## PHẦN 3. 16 CÂU HỎI NGÁCH PHẢN BIỆN & CÁCH TRẢ LỜI CHUẨN KỸ SƯ

### Nhóm A — Kiến trúc YOLO26

**Q1. Nhóm nói YOLO26 là "DFL-free", vậy sao mở `args.yaml` của E10 lên vẫn thấy dòng `dfl: 1.5`?**  
- **Trả lời:** `dfl: 1.5` trong `args.yaml` là khóa gain mặc định nằm trong file YAML cấu hình chung của `ultralytics`, nhưng trong kiến trúc mạng thực tế của `best.pt` (kiểm tra bằng `m.model.yaml`), tham số đầu head là **`reg_max: 1`**. Khi `reg_max = 1`, head không còn dự đoán phân phối xác suất `16` bins mỗi cạnh box nữa mà hồi quy trực tiếp tọa độ (`l1_loss`). Vì vậy trên `YOLO26l` có tới `392 layers / 26.18M params`, `best.pt` vẫn gọn `50.54 MB` và bám viền box cực chính xác.

**Q2. YOLO26 được quảng cáo là "NMS-free native end-to-end", tại sao nhóm không chạy `nms=False` mà phải bật `nms=True`?**  
- **Trả lời:** Ultralytics thiết kế YOLO26 dạng **Dual-Head**: nhánh `one-to-one` (bỏ NMS) và nhánh `one-to-many` (vẫn dùng NMS). Nhóm đã **đo đối chứng trực tiếp trên cùng `E8b best.pt` (`15,274` ảnh Val)**: khi bật `nms=True`, cả 4 độ đo chính đều cao hơn rõ rệt (`mAP@0.5: 87.32% vs 85.13%`, `mAP@0.5:0.95: 70.14% vs 68.24%`, đặc biệt **`Recall: 83.74% vs 77.83%`, hơn +5.91%**) trong khi `nms=False` chỉ tiết kiệm **13 giây** trên hơn 15 nghìn ảnh (`2m06s` vs `2m19s`). Với bài toán theo dõi đa đối tượng trong cảnh giao thông đông, mất gần `6% Recall` sẽ gây đứt track hàng loạt nên `nms=True` là lựa chọn bắt buộc.

**Q3. Kiến trúc `C2PSA` và `C3k2` trong YOLO26 giúp gì cụ thể cho dữ liệu UA-DETRAC?**  
- **Trả lời:** UA-DETRAC đặt camera từ trên cao nhìn chéo xuống: xe ở gần chiếm diện tích lớn, xe ở xa chỉ `~20–30 px` và thường xuyên chồng lấn nhau. Khối `C3k2` kết hợp `PAN-FPN` ở mức `P3 (stride 8)` giữ đặc trưng biên sắc nét cho xe nhỏ, còn `C2PSA` tại tầng sâu `P5` bổ sung spatial/pyramid attention để phân biệt hình thái dễ nhầm như `van` vs `car` hoặc xe bị che khuất một phần.

### Nhóm B — Tối ưu hóa & Các bẫy kỹ thuật khi Train

**Q4. Tại sao `E4` và `E5` chạy `optimizer=auto` lại đạt đỉnh ngay Epoch 1–2 rồi tụt thảm hại? Đây là lỗi phát hiện lớn nhất nào?**  
- **Trả lời:** Kiểm tra mã nguồn Ultralytics và `results.csv` cho thấy: khi `total_iters = ceil(N/batch) × epochs <= 10,000` (`E1–E3`), `auto` âm thầm chọn `AdamW` (`peak LR ~0.0012`). Nhưng khi lên tập `full` (`20,900` iters ở `E4`, `41,800` iters ở `E5` `> 10,000`), `auto` tự nhảy sang `MuSGD` nhưng vẫn giữ `lr0 = 0.01`, cộng hệ số khuếch đại `3×` của Muon đẩy **peak LR lên `0.02879`** (gấp **24 lần** mức fine-tune an toàn), phá hỏng trọng số COCO pretrained ngay Epoch 3 (`mAP@0.5:0.95` của `E4` sập `-10.12%`). Khi chủ động khóa `optimizer=MuSGD, lr0=0.0004`, peak LR nằm đúng vùng vàng `0.001195` và mô hình hội tụ mượt.

**Q5. Tại sao trên cùng số liệu `n5000` (E3) lại thua cả `n1000` (E2) tới `-9.10% mAP@0.5`? Có phải lỗi bộ đánh giá cũ không?**  
- **Trả lời:** Không phải lỗi evaluator — sau khi nhóm chuẩn hóa chạy lại toàn bộ `E1–E5` trên cùng Lean Eval (`val_metrics_new.json`), `E3` vẫn thua `E2` `-9.10% mAP@0.5` (`84.11% → 75.01%`). Nguyên nhân là phân rã theo lớp cho thấy `car/bus/van` đều giữ ở `85–95%`, duy chỉ **lớp hiếm `others` sập từ `63.27% → 25.36% AP@0.5`**: với `~7,850` bước chạy linear decay đủ 50 epoch (`patience=100`), `AdamW` ép `cls_loss` xuống `0.205` bằng cách quá khớp hoàn toàn vào 3 lớp chiếm `99.4%` dữ liệu và bỏ mặc lớp `others (0.61%)`.

**Q6. Vì sao E10 chọn `batch = 12` (số lẻ theo lũy thừa của 2) mà không giữ `batch = 16` như E6–E9?**  
- **Trả lời:** Thứ nhất, `yolo26l` (`26.18M params`) ở độ phân giải `960×960` + `Mosaic` chiếm VRAM nhiều hơn `yolo26s`, hạ `batch = 12` giúp chạy ổn định không tràn bộ nhớ GPU L4. Thứ hai, Ultralytics sử dụng `nbs = 64` (nominal batch size) để **tự động chuẩn hóa tích lũy gradient**, nhưng hạ batch xuống `12` làm tăng số lần cập nhật trọng số mỗi epoch thêm **1.33×** (`1,477` vs `1,108` bước) trên nền dữ liệu RFS, giúp mô hình học mượt hơn.

**Q7. Trong `E10`, việc đặt `erasing = 0.0` có phải là lý do giúp `mAP` tăng vọt từ `E8b (87.32%)` lên `E10 (91.64%)` không?**  
- **Trả lời:** **Không.** Theo mã nguồn `ultralytics`, `erasing` và `auto_augment` chỉ được gọi trong pipeline **`classify_augmentations` (`task: classify`)**, hoàn toàn không gắn vào `v8_transforms` của `task: detect`. Việc set `erasing=0.0` chỉ là khóa an toàn cho sạch cấu hình log; cú nhảy `+4.32% mAP@0.5` và `+6.36% Recall` của `E10` đến từ **3 yếu tố thật sự có hiệu lực**: (1) nâng xương sống lên `yolo26l` dưới `MuSGD` ổn định, (2) hạ `batch=12`, và (3) tắt `mixup=0.0` tránh nhòe cạnh xe nhỏ/hiếm.

**Q8. Tại sao E10 đạt đỉnh rất sớm ở Epoch 6 và dừng ở Epoch 16? Liệu mô hình có bị underfitting? Vì sao không dùng Model Soup?**  
- **Trả lời:** Với pretrained COCO cộng Targeted RFS (lặp mẫu hiếm `3×`) và nền sạch sau Masking, mỗi epoch của `E10` cập nhật `>1,400` step trên một miền cố định (giao thông 4 lớp) nên đạt đỉnh `mAP50 = 86.71%`, đỉnh `mAP50-95 = 71.53%` và cực tiểu `val/cls_loss = 1.21547` (`val/box_loss = 0.92784`; thấp nhất `0.88388` ở Ep 2) tại Epoch 6 là bình thường; từ Epoch 7 đến 16 loss validation đi ngang/tăng dần nên Early Stopping (`patience=10`) dừng đúng lúc để chống overfit. Kiểm chứng trên `E8b` (Cell 17) xác nhận `last.pt` tụt `-3.93% mAP@0.5` và `Model Soup` bị giảm `-2.48% mAP@0.5 / -3.91% Recall` do `save_period=5` dính checkpoint non `epoch0.pt`.

### Nhóm C — Dữ liệu, Masking, Targeted RFS & Phân tích Lỗi

**Q9. Vì sao `val/cls_loss` tăng gấp đôi (`0.56 → 1.14`) khi tô xám vùng ignore (`Masking`) ở E8a/E8b/E10 lại được xem là tín hiệu TỐT?**  
- **Trả lời:** Vòng validation mặc định trong lúc train của Ultralytics **không đọc file `ignored_regions.csv`**. Trước khi mask (`E6`), model bị phạt nên phải học "lờ đi" xe thật đứng trong vùng ignore (`Recall` kẹt ở `80.48%`). Sau khi mask train (`E8a/E8b/E10`), model tự do nhận diện mọi chiếc xe thật trên ảnh (Recall tăng lên `81.96% → 90.10%`); khi chạy vòng val nội bộ không lọc ignore, các xe thật ở vùng ignore bị tính nhầm thành FP khiến `val/cls_loss` tăng. Bảng Ignore Ablation trong `bao_cao_detector_yolo26.md` chứng minh rõ: tắt lọc ignore khiến `car Precision` của `E8b` sập xuống `39.72%`, còn bật lọc `post_match` chuẩn UA-DETRAC giúp `mAP@0.5` bật lên đỉnh.

**Q10. Tại sao `E9 (Raw + RFS)` thua cả `E6` (không RFS) lẫn `E8a` (chỉ Mask)? Và sao không dùng Class Weights / Focal Loss thay cho RFS?**  
- **Trả lời:** Các khung hình chứa `others` và `night van` thường có mật độ xe dày đặc và chứa **rất nhiều vùng ignore**. Khi lặp `3×` trên ảnh thô chưa mask (`E9`), ta vô tình **khuếch đại `3×` gradient sai nhãn nền ở vùng ignore**, làm tụt `mAP@0.5` còn `84.48%` và kéo lê `239.3 phút`. Chỉ khi Mask sạch vùng ignore trước rồi mới RFS (`E8b/E10`) mới sinh hiệu ứng cộng hưởng. Nhóm chọn RFS thay cho Class Weights lớn vì nhân trọng số loss trực tiếp lên lớp chiếm `0.61%` rất dễ làm bất ổn gradient box regression, trong khi RFS lặp lại ảnh để mỗi bản sao đi qua biến đổi `Mosaic + Scale + HSV` khác nhau, giàu đa dạng mà ổn định hơn.

**Q11. Lỗi lớn nhất của Detector E10 nằm ở định vị hộp (box localization) hay phân loại (classification)? Có bằng chứng định lượng không?**  
- **Trả lời:** Nằm ở **phân loại giữa các lớp gần hình thái (`van ↔ car / bus`)**, không phải lệch hộp. Bằng chứng là thí nghiệm **IoU Sweep** trên `sunny van` (`2,798` GT): khi nới lỏng ngưỡng IoU từ `0.70 → 0.50 → 0.30` trên `E8b`, tỷ lệ bắt đúng `van_gt → van` hầu như đứng yên (`69.8% → 70.1% → 70.2%`, chỉ +0.4%), trong khi **`20.5%` bị nhận nhầm thành `car`**. Chuyển sang Tracking dùng `class_agnostic_nms=True` (`vehicle_AP@0.7`), độ chính xác hình học đạt tới **`89.54%` (Val)** và **`89.07%` (Test)**.

**Q12. Vì sao từ Validation sang Official Test, `mAP@0.5` giảm `91.64% → 84.18%` (`-7.46%`), nhưng `vehicle_AP@0.7` gần như không đổi (`89.54% → 89.07%`)?**  
- **Trả lời:** Do **Domain Shift về thời tiết và phân bố lớp**: tập Val 12 chuỗi **không có bất kỳ chuỗi `cloudy` nào (`0%`)**, trong khi tập Test có `31.0%` là `cloudy` (`209,369` GT), lượng `others` tăng gấp **20.5 lần** (`825 → 16,915` GT) và chuỗi `rainy` Test khắc nghiệt hơn (`van AP@0.5 = 64.13%`). Tuy vậy, độ chính xác định vị chung của mọi phương tiện (`vehicle_AP@0.7`, thước đo sát nhất với đầu vào Tracking 1-class) gần như giữ nguyên tuyệt đối (`89.07%`, `Precision` chỉ giảm `-0.98%` từ `81.88% → 80.90%`).

### Nhóm D — Bàn giao sang Tracking, Protocol v2 & Demo ZeroGPU

**Q13. Tại sao chấm Detector thì dùng `eval_conf=0.25, post_dedup='none'`, nhưng lúc xuất CSV sang Tracking lại dùng `conf=0.05, class_agnostic_nms=True`?**  
- **Trả lời:**
  - `eval_conf=0.25, post_dedup='none'` đánh giá đúng năng lực nhận diện và phân biệt 4 lớp độc lập.
  - Khi xuất sang `Canonical Detection Cache`, giữ đuôi tin cậy xuống tới **`0.05`** để lưu 1 lần duy nhất cho cả 3 tracker (ví dụ `UCMCTrack` cần phân tách high-score `>=0.60` với low-score `0.40–0.60`; hoặc khi thử nghiệm `BYTE`), không phải chạy lại GPU YOLO mỗi lần đổi `det_thresh`. Bắt buộc bật **`class_agnostic_nms=True (IoU=0.70)`** vì cả 3 tracker đánh giá ở chế độ 1-class `vehicle`: nếu giữ 2 box `car + van` chồng lên cùng một xe, tracker sẽ sinh 2 track song song gây lỗi FP và IDSW.

**Q14. Vì sao nâng từ Protocol v1 lên Protocol v2 lại làm HOTA của OC-SORT & DeepSORT tăng thêm +4.2 điểm? Có so sánh trực tiếp số `79.02 / 82.44` với các bài báo UA-DETRAC được không?**  
- **Trả lời:** Ở v1 (`filter_predictions_only`), hệ thống chỉ xóa prediction trong vùng ignore nhưng **giữ lại 49,689 GT nằm trong vùng ignore**, tạo lỗi phạt kép vô lý (~48,500 FN oan). Protocol v2 (`filter_gt_and_predictions`) lọc đối xứng cả GT lẫn prediction trong vùng ignore (`675,774 → 626,085` GT), nên triệt tiêu hàng chục nghìn FN giả và đẩy điểm cả 3 tracker lên công bằng ngang nhau. **Tuy nhiên, không thể so sánh trực tiếp 1–1 số v2 với bảng PR-MOTA trong các paper UA-DETRAC cũ** vì khác detector, khác `IoU` (`0.7` vs `0.5`), khác cách quét ngưỡng PR và `class_agnostic` — số liệu bảng paper chỉ nên dẫn làm tham chiếu bối cảnh kèm ghi chú rõ ràng.

**Q15. Trên Demo Hugging Face ZeroGPU (`demo_hf/`), làm sao đảm bảo YOLO26 + 3 Tracker chạy không bị lỗi CUDA hoặc tràn bộ nhớ/trộn ID giữa hai người dùng?**  
- **Trả lời:** Kiến trúc [demo_hf/pipeline.py](../../demo_hf/pipeline.py) tách đôi thực thi giữa giai đoạn GPU và CPU:
  1. **Giai đoạn GPU (`@spaces.GPU(duration=get_duration)` / `get_compare_duration`):** Chỉ load model ở mức khởi tạo an toàn không chạy kernel CUDA lúc import (`MobileNetv2_Embedder` khởi tạo warmup với `gpu=False` rồi chuyển `.to(device)`). Quota GPU được ước lượng động trong `[15, 120]` giây theo số frame và bước nhảy `frame_stride` (`compute_gpu_duration` / `compute_compare_gpu_duration`). Bên trong hàm GPU chỉ chạy **YOLO26-L FP16** (`batch=16`, `imgsz=960`, `class_agnostic_nms`, tự động đồng bộ ngưỡng `conf` chuẩn theo tracker: `0.40` cho UCMCTrack/DeepSORT, `0.50` cho OC-SORT Frozen Val-12) + MobileNetV2 (chỉ trích xuất nếu có DeepSORT) và chỉ trả về mảng Python/NumPy thuần. Tab **So sánh trực tiếp 2 Trackers** dùng chung đúng 1 lượt chạy GPU cho cả 2 thuật toán.
  2. **Giai đoạn CPU (cô lập từng request):** `OC-SORT` và `UCMCTrack` dùng `threading.Lock` (`_OCSORT_LOCK`, `_UCMC_LOCK`) reset bộ đếm ID tĩnh mỗi lần chạy; riêng `UCMCTrack` tự dò `MVI_xxxxx` trong tên file để nạp đúng homography trong 100 camera reviewed (nếu video ngoài UA-DETRAC sẽ chuyển sang ma trận phối cảnh mặc định có horizon tại `y = -0.20H` kèm `gr.Warning`). Khi render video H.264, pipeline còn tự nhận diện & lọc **Ignored Regions UA-DETRAC** (`demo_hf/calibration/ignored_regions.csv`), vẽ lớp phủ **Ground-Plane**, ổn định nhãn lớp theo Track ID bằng biểu quyết đa số có trọng số `conf`, làm mượt bbox hiển thị thích ứng (display-only, không làm sai lệch tọa độ `MOT .txt` / `_details.csv`), khóa vị trí nhãn bằng hysteresis và vẽ biểu đồ Matplotlib.

**Q16. Việc nâng từ `yolo26s` (19.39 MB) lên `yolo26l` (50.54 MB) có làm chậm 3 tracker không?**  
- **Trả lời:** Trong đánh giá chuẩn trên 40 chuỗi Test, 3 tracker chạy trên **Detection CSV đã xuất sẵn** (`detections_E10`), và vì đầu ra E10 gọn sạch hơn `-9.2%` box nhiễu (trên Val-12 là `389,508` vs `429,030` của `E8b`), nó thực tế giúp **OC-SORT chạy nhanh hơn +24.7% (`144.13 → 179.80 FPS`)** và giảm `-78.2% IDSW` (`55 → 12`). Trên demo end-to-end thực tế thì GPU `YOLO26l` nặng hơn `YOLO26s` (`93.5 GFLOPs`) nhưng nhờ suy luận FP16 theo batch 16 ở `960×960` vẫn đủ nhanh cho mức 30s demo trên ZeroGPU A10G.

---

## PHẦN 4. BẢN ĐỒ TÀI NGUYÊN CHART & HÌNH ẢNH SẴN CÓ (LOCAL + DRIVE)

Để không phải vẽ tay lại từ đầu, bạn có thể giải nén và nhúng trực tiếp các file ảnh/chart đã tạo sẵn:

### 4.1. Ảnh & Biểu đồ Detector nằm ngay trên Local (`detector-experiments/` *(lưu cục bộ / Google Drive)*)

| Mục tiêu trực quan | Tên archive `.zip` nguồn | Đường dẫn ảnh bên trong `.zip` | Ghi chú sử dụng trên slide |
| :--- | :--- | :--- | :--- |
| **Sơ đồ Pipeline tổng thể** | *(Nằm sẵn ngoài zip)* | [docs/specs/diagrams/pipeline_vi.png](../specs/diagrams/pipeline_vi.png) | Dùng thẳng cho slide kiến trúc pipeline 6 khối. |
| **Cú sập Optimizer `auto` (`E4/E5`) vs Hội tụ mượt (`E10`)** | `E4-yolo26s-full-...zip`<br>`E10-yolo26l-full-masked-rfs-...zip` | `E4-yolo26s-full/results.png`<br>`E10-yolo26l-full-masked-rfs/results.png` | Đặt cạnh nhau 2 biểu đồ `results.png` để chứng minh bằng mắt thường lỗi `peak LR 0.0288` ở Ep 3 và đường học đẹp của `E10`. |
| **Ảnh minh họa Masking `(114,114,114)` + Mosaic** | `E10-yolo26l-full-masked-rfs-...zip` | `E10-yolo26l-full-masked-rfs/train_batch0.jpg`<br>`train_batch1.jpg`, `train_batch2.jpg` | Cho hội đồng thấy trực tiếp ô chữ nhật xám che vùng ignore ngay trên ảnh batch train. |
| **Đường cong Precision–Recall & F1 của mô hình chốt E10** | `E10-yolo26l-full-masked-rfs-...zip` | `E10-yolo26l-full-masked-rfs/BoxPR_curve.png`<br>`BoxF1_curve.png`, `BoxP_curve.png`, `BoxR_curve.png` | Chèn `BoxPR_curve.png` chứng minh độ tách lớp `car/bus/van/others` và lý do `others` lên `82.95%`. |
| **Ma trận nhầm lẫn chuẩn hóa (Phân tích lỗi `van ↔ car/bus`)** | `E10-yolo26l-full-masked-rfs-...zip`<br>`E7-...-adamw-...zip` | `E10.../confusion_matrix_normalized.png`<br>`E7.../confusion_matrix_normalized.png` | Chứng minh định lượng nhầm lẫn `car ↔ van` và sự vượt trội của `E10 MuSGD` so với `AdamW`. |
| **Ảnh suy luận thực tế trên Validation (`labels` vs `pred`)** | `E10-yolo26l-full-masked-rfs-...zip` | `E10.../val_batch0_labels.jpg` & `val_batch0_pred.jpg`<br>(`val_batch1_*`, `val_batch2_*`) | So trực tiếp GT vs dự đoán của `E10` trên ảnh Val chưa bị che vùng ignore. |
| **Ảnh chẩn đoán lỗi FP vùng ignore (`E6 vs E8b`)** | `E6-...-musgd-...zip`<br>`E8-...-masked-rfs-...zip` | `viz_gt_wrong_MVI_20012.png`<br>`viz_pred_fp_MVI_20052.png` | Minh họa trực quan lỗi gán nhãn & FP vùng ignore giải thích mục 3 Phân tích lỗi. |

### 4.2. Biểu đồ Tracking & Video Demo trên Google Drive (`MyDrive/CS331_Colab/results/Universal_Test_Evaluation/test_eval_run_02_e10_v2/`)
- **Charts so sánh 3 Tracker (`charts/`):**
  - `01_hota_comparison.png`, `02_deta_assa_comparison.png`, `03_idf1_mota_comparison.png`, `04_idsw_fp_fn_comparison.png`, `05_fps_comparison.png`, `06_per_sequence_heatmap.png`.
- **Ảnh trực quan hóa frame & tình huống lỗi (`visualizations/`):**
  - `comparison_frames/compare_3_trackers_MVI_40761_f000001.jpg`, `f000676.jpg`, `f001353.jpg`.
  - `idsw_and_frag/{UCMCTrack, OC-SORT, DeepSORT}_MVI_40761_{FRAG, IDSW}_f*.jpg`.
- **4 Video UA-DETRAC nên dùng chạy Demo `demo_hf/`:** `MVI_40792` (HOTA cao nhất `90.10%`, `0` IDSW), `MVI_40905` (`88.54%`, nhiều xe rõ nét), `MVI_40762` (UCMCTrack hơn OC-SORT `+5.52` HOTA), `MVI_40864` (ca đông đúc `~28.3 GT/frame`, giảm mạnh IDSW).

---

## PHẦN 5. THIẾT KẾ SLIDE THAM KHẢO THEO `Vehicle_Detection_Tracking_Content`

> Giữ đúng chuẩn 2 lớp của `Vehicle_Detection_Tracking_Content`: **trên slide chỉ đặt từ khóa ngắn, bảng gọn, sơ đồ/biểu đồ sắc nét; giải thích sâu nằm ở phần Lời nói (Speaker Notes)**. Đề xuất mở rộng phần YOLO26 + Handoff + Demo thành **5 slide** (3 slide cốt lõi YOLO26 + 2 slide nối sang Tracking Protocol v2 & Demo):

---

### SLIDE 1 (Cốt lõi 1/3): Kiến trúc YOLO26-L & Lý do Lựa chọn cho Bài toán Giao thông

#### 1. Bố cục hiển thị trên Slide
- **Tiêu đề:** *Phương pháp Phát hiện: YOLO26-L (`E10`) cho Dòng chảy 25 FPS*
- **Cột trái (45% — Sơ đồ & Thông số mô hình thật):**
  - Biểu đồ khối ngang/dọc: **Backbone** (`Conv → C3k2 → SPPF → C2PSA`) → **Neck** (`PAN-FPN P3/P4/P5`) → **Head** (`Detect nc=4, reg_max=1`).
  - Thẻ thông số gọn: `392 layers` | `26.18M params` | `93.5 GFLOPs` | `50.54 MB (best.pt)`.
- **Cột phải (55% — 4 Điểm mới thực dụng + Ảnh minh họa):**
  - Ảnh chèn: `E10/val_batch0_pred.jpg` *(đặt cạnh chú thích bắt xe nhỏ & đa lớp `car/bus/van/others`)*.
  - 4 bullet súc tích:
    1. **DFL-free (`reg_max=1`):** Head nhẹ, hồi quy trực tiếp tọa độ, xuất FP16 mượt.
    2. **Dual-Head (`nms=True` chốt):** Kiểm chứng trên Val: `nms=True` hơn `nms=False` **+5.91% Recall**.
    3. **ProgLoss + STAL + P3/C2PSA:** Tăng khả năng giữ nhãn cho xe nhỏ ở xa trên làn đường.
    4. **MuSGD Optimizer:** Hội tụ sâu, giảm nhiễu đa lớp, hỗ trợ `scale=0.9` và `imgsz=960`.

#### 2. Lời nói thuyết trình (Speaker Notes — ~60–75 giây)
> *"Ở khâu phát hiện phương tiện, nhóm chọn họ YOLO26 phiên bản Large (`26.18M` tham số, `93.5 GFLOPs`). Lý do thứ nhất là đặc thù UA-DETRAC có góc nhìn cao và nhiều xe nhỏ ở xa, tầng `P3 (stride 8)` kết hợp khối attention `C2PSA` và cơ chế gán nhãn cho vật nhỏ `STAL` giải quyết rất tốt nhóm đối tượng này. Lý do thứ hai là đầu head DFL-free (`reg_max=1`) giúp mô hình gọn nhẹ chỉ `50.54 MB` khi đóng gói demo. Một điểm rất quan trọng mà nhóm đã thực nghiệm kiểm chứng chứ không chọn theo lý thuyết suông: YOLO26 hỗ trợ chế độ NMS-free qua nhánh one-to-one, nhưng khi đo trực tiếp trên `15,274` ảnh Validation, bật `nms=True` giúp `Recall` tăng gần `6%` (`83.74%` vs `77.83%`) trong khi chỉ chậm hơn 13 giây — đây là yếu tố sống còn để tracker phía sau không bị đứt quỹ đạo."*

---

### SLIDE 2 (Cốt lõi 2/3): Hành trình Tối ưu `E1 → E10` & Cơ sở Chọn Tham số

#### 1. Bố cục hiển thị trên Slide
- **Tiêu đề:** *Từ Thử nghiệm Sơ khai đến `E10`: Mọi Tham số Đều Có Thực nghiệm Chứng minh*
- **Nửa trên (Pipeline tiến hóa 4 bước + Cặp chart đối chứng):**
  - Bên trái: Sơ đồ ngắn `E1–E3 (Scaling)` → `E4–E5 (Bẫy auto LR)` → `E6 vs E7 (MuSGD thắng AdamW)` → `E8a/E9/E8b (2×2 Mask×RFS)` → **`E10 (26l + batch=12 + mixup=0)`**.
  - Bên phải: Đặt 2 biểu đồ `E4/results.png` *(đánh dấu mũi tên đỏ chỗ LR=0.0288 sập ở Ep 3)* cạnh `E10/results.png` *(đánh dấu đỉnh Ep 6 mượt mà)* + ảnh nhỏ `E10/train_batch0.jpg` *(chỉ vào vùng xám Masking `(114,114,114)`)*.
- **Nửa dưới (Bảng rút gọn các tham số chốt & lý do):**

| Tham số chốt (`E10`) | Loại bỏ / Sửa từ | Lý do & Bằng chứng |
| :--- | :--- | :--- |
| **`MuSGD` (`lr0=4e-4`, `cos_lr`)** | `auto (0.0288)`, `AdamW` | Tránh sập Epoch 2–3; thắng `AdamW` **+5.02% mAP@0.5** & giảm **4.65×** trùng `car+van`. |
| **Train Mask `(114,114,114)` + RFS (`3×/2×`)** | `Raw`, `E9 (Raw+RFS)` | Không mask + RFS (`E9`) khuếch đại nền giả (`84.48%`); ghép đôi tạo cộng hưởng (`87.32%→91.64%`). |
| **`yolo26l` + `batch=12` + `mixup=0.0`** | `26s (E8b)`, `mixup=0.05` | Vừa VRAM `imgsz=960`, tắt trộn ảnh nhòe xe nhỏ, tăng Recall lên **`90.10%`**. |

#### 2. Lời nói thuyết trình (Speaker Notes — ~75–90 giây)
> *"Nhóm không chạy một cấu hình mặc định rồi báo cáo, mà thực hiện 11 thử nghiệm từ `E1` đến `E10` trên cùng một thước đo chuẩn hóa. Trên biểu đồ bên trái, ở `E4/E5` khi dùng `optimizer=auto` và vượt `10,000` iterations, Ultralytics âm thầm đổi sang `MuSGD` nhưng giữ nguyên `lr0=0.01`, nhân thêm hệ số `3×` tạo peak LR `0.0288` khiến model sập ngay Epoch 3. Nhóm khắc phục bằng cách khóa `MuSGD` với `lr0=0.0004` (`cos_lr`), qua đối chứng `E6 vs E7` thắng `AdamW` tới `5% mAP@0.5`. Tiếp theo ở đối chứng `2×2` giữa Masking vùng ignore và Targeted RFS: nếu chỉ RFS trên ảnh thô (`E9`) thì nhiễu nền vùng ignore bị nhân 3 lần làm tụt điểm; phải tô xám `(114,114,114)` làm sạch tập Train trước rồi mới RFS (`E8b`), cuối cùng mới nâng lên `yolo26l`, hạ `batch=12` và tắt `mixup=0.0` để đạt `best.pt` ở Epoch 6 như đường cong hội tụ bên phải."*

---

### SLIDE 3 (Cốt lõi 3/3): Kết quả Detection `E10` (Val & Test) và Phân tích Lỗi

#### 1. Bố cục hiển thị trên Slide
- **Tiêu đề:** *Hiệu năng `E10` & Phân tích Lỗi Định lượng*
- **Cột trái (52% — Bảng kết quả tổng hợp & Lát cắt thời tiết):**

| Tập đánh giá (`IoU=0.70, conf=0.25`) | `mAP@0.5` | `mAP@0.5:0.95` | `Precision` | `Recall` | `others AP@0.5` | `vehicle_AP@0.7` *(Handoff)* |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Val (12 seq, 124,562 GT)** | **91.64%** | **74.18%** | **81.88%** | **90.10%** | **82.95%** | **89.54%** |
| **Test (40 seq, 675,774 GT)** | **84.18%** | **65.98%** | **80.90%** | **83.19%** | **73.52%** *(16,915 GT)* | **89.07%** *(chỉ `-0.47%`)* |

- Box ghi chú nhỏ: *IoU Sweep trên `sunny van` (`0.7→0.5→0.3`): đúng lớp chỉ tăng `69.8% → 70.2% (+0.4%)` → **Định vị box rất chặt; nút thắt nằm ở phân loại `van ↔ car/bus`** (đặc biệt `night van`).*
- **Cột phải (48% — 2 Biểu đồ chẩn đoán):**
  - Trên: `E10/BoxPR_curve.png` *(đường PR 4 lớp)*.
  - Dưới: `E10/confusion_matrix_normalized.png` *(khoanh tròn ô `van ↔ car/bus`)*.

#### 2. Lời nói thuyết trình (Speaker Notes — ~60–75 giây)
> *"Trên tập Validation 12 chuỗi, `E10` đạt `91.64% mAP@0.5`, `74.18% mAP@0.5:0.95` và `90.10% Recall` — riêng lớp hiếm nhất `others` (`0.61%` tập train) vọt lên `82.95%`. Khi mở khóa chấm một lần duy nhất trên 40 chuỗi Official Test (`675,774` GT), `Precision` hầu như giữ nguyên (`80.90%`, chỉ hụt `-0.98%`) dù gặp `31%` cảnh `cloudy` chưa từng thấy ở Val và lượng mẫu `others` gấp `20.5×`. Đặc biệt, nếu nhìn độ đo định vị 1-class `vehicle_AP@0.7` phục vụ Tracking, mức Test đạt `89.07%` — gần như ngang bằng Validation (`89.54%`). Phân tích ma trận nhầm lẫn và IoU Sweep xác nhận điểm yếu còn lại không phải do lệch box mà là nhầm nhãn giữa `van` và `car/bus` vào ban đêm."*

---

### SLIDE 4 (Mở rộng 1/2): Handoff Detection → 3 Tracker & Kết quả Test Protocol v2

#### 1. Bố cục hiển thị trên Slide
- **Tiêu đề:** *Từ Detection `E10` sang 3 Tracker trên Hệ quy chiếu Công bằng Protocol v2*
- **Phía trên (Thanh hợp đồng Handoff + Giải thích v1 → v2):**
  - `detections_E10` (`conf >= 0.05`, `class_agnostic_nms@0.70`, `min_box_wh=2.0`, `FP16`) → cắt `-9.2%` box nhiễu so với `E8b`.
  - **Protocol v2:** lọc đối xứng vùng ignore trên cả GT & Prediction (`675,774 → 626,085` GT, loại 49,689 FN oan của v1) + `CLEAR empty-frame reset`. *(Ghi chú: không so trực tiếp 1–1 với PR-MOTA IoU=0.5 của paper cũ).*
- **Nửa dưới (Bảng kết quả Test `test_eval_run_02_e10_v2` + Chart):**
  - Bên trái: Bảng gọn 3 dòng: `UCMCTrack` (`HOTA 79.02% / IDF1 87.74% / MOTA 82.44% / IDS 296`), `OC-SORT` (`78.26% / 86.91% / 82.49% / 305 / 124.54 FPS`), `DeepSORT` (`77.94% / 86.10% / 81.99% / 858 / 6.20 FPS`).
  - Bên phải: Biểu đồ `charts/01_hota_comparison.png` & khung ảnh so sánh `visualizations/comparison_frames/compare_3_trackers_MVI_40761_f000676.jpg`.

#### 2. Lời nói thuyết trình (Speaker Notes — ~60 giây)
> *"Nhờ giữ ngưỡng đáy `0.05` và chạy `class-agnostic NMS` ngay ở đầu ra CSV của `E10`, ba tracker cùng nhận một đầu vào sạch đồng nhất, giúp riêng OC-SORT giảm `-78%` lỗi IDSW trên Validation. Khi đánh giá 40 video Test dưới Protocol v2 (lọc đối xứng 49,689 GT vùng ignore thay vì phạt FN oan như v1), cả ba phương pháp đều cho điểm thực chất: UCMCTrack vươn lên đứng đầu về `HOTA (79.02%)`, `IDF1 (87.74%)` và ít ID Switch nhất (`296`); OC-SORT dẫn đầu tuyệt đối về tốc độ (`124.54 FPS`) và nhỉnh hơn `0.05% MOTA`; còn DeepSORT có `FN` thấp nhất nhưng tốn chi phí MobileNetV2 và nhiều IDSW hơn trong cảnh xe giống nhau."*

---

### SLIDE 5 (Mở rộng 2/2): Hệ thống Demo `demo_hf/` (ZeroGPU) & Kịch bản Trình diễn Live

#### 1. Bố cục hiển thị trên Slide
- **Tiêu đề:** *Demo Triển khai Thực tế: Gradio + Hugging Face ZeroGPU*
- **Cột trái (45% — Sơ đồ kiến trúc ZeroGPU an toàn):**
  - `[Upload / Video mẫu UA-DETRAC]` → **`@spaces.GPU`** (ước lượng quota động `15–120s`, `YOLO26l FP16 imgsz=960`, auto-sync `conf`: `0.40` UCMC/DeepSORT, `0.50` OC-SORT; + `MobileNetV2` nếu DeepSORT; **Tab So sánh 2 Tracker** dùng chung 1 lần GPU) → Trả thuần `NumPy/Python` → **`CPU Isolated Trackers`** (`_UCMC_LOCK` / `_OCSORT_LOCK` + Auto-match 100 camera reviewed / Fallback `y=-0.20H` + Ignored Regions `ignored_regions.csv`) → **`H.264 MP4` (bbox smoothing + label hysteresis + Ground-Plane overlay) + `MOT .txt` + `_details.csv` + Biểu đồ Matplotlib**.
- **Cột phải (55% — 4 Video mẫu & Kịch bản đối chứng trực tiếp):**
  - Bảng 4 video demo chọn lọc từ kết quả Test:
    - `MVI_40792` *(Best case: HOTA 90.10%, 0 IDSW)*
    - `MVI_40905` *(Mật độ chuẩn đẹp: HOTA 88.54%, IDF1 97.13%)*
    - `MVI_40762` *(UCMCTrack vượt OC-SORT +5.52 HOTA, +8.72 IDF1)*
    - `MVI_40864` *(Ca khó ~28.3 xe/frame: giảm mạnh IDSW)*
  - *(Chụp 1 ảnh màn hình UI Gradio lúc demo xong chạy `MVI_40762` hoặc Tab So sánh side-by-side đặt làm nền góc phải.)*

#### 2. Lời nói thuyết trình (Speaker Notes — ~45–60 giây)
> *"Để chứng minh khả năng ứng dụng thực tế chứ không chỉ dừng ở file CSV offline, nhóm đã đóng gói toàn bộ pipeline YOLO26-L và cả 3 tracker đóng băng lên ứng dụng Gradio chuẩn ZeroGPU (`demo_hf/`). Phần GPU chỉ chạy YOLO26-L theo batch rồi giải phóng (ước lượng quota động `15–120s`), thậm chí ở Tab So sánh hai tracker chỉ cần chạy GPU đúng một lần. Logic tracking và bù chuyển động camera CMC chạy cô lập từng phiên trên CPU, tự khớp ma trận homography và vùng ignore UA-DETRAC, ổn định nhãn lớp theo Track ID, đồng thời xuất video H.264 mượt, file `MOT .txt`, bảng `_details.csv` và biểu đồ lưu lượng. Mời hội đồng xem trực tiếp trên ca chuẩn `MVI_40792` và ca khó `MVI_40762`."*
