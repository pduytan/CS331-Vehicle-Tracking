# Báo cáo Thực nghiệm, Phân tích Lỗi và Luận giải Thiết kế Bộ Phát hiện Phương tiện YOLO26 trên UA-DETRAC v1.1–v1.2

## Tóm tắt Điều hành (Executive Summary)

Báo cáo này tổng hợp toàn bộ chuỗi thực nghiệm, phân tích lỗi định lượng và luận giải cơ sở khoa học cho mọi quyết định kiến trúc, dữ liệu, tăng cường ảnh (*augmentation*) và siêu tham số trong quá trình xây dựng **bộ phát hiện phương tiện (Object Detector)** sử dụng họ mô hình **YOLO26** (`ultralytics==8.4.220`, PyTorch `2.14.1+cu130`, GPU `NVIDIA L4`) trên tập dữ liệu giao thông **UA-DETRAC** (100 chuỗi video, độ phân giải gốc `960×540`, `25 FPS`). Đầu ra của detector đóng vai trò nền tảng cung cấp **Canonical Detection** thống nhất cho cả ba bộ bám vết đa đối tượng: **DeepSORT**, **OC-SORT** và **UCMCTrack**.

* **Giao thức chống rò rỉ dữ liệu (*zero data leakage*)**: Giữ nguyên ranh giới benchmark chính thức gồm `60` chuỗi train và `40` chuỗi test (`56,167` frames, `675,774` GT boxes). Phần `60` chuỗi train được tách cố định **theo cấp độ chuỗi video (`sequence-level split`)** thành **48 chuỗi Train (`13,376` frames, `98,446` GT boxes, `train_stride=5`)** và **12 chuỗi Validation (`15,274` frames, `124,562` GT boxes, `val_stride=1`, `0` frame chưa gán nhãn)**. Toàn bộ quá trình phát triển, tối ưu và chọn mô hình (`E1–E10`) chỉ sử dụng Train/Validation; tập Official Test `40` chuỗi chỉ được chấm duy nhất **1 lần sau khi chốt `E10`** (`test_metrics_new.json`) để kiểm chứng độ tổng quát hóa phát hiện, đồng thời **không bao giờ dùng vào việc tune tham số cho 3 tracker**.
* **Hệ thống Độ đo Chính & Chuẩn hóa Thước đo Thống nhất (`val_metrics_new.json`)**: Triển khai trọn vẹn **11 thử nghiệm chính** trong `detector-experiments/` (**E1–E5**, **E6–E7**, **E8a**, **E8b**, **E9**, **E10**) cùng 2 mốc tham chiếu nội bộ (`yolo26s_n1000_E15` và `yolo26l_full_E17`). Toàn bộ **E1–E5** đã được đánh giá lại bằng *Lean Evaluation Pipeline* (`val_metrics_new.json`, `nms=True`, `ignore_mode='post_match'`, `eval_conf_thresh=0.25`, `op_iou_thresh=0.70`; E7 dùng `val_metrics.json` đồng schema) để đặt cả **11/11 thử nghiệm** lên cùng một mặt bằng so sánh công bằng theo **4 độ đo chính**: **`mAP@0.5`**, **`mAP@0.5:0.95`**, **`Precision`** và **`Recall`** *(cùng hai độ đo phụ tham chiếu theo chuẩn lịch sử UA-DETRAC và 1-class là `AP@0.7` và `vehicle_AP@0.7`)*.
* **Kết quả chốt cuối cùng**: Mô hình **`E10-yolo26l-full-masked-rfs`** (`yolo26l.pt`, tệp trọng số `best.pt` tại Epoch 6, dung lượng **`50.54 MB`**, SHA-256 `8c5bd98d2dd2584d3d1df0fd107964c6d07c70ab1cfb2b166fcb8de3d950f2d6`, suy luận `nms=True`, `batch=12`, `mixup=0.0`, giữ các augmentation mặc định `hsv_h/s/v`, `translate=0.1`, `fliplr=0.5`, `mosaic=1.0` cùng `scale=0.9`) đạt hiệu năng cao nhất toàn chuỗi thực nghiệm:
  * **Toàn bộ Validation (`12` chuỗi, `124,562` GT)**: **`mAP@0.5 = 91.64%`** (**+12.51%** so với E1 `79.13%`, **+8.64%** so với E4 `83.00%`, **+5.67%** so với E5 `85.97%`, **+4.32%** so với E8b `87.32%`), **`mAP@0.5:0.95 = 74.18%`** (**+12.20%** so với E1 `61.98%`, **+8.17%** so với E4 `66.01%`, **+6.14%** so với E5 `68.04%`, **+4.04%** so với E8b `70.14%`), **`Precision = 81.88%`** (`+1.70%` so với E8b) và **`Recall = 90.10%`** (**+6.36%** so với E8b `83.74%`, **+17.65%** so với E1 `72.45%`) *(độ đo phụ: `AP@0.7 = 84.96%`, `vehicle_AP@0.7 = 89.54%`)*.
  * **Bứt phá ở các lát cắt khó trên Validation**: Lớp hiếm nhất `others` (`0.61%` GT train) nhảy từ `44.97% AP@0.5 / 32.19% AP@0.5:0.95` (E1) và `71.32% / 54.49%` (E8b) lên **`82.95% AP@0.5`** và **`65.32% AP@0.5:0.95`** (Recall `82.79%`); `night` đạt **`mAP@0.5 = 80.67% / mAP@0.5:0.95 = 61.73%`** (`night others AP@0.5 = 94.82%`, Recall `92.32%`); `rainy` đạt **`86.66% / 72.30%`** (`rainy van AP@0.5 = 93.10%`); `sunny` đạt **`95.28% / 78.11%`** (Recall `94.53%`).
  * **Kiểm chứng trên Official Test (`40` chuỗi, `56,167` frames, `675,774` GT)**: Đạt **`mAP@0.5 = 84.18%`**, **`mAP@0.5:0.95 = 65.98%`**, **`Precision = 80.90%`** (chỉ giảm **`-0.98%`** so với Val!), **`Recall = 83.19%`**, lớp hiếm `others` giữ vững `AP@0.5 = 73.52% / AP@0.5:0.95 = 58.41%` (`P = 85.25%`) trên `16,915` GT thực tế *(độ đo phụ: `AP@0.7 = 79.96%`, `vehicle_AP@0.7 = 89.07%` — chỉ hụt `-0.47%` so với Val `89.54%`)*.
  * **Bàn giao & tác động thực tế lên Tracking (`detections_E10-yolo26l-full-masked-rfs_best_nmsTrue`)**: Xuất trọn `100/100` chuỗi (`conf_threshold=0.05`, `class_agnostic_nms=True`, `iou=0.7`, `min_box_wh=2.0`, `FP16`). Trên **OC-SORT** (`12` chuỗi Val, phiên `ocsort_tuning_v1`), đầu vào E10 cắt `-9.2%` box nhiễu so với E8b (`429,030 → 389,508`), đẩy `HOTA` `74.46% → 75.43%` (`+0.97%`), giảm **`-78.2%` lỗi `IDSW` (`55 → 12`)** và tăng **`+24.7% FPS`** (`144.13 → 179.80 FPS`).

### Lộ trình Tiến hóa Thực nghiệm (E1 → E10 Final)

```mermaid
flowchart TD
    D["UA-DETRAC v1.1 (48 Train / 12 Val / 40 Test - Sequence Split)"] --> S1["Giai đoạn 1: Data Scaling với optimizer=auto (E1 n500 -> E2 n1000 -> E3 n5000 -> E4 full)"]
    S1 -->|"Bẫy auto chuyển MuSGD LR 0.0288 + E3 collapse"| S2["Giai đoạn 2: Model Scaling (E4 YOLO26s mAP50 83.00/66.01 vs E5 YOLO26l 85.97/68.04)"]
    S2 -->|"E5 sập sau Epoch 1 -> Cần kiểm soát Optimizer"| S3["Giai đoạn 3: Optimizer Ablation (E6 MuSGD 86.39/69.98 vs E7 AdamW 81.37/64.64)"]
    S3 -->|"MuSGD thắng +5.02% mAP@0.5 & giảm 4.65x trùng car+van"| S4["Giai đoạn 4: Đối chứng Masking x RFS (E8a 84.78/68.75 | E9 Raw+RFS 84.48/68.73 | E8b Masked+RFS 87.32/70.14)"]
    S4 -->|"Hiệu ứng cộng hưởng Mask+RFS + Sweep nms=True"| S5["Giai đoạn 5: Nâng YOLO26l + batch=12 + tắt mixup=0.0 (E10 -> Val mAP@0.5 91.64%, mAP50-95 74.18%, R 90.10%)"]
    S5 --> EXP["Chốt E10 best.pt nms=True -> Xuất 100 CSV sang OC-SORT / DeepSORT / UCMCTrack"]
```

### Bảng Tổng hợp Toàn cảnh Các Thử nghiệm trên Tập Validation (12 Sequences, 15,274 Frames — Đánh giá Thống nhất Lean Eval)

> **Lưu ý đồng bộ thước đo**: Tất cả 11 dòng `E1–E10` lấy trực tiếp từ `val_metrics_new.json` (riêng `E7` từ `val_metrics.json`) trên cùng cấu hình *Lean Eval* (`nms=True`, `ignore_mode='post_match'`, `eval_conf_thresh=0.25`, `op_iou_thresh=0.70`, `agnostic_nms_iou=0.70`). Bảng đặt **4 độ đo chính (`mAP@0.5`, `mAP@0.5:0.95`, `Precision`, `Recall`)** ở trung tâm; hai cột cuối trình bày độ đo phụ (`AP@0.7` & `vehicle_AP@0.7`) để tiện đối chiếu mốc tham chiếu lịch sử `E15 / E17` và chất lượng hình học 1-class cho Tracking.

| Mã | Tên Run | Model (`best.pt` / `ep*.pt`) | Dữ liệu & Key Augment | Batch / Opt / Schedule | Peak / Stop Ep (Thời gian) | **`mAP@0.5`** | **`mAP@0.5:0.95`** | **`P / R`** | Per-class `AP@0.5` (`car / bus / van / others`) | By-weather `mAP@0.5` (`night / rainy / sunny`) | By-weather `mAP@0.5:0.95` (`night / rainy / sunny`) | Phụ: `AP@0.7` / `veh_AP@0.7` |
| :---: | :--- | :---: | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **E1** | `E1-yolo26s-n500` *(cũ: `yolo26s_n500...`)* | `26s` (19.39M) | `n500` (500) + mặc định YOLO | `32` / `auto→AdamW` (pk `1.18e-3`) / linear | 40 / 50 (103.4m) | **79.13%** | **61.98%** | `84.08 / 72.45` | `93.49 / 95.59 / 82.49 / 44.97` | `66.41 / 74.69 / 92.13` | `50.79 / 57.84 / 74.36` | `73.53% / 88.84%` *(cũ: 70.66%)* |
| **E2** | `E2-yolo26s-n1000` *(cũ: `yolo26s_n1000...`)* | `26s` (19.39M) | `n1000` (1,000) + mặc định YOLO | `32` / `auto→AdamW` (pk `1.19e-3`) / linear | 24 / 50 (109.7m) | **84.11%** | **64.29%** | `84.91 / 74.42` | `94.88 / 94.98 / 83.31 / 63.27` | `68.89 / 80.60 / 93.10` | `51.26 / 61.59 / 74.56` | `77.29% / 89.08%` *(cũ: 73.58%)* |
| **E3** | `E3-yolo26s-n5000` *(cũ: `yolo26s_n5000...`)* | `26s` (19.39M) | `n5000` (5,000) + mặc định YOLO | `32` / `auto→AdamW` (pk `1.20e-3`) / linear | 37 / 50 (184.7m) | **75.01%** | **60.88%** | `77.52 / 73.29` | `94.52 / 94.69 / 85.49 / 25.36` | `65.75 / 72.24 / 92.73` | `50.78 / 58.98 / 75.96` | `71.26% / 89.03%` *(cũ: 67.28%)* |
| **E4** | `E4-yolo26s-full` *(cũ: `yolo26s_full...`)* | `26s` (19.39M) | `full` (13,376) + mặc định YOLO | `32` / `auto→MuSGD` (pk `2.88e-2`) / linear | **2** / 50 (338.3m) | **83.00%** | **66.01%** | `78.94 / 79.06` | `94.83 / 94.24 / 87.33 / 55.58` | `71.16 / 81.89 / 94.79` | `54.39 / 65.74 / 75.13` | `77.39% / 88.59%` *(cũ: 74.41%)* |
| **E5** | `E5-yolo26l-full` *(cũ: `yolo26l_full...`)* | `26l` (50.55M) | `full` (13,376) + mặc định YOLO | `16` / `auto→MuSGD` (pk `2.88e-2`) / linear | **1** / 50 (232.5m) | **85.97%** | **68.04%** | `83.77 / 81.68` | `95.84 / 97.02 / 86.40 / 64.63` | `76.48 / 83.51 / 95.62` | `58.10 / 67.12 / 77.81` | `79.71% / 88.89%` *(cũ: 76.42%)* |
| *Ref* | `yolo26s_n1000_seed42_img960_E15` | `26s` | `n1000` (Mốc lịch sử) | — | — | — | — | `81.21 / 77.86` | — | — | — | `74.53% / 80.89%` |
| *Ref* | `yolo26l_full_seed42_img960_E17` | `26l` | `full` (Mốc `oc_sort` v1) | — | — | — | — | `82.85 / 78.17` | — | — | — | `77.99% / 80.95%` |
| **E6** | `E6-yolo26s-full-optimizer-musgd` | `26s` (19.39M / 57.46M) | `full` (raw), `s=0.9, m=0.05` | `16` / **`MuSGD`** (`lr0=4e-4`, `cos_lr`) | 16 / 26 (175.5m) | **86.39%** | **69.98%** | `86.98 / 80.48` | `95.48 / 95.98 / 88.11 / 65.99` | `71.90 / 86.87 / 94.35` | `55.16 / 71.77 / 77.82` | `80.32% / 88.96%` |
| **E7** | `E7-yolo26s-full-optimizer-adamw` | `26s` (19.39M / 95.65M) | `full` (raw), `s=0.9, m=0.05` | `16` / **`AdamW`** (`lr0=1e-3`, `cos_lr`) | 11 / 21 (139.2m) | **81.37%** | **64.64%** | `83.29 / 76.16` | `95.35 / 95.00 / 83.27 / 51.86` | `67.32 / 84.51 / 93.57` | `51.03 / 67.33 / 76.49` | `75.86% / 88.48%` |
| **E8a** | `E8-yolo26s-full-optimizer-musgd-masked` | `26s` (19.39M / 57.46M) | `masked`, `s=0.9, m=0.05` | `16` / **`MuSGD`** (`lr0=4e-4`, `cos_lr`) | 12 / 22 (149.9m) | **84.78%** | **68.75%** | `84.21 / 81.96` | `95.98 / 96.43 / 86.99 / 59.72` | `69.99 / 85.83 / 93.66` | `53.05 / 71.48 / 76.99` | `79.25% / 89.51%` |
| **E9** | `E9-yolo26s-full-optimizer-musgd-raw-rfs` | `26s` (19.39M / 57.46M) | `raw + rfs` (`3×/2×`), `s=0.9, m=0.05` | `16` / **`MuSGD`** (`lr0=4e-4`, `cos_lr`) | 22 / 32 (239.3m) | **84.48%** | **68.73%** | `86.71 / 79.83` | `95.12 / 96.36 / 87.49 / 58.97` | `72.27 / 87.48 / 92.88` | `55.64 / 72.23 / 77.01` | `78.46% / 89.20%` |
| **E8b** | `E8-yolo26s-full-optimizer-musgd-masked-rfs` | `26s` (19.39M / 57.46M) | `masked_rfs` (`3×/2×`), `s=0.9, m=0.05` | `16` / **`MuSGD`** (`lr0=4e-4`, `cos_lr`) | **4 / 14** (`105.3m`) | **87.32%** | **70.14%** | `80.18 / 83.74` | `95.82 / 96.74 / 85.41 / 71.32` | `78.05 / 84.92 / 92.22` | `59.51 / 70.25 / 75.48` | `80.98% / 89.46%` |
| **E10** | **`E10-yolo26l-full-masked-rfs` (CHỐT)** | **`26l` (50.54M / 150.57M)** | **`masked_rfs`**, `s=0.9`, **`m=0.0`** | **`12` / `MuSGD`** (`lr0=4e-4`, `cos_lr`) | **6 / 16** (`253.3m`) | **`91.64%`** | **`74.18%`** | **`81.88 / 90.10`** | **`96.53 / 97.34 / 89.75 / 82.95`** | **`80.67 / 86.66 / 95.28`** | **`61.73 / 72.30 / 78.11`** | `84.96% / 89.54%` |
| **E10 (Test)** | `E10-yolo26l-full-masked-rfs` *(40 seq Official Test, 56,167 fr, 675,774 GT)* | `26l` (50.54M) | Chấm 1 lần trên Official Test | `best.pt`, `nms=True`, `post_match` | — | **`84.18%`** | **`65.98%`** | **`80.90 / 83.19`** | `94.23 / 94.86 / 74.13 / 73.52` | `n:81.77 / r:80.98 / s:93.93 / c:85.94` | `n:63.06 / r:63.77 / s:75.85 / c:67.16` | `79.96% / 89.07%` |

> **4 lưu ý minh bạch về phương pháp đo và nhất quán artifact**:
> 1. **Ý nghĩa của việc đánh giá lại E1–E5 bằng `val_metrics_new.json`**: Bộ kết quả cũ (`val_metrics_ua_detrac.json`) của E1–E5 chỉ chấm bằng script cũ với mặc định `nms=None` (*NMS-free*), thiếu các thước đo `mAP@0.5`, `mAP@0.5:0.95`, `Precision`, `Recall` đầy đủ, và ở E1/E3/E5 còn dính lỗi tính `sunny others = 0.0` (chia cho 4). Sau khi chạy lại toàn bộ E1–E5 theo *Lean Evaluation Pipeline* (`nms=True`, `post_match`, `eval_conf_thresh=0.25`, `op_iou_thresh=0.70`), ta thu được trọn vẹn **`mAP@0.5`**, **`mAP@0.5:0.95`**, **`Precision`**, **`Recall`** đồng nhất 100% với E6–E10 (đồng thời độ đo phụ `AP@0.7` của E1–E5 cũng tăng `+2.87%..+3.98%` lên `71.26%–79.71%` chủ yếu nhờ `car AP@0.7` nhảy từ `~80%` lên `87.15%–88.10%` khi dùng `nms=True` + `post_match`).
> 2. **Kiểm chứng hiện tượng `E3` vẫn giữ nguyên dưới bộ đo chính**: Dù đã chuẩn hóa evaluator, `E3 (n5000)` vẫn tụt mạnh so với `E2 (n1000)` tới **`-9.10% mAP@0.5`** (`84.11% → 75.01%`) và **`-3.41% mAP@0.5:0.95`** (`64.29% → 60.88%`), vì lớp `others AP@0.5` sập sâu xuống **`25.36%`** (`AP@0.5:0.95 = 20.61%`).
> 3. **Nguồn chân lý cấu hình ở E2, E4 và COCO Val nội bộ**: Tệp `args.yaml` do Ultralytics ghi lúc train xác nhận **E1–E4 chạy `batch=32`**, **E5–E9 chạy `batch=16`**, **E10 chạy `batch=12`**. Giá trị COCO nội bộ trong `results.csv` ở E8a/E8b/E10 khác Custom `mAP@0.5 / mAP@0.5:0.95` vì vòng val mặc định của Ultralytics chạy trên `nms=None` và không lọc `ignored_regions.csv`.
> 4. **Thông số `results.csv`**: Thời gian tổng (`t=105.3m` cho E8b, `t=253.3m` cho E10) bao gồm cả training + validation nội bộ từng epoch trên NVIDIA L4; đỉnh Epoch 4 (E8b) và Epoch 6 (E10) ứng với cực đại `metrics/mAP50-95(B)` và chỉ số fitness nội bộ (`0.1×mAP50 + 0.9×mAP50-95`).

---

## 1. Thiết lập Thực nghiệm, Tập dữ liệu UA-DETRAC, Giao thức Đánh giá & Cơ chế Augmentation

### 1.1. Kiến trúc dữ liệu & Phân hoạch Chống rò rỉ (`manifest_v1.1.json`)

UA-DETRAC v1.1 gồm `100` chuỗi video giao thông quay tại nhiều nút giao khác nhau ở độ phân giải `960×540` và tốc độ `25 FPS` (`resize=false`, giữ nguyên tỷ lệ khung hình gốc để không bóp méo hình dạng xe). Trong tiền xử lý, `1,879` frame chưa có annotation trong tập train gốc được loại khỏi cả huấn luyện lẫn đánh giá (`unannotated_frame_policy: exclude_from_detection_and_evaluation`), và `407` vùng bỏ qua (`ignored_regions` — vùng quá xa, bị che bởi cầu vượt/cây cối hoặc lưu lượng không được gán nhãn) được bảo toàn nguyên vẹn (`preserve_ignored_regions: true`).

| Phân tập | Nguồn tách | Số chuỗi | Stride lấy mẫu | Số ảnh thực tế | Frame chưa gán nhãn bị loại | Tổng GT Boxes | Mục đích & Quy tắc sử dụng |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **Train** | 48 / 60 official train | 48 | `5` (5 FPS) | **13,376** | 1,879 *(thuộc phần 60 train gốc)* | **98,446** | Chỉ dùng học trọng số (kèm các bản `n500`, `n1000`, `n5000`, `masked`, `raw_rfs`, `masked_rfs`). |
| **Validation** | 12 / 60 official train | 12 | `1` (25 FPS) | **15,274** | **0** | **124,562** | Chọn mô hình, optimizer, xử lý dữ liệu, checkpoint sweep, ngưỡng tin cậy & phân tích lỗi. |
| **Test** | 40 official test | 40 | `1` (25 FPS) | **56,167** | **0** | **675,774** | Không chạm tới trong suốt quá trình chọn mô hình (`E1–E10`); chấm 1 lần kiểm chứng `E10` (`test_metrics_new.json`) và giữ nguyên không tune tracker trên Test. |

* **Danh sách cố định 12 chuỗi Validation**: `MVI_20012`, `MVI_20051`, `MVI_20052`, `MVI_20061`, `MVI_39771`, `MVI_39781`, `MVI_39811`, `MVI_40732`, `MVI_40871`, `MVI_40991`, `MVI_63521`, `MVI_63554`.
* **Danh sách cố định 48 chuỗi Train**: `MVI_20011`, `MVI_20032`, `MVI_20033`, `MVI_20034`, `MVI_20035`, `MVI_20062`, `MVI_20063`, `MVI_20064`, `MVI_20065`, `MVI_39761`, `MVI_39801`, `MVI_39821`, `MVI_39851`, `MVI_39861`, `MVI_39931`, `MVI_40131`, `MVI_40141`, `MVI_40152`, `MVI_40161`, `MVI_40162`, `MVI_40171`, `MVI_40172`, `MVI_40181`, `MVI_40191`, `MVI_40192`, `MVI_40201`, `MVI_40204`, `MVI_40211`, `MVI_40212`, `MVI_40213`, `MVI_40241`, `MVI_40243`, `MVI_40244`, `MVI_40751`, `MVI_40752`, `MVI_40962`, `MVI_40963`, `MVI_40981`, `MVI_40992`, `MVI_41063`, `MVI_41073`, `MVI_63525`, `MVI_63544`, `MVI_63552`, `MVI_63553`, `MVI_63561`, `MVI_63562`, `MVI_63563`.
* **Danh sách cố định 40 chuỗi Official Test**: `MVI_39031`, `MVI_39051`, `MVI_39211`, `MVI_39271`, `MVI_39311`, `MVI_39361`, `MVI_39371`, `MVI_39401`, `MVI_39501`, `MVI_39511`, `MVI_40701`, `MVI_40711`, `MVI_40712`, `MVI_40714`, `MVI_40742`, `MVI_40743`, `MVI_40761`, `MVI_40762`, `MVI_40763`, `MVI_40771`, `MVI_40772`, `MVI_40773`, `MVI_40774`, `MVI_40775`, `MVI_40792`, `MVI_40793`, `MVI_40851`, `MVI_40852`, `MVI_40853`, `MVI_40854`, `MVI_40855`, `MVI_40863`, `MVI_40864`, `MVI_40891`, `MVI_40892`, `MVI_40901`, `MVI_40902`, `MVI_40903`, `MVI_40904`, `MVI_40905`.
* **Tính tái lập tập con (`n500`, `n1000`, `n5000`)**: Dùng chiến lược `sequence_round_robin_hash_order` với `seed=42`, trải đều trên đủ `48/48` chuỗi train và khóa checksum SHA-256 (`parent_train_sha256: efd8df60...`, `val_sha256: 4163e6fc...`, `test_sha256: 30d67476...`).

### 1.2. Thống kê Mất cân bằng Nghiêm trọng theo Lớp × Thời tiết

#### Phân bố GT Boxes trên Tập Train Đầy đủ (`13,376` ảnh) và Tập con `train_n1000` (`1,000` ảnh)

| Lớp (`class_id`) | Train `cloudy` | Train `night` | Train `rainy` | Train `sunny` | Tổng GT Train (Tỷ lệ %) | Tổng GT `n1000` (Chi tiết `c / n / r / s`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`0: car`** | 43,554 | 14,294 | 8,755 | 17,144 | **83,747** (**85.07%**) | **6,366** (`2,719 / 1,016 / 734 / 1,897`) |
| **`2: van`** | 5,340 | **1,091** | 1,353 | 1,827 | **9,611** (9.76%) | **716** (`332 / 71 / 132 / 181`) |
| **`1: bus`** | 2,283 | 956 | 314 | 931 | **4,484** (4.55%) | **377** (`165 / 75 / 27 / 110`) |
| **`3: others`** | 243 | **64** | 132 | 165 | **604** (**0.61%**) | **50** (`8 / 5 / 11 / 26`) |
| **Tổng cộng** | 51,420 | 16,405 | 10,554 | 20,067 | **98,446** (100%) | **7,509** |

#### Phân bố GT Boxes trên Tập Validation (`15,274` ảnh) và Tập Official Test (`56,167` ảnh)

| Lớp (`class_id`) | Val `night` | Val `rainy` | Val `sunny` | Tổng GT Val (`%`) | Test `cloudy` | Test `night` | Test `rainy` | Test `sunny` | Tổng GT Test (`%`) | Ghi nhận dịch chuyển phân phối (Domain Shift) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **`0: car`** | 22,875 | 49,799 | 28,549 | **101,223** (81.26%) | 175,487 | 140,352 | 165,288 | 67,428 | **548,555** (81.17%) | Áp đảo hoàn toàn trên cả 3 tập. |
| **`1: bus`** | 3,869 | 3,819 | 3,810 | **11,498** (9.23%) | 17,516 | 21,248 | 24,117 | 8,904 | **71,785** (10.62%) | Xuất hiện nhiều ở `cloudy` Test (Val có 0 chuỗi `cloudy`). |
| **`2: van`** | **528** | 7,690 | 2,798 | **11,016** (8.84%) | 13,521 | 3,010 | 17,539 | 4,449 | **38,519** (5.70%) | `night van` vẫn thưa; Test có lượng lớn `rainy van` (17,539 GT). |
| **`3: others`** | **573** | **252** | **0** | **825** (**0.66%**) | 2,845 | 2,585 | **11,485** | **0** | **16,915** (2.50%) | **`others` Test gấp `20.5×` Val**, tập trung nặng ở `rainy` (11,485 GT); `sunny others = 0`. |
| **Tổng cộng** | **27,845** (22.35%) | **61,560** (49.42%) | **35,157** (28.23%) | **124,562** (100%) | **209,369** (30.98%) | **167,195** (24.74%) | **218,429** (32.32%) | **80,781** (11.95%) | **675,774** (100%) | Val thiếu `cloudy` (0% vs 31% Test) và ít `others` (0.66% vs 2.50% Test). |

### 1.3. Giao thức Đánh giá (*Lean Evaluation Pipeline*)

Hệ thống đánh giá tách biệt rõ **Nhóm độ đo chính (Primary Metrics)** dùng để xếp hạng và quyết định mô hình với **Nhóm độ đo phụ tham chiếu (Supplementary Metrics)**:

1. **Nhóm Độ đo Chính — Phát hiện Đa lớp Chuẩn Object Detection (4-class Primary Metrics)**:
   * **`mAP@0.5`**: Trung bình macro qua 4 lớp (`car`, `bus`, `van`, `others`) theo chuẩn COCO nội suy 101 điểm tại `IoU = 0.50` (quét toàn bộ đường cong P–R với `infer_conf_thresh = 0.001`); bỏ qua lớp `0` GT khi chia theo thời tiết (`sunny others`). Đo năng lực nhận diện và phân loại tổng quát.
   * **`mAP@0.5:0.95`**: Trung bình qua 10 ngưỡng IoU từ `0.50` đến `0.95` (bước `0.05`) theo chuẩn COCO 101 điểm — thước đo khắt khe nhất đánh giá đồng thời khả năng phân loại lẫn độ ôm sát viền box ở mọi mức độ chặt lỏng.
   * **`Precision` và `Recall` tại điểm vận hành (`eval_conf_thresh = 0.25`, `op_iou_thresh = 0.70`)**: Đo trực tiếp tỷ lệ dự đoán chính xác (chống báo giả FP) và tỷ lệ bắt đủ xe thật (chống bỏ sót FN) tại ngưỡng khớp chặt `IoU = 0.70`.
2. **Nhóm Độ đo Phụ Tham chiếu (Supplementary Metrics)**:
   * **`AP@0.7` (4-class, nội suy 11 điểm VOC tại `IoU = 0.70`)**: Giữ lại để đối chiếu nhất quán với giao thức công bố gốc của bộ dữ liệu UA-DETRAC và các mốc lịch sử `E15 / E17`.
   * **`vehicle_AP@0.7` (1-class `class_agnostic`)**: Gộp 4 lớp thành 1 lớp `vehicle`, chạy `class-agnostic NMS` (`IoU = 0.70`) trước khi tính `AP@0.7`, dùng riêng để ước lượng **trần định vị hình học cho Tracking** (vì cả 3 tracker đều chạy `class_agnostic`), không dùng thay thế độ đo 4 lớp khi đánh giá chất lượng Detector.
3. **Xử lý vùng Ignore chuẩn UA-DETRAC (`ignore_mode = 'post_match'`, `ignore_overlap = 0.5`)**:
   * Khi đánh giá trên Validation và Official Test, hệ thống **khớp prediction với GT trước**, rồi mới lọc bỏ các **prediction chưa khớp GT (FP)** có diện tích giao với `ignored_regions` đạt `>= 50%` diện tích chính box prediction đó. Prediction nào đã khớp đúng xe GT sát mép vùng ignore vẫn được giữ nguyên.

### 1.4. Cơ chế Augmentation Mặc định trong Ultralytics (`task: detect`) & Phân biệt Khóa `classify`

Khi không truyền tường minh các tham số augmentation màu sắc hay hình học trong `train_config.json`, Ultralytics tự động nạp đầy đủ bộ giá trị mặc định và ghi toàn bộ tham số thực thi thực tế vào `args.yaml`. Đối chiếu trực tiếp `args.yaml` qua toàn bộ `E1–E10` cho thấy cấu trúc augmentation thực sự chạy trong pipeline `v8_transforms` (`task: detect`) như sau:

| Nhóm tham số | Tham số trong `args.yaml` | `E1–E5` | `E6–E9` | `E10` | Hiệu lực thực tế trong `task: detect` (`v8_transforms`) |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **Màu sắc mặc định YOLO** *(không khai báo vẫn tự chạy)* | `hsv_h`, `hsv_s`, `hsv_v` | `0.015 / 0.7 / 0.4` | `0.015 / 0.7 / 0.4` | `0.015 / 0.7 / 0.4` | **Đang chạy** trên cả `E1–E10`: biến thiên nhẹ sắc độ (`±1.5%`), mạnh độ bão hòa (`±70%`) & độ sáng (`±40%`), giúp tổng quát hóa giữa ngày/đêm/mưa. |
| **Hình học mặc định YOLO** *(không khai báo vẫn tự chạy)* | `translate`, `fliplr`, `mosaic`, `close_mosaic` | `0.1 / 0.5 / 1.0 / 10` | `0.1 / 0.5 / 1.0 / 10` | `0.1 / 0.5 / 1.0 / 10` | **Đang chạy** trên cả `E1–E10`: dịch khung `±10%`, lật ngang `50%`, ghép `4` ảnh Mosaic (`close_mosaic=10` tắt ở 10 ep cuối nếu chạy tới Ep 41–50). |
| **Thu phóng & Trộn ảnh** *(chủ động điều chỉnh)* | `scale` / `mixup` | `0.5` / `0.0` | **`0.9`** / **`0.05`** | **`0.9`** / **`0.0`** | **Đang chạy & tinh chỉnh**: `E6–E10` tăng `scale` lên `0.9` cho biến thiên kích thước gần–xa; `E10` tắt `mixup=0.0` để tránh mờ cạnh box và nhiễu ghép mẫu nhỏ. |
| **Tắt mặc định (`0.0`)** | `degrees`, `shear`, `perspective`, `flipud`, `bgr`, `cutmix`, `copy_paste` | `0.0` | `0.0` | `0.0` | **Không chạy**: tránh làm méo bounding box trục ngang-dọc (`xyxy`) trên camera gắn cố định và không lật ngược đường bộ. |
| **Albumentations nội bộ** *(khi môi trường có gói `albumentations`)* | `Blur`, `MedianBlur`, `ToGray`, `CLAHE` | mặc định (`p=0.01`) | mặc định (`p=0.01`) | mặc định (`p=0.01`) | Tự động gắn vào `v8_transforms` ở xác suất rất nhỏ (`1%`) để chống quá khớp kết cấu ảnh nén. |
| **Khóa CHỈ thuộc `task: classify`** *(không hiệu lực với `detect`)* | `auto_augment`, `erasing` | `randaugment / 0.4` | `randaugment / 0.4` | `randaugment` / **`0.0`** | **KHÔNG chạy trong `v8_transforms` của `task: detect`**: theo mã nguồn Ultralytics, `RandAugment` và `torchvision.transforms.RandomErasing(p=erasing)` chỉ gắn vào `classify_augmentations`. Đặt `erasing=0.0` ở `E10` chỉ là cấu hình tường minh/khóa an toàn, **không phải** nguyên nhân trực tiếp thay đổi pipeline ảnh `detect`. |

---

## 2. Diễn biến Chi tiết Toàn bộ 11 Thử nghiệm (E1 → E10)

### 2.1. Giai đoạn 1 — Khảo sát Quy mô Dữ liệu (E1 → E4) & Phát hiện "Cái bẫy `optimizer=auto`"

Mục tiêu ban đầu của Giai đoạn 1 là kiểm tra đường cong học theo lượng dữ liệu (`500 → 1,000 → 5,000 → 13,376` ảnh) trên cùng kiến trúc nhẹ `yolo26s.pt`, giữ nguyên toàn bộ cấu hình mặc định của Ultralytics (`optimizer=auto`, `batch=32`, `imgsz=960`, `lr0=0.01`, `cos_lr=False`, `patience=100`, `scale=0.5`, `mixup=0.0`, cùng HSV & Mosaic mặc định). Số liệu chuẩn hóa từ `val_metrics_new.json`:

| Thử nghiệm | Số ảnh (`Iters/ep × 50`) | Tổng Iters | Optimizer ngầm từ `auto` | Peak LR (`results.csv`) | `best` Ep | **`mAP@0.5`** | **`mAP@0.5:0.95`** | **`P / R`** | Per-class `AP@0.5` (`car / bus / van / others`) | Phụ: `AP@0.7` / `veh` | Hiện tượng quan sát được |
| :---: | :---: | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **E1 (`n500`)** | 500 (~16 × 50) | ~800 | **AdamW** (3 pg) | `0.001176` | 40 | **79.13%** | **61.98%** | `84.08 / 72.45` | `93.49 / 95.59 / 82.49 / 44.97` | `73.53% / 88.84%` | Hội tụ ổn nhưng `others` thấp (`44.97%` AP@0.5), Recall mới `72.45%`. |
| **E2 (`n1000`)** | 1,000 (~32 × 50) | ~1,600 | **AdamW** (3 pg) | `0.001188` | 24 | **84.11%** | **64.29%** | `84.91 / 74.42` | `94.88 / 94.98 / 83.31 / 63.27` | `77.29% / 89.08%` | Tăng **+4.98% `mAP@0.5`**, **+2.31% `mAP@0.5:0.95`**; `others` bật lên `63.27%`. |
| **E3 (`n5000`)** | 5,000 (~157 × 50) | ~7,850 | **AdamW** (3 pg) | `0.001198` | 37 | **75.01%** | **60.88%** | `77.52 / 73.29` | `94.52 / 94.69 / 85.49 / 25.36` | `71.26% / 89.03%` | **Nghịch lý tụt `-9.10% mAP@0.5`**: `others AP@0.5` sập xuống **`25.36%`**. |
| **E4 (`full`)** | 13,376 (418 × 50) | **20,900** | **MuSGD** (8 pg) | **`0.028789`** | **2** | **83.00%** | **66.01%** | `78.94 / 79.06` | `94.83 / 94.24 / 87.33 / 55.58` | `77.39% / 88.59%` | Đạt đỉnh `best.pt` ở **Ep 2**, sập ở Ep 3; `last.pt` thoái hóa nặng. |

**Hai phát hiện mang tính bước ngoặt ở Giai đoạn 1**:

1. **Giải mã "Nghịch lý E3 (`n5000` thua cả `n500`)"**: So với `E2`, `E3 (n5000)` tụt **`-9.10% mAP@0.5`** (`84.11% → 75.01%`) và **`-3.41% mAP@0.5:0.95`** (`64.29% → 60.88%`) ngay cả sau khi chuẩn hóa evaluator — dù 3 lớp đa số `car`, `bus`, `van` vẫn tăng nhẹ lên `94.52% / 94.69% / 85.49% AP@0.5` (và `van AP@0.5:0.95 = 72.52%`). Toàn bộ cú tụt nằm ở **lớp hiếm `others` rơi từ `63.27% → 25.36% AP@0.5`** (`AP@0.5:0.95` rơi `44.65% → 20.61%`), vì với `~7,850` bước cập nhật chạy linear LR decay đủ `50 epochs` (`patience=100` không cắt sớm), mô hình ép `train/cls_loss` xuống `0.205` và quá khớp vào ba lớp áp đảo.
2. **Bằng chứng pháp y từ `results.csv` về "Cái bẫy `optimizer=auto`" trên E4**:
   * Ultralytics cài đặt `optimizer='auto'` theo ngưỡng **`10,000` iterations**: khi tổng bước lặp `<= 10,000` (E1, E2, E3), nó tự chọn **AdamW** (3 nhóm `lr/pg0..pg2`, LR an toàn ~`0.0012`).
   * Khi lên **`full` (`13,376` ảnh, `batch=32`, `50 epochs` = `20,900` iters `> 10,000`)**, `auto` **tự động chuyển ngầm sang `MuSGD`** (`8` nhóm `lr/pg0..pg7`) nhưng giữ nguyên **`lr0 = 0.01`** của SGD, cộng thêm hệ số **`3×`** của Muon đẩy **peak LR lên `0.02879`** ở cuối warmup (Epoch 3) — cao gấp `24×` mức fine-tune an toàn!
   * Trên `results.csv` E4: Epoch 2 (`lr=0.01958`) chạm đỉnh `mAP50-95 = 66.52%`; ngay Epoch 3 khi LR chạm **`0.02879`**, **`mAP50-95` rơi thẳng đứng `-10.12%` xuống `56.40%`** (`mAP50` rơi `83.07% → 72.49%`). Do không có Early Stopping (`patience=100`), run kéo dài lãng phí `338.3 phút` (`50 epochs`) rồi kết thúc trong trạng thái thoái hóa (`mAP50-95 = 60.19%`).

### 2.2. Giai đoạn 2 — Khảo sát Quy mô Mô hình (E4 `yolo26s` vs E5 `yolo26l` & Mốc `E17`)

Thử nghiệm **E5** nâng cấp xương sống từ `yolo26s.pt` (`19.39 MB`) lên `yolo26l.pt` (`50.55 MB`), hạ `batch=16` nhưng vẫn giữ `optimizer=auto`.

* Với `41,800 iters > 10,000`, E5 tiếp tục dính bẫy `auto → MuSGD` (peak LR **`0.02880`**), chạm đỉnh ngay **Epoch 1** (`mAP50 = 86.42%`, `mAP50-95 = 69.78%`), sau đó trượt dốc từ Epoch 2 (`66.46%`) xuống `57.35%` ở Epoch 5 (`232.5 phút` toàn run).
* Dẫu chỉ lấy trọng số Epoch 1 (`best.pt`), dưới thước đo `val_metrics_new.json`, **E5 vẫn vượt E4 trên cả 4 độ đo chính**: **`mAP@0.5` tăng `+2.97%` (`83.00% → 85.97%`)**, **`mAP@0.5:0.95` tăng `+2.03%` (`66.01% → 68.04%`)**, `Precision` tăng `+4.83%` (`78.94% → 83.77%`), `Recall` tăng `+2.62%` (`79.06% → 81.68%`), riêng `others AP@0.5` tăng `+9.05%` (`55.58% → 64.63%`) *(độ đo phụ `AP@0.7 = 79.71%`)*.
* **Kết luận bản lề**: Ngay cả `yolo26l` bị cắt ngang quá trình học từ Epoch 2 đã đạt gần `86% mAP@0.5` / `68% mAP@0.5:0.95`. Muốn bứt phá thực chất trước hết phải **chủ động kiểm soát Optimizer, Learning Rate, Schedule và Dữ liệu** trên nền nhẹ `yolo26s`, trước khi nâng trở lại lên `yolo26l` ở Giai đoạn 5 (E10).

### 2.3. Giai đoạn 3 — Thử nghiệm Đối chứng Bộ Tối ưu (Controlled Ablation: E6 `MuSGD` vs E7 `AdamW`)

Để giải quyết dứt điểm lỗi của E4–E5, Giai đoạn 3 chạy **đối chứng có kiểm soát chặt chẽ** trên cùng `yolo26s.pt`, tập `full` gốc (`13,376` ảnh), `batch=16`, `imgsz=960`, `seed=42`, `cos_lr=True`, `scale=0.9`, `mixup=0.05`, `patience=10`, `save_period=5` (giữ HSV/Mosaic/Translate/FlipLR mặc định):

* **E6 (`MuSGD`)**: `lr0=0.0004` (peak LR thực tế tại Epoch 3: **`0.001195`** cho nhóm Muon `pg0,2,6` và **`0.000398`** cho nhóm SGD `pg1,3,7`), `lrf=0.05`, `momentum=0.9475`, `weight_decay=0.0003`, `warmup_bias_lr=0.057`.
* **E7 (`AdamW`)**: `lr0=0.001` (peak LR **`0.000996`** đồng đều trên `pg0..pg2`), `lrf=0.01`, `momentum=0.9`, `weight_decay=0.0005`, `warmup_bias_lr=0.0`.

| Tiêu chí so sánh | E6 (`MuSGD`) | E7 (`AdamW`) | Chênh lệch (`E6 vs E7`) | Ý nghĩa kỹ thuật |
| :--- | :---: | :---: | :---: | :--- |
| **`mAP@0.5` (Chính)** | **`86.39%`** | `81.37%` | **+5.02%** | `yolo26s + MuSGD` vượt cả E5 `yolo26l auto` (`85.97%`, +0.42%). |
| **`mAP@0.5:0.95` (Chính)** | **`69.98%`** | `64.64%` | **+5.34%** | Độ chính xác biên box & phân loại đa ngưỡng IoU vượt trội rõ rệt. |
| **`Precision / Recall` (`@0.7`, Chính)** | **`86.98% / 80.48%`** | `83.29% / 76.16%` | **+3.69% / +4.32%** | Vừa ít báo giả vừa bắt đủ xe hơn đồng thời. |
| **Lớp hiếm `others` (`AP@0.5 / AP@0.5:0.95`)** | **`65.99% / 52.32%`** | `51.86% / 40.77%` | **+14.13% / +11.55%** | MuSGD bảo toàn đặc trưng lớp thiểu số tốt hơn hẳn AdamW. |
| **`night` / `rainy` / `sunny` (`mAP@0.5`)** | **`71.90 / 86.87 / 94.35%`** | `67.32 / 84.51 / 93.57%` | **+4.58 / +2.36 / +0.78%** | Chênh lệch lớn nhất trong đêm & mưa (`night mAP50-95`: `55.16%` vs `51.03%`). |
| **Xung đột đa lớp `car+van` (`rainy`)** | **`5.0%` (`384` ca)** | `23.3%` (`1,787` ca) | **Giảm 4.65×** | AdamW tạo gần 5× ca dự đoán trùng `car+van` trên cùng xe trong mưa. |
| **Epoch Peak / Early Stop (Thời gian)** | `16 / 26` (`175.5m`) | `11 / 21` (`139.2m`) | Hội tụ sâu hơn (+5 ep) | Cả hai thoát hoàn toàn cú sốc Epoch 1–2 của E4/E5. |
| **Thoái hóa `best.pt → last.pt` (`mAP@0.5` / `mAP@0.5:0.95`)** | `86.39→83.89%` (`-2.50%`)<br>`69.98→68.35%` (`-1.63%`) | `81.37→78.56%` (`-2.81%`)<br>`64.64→61.41%` (`-3.23%`) | Ổn định hơn gấp đôi ở `mAP@0.5:0.95` | `last.pt` của AdamW bị quá khớp nặng vào lớp đa số (`others AP@0.5` tụt xuống `41.17%`). |
| **Dung lượng checkpoint đầy đủ (`epoch*.pt`)** | **`57.46 MB`** | `95.65 MB` | **Nhẹ hơn 1.66×** | MuSGD không cần 2 buffer moment bậc 1 & bậc 2 FP32 như AdamW. |
| *Độ đo phụ*: `AP@0.7` / `vehicle_AP@0.7` | `80.32% / 88.96%` | `75.86% / 88.48%` | `+4.46% / +0.48%` | Nhất quán hoàn toàn với xu hướng độ đo chính. |

### 2.4. Giai đoạn 4 — Tối ưu Hướng Dữ liệu: Đối chứng `2×2` (**Masking × RFS**: `E6 / E8a / E9 / E8b`) & Hậu xử lý

Dù E6 đạt `86.39% / 69.98%`, phân tích lỗi phơi bày hai nút thắt thuần về **dữ liệu**: (1) xe không gán nhãn trong `ignored_regions` gây xung đột gradient nền giả, và (2) mất cân bằng cực đoan ở `others` (`0.61%`) & `night van` (`1,091` GT train). Nhóm thực hiện trọn bộ **ma trận đối chứng `2×2`** trên cùng hoàn toàn `yolo26s.pt` và siêu tham số `MuSGD` của E6.

#### Bước 4A (E8a): Tô che Vùng Bỏ qua (*Ignore-Region Masking*) — `E8-yolo26s-full-optimizer-musgd-masked`
* **Cơ chế (`detector.ipynb`, Cell 8)**: Trên tập Train gốc (`detection`), đọc `ignored_regions.csv`, tô hình chữ nhật đặc màu xám trung tính **`(114, 114, 114)`** lên tất cả `11,953` ảnh train thuộc chuỗi có vùng ignore (`912.78 it/s`, ~13 giây; `4` chuỗi không có ignore symlink trực tiếp) để tạo `detection_v1.2_masked`. **Không tô che tập Validation và Test** nhằm phản ánh đúng ảnh camera thực tế và tránh rò rỉ metadata test.
* **Tác động đo được (E8a vs E6) & Kiểm chứng giải mã nghịch lý `val/cls_loss` (`diagnostics_stage0.json`)**:
  * Tô che vùng ignore nâng **`Recall@0.7` từ `80.48% → 81.96%` (+1.48%)**, đẩy `car AP@0.5` lên `95.98%` (+0.50%), `bus AP@0.5` lên `96.43%` (+0.45%), và độ đo phụ `vehicle_AP@0.7` lên **`89.51%`** (+0.55%).
  * Giải thích vì sao `val/cls_loss` trong log Ultralytics tăng `0.562 → 1.139` (`mAP50` nội bộ giảm `86.76% → 81.76%`) và vì sao **Ignore Ablation** kiểm chứng đúng hiện tượng:

| Mô hình | Chế độ lọc Ignore khi chấm Val | **`mAP@0.5`** | **`mAP@0.5:0.95`** | **`Precision`** | **`car Precision`** | **`Recall`** | Phụ: `AP@0.7` / `vehicle_AP@0.7` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **E6 (Không Mask)** | `post_match` (Chuẩn UA-DETRAC) | `86.39%` | `69.98%` | **`86.98%`** | **`87.76%`** | `80.48%` | `80.32% / 88.96%` |
| **E6 (Không Mask)** | `none` (Tắt lọc Ignore) | `85.63%` (-0.76%) | `69.43%` (-0.55%) | `81.25%` (-5.73%) | `81.63%` (-6.13%) | `80.48%` | `79.79% / 87.88%` |
| **E8a (Có Mask)** | `post_match` (Chuẩn UA-DETRAC) | `84.78%` | `68.75%` | `84.21%` | `81.26%` | **`81.96%`** | `79.25%` / **`89.51%`** |
| **E8a (Có Mask)** | `none` (Tắt lọc Ignore) | `80.45%` (**-4.33%**) | `65.73%` (**-3.02%**) | **`58.14%`** (**-26.07%**) | **`37.32%`** (**-43.94%**) | **`81.96%`** | `75.91% / 83.10%` |
| **E8b (Mask + RFS)** | `post_match` (Chuẩn UA-DETRAC) | **`87.32%`** | **`70.14%`** | `80.18%` | `81.58%` | **`83.74%`** | **`80.98%` / `89.46%`** |
| **E8b (Mask + RFS)** | `none` (Tắt lọc Ignore) | `81.36%` (**-5.96%**) | `65.82%` (**-4.32%**) | **`54.47%`** (**-25.71%**) | **`39.72%`** (**-41.86%**) | **`83.74%`** | `76.32% / 81.83%` |

  * *Ý nghĩa*: Không mask (`E6`), mô hình bị ép học xe trong vùng ignore là nền (`Background`) nên kẹt `Recall` ở `80.48%`. Khi mask (`E8a/E8b`), mô hình nhận diện mọi xe thật trên ảnh (Recall lên `81.96%–83.74%`); nhưng khi tắt lọc ignore (`none` hoặc vòng val nội bộ Ultralytics), hàng loạt xe thật trong vùng ignore bị chấm oan thành FP (`car Precision` tụt còn `37.32%–39.72%`), kéo `mAP@0.5` giả xuống `80.45%–81.36%`.
* **Tác dụng phụ của E8a**: Lượng dự đoán tăng làm lớp đa số lấn lớp hiếm: `others AP@0.5` tụt `65.99% → 59.72%` (`AP@0.5:0.95` tụt `52.32% → 47.54%`), kéo `mAP@0.5` chung từ `86.39% → 84.78%` (`mAP@0.5:0.95`: `69.98% → 68.75%`).

#### Bước 4B (E9 vs E8b): Thí nghiệm Đối chứng `2×2` (**Masking × Targeted RFS**)
Để kiểm chứng liệu **Targeted RFS** (`others_repeat = 3`, `night_van_repeat = 2`, `max_repeat = 3`, `seed = 42`) có thể đứng độc lập mà không cần Masking hay không, nhóm chạy đối chứng **`E9-yolo26s-full-optimizer-musgd-raw-rfs`** (áp dụng đúng `train_rfs.txt` lên tập ảnh gốc chưa tô che `detection/data_rfs.yaml`, giữ nguyên toàn bộ tham số `MuSGD` của E6/E8b):

| Mã | Tô che (`Mask`) | Lấy mẫu lặp (`RFS`) | Peak / Stop Ep (Time) | **`mAP@0.5`** | **`mAP@0.5:0.95`** | **`P / R`** | `others` (`AP@0.5 / 50-95`) | By-weather `mAP@0.5` (`n / r / s`) | By-weather `mAP@0.5:0.95` (`n / r / s`) | Phụ: `AP@0.7` / `veh` | Nhận định tương tác `Mask × RFS` |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **E6** | Không | Không | `16 / 26` (`175.5m`) | `86.39%` | `69.98%` | `86.98 / 80.48` | `65.99 / 52.32%` | `71.90 / 86.87 / 94.35` | `55.16 / 71.77 / 77.82` | `80.32% / 88.96%` | Mốc chuẩn MuSGD thô. |
| **E8a** | **Có** | Không | `12 / 22` (`149.9m`) | `84.78%` | `68.75%` | `84.21 / 81.96` | `59.72 / 47.54%` | `69.99 / 85.83 / 93.66` | `53.05 / 71.48 / 76.99` | `79.25% / 89.51%` | Tăng Recall (`+1.48%`), nhưng hụt `others`. |
| **E9** | Không | **Có** | `22 / 32` (`239.3m`) | `84.48%` | `68.73%` | `86.71 / 79.83` | `58.97 / 47.50%` | `72.27 / 87.48 / 92.88` | `55.64 / 72.23 / 77.01` | `78.46% / 89.20%` | **Khuếch đại nhiễu vùng ignore gấp 3×** → kéo 32 ep, tụt cả `mAP@0.5` & `Recall`. |
| **E8b** | **Có** | **Có** | **`4 / 14`** (**`105.3m`**) | **`87.32%`** | **`70.14%`** | `80.18` / **`83.74`** | **`71.32 / 54.49%`** | **`78.05`** / `84.92 / 92.22` | **`59.51`** / `70.25 / 75.48` | **`80.98%` / `89.46%`** | **Hiệu ứng cộng hưởng**: nhanh hơn 2.27× & lập đỉnh nhánh `26s`! |

* **Giải mã `E9 (Raw + RFS)` thua cả `E6` lẫn `E8a`**: Khung hình chứa `others` và `night van` có mật độ xe dày và chứa **nhiều xe không gán nhãn trong `ignored_regions`**. Lặp lại các frame đó `2×–3×` mà **không mask** khiến `E9` khuếch đại `2×–3×` gradient nền giả (`rainy car` tụt từ `96.49% / 73.97%` ở E8b xuống `94.71% / 70.17%` ở E9; `others AP@0.5` tụt còn `58.97%`), làm mô hình hội tụ chậm tới Epoch `22/32` (`239.3 phút`). Khi **Masking làm sạch nền trước rồi mới RFS (`E8b`)**, cả `mAP@0.5` (`87.32%`), `mAP@0.5:0.95` (`70.14%`), `Recall` (`83.74%`) lẫn `night mAP@0.5` (`78.05%`) đều đạt đỉnh nhanh chỉ trong **`4/14` epochs (`105.3 phút`)**.

#### Hiệu năng chi tiết 12 lát cắt (`Weather × 4 Classes`) của `E8b (yolo26s Masked + RFS, best.pt, nms=True)`

| Phạm vi | Lớp | GT Val | **`AP@0.5`** | **`AP@0.5:0.95`** | **`Precision`** | **`Recall`** | Biến động chính (vs E8a / vs E6) | Phụ: `AP@0.7` / `veh` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- | :---: |
| **Overall** | **All (Macro)** | **124,562** | **87.32%** | **70.14%** | 80.18% | **83.74%** | **+2.54% `mAP@0.5`** vs E8a \| **+3.26% R** vs E6 | `80.98% / 89.46%` |
| Overall | `car` | 101,223 | 95.82% | **72.93%** | 81.58% | **92.32%** | Bảo toàn Recall `car > 92%` nhờ masking | `88.85%` |
| Overall | `bus` | 11,498 | **96.74%** | **82.47%** | 90.79% | **95.76%** | Ổn định cao trên mọi thời tiết | `90.40%` |
| Overall | `van` | 11,016 | 85.41% | 70.66% | 84.75% | 84.56% | Giữ nền tốt dù RFS kéo mạnh nhóm hiếm | `79.85%` |
| Overall | **`others`** | 825 | **71.32%** | **54.49%** | 63.61% | **62.30%** | **+11.60% `AP@0.5`** vs E8a \| **+19.46%** vs E7 | `64.82%` |
| **Night** | **All** | 27,845 | **78.05%** | **59.51%** | 70.97% | **74.41%** | **+8.06% `mAP@0.5`** & **+6.46% `mAP50-95`** vs E8a | `71.96% / 89.41%` |
| Night | `car / bus` | 22,875 / 3,869 | 97.47 / 95.99% | 70.19 / 81.58% | 82.86 / 89.48% | 90.99 / 94.52% | Cân bằng tốt trong đêm | `89.11 / 89.65%` |
| Night | **`van / others`** | 528 / 573 | 37.79 / **80.94%** | 27.27 / **59.01%** | 41.52 / 70.02% | 47.73 / 64.40% | RFS kéo mạnh `night others` lên `80.94% AP@0.5` | `38.84 / 70.26%` |
| **Rainy** | **All** | 61,560 | 84.92% | 70.25% | 79.85% | 82.66% | Giữ `mAP@0.5:0.95 > 70%` dưới mưa | `81.31% / 90.16%` |
| Rainy | `car / bus` | 49,799 / 3,819 | 96.49 / 94.86% | 73.97 / 81.68% | 88.20 / 87.53% | 91.52 / 92.98% | Ổn định & chính xác cao dưới mưa | `89.47 / 90.78%` |
| Rainy | `van / others` | 7,690 / 252 | 89.74 / 58.57% | 74.84 / 50.50% | 89.18 / 54.51% | 88.61 / 57.54% | `rainy van` đạt `89.74% AP@0.5` | `87.96 / 57.01%` |
| **Sunny** | **All** | 35,157 | **92.22%** | **75.48%** | 83.03% | **91.65%** | `sunny others` = `0 GT` (bỏ qua khỏi macro) | `85.66% / 89.15%` |
| Sunny | `car / bus / van` | 28,549 / 3,810 / 2,798 | 95.79 / 99.49 / 81.38% | 74.83 / 84.94 / 66.67% | 71.65 / 95.46 / 81.99% | 94.78 / 99.79 / 80.38% | Recall `bus` `99.79%`, `car` `94.78%` | `88.52 / 90.85 / 77.61%` |

#### Bước 4C: Checkpoint Sweep, Model Soup, NMS Ablation & Post-Dedup Ablation (trên E8b)

Từ các checkpoint (`epoch0.pt`, `epoch5.pt`, `best.pt`, `last.pt`) và trộn trọng số *Intra-run Model Soup* (`soup_top3_best_epoch5_epoch0.pt`), nhóm quét trực tiếp ứng viên cùng đối chiếu `nms=True` vs `nms=False` trên `15,274` ảnh Val (`detector.ipynb`, Cell 17 & Cell 21):

| Checkpoint | NMS | **`mAP@0.5`** | **`mAP@0.5:0.95`** | **`Precision`** | **`Recall`** | `AP@0.5` (`car / bus / van / oth`) | Tốc độ Val (15,274 ảnh) | Phụ: `AP@0.7` / `veh` | Quyết định |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`best.pt` (Ep 4)** | **`True`** | **`87.32%`** | **`70.14%`** | 80.18% | **`83.74%`** | `95.82 / 96.74 / 85.41 / 71.32` | `2m19s` (`~110 FPS`) | **`80.98% / 89.46%`** | **CHỌN** |
| `epoch5.pt` | `True` | `86.41%` | `68.99%` | 82.67% | 82.15% | *(AP@0.7: `88.51/89.86/83.56/61.10`)* | `2m17s` | `80.76% / 89.17%` | Hạng 2 |
| `soup_top3_best_epoch5_epoch0.pt` | `True` | `84.84%` | `68.47%` | **85.24%** | 79.83% | *(AP@0.7: `88.61/90.57/77.25/58.74`)* | `2m18s` | `78.79% / 89.25%` | Loại (nhiễm ep 0) |
| `best.pt` (Ep 4) | **`False`** | `85.13%` | `68.24%` | 81.90% | **77.83%** | *(AP@0.7: `88.11/90.40/82.93/54.95`)* | **`2m06s` (`~121 FPS`)** | `79.10% / 88.73%` | Loại (`-5.91% R`, `-2.19% mAP50`) |
| `last.pt` (Ep 14) | `True` | `83.39%` | `67.80%` | 79.46% | 81.41% | `96.00 / 96.31 / 87.19 / 54.07` | `2m19s` | `78.64% / 89.59%` | Loại (`-3.93% mAP50`) |
| `soup_top3` | `False` | `80.17%` | `65.09%` | 85.10% | 69.23% | *(AP@0.7: `88.22/90.64/76.02/46.08`)* | `2m06s` | `75.24% / 88.57%` | Loại |
| `epoch0.pt` | `True` | `71.24%` | `57.04%` | 75.07% | 65.57% | *(AP@0.7: `85.47/90.41/65.26/26.41`)* | `2m21s` | `66.89% / 88.68%` | Checkpoint thô |

Thí nghiệm **Cross-Class Post-Dedup Ablation** (trên dự đoán đã lưu ở E6, E7, E8a, E8b) khẳng định việc khử trùng lặp đa lớp bằng `agnostic_nms@0.70` giúp sạch đầu vào Tracking (`1-class`) nhưng làm hụt điểm chấm 4 lớp:

| Thử nghiệm | Chiến lược Post-Dedup | **`mAP@0.5`** | **`mAP@0.5:0.95`** | **`Precision`** | **`Recall`** | `rainy AP@0.7` / `night van` | Phụ: `AP@0.7` / `veh` |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **E6** | `raw (none)` | **`86.39%`** | **`69.98%`** | 86.98% | **`80.48%`** | `81.47%` / `34.15%` | `80.32% / 88.96%` |
| **E6** | `agnostic_nms@0.70` / `soft_nms@0.65` | `82.67 / 84.44%` | `67.28 / 68.58%` | `89.14 / 89.25%` | `79.34 / 79.24%` | `78.78 / 79.17%` \| `31.09 / 33.04%` | `78.04 / 78.90%` \| `88.96 / 88.98%` |
| **E7** | `raw (none)` | **`81.37%`** | **`64.64%`** | 83.29% | **`76.16%`** | `78.30%` / `31.71%` | `75.86% / 88.48%` |
| **E7** | `agnostic_nms@0.70` / `soft_nms@0.65` | `78.95 / 80.54%` | `62.78 / 63.99%` | `86.24 / 86.53%` | `74.43 / 74.21%` | `72.58 / 75.69%` \| `29.31 / 31.91%` | `74.32 / 75.36%` \| `88.48 / 88.47%` |
| **E8a** | `raw (none)` | **`84.78%`** | **`68.75%`** | 84.21% | **`81.96%`** | `81.84%` / `24.16%` | `79.25% / 89.51%` |
| **E8a** | `agnostic_nms@0.70` / `soft_nms@0.65` | `81.88 / 83.56%` | `66.59 / 67.85%` | `86.01 / 86.42%` | `80.14 / 79.94%` | `78.94 / 81.46%` \| `17.67 / 23.63%` | `78.47 / 78.63%` \| `89.51 / 89.48%` |
| **E8b** | **`raw (none)`** | **`87.32%`** | **`70.14%`** | 80.18% | **`83.74%`** | `81.31%` / `38.84%` | **`80.98% / 89.46%`** |
| **E8b** | `agnostic_nms@0.70` | `82.91%` (-4.41%) | `66.90%` (-3.24%) | `83.06%` | `80.66%` | `78.47%` / `31.37%` | `77.25%` / `89.46%` (bất biến) |
| **E8b** | `soft_nms_cross_cls@0.65` | `85.64%` (-1.68%) | `69.03%` (-1.11%) | `83.53%` | `80.25%` | `80.78%` / `37.21%` | `79.80% / 89.42%` |

---

### 2.5. Giai đoạn 5 (MÔ HÌNH CHỐT CUỐI CÙNG) — Nâng cấp `yolo26l` + `batch=12` + Tắt `mixup=0.0` (`E10-yolo26l-full-masked-rfs`)

Sau khi thuần hóa bài toán tối ưu & dữ liệu qua chuỗi `E6–E9`, rào cản chính ở `E8b` (`yolo26s`) là trần dung lượng phân loại lớp hiếm `others` (`71.32% AP@0.5`, `54.49% AP@0.5:0.95`) và hiện tượng `mixup=0.05` làm nhòe nhẹ biên xe nhỏ. Ở **E10**, nhóm giữ nguyên bộ dữ liệu `detection_v1.2_masked/data_rfs.yaml`, bộ tối ưu `MuSGD` (`lr0=0.0004`, `cos_lr=True`) cùng bộ augmentation mặc định YOLO (`hsv_h=0.015`, `hsv_s=0.7`, `hsv_v=0.4`, `translate=0.1`, `fliplr=0.5`, `mosaic=1.0`) và `scale=0.9`, thực hiện **3 thay đổi có hiệu lực trực tiếp so với `E8b`**:
1. **Nâng xương sống lên `yolo26l.pt` (`50.54 MB`)** thay thế `yolo26s.pt` (`19.39 MB`) trên nền tối ưu `MuSGD` ổn định (tránh hẳn cái bẫy `auto` của E5).
2. **Hạ `batch = 12`** (thay vì `16`) để vừa VRAM ở `imgsz = 960` và tăng `1.33×` số bước cập nhật mỗi epoch.
3. **Tắt `mixup = 0.0`** (so với `0.05` ở E6–E9) để loại bỏ nhiễu trộn ảnh làm mờ ranh giới hộp và đặc trưng xe hiếm/nhỏ *(kèm truyền tường minh `erasing=0.0` như khóa an toàn, dù như đã giải thích ở Mục 1.4 thì `erasing` vốn không chạy ở `task: detect`)*.

* **Diễn biến huấn luyện (`results.csv`)**: Không bị sập sớm như E5! Mô hình tăng đều qua giai đoạn warmup (`ep=1: mAP50-95 50.62%` → `ep=2: 65.67%` → `ep=3: 68.90%` → `ep=4: 71.37%`), chạm **đỉnh tại Epoch 6** (`mAP50 = 86.71%`, `mAP50-95 = 71.53%`, `val/box_loss = 0.92784`), và dừng theo `patience = 10` ở **Epoch 16** (`253.3 phút`).

#### Hiệu năng chi tiết của `E10 (best.pt, nms=True)` trên 12 lát cắt Validation (`15,274` ảnh, `124,562` GT)

| Phạm vi | Lớp | GT Val | **`AP@0.5`** | **`AP@0.5:0.95`** | **`Precision`** | **`Recall`** | Biến động chính vs `E8b (26s)` / vs `E5 (26l auto)` | Phụ: `AP@0.7` / `veh` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- | :---: |
| **Overall** | **All (Macro)** | **124,562** | **`91.64%`** | **`74.18%`** | **`81.88%`** | **`90.10%`** | **+4.32% `mAP@0.5`**, **+4.04% `mAP50-95`**, **+6.36% `R`** vs E8b | `84.96% / 89.54%` |
| Overall | `car` | 101,223 | **96.53%** | 72.80% | **82.82%** | 92.12% | Precision `car` nhỉnh hơn E8b (`+1.24%`), AP@0.5 đạt `96.53%` | `88.75%` |
| Overall | `bus` | 11,498 | **97.34%** | **83.29%** | **92.97%** | **96.24%** | Cân bằng xuất sắc cả Precision & Recall | `90.51%` |
| Overall | `van` | 11,016 | **89.75%** | **75.30%** | **85.01%** | **89.24%** | **+4.34% `AP@0.5`**, **+4.64% `AP@0.5:0.95`**, **+4.68% `R`** vs E8b | `81.37%` |
| Overall | **`others`** | 825 | **82.95%** | **65.32%** | **66.70%** | **82.79%** | **+11.63% `AP@0.5`**, **+10.83% `AP50-95`**, **+20.49% `R`** vs E8b! | `79.22%` |
| **Night** | **All** | 27,845 | **80.67%** | **61.73%** | **75.15%** | **80.56%** | **+2.62% `mAP@0.5`**, **+2.22% `mAP50-95`**, **+6.15% `R`** vs E8b | `76.08% / 89.42%` |
| Night | `car / bus` | 22,875 / 3,869 | 97.29 / 96.87% | 69.22 / 82.46% | 83.09 / 90.02% | 91.83 / **97.18%** | Recall `bus` đêm đạt `97.18%` | `88.84 / 90.02%` |
| Night | **`van / others`** | 528 / 573 | 33.72 / **94.82%** | 23.59 / **71.66%** | 41.46 / **86.02%** | 40.91 / **92.32%** | **`night others AP@0.5` vọt +13.88%** lên **`94.82%`** (`+12.65% AP50-95`) | `36.42 / 89.03%` |
| **Rainy** | **All** | 61,560 | **86.66%** | **72.30%** | **81.27%** | **84.07%** | **+1.74% `mAP@0.5`** & **+2.05% `mAP50-95`** vs E8b | `82.80% / 90.03%` |
| Rainy | `car / bus` | 49,799 / 3,819 | 96.81 / 96.08% | 73.54 / 80.83% | 88.74 / **93.02%** | 90.17 / 92.12% | Precision `bus` mưa lên `93.02%` | `89.21 / 90.58%` |
| Rainy | `van / others` | 7,690 / 252 | **93.10** / 60.63% | **80.71** / 54.13% | 89.08 / 54.23% | **92.86** / 61.11% | **`rainy van` đạt `93.10% AP@0.5 / 80.71% AP50-95`** | `90.21 / 61.19%` |
| **Sunny** | **All** | 35,157 | **95.28%** | **78.11%** | **84.09%** | **94.53%** | **+3.06% `mAP@0.5`** & **+2.63% `mAP50-95`** vs E8b | `86.94% / 89.76%` |
| Sunny | `car / bus / van` | 28,549 / 3,810 / 2,798 | 96.48 / 98.89 / **90.48%** | 75.55 / 86.36 / **72.41%** | 74.49 / 96.04 / 81.73% | 95.76 / 99.42 / **88.42%** | `sunny van AP@0.5` tăng **+9.10%** (`81.38→90.48%`) | `89.05 / 90.86 / 80.92%` |

#### Kiểm chứng Độ tổng quát hóa trên Tập Official Test (`test_metrics_new.json` — `40` chuỗi, `56,167` frames, `675,774` GT)

Sau khi chốt `E10 (best.pt, nms=True)` trên Validation, nhóm đánh giá 1 lần trên toàn bộ `40` chuỗi Official Test (nơi xuất hiện `cloudy` chiếm `31.0%` và lượng mẫu `others` gấp `20.5×` Validation):

| Phạm vi | Lớp | GT Test | **`AP@0.5`** | **`AP@0.5:0.95`** | **`Precision`** | **`Recall`** | So sánh với Validation & Nhận định Tổng quát hóa | Phụ: `AP@0.7` / `veh` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- | :---: |
| **Test Overall** | **All (Macro)** | **675,774** | **84.18%** | **65.98%** | **80.90%** | **83.19%** | **`Precision` chỉ hụt `-0.98%`** (81.88→80.90%); `mAP@0.5` giữ `84.18%` trên 40 camera mới | `79.96% / 89.07%` |
| Overall | `car` | 548,555 | 94.23% | 71.59% | **88.72%** | 89.87% | `Precision` cao hơn Val (`88.72%` vs `82.82%`), `AP50-95` chỉ hụt `-1.21%` | **89.05%** |
| Overall | `bus` | 71,785 | 94.86% | 75.19% | 81.97% | 92.31% | Recall cao `92.31%`; `AP50-95` giảm chủ yếu ở chuỗi `cloudy` mới | `87.35%` |
| Overall | `van` | 38,519 | 74.13% | 58.72% | 67.67% | 79.72% | Chịu ảnh hưởng domain shift nặng ở tập `rainy` Test | `72.68%` |
| Overall | `others` | 16,915 | **73.52%** | **58.41%** | **85.25%** | 70.87% | Vượt cả kết quả Val của E8b (`71.32% / 54.49%`) dù `others` nhiều gấp 20.5×! | `70.76%` |
| **Cloudy** *(mới)* | **All** | 209,369 | **85.94%** | **67.16%** | 76.00% | **85.20%** | Val có `0` chuỗi `cloudy`, nhưng vẫn đạt `85.94% mAP50` (`car 97.17`, `bus 86.44`, `van 85.18`, `oth 74.96`) | `78.93% / 88.79%` |
| **Night** | **All** | 167,195 | **81.77%** | **63.06%** | **76.50%** | **81.66%** | **Thắng cả Val `night` trên mọi độ đo chính**: `mAP50 81.77%` vs `80.67%`, `mAP50-95 63.06%` vs `61.73%` (`van AP50 = 59.35%`) | `76.43% / 90.13%` |
| **Rainy** | **All** | 218,429 | **80.98%** | **63.77%** | 81.13% | 80.30% | **Domain shift lớn nhất**: `car AP50 = 90.39%`, `van = 64.13%`, `bus = 98.48%`, **`others = 70.91%`** | `75.88% / 82.93%` |
| **Sunny** | **All** | 80,781 | **93.93%** | **75.85%** | **85.72%** | 93.46% | Sát ngưỡng Val (`93.93%` vs `95.28%`, `P` tăng lên `85.72%`, `van AP50 = 87.92%`, `others = 0 GT`) | `88.59% / 89.65%` |

---

## 3. Phân tích Lỗi Chuyên sâu (Error Analysis)

Phân tích dưới đây tổng hợp trực tiếp từ các tệp chẩn đoán chi tiết (`diagnostics_stage0.json`, `cross_class_matches.json`, `sunny_van_iou_breakdown.json`, `sunny_van_fp.csv` tại `eval_conf=0.25`, `IoU=0.70`) qua chuỗi **E4 → E6 → E7 → E8a → E8b**, kèm đánh giá bước cải thiện ở **E10**.

### 3.1. Phân rã Lỗi Phân loại (`van` & `others` GT) theo Điều kiện Thời tiết (Chuỗi E4–E8b)

| Điều kiện & GT | Chỉ số thành phần | E4 (`26s auto`) | E6 (`MuSGD`) | E7 (`AdamW`) | E8a (`Masked`) | **E8b (`Masked+RFS`)** | Chẩn đoán nguyên nhân gốc |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **`night` `van_gt`** (`528`) | Đúng `van` / **`→ bus`** / `→ car` / `missed` | `32.4 / 38.3 / 16.5 / 12.9%` | `32.0 / 47.7 / 9.3 / 11.0%` | `30.1 / 49.6 / 10.8 / 9.5%` | `34.1 / 37.9 / 20.5 / 7.6%` | **`37.7 / 41.3 / 13.4 / 7.6%`** | **Lỗi #1 là nhầm sang `bus` (~41.3%)** do thiếu sáng làm mờ chi tiết; `missed` giảm còn **`7.6%`** → detector thấy đủ xe. |
| **`night` `others_gt`** (`573`) | **Đúng `others`** / `→ van` / `→ car` / **`missed`** | `44.9 / 7.7 / 13.4 / 32.6%` | `50.1 / 4.9 / 15.0 / 29.8%` | `41.7 / 12.7 / 7.7 / 36.8%` | `41.2 / 29.5 / 4.2 / 25.1%` | **`60.7 / 15.9 / 5.8 / 16.8%`** | RFS nâng nhận diện đúng từ `41.2% → 60.7%` và cắt giảm gần một nửa tỷ lệ bỏ sót (`32.6% → 16.8%`). |
| **`rainy` `van_gt`** (`7,690`) | Đúng `van` / `→ car` / `missed` | `71.0 / 15.7 / 13.2%` | **`75.5 / 8.6 / 15.9%`** | `58.5 / 22.6 / 18.7%` | `72.9 / 10.7 / 16.4%` | `69.1 / 14.4 / 16.3%` | Ánh phản chiếu mặt đường mưa & nhòe làm nhập nhằng biên hình thái `van ↔ car`. |
| **`rainy` `others_gt`** (`252`) | **Đúng `others`** / `→ van` / `→ car` / `missed` | `36.9 / 13.5 / 22.2 / 9.5%` | `51.2 / 23.0 / 14.3 / 7.5%` | `31.7 / 27.0 / 11.9 / 24.6%` | `45.6 / 32.9 / 7.5 / 7.5%` | **`52.0 / 23.8 / 14.3 / 7.5%`** | `E8b` đạt đỉnh nhận diện `others` trong mưa ở nhánh `26s` (`52.0%`), `missed` thấp nhất (`7.5%`). |
| **`sunny` `van_gt`** (`2,798`) | Đúng `van` / `→ car` / `missed` | `83.5 / 6.2 / 10.0%` | `82.3 / 8.9 / 8.9%` | `77.9 / 11.2 / 10.3%` | `75.4 / 15.7 / 8.9%` | `69.8 / 20.5 / 9.5%` | RFS giúp Recall chung tăng, nhưng kéo ranh giới `car/van` ở `26s` hơi bảo thủ; `van_pred` đúng vẫn đạt `81.4%`. |

### 3.2. Phân tách Lỗi Định vị (Localization) vs Phân loại (Classification) qua IoU Sweep (`0.7 → 0.5 → 0.3`)

Quét ngưỡng IoU trên lát cắt `sunny van` (`2,798 GT`) chứng minh lỗi chủ yếu đến từ phân loại `van ↔ car` chứ không phải lệch hộp định vị:

| Thử nghiệm | `van_pred` (Tổng) | `IoU = 0.70` (`GT→van / GT→car / missed`) | `IoU = 0.50` (`GT→van / GT→car / missed`) | `IoU = 0.30` (`GT→van / GT→car / missed`) | Tỷ lệ FP theo chuỗi `sunny` (`pred_no_match`) |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **E6 (`MuSGD`)** | 2,959 | `82.3 / 8.9 / 8.9%` | `82.7 / 9.1 / 8.2%` | `82.7 / 9.1 / 8.2%` | `MVI_20052`: 182 \| `20051`: 90 \| `20061`: 90 \| `20012`: 36 |
| **E7 (`AdamW`)** | 2,608 | `77.9 / 11.2 / 10.3%` | `78.1 / 11.8 / 9.5%` | `78.1 / 11.8 / 9.5%` | `MVI_20052`: 119 \| `20012`: 26 \| `20051`: 23 \| `20061`: 11 |
| **E8a (`Masked`)** | 2,650 | `75.4 / 15.7 / 8.9%` | `75.5 / 16.0 / 8.5%` | `75.5 / 16.0 / 8.5%` | `MVI_20052`: 107 \| `20061`: 73 \| `20012`: 49 \| `20051`: 34 |
| **E8b (`Masked+RFS`)** | **2,640** | **`69.8 / 20.5 / 9.5%`** | **`70.1 / 21.4 / 8.4%`** | **`70.2 / 21.6 / 7.9%`** | `MVI_20052`: 144 \| `20061`: 92 \| `20012`: 75 *(+ `20051`: 91)* |

* **Kết luận chẩn đoán**: Trên **E8b**, khi nới ngưỡng hộp từ `IoU=0.7` xuống `0.5` và `0.3`, `van_gt → van` chỉ nhích **`69.8% → 70.1% → 70.2%` (+0.4%)**, `missed` chỉ hạ `9.5% → 7.9%`. Điều này khẳng định **box regression của YOLO26 ở `imgsz=960` đã rất chính xác**; phần hụt điểm nằm ở **nhập nhằng phân loại `van ↔ car` (`20.5%`)**.

### 3.3. Trùng lặp Dự đoán Đa lớp (`cross_class_matches`) trên GT `van`

Khi bật `nms=True` (Ultralytics chạy per-class NMS), một chiếc MPV/tải nhẹ có thể nhận đồng thời 2 box chồng lấn (`car + van` hoặc `bus + van`):

| Thử nghiệm | `night` (`multi_class` / Tổ hợp chính) | `rainy` (`multi_class` / Tổ hợp chính) | `sunny` (`multi_class` / Tổ hợp chính) | Ý nghĩa |
| :--- | :--- | :--- | :--- | :--- |
| **E6 (`MuSGD`)** | `16.1%` (`47 car+van`, `38 bus+van`) | **`5.0%`** (`384 car+van`) | `4.2%` (`116 car+van`, `1 others+van`) | Hội tụ sắc nét, rất ít box kép. |
| **E7 (`AdamW`)** | `7.6%` (`28 car+van`, `12 bus+van`) | **`23.3%`** (**`1,787 car+van`**, `5 o+v`, `2 c+o`) | `4.0%` (`81 car+van`, `30 others+van`, `1 b+v`) | AdamW do dự nghiêm trọng giữa `car` và `van` trong mưa. |
| **E8a (`Masked`)** | `22.5%` (`82 bus+van`, `37 car+van`) | `9.0%` (`695 car+van`) | `9.4%` (`262 car+van`) | Giảm nền giả giúp Recall lên cao, kéo theo một phần trùng lớp. |
| **E8b (`Masked+RFS`)** | `25.8%` (`69 bus+van`, `67 car+van`) | `11.0%` (`824 car+van`, `11 b+v`, `7 o+v`, `1 c+o+v`) | `16.5%` (`455 car+van`, `7 b+v`, `1 o+v`) | Đánh đổi có kiểm soát: tăng nhạy 4-class, **triệt tiêu 100% khi xuất sang Tracking nhờ `class_agnostic_nms=True`**. |

### 3.4. Đánh giá Tác động của `E10` (`yolo26l` + `batch=12` + `mixup=0.0`) lên Các Điểm nghẽn Lỗi

Đối chiếu số liệu Validation & Test của `E10` cho thấy nút thắt phân loại ở nhánh nhẹ `yolo26s` (`E8b`) đã được tháo gỡ rõ rệt:
1. **Giải phóng nút thắt `others`**: Trên Validation, `others AP@0.5` vọt từ **`71.32% → 82.95%` (+11.63%)**, `AP@0.5:0.95` vọt từ **`54.49% → 65.32%` (+10.83%)** và `Recall` tăng từ **`62.30% → 82.79%` (+20.49%)**; riêng `night others` đạt **`94.82% AP@0.5`** (`AP@0.5:0.95 = 71.66%`, Recall `92.32%`). Trên Test (`16,915` GT), `others` vẫn giữ vững `AP@0.5 = 73.52%`, `AP@0.5:0.95 = 58.41%`, `Precision = 85.25%`.
2. **Hồi phục ranh giới `van` ban ngày & trong mưa trên Validation**: Ở `E8b` (`26s`), `sunny van AP@0.5` hơi sụt xuống `81.38%` (`AP@0.5:0.95 = 66.67%`). Lên **E10**, `sunny van` bật mạnh lên **`90.48% AP@0.5 / 72.41% AP@0.5:0.95`** (Recall `88.42%`), và `rainy van` đạt đỉnh **`93.10% AP@0.5 / 80.71% AP@0.5:0.95`** (Recall `92.86%`).
3. **Hai điểm nghẽn tồn tại còn lại ở E10**: (i) `night van` trên Val đạt `33.72% AP@0.5 / 23.59% AP@0.5:0.95` (lên Test 3,010 GT đạt khá hơn ở `59.35% / 48.72%`, Recall `77.28%` nhưng Precision còn thấp `43.44%` do nhầm `bus`); (ii) lát cắt `rainy` trên Official Test (`218,429` GT) có hiện tượng dịch chuyển domain lớn nhất (`80.98% mAP@0.5 / 63.77% mAP@0.5:0.95`, `van AP@0.5 = 64.13%`).

---

## 4. Bộ Câu Hỏi Phản Biện & Luận Giải Từng Tham Số ("Câu Hỏi Xoáy — Mọi Tham Số Đều Có Lý Do")

### Q1. Tại sao dùng **YOLO26** mà không dùng các phiên bản YOLO cũ hơn (`YOLOv5`, `YOLOv8`, `YOLOv10`, `YOLOv11`) hay các mô hình 2 giai đoạn (`Faster R-CNN`)?

* **Trả lời cốt lõi**: Bài toán giám sát giao thông `25 FPS` theo kiến trúc *tracking-by-detection* đòi hỏi detector một giai đoạn có tốc độ cao, định vị sắc nét qua mọi ngưỡng IoU (`mAP@0.5:0.95`), bắt tốt **xe nhỏ ở xa**, và cho phép kiểm chứng trực tiếp `nms=True` vs `nms=False` trên cùng trọng số. YOLO26 giải quyết đồng bộ cả 4 yêu cầu:
  1. **Hồi quy box DFL-free (`l1_loss`)**: Bỏ Distribution Focal Loss nặng nề giúp head nhẹ, xuất FP16 mượt và bám sát viền xe (Mục 3.2 chứng minh định vị rất chặt).
  2. **Dual-Head (`nms=False` vs `nms=True`)**: Cho phép kiểm chứng công bằng hai chế độ trên cùng một checkpoint `best.pt`.
  3. **Hỗ trợ nguyên bản `MuSGD`**: Kết hợp trực giao hóa ma trận của *Muon* với *SGD* giúp `yolo26s` nhảy vọt **+5.02% `mAP@0.5` / +5.34% `mAP@0.5:0.95`** so với `AdamW` (E6 vs E7), và mở đường cho `yolo26l` (E10) đạt **`91.64% mAP@0.5 / 74.18% mAP@0.5:0.95`**.
  4. **ProgLoss + STAL (*Small-Target-Aware Label Assignment*)**: Cải thiện khả năng gán nhãn cho xe kích thước nhỏ ở phần xa khung hình UA-DETRAC.

### Q2. Tại sao `yolo26l` thất bại trước `yolo26s` ở Giai đoạn 2–4 (E5 thua E6), nhưng cuối cùng nhóm lại chốt **`E10 (yolo26l)`** thay vì **`E8b (yolo26s)`**?

* **Trả lời cốt lõi**: Dữ liệu đối chứng tách bạch hoàn toàn lỗi tối ưu khỏi năng lực kiến trúc:
  1. **E5 (`yolo26l`) chỉ sập vì `optimizer=auto` (peak LR `0.0288`), không phải vì `yolo26l` kém hơn**: Ngay khi chạy lại trên thước đo chuẩn hóa `val_metrics_new.json`, chỉ riêng trọng số Epoch 1 của E5 đã đạt **`85.97% mAP@0.5 / 68.04% mAP@0.5:0.95`** (`Precision 83.77%`, `Recall 81.68%`) — chứng tỏ `yolo26l` chỉ bị chặn đứng tiềm năng do sập tối ưu sau Epoch 1.
  2. **Khi đặt lên cùng bệ phóng `MuSGD + Masked + RFS` + tắt `mixup=0.0` (`E10` vs `E8b`)**:
     * **`E10 (yolo26l)` vượt trội hoàn toàn `E8b (yolo26s)` trên mọi độ đo chính của Validation**: **`mAP@0.5` tăng `87.32% → 91.64%` (`+4.32%`)**, **`mAP@0.5:0.95` tăng `70.14% → 74.18%` (`+4.04%`)**, **`Precision` tăng `80.18% → 81.88%` (`+1.70%`)**, **`Recall` tăng `83.74% → 90.10%` (`+6.36%`)**, `others AP@0.5` tăng `71.32% → 82.95%` (`+11.63%`) và `van AP@0.5` tăng `85.41% → 89.75%` (`+4.34%`).
     * **Thắng luôn khi kiểm chứng trên Official Test & Tracking**: Trên 40 chuỗi Test (`675,774` GT), `Precision` giữ `80.90%` (`-0.98%`), `mAP@0.5 = 84.18%`, `Recall = 83.19%`; và bên OC-SORT Val-12, đầu vào CSV của E10 cắt `-9.2%` box nhiễu thô, giảm **`-78.2% IDSW` (`55 → 12`)** và tăng **`+24.7% FPS`**, trong khi không làm chậm tracking vì tracker chạy trên detection cache đã xuất sẵn.

### Q3. Tại sao tách dữ liệu theo **chuỗi video (`48 / 12 / 40`)**, dùng **`train_stride = 5`** nhưng lại dùng **`val_stride = 1` và `test_stride = 1`**?

* **Tách theo chuỗi**: Video `25 FPS` có frame liền kề giống nhau `> 95%`; tách ngẫu nhiên theo ảnh gây rò rỉ dữ liệu nghiêm trọng. Tách `48/12/40` theo chuỗi bảo đảm đánh giá đúng khả năng tổng quát hóa chéo góc camera.
* **`train_stride = 5` (`5 FPS`)**: Rút `~66k` ảnh xuống `13,376` ảnh train, bỏ trùng lặp dày đặc giữa 5 frame liên tiếp (~0.2s) và giảm `5×` thời gian mỗi epoch.
* **`val_stride = 1` và `test_stride = 1` (`25 FPS`)**: Phục vụ đồng bộ cả Detection lẫn Multi-Object Tracking (`TrackEval`), nơi Kalman Filter, `max_age` và `delta_t` đòi hỏi chuỗi frame liên tục `1, 2, 3...` ở đúng `25 FPS`.

### Q4. Tại sao thử nghiệm tuần tự `n500 → n1000 → n5000 → full`? Và tại sao từ `n1000` (E2) lên `n5000` (E3) điểm vẫn tụt mạnh dưới `val_metrics_new.json`?

* **Mục đích thăm dò scaling**: Đo tương quan chi phí–hiệu năng (`n500 103.4m` → `n1000 109.7m` → `n5000 184.7m` → `full 338.3m`) trên đủ `48` chuỗi. `E1 → E2` cho thấy tăng dữ liệu ban đầu giúp **`mAP@0.5` vọt `79.13% → 84.11% (+4.98%)`**, **`mAP@0.5:0.95` tăng `61.98% → 64.29% (+2.31%)`**, và `others AP@0.5` nhảy `44.97% → 63.27%`.
* **Nguyên nhân `E3` tụt (`mAP@0.5: 84.11% → 75.01%`, `-9.10%`; `mAP@0.5:0.95: 64.29% → 60.88%`, `-3.41%`)**: Với `~7,850` iters chạy đủ 50 epochs (`patience=100`, linear decay, `AdamW` tự động), `train/cls_loss` bị ép xuống `0.205`, khiến mô hình quá khớp vào 3 lớp đa số (`car/bus/van` đều giữ `85%–95% AP@0.5`) trong khi **bỏ mặc `others` rơi từ `63.27% → 25.36% AP@0.5`** (`AP@0.5:0.95 = 20.61%`).

### Q5. Tại sao E4 và E5 chạy **`optimizer=auto`** lại đạt đỉnh ngay **Epoch 1–2** rồi tụt thảm hại?

* **Cơ chế ẩn của Ultralytics**: Khi `total_iters = ceil(N / batch) × epochs <= 10,000` (E1–E3), `auto` âm thầm chọn **AdamW** (`lr ≈ 0.0012`). Lên tập `full` (`20,900` iters ở E4, `41,800` iters ở E5 `> 10,000`), `auto` chuyển ngầm sang **`MuSGD`** nhưng giữ nguyên `lr0 = 0.01`, cộng hệ số `3×` của Muon tạo **peak LR `0.02879–0.02880`** (gấp `24×` mức fine-tune), thổi bay trọng số COCO pretrained ngay Epoch 2–3 (`mAP50-95` E4 sập `-10.12%` từ Epoch 2 `66.52% → 56.40%` ở Epoch 3).

### Q6. Tại sao chốt **`MuSGD`** thay vì **`AdamW`** khi cả hai đều đã giảm LR nhỏ (E6 vs E7)?

* **E6 (`MuSGD`) thắng toàn diện E7 (`AdamW`)**: **`+5.02% mAP@0.5`** (`86.39%` vs `81.37%`), **`+5.34% mAP@0.5:0.95`** (`69.98%` vs `64.64%`), **`+3.69% Precision`** (`86.98%` vs `83.29%`), **`+4.32% Recall`** (`80.48%` vs `76.16%`), **`+14.13% others AP@0.5`** (`65.99%` vs `51.86%`), **giảm `4.65×` lỗi trùng `car+van` trong mưa** (`384` vs `1,787` ca), giảm một nửa độ thoái hóa `mAP@0.5:0.95` từ `best→last` (`-1.63%` vs `-3.23%`), và tiết kiệm `1.66×` dung lượng checkpoint đầy đủ (`57.46 MB` vs `95.65 MB` trên `26s`, giúp `yolo26l` E10 khả thi gọn nhẹ hơn).

### Q7. Tại sao chọn từng tham số huấn luyện trong E6–E10? Những tham số Augmentation nào không khai báo vẫn chạy mặc định trong YOLO, và `erasing` / `auto_augment` có tác dụng gì không?

* **1) Nhóm Augmentation mặc định của YOLO vẫn tự động chạy dù không truyền trong `train_config.json`**:
  * Khi bỏ qua trong code gọi `model.train(...)`, Ultralytics vẫn tự chạy và ghi vào `args.yaml` gồm: **biến đổi không gian màu `hsv_h = 0.015`, `hsv_s = 0.7`, `hsv_v = 0.4`** (tăng khả năng thích nghi biến thiên ánh sáng/thời tiết), **dịch ảnh `translate = 0.1`**, **lật ngang `fliplr = 0.5`** (hợp lệ vì giao thông đối xứng trái–phải), **ghép 4 ảnh `mosaic = 1.0`** (`close_mosaic = 10`), cộng thêm `Blur`, `MedianBlur`, `ToGray`, `CLAHE` (xác suất `p = 0.01`) của `Albumentations` nếu gói có sẵn trên Colab.
  * Nhóm tắt mặc định (`0.0`): `degrees`, `shear`, `perspective`, `flipud`, `bgr`, `cutmix`, `copy_paste` — phù hợp tuyệt đối vì camera giao thông gắn cố định, xoay nghiêng làm phồng diện tích hộp `xyxy` và lật dọc tạo cảnh xe lộn ngược phi thực tế.
* **2) Giải thích chính xác về `erasing` và `auto_augment` trong mã nguồn Ultralytics**:
  * Dù `args.yaml` luôn ghi `auto_augment: randaugment` và `erasing: 0.4` (mặc định; E10 ghi `0.0`), trong mã nguồn Ultralytics, hai tham số này **CHỈ được dùng trong `classify_augmentations` của `task: classify`**, hoàn toàn **không được gọi trong `v8_transforms` của `task: detect`**.
  * Vì vậy ở `E10`, tham số `erasing = 0.0` chỉ mang tính ghi tường minh/khóa an toàn cho đồng bộ log cấu hình, **không phải** tác nhân thay đổi dữ liệu ảnh đầu vào của bài toán detect.
* **3) Nhóm tham số chủ động điều chỉnh & tối ưu qua các giai đoạn**:
  * **`imgsz = 960`, `rect = False`**: Bảo toàn 100% chiều rộng gốc `960×540` của UA-DETRAC, chia hết stride 32; `rect = False` kích hoạt Mosaic chuẩn đồng kích thước batch.
  * **`batch = 16` (`E6–E9`) → `batch = 12` (`E10`)**: Hạ xuống `12` ở `yolo26l` giúp vừa vặn VRAM khi chạy `960×960` + Mosaic và tăng số bước cập nhật mỗi epoch (`1.33×` so với `batch=16`).
  * **`lr0 = 0.0004`, `lrf = 0.05`, `cos_lr = True` (MuSGD)**: Với hệ số `3×` của Muon, `lr0 = 0.0004` cho peak LR thực tế ~`0.001195` (vùng hội tụ vàng của E1–E2), cộng Cosine decay giữ đà tinh chỉnh cuối.
  * **`momentum = 0.9475`, `weight_decay = 0.0003`, `warmup_bias_lr = 0.057`**: Mượt hóa gradient mini-batch, giảm phạt co trọng số để bảo vệ lớp `others`, ổn định nhanh bias 4 lớp trong 3 epoch warmup đầu (`0.0384 → 0.0198 → 0.0012`).
  * **`scale = 0.9`** *(tăng từ `0.5` mặc định)*: Phủ biến thiên kích thước xe gần (>250 px) và xa (~20 px) trong UA-DETRAC.
  * **`mixup = 0.05` (`E6–E9`) → `0.0` (`E10`)**: Trên `yolo26l` có dung lượng biểu diễn cao và đã có `Mosaic + Scale=0.9 + RFS` tạo biến thể, tắt `mixup = 0.0` loại bỏ hiện tượng làm mờ ranh giới hộp và chồng bóng xe nhỏ, góp phần đẩy `Recall` từ `83.74% → 90.10%` và `mAP@0.5:0.95` từ `70.14% → 74.18%`.
  * **`epochs = 50`, `patience = 10`, `save_period = 5`, `seed = 42`, `amp = True`**: Dừng sớm tự động khi quá khớp (`E8b` Ep 14, `E10` Ep 16), tái lập thực nghiệm và tăng tốc Tensor Core FP16.

### Q8. Tại sao tô che vùng ignore bằng màu xám **`(114, 114, 114)`**, tại sao **CHỈ tô trên Train**, và tại sao **`val/cls_loss` trong log tăng gấp đôi (`0.56 → 1.14–1.22`)** lại là tín hiệu TỐT?

* **Lý do kỹ thuật**: Vùng `ignored_regions` chứa xe thật không có nhãn GT; để nguyên khi train sẽ ép detector học nhầm xe thật thành `Background`. Màu xám `(114, 114, 114)` là hằng số padding chuẩn của YOLO, không tạo biên tương phản giả gắt tại mép polygon. Chỉ mask Train để giữ Val/Test nguyên bản phản ánh thực tế camera ngoài đời.
* **Giải thích `val/cls_loss` tăng**: Vòng val nội bộ Ultralytics không đọc `ignored_regions.csv`, nên khi mô hình hết bị ức chế và phát hiện đúng nhiều xe thật trong vùng ignore, nó bị chấm nhầm là FP (bảng Ignore Ablation Mục 2.4A cho thấy khi tắt lọc ignore ở E8b, `Precision` sập `80.18% → 54.47%` và `mAP@0.5` sập `87.32% → 81.36%`; bật lọc `post_match` đúng chuẩn UA-DETRAC giúp `Recall` và `mAP@0.5` cùng vượt trội).

### Q9. Tại sao Masking (E8a) làm tụt `others`, tại sao dùng **Targeted RFS (`3× / 2× / max 3`)** và **E9 (`Raw + RFS`)** chứng minh điều gì?

* **Cơ chế bổ trợ bắt buộc**: Khi bỏ ức chế vùng ignore ở `E8a`, lượng box dương lớp đa số tăng lên khiến `others AP@0.5` tụt `65.99% → 59.72%`. Nếu áp dụng RFS trực tiếp trên ảnh thô chưa mask (`E9`), các frame chứa lớp hiếm vốn nhiều vùng ignore sẽ **khuếch đại `3×` gradient nền giả**, khiến `E9` tụt còn **`84.48% mAP@0.5 / 68.73% mAP@0.5:0.95 / 79.83% Recall`** (thua cả `E6` lẫn `E8a` và kéo lê `32` epochs). Chỉ khi **kết hợp Masking + RFS (`E8b` và `E10`)**, mỗi lượt lặp vừa sạch nền giả vừa đi qua biến thể augmentation ngẫu nhiên (tránh nổ gradient như Class Weights), giúp `E8b` đạt `87.32% / 70.14%` và `E10` đạt `91.64% / 74.18%`.

### Q10. Tại sao các bản Masked+RFS đạt đỉnh sớm (**Epoch 4/14** ở E8b, **Epoch 6/16** ở E10) — liệu có underfitting? Tại sao chọn **`best.pt`** thay vì **`last.pt`** hay **`Model Soup`**?

* Nhờ RFS lặp mẫu hiếm `3×` và phân tách rạch ròi nền/xe sau Masking, `E8b` chạm đáy `val/box_loss` tại Ep 4 (`mAP50-95 = 70.14%`) và `E10` đạt cực đại `mAP50-95` tại **Epoch 6** (`71.53%` nội bộ, `74.18%` chuẩn Lean Eval), sau đó cả hai bắt đầu tăng `val/loss` nên `patience=10` dừng đúng lúc ở Ep 14 / Ep 16. Mục 2.4C chứng minh `last.pt` thoái hóa `-3.93% mAP@0.5 / -2.34% mAP@0.5:0.95` (E8b), còn `Model Soup` bị kéo tụt `-2.48% mAP@0.5 / -3.91% Recall` do `save_period=5` dính `epoch0.pt`. Vì vậy **`best.pt`** là lựa chọn sạch nhất.

### Q11. Tại sao không dùng **NMS-free (`nms=False`)** mà lại chọn **`nms=True`**?

* Trên cùng `E8b best.pt` (Cell 17), **`nms=True` thắng `nms=False` trên toàn bộ 4 độ đo chính**: **`mAP@0.5` (`87.32%` vs `85.13%`, `+2.19%`)**, **`mAP@0.5:0.95` (`70.14%` vs `68.24%`, `+1.90%`)**, **`Recall` (`83.74%` vs `77.83%`, `+5.91%`)** (chỉ nhường nhẹ `Precision` `80.18%` vs `81.90%`), trong khi `nms=False` chỉ tiết kiệm `13s` trên `15,274` ảnh (`2m06s` vs `2m19s`). Với bài toán Tracking, mất gần `6% Recall` ở mật độ xe dày đặc là cái giá quá đắt → chốt **`nms=True`**.

### Q12. Tại sao tham số lúc Evaluation (`eval_conf=0.25`, `post_dedup='none'`) khác lúc Xuất CSV bàn giao cho Tracking (`conf_threshold=0.05`, `class_agnostic_nms=True`, `min_box_wh=2.0`, `fp16`, `filter_ignored_regions_in_csv=False`)?

| Tham số | Giá trị Evaluation (`CFG['eval']`) | Giá trị Export Tracking (`CFG['export']`) | Lý do thiết kế khác biệt |
| :--- | :---: | :---: | :--- |
| **`conf` hoạt động** | `infer=0.001` (P–R curve)<br>`eval=0.25` (P / R) | **`0.05`** | Giữ đầy đủ dải tin cậy `0.05–0.99` trong CSV cache dùng chung để từng tracker tự quét ngưỡng `det_thresh` / BYTE mà không cần infer lại detector. |
| **`class_agnostic_nms`** | `post_dedup = 'none'` (cho 4-cls AP) | **`True`** (`IoU = 0.7`, `max_det = 300`) | Chấm 4-class giữ nguyên box theo lớp; nhưng xuất sang 3 tracker `class_agnostic` bắt buộc khử box trùng đa lớp để không sinh track ma/IDSW (đưa nền box về mức phụ `vehicle_AP@0.7 = 89.54%` Val / `89.07%` Test). |
| **`min_box_wh`** | Không lọc thêm | **`2.0 px`** | Loại box thoái hóa `< 2 px` sát mép ảnh, bảo vệ Kalman Filter và crop CNN MobileNetV2 của DeepSORT. |
| **`quantize` / `ignore`** | `fp16` / lọc `post_match` lúc chấm | **`16` (`fp16`, `bs=32`)** / **`False`** | Không lọc trước ignore trong CSV thô; chính sách `ignored_regions.csv` được áp dụng thống nhất tại bước `TrackEval`. |

### Bảng Tổng hợp Tra cứu Nhanh Toàn bộ Tham số Chốt (`E10`) (Master Parameter Matrix)

| Nhóm | Tham số | Giá trị chốt (`E10`) | Phương án bị loại | Lý do cốt lõi & Bằng chứng thực nghiệm (theo Độ đo chính) |
| :--- | :--- | :---: | :--- | :--- |
| Kiến trúc | Họ & Cỡ mô hình | **YOLO26 (`yolo26l.pt`, 50.54 MB)** | YOLOv8/v10/v11, `yolo26s` (`E8b`), `E5 auto` | DFL-free + ProgLoss/STAL + MuSGD + Dual-Head; `E10` thắng `E8b` **+4.32% `mAP@0.5`** (`91.64%`), **+4.04% `mAP50-95`** (`74.18%`), **+6.36% `R`** (`90.10%`). |
| Dữ liệu | Tách tập & Stride | **`48 / 12 / 40` (Sequence)**<br>Stride `5 / 1 / 1` | Frame split, `n500/1000/5000` | Chống rò rỉ liên frame; giữ 25 FPS cho MOT; `E1→E2` chứng minh scaling ban đầu (`+4.98% mAP@0.5`), E3 sập do optimizer+schedule. |
| Tiền xử lý | `imgsz` / `rect` | **`960` / `False`** | `640`, `rect=True` | Bảo toàn 100% độ phân giải ngang `960×540`, chia hết stride 32; `rect=False` mở Mosaic vuông chuẩn. |
| Train Mask | `fill_color` & phạm vi | **`(114, 114, 114)`**, **Train-only** | `(0,0,0)`, Mask Val/Test, `E9 raw+rfs` | Xám letterbox triệt tiêu xung đột nền vùng ignore (`E9 84.48/68.73%` chứng minh phải Mask trước RFS); giữ Val/Test thật. |
| Lấy mẫu | Targeted RFS | **`others 3×`, `night van 2×`, `max 3×`** | `masked` thuần (`E8a`), lặp `10×` | Cứu nhóm hiếm (`E10 others = 82.95% / 65.32%` Val, `73.52% / 58.41%` Test), tránh lặp vùng ignore thô như `E9`. |
| Augment mặc định | `hsv_h/s/v`, `translate`, `fliplr`, `mosaic` | **`0.015/0.7/0.4`**, `0.1`, `0.5`, `1.0` | Xoay (`degrees`), lật dọc (`flipud`) | Ultralytics tự kích hoạt giúp thích nghi sáng–tối/mật độ; không xoay hay lật dọc làm hỏng box camera cố định. |
| Augment tinh chỉnh | `scale`, `mixup`, `(erasing=0.0)` | **`0.9`**, **`0.0`**, *(`erasing=0.0` khóa an toàn)* | `scale=0.5`, `mixup=0.05` | `scale=0.9` phủ gần–xa; tắt `mixup=0.0` trên `26l` tránh nhòe cạnh xe nhỏ (`R = 90.10%`); lưu ý `erasing`/`auto_augment` chỉ thuộc `classify`. |
| Tối ưu hóa | `optimizer`, `lr0`, `lrf`, `cos_lr` | **`MuSGD`**, **`0.0004`**, **`0.05`**, **`True`** | `auto`, `AdamW` | Vượt `AdamW` **+5.02% `mAP@0.5` / +5.34% `mAP50-95`** (E6 vs E7), hệ số `3×` Muon cho peak LR vàng `~0.0012`. |
| Regularize & Lập lịch | `momentum/wd/wblr`, `batch/ep/pat` | `0.9475 / 0.0003 / 0.057`<br>**`12 / 50 / 10` (`seed=42`)** | `batch=32`, `batch=16` (`26s`), `patience=100` | Bảo vệ đặc trưng `others`, vừa VRAM `26l` ở `960px`, early stopping cắt đúng Ep 16 khi đỉnh ở Ep 6. |
| Lựa chọn | Checkpoint & NMS | **`best.pt` (Ep 6)**, **`nms=True`** | `last.pt`, `Model Soup`, `nms=False` | Tránh thoái hóa ở `last.pt` (`-3.93% mAP50` E8b) & nhiễu `ep0` ở Soup; `nms=True` hơn `nms=False` **+5.91% Recall**. |
| Đánh giá & Xuất | `ignore_mode` / Export MOT | `post_match (0.5)` / `conf=0.05, agnostic=True` | `none` ignore / `conf=0.25` | Công bằng chuẩn UA-DETRAC khi chấm 4-class; giữ tail & khử trùng đa lớp khi xuất sang 3 tracker. |

---

## 5. Kết luận, Hạn chế & Tác động Handoff sang Pipeline Tracking

### 5.1. Tổng kết Thành quả
Qua **11 thử nghiệm (`E1–E10`)** được chuẩn hóa đồng nhất trên *Lean Evaluation Pipeline* (`val_metrics_new.json` / `val_metrics.json`) với **4 độ đo chính (`mAP@0.5`, `mAP@0.5:0.95`, `Precision`, `Recall`)**, đề tài đã chốt được mô hình detector tối ưu **`E10-yolo26l-full-masked-rfs` (`best.pt`, `nms=True`)**:
* Nâng hiệu năng Validation lên **`mAP@0.5 = 91.64%`** (`+12.51%` vs E1, `+5.67%` vs E5, `+4.32%` vs E8b), **`mAP@0.5:0.95 = 74.18%`** (`+12.20%` vs E1, `+6.14%` vs E5, `+4.04%` vs E8b), **`Precision = 81.88%`** và **`Recall = 90.10%`** *(phụ: `AP@0.7 = 84.96%`, `vehicle_AP@0.7 = 89.54%`)*.
* Kiểm chứng một lần trên `40` chuỗi **Official Test** (`56,167` frames, `675,774` GT): đạt **`mAP@0.5 = 84.18%`**, **`mAP@0.5:0.95 = 65.98%`**, **`Precision = 80.90%`** (chỉ hụt `-0.98%` so với Val), **`Recall = 83.19%`** *(phụ: `AP@0.7 = 79.96%`, `vehicle_AP@0.7 = 89.07%`)*.
* Chứng minh rõ đóng góp từng lớp kỹ thuật: kiểm soát optimizer (`MuSGD`), làm sạch dữ liệu (`Masking + RFS`), kế thừa bộ augmentation mặc định chuẩn xác của YOLO (`hsv_h/s/v`, `translate`, `fliplr`, `mosaic`), tắt `mixup=0.0` và nâng lên `yolo26l`. Nhánh nhẹ `E8b (yolo26s, 19.39 MB)` với `87.32% / 70.14%` vẫn là phương án dự phòng gọn nhẹ tốt nếu ưu tiên dung lượng biên.

### 5.2. Hạn chế còn tồn tại
1. **Dịch chuyển domain ở `rainy` và `cloudy` trên Official Test**: Do Val có `0` chuỗi `cloudy` (Test có `209,369` GT `cloudy`, đạt `85.94% / 67.16%`) và `rainy` Test khắc nghiệt hơn Val (`80.98% mAP@0.5 / 63.77% mAP@0.5:0.95`, `van AP@0.5 = 64.13%`), độ lệch `mAP` tổng Val→Test vào khoảng `~7.5–8.2%` chủ yếu tập trung vào 2 lát cắt thời tiết này.
2. **`night van` vẫn là điểm nghẽn phân loại khó**: Đạt `33.72% AP@0.5 / 23.59% AP@0.5:0.95` trên Val (`528` GT) và `59.35% / 48.72%` trên Test (`3,010` GT, Precision `43.44%`) do dễ nhầm `bus` vào ban đêm.
3. **Chi phí train lớn hơn nhánh nhẹ**: `E10 (50.54 MB)` mất `253.3 phút` train `16` epochs (`batch=12`) so với `105.3 phút` của `E8b (19.39 MB)` — tuy nhiên chỉ xuất detection cache một lần nên không làm chậm quá trình chạy 3 tracker.
4. **Chưa có mẫu kiểm chứng `others` ban ngày**: Cả Val lẫn Test đều có `0 GT` `others` ở điều kiện `sunny`.

### 5.3. Kiểm chứng Bàn giao & Tác động Thực tế lên Tracking (`detections_E10-yolo26l-full-masked-rfs_best_nmsTrue`)

* **Hợp đồng bàn giao (`detection_handoff_config.json`)**:
  * Thư mục Drive: `CS331_Colab/detections_E10-yolo26l-full-masked-rfs_best_nmsTrue` (`100` CSV + `detection_handoff_config.json`, SHA-256 **`9545c8279545373d980954e7ec3c4154348797173bd9a1ea9d023ba3145a647b`**).
  * Checkpoint: `E10-yolo26l-full-masked-rfs/weights/best.pt` (Ep 6, SHA-256 **`8c5bd98d2dd2584d3d1df0fd107964c6d07c70ab1cfb2b166fcb8de3d950f2d6`**), `conf_threshold = 0.05`, `nms = True`, `nms_iou_threshold = 0.7`, `max_det = 300`, `class_agnostic_nms = True`, `min_box_wh = 2.0`, `batch_size = 32`, `quantize = 16`, `filter_ignored_regions_in_csv = False`.
  * Trên `12` chuỗi Val ở ngưỡng nền `conf >= 0.05`, E10 xuất **`389,508` boxes**, giảm **`-9.2%`** so với **`429,030` boxes** của E8b (giảm nhiễu nền thấp mà vẫn nâng `Recall@0.7` từ `83.74% → 90.10%`).
* **Tác động đã đo kiểm thực tế trên OC-SORT (`12` chuỗi Val — `ocsort_tuning_v3` E8b vs `ocsort_tuning_v1` E10)**:

| Biến thể OC-SORT (12 Val Seqs) | Detector | `HOTA (%)` | `DetA (%)` | `AssA (%)` | `IDF1 (%)` | `MOTA (%)` | `IDSW` | `Frag` | `FP` | `FN` | `FPS` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Baseline (`dt=0.05, No-BYTE`) | `E8b` (`26s`) | `69.08` | `64.87` | `74.26` | `77.20` | `56.98` | `281` | `1,163` | `30,144` | `16,473` | `97.64` |
| Baseline (`dt=0.05, No-BYTE`) | **`E10` (`26l`)** | **`70.55`** (`+1.47`) | **`65.82`** (`+0.95`) | **`76.22`** (`+1.96`) | **`79.65`** (`+2.45`) | **`60.26`** (`+3.28`) | **`150`** (`-46.6%`) | **`1,041`** | `30,706` (`+562`) | **`16,226`** (`-247`) | **`123.81`** (`+26.8%`) |
| Tuned Chốt (`dt=0.50, iou=0.2`) | `E8b` (`26s`) | `74.46` | `72.38` | `76.88` | `85.50` | `73.79` | `55` | `1,155` | **`9,910`** | `18,626` | `144.13` |
| **Tuned Chốt (`dt=0.50, diou=0.4`)** | **`E10` (`26l`)** | **`75.43`** (`+0.97`) | **`72.79`** (`+0.41`) | **`78.52`** (`+1.64`) | **`86.86`** (`+1.36`) | **`74.87`** (`+1.08`) | **`12`** (`-78.2%`) | **`958`** (`-17.1%`) | `11,180` (`+1,270`) | **`18,044`** (`-582`) | **`179.80`** (`+24.7%`) |
| Ablation `Tuned + BYTE` | **`E10` (`26l`)** | `73.90` | `70.42` | `77.94` | `84.81` | `70.03` | `15` | **`849`** | `17,510` | **`17,134`** | `148.42` |

* **Kết luận bàn giao**: Đầu vào `E10` giúp OC-SORT tăng ổn định liên kết quỹ đạo (`AssA +1.64%`, `HOTA 75.43%`, `IDSW` giảm `55 → 12`, tốc độ tăng `+24.7% FPS`). Cả **DeepSORT** (`embedder_gpu=True`, GPU FP32) và **UCMCTrack** đều sử dụng cùng hợp đồng `E10 (9545c827...)` để đảm bảo so sánh công bằng trên `multi_tracker_test.ipynb`.
