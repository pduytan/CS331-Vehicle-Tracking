# Báo cáo Đánh giá Kết quả Tối ưu Siêu tham số (Hyperparameter Tuning) cho OC-SORT trên UA-DETRAC v1.1

> [!NOTE]
> Tài liệu này lưu trữ kết quả lịch sử từ phiên tuning OC-SORT ban đầu trên detector **`E17`** (`2026-11-21`, `use_byte=True`, `Val-12 HOTA 74.78%`). Cấu hình OC-SORT đóng băng cuối cùng được tune lại trên detector chốt **`E10-yolo26l-full-masked-rfs`** (`det_thresh=0.50`, `max_age=25`, `min_hits=2`, `iou_threshold=0.40`, `delta_t=1`, `asso_func='diou'`, `inertia=0.10`, `use_byte=False`; đạt `Val-12 HOTA 75.43%`, `IDSW 12`, `179.80 FPS`) được lưu tại [`configs/frozen/ocsort/ocsort_frozen_for_test.yaml`](../../configs/frozen/ocsort/ocsort_frozen_for_test.yaml), thư mục log [`experiments/tracking/ocsort_e10_val12/`](../../experiments/tracking/ocsort_e10_val12/) và tổng hợp đối chiếu trong [`bao_cao_detector_yolo26.md`](./bao_cao_detector_yolo26.md) (Mục 5.3).

## Tóm tắt Điều hành (Executive Summary)

Báo cáo này tổng hợp quy trình thực nghiệm, phân tích định lượng và kết quả tối ưu hóa siêu tham số (hyperparameter tuning) cho bộ bám vết đa đối tượng **OC-SORT** trên tập dữ liệu giao thông **UA-DETRAC v1.1**, sử dụng đầu vào phát hiện từ mô hình **YOLO26l** (`yolo26l_full_seed42_img960_E17`). Toàn bộ quá trình được triển khai theo giao thức tách dữ liệu nghiêm ngặt nhằm loại bỏ hoàn toàn rò rỉ dữ liệu (*zero data leakage*):

* **12 chuỗi video thuộc tập Validation** được phân hoạch cố định thành **8 chuỗi Tuning (`Tune-8`)** để phân tích lỗi và tìm cấu hình tối ưu, và **4 chuỗi Hold-out (`Hold-out 4`)** chỉ dùng để kiểm chứng độc lập một lần sau khi chốt cấu hình. Tập **Test** hoàn toàn chưa được chạm tới (`test_set_touched = False`).
* **Quy mô thực nghiệm**: Thực hiện **495 lượt chạy (trials)** trong 5 giai đoạn trên `Tune-8` (Vòng 1–4 + Ablation Study `use_byte=True`) và **16 lượt chạy kiểm chứng** trên `Hold-out 4` (12 trials benchmark đơn luồng không xuất video để đo FPS thuần + 4 trials xuất đầy đủ video minh họa).
* **Kết quả chốt**: Cấu hình đóng băng phiên bản `ocsort-val-frozen-v1` (`dt0.40_mh2_ma30_iou0.40_in0.10_dlt3_af-iou_byte1`, bật ghép 2 tầng **BYTE** với `det_thresh=0.40, min_hits=2, max_age=30, iou_threshold=0.40, inertia=0.10, delta_t=3, asso_func='iou', use_byte=True`) đạt hiệu năng vượt trội và khả năng khái quát hóa ổn định nhất:
  * Trên **Hold-out 4** (chưa từng thấy khi tune): thắng **4/4 chuỗi**, đạt **78.89% HOTA** (**+0.57%**), **79.35% MOTA** (**+1.27%**), **89.27% IDF1** (**+0.77%**), giảm **19.45% False Positive** (`4,828 → 3,889`), giảm **20.0% ID Switch** (`15 → 12`) và tăng tốc xử lý lên **157.70 FPS** (**+12.68%**) so với Baseline.
  * Trên **toàn bộ 12 chuỗi Validation**: đạt **74.78% HOTA** (**+0.38%**), **74.83% MOTA** (**+0.98%**), **86.34% IDF1** (**+0.85%**), giảm **70.8% số lỗi ID Switch** (`65 → 19`), giảm **7.6% Fragmentation** (`851 → 786`), giảm **18.4% FP** (`12,700 → 10,359`) và đạt **152.10 FPS** (**+8.3%**) ở chế độ không xuất video.

| Biến thể cấu hình | Siêu tham số khác biệt so với Baseline | Tune-8 HOTA (%) | Tune-8 IDSW | Hold-out 4 HOTA (%) | Hold-out 4 IDSW | Val-12 HOTA (%) | Val-12 MOTA (%) | Val-12 IDF1 (%) | Val-12 IDSW | Val-12 FPS (`--no-video`) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Baseline (No-BYTE)** | `dt=0.05, mh=3, ma=30, iou=0.30, in=0.20, dlt=3, iou, byte=False` | 72.44 | 50 | 78.32 | 15 | 74.40 | 73.85 | 85.49 | 65 | 140.41 |
| **Tuned (No-BYTE)** | `iou=0.40, in=0.10` | **72.76** | 40 | 78.26 | 14 | 74.60 | 73.96 | 85.73 | 54 | 144.08 |
| **Tuned (BYTE — Frozen)** | `dt=0.40, mh=2, iou=0.40, in=0.10, use_byte=True` | 72.72 | **7** | **78.89** | **12** | **74.78** | **74.83** | **86.34** | **19** | **152.10** |

---

## 1. Thiết lập Thực nghiệm & Giao thức Chống Rò rỉ Dữ liệu

### 1.1. Kiến trúc Tracker & Tính toàn vẹn Mã nguồn
* **Backend thuật toán**: Sử dụng mã nguồn gốc **`noahcao/OC_SORT`** được đóng gói nội bộ tại `src/tracking/_vendor/ocsort/` (`ocsort.py`, `association.py`, `kalmanfilter.py`, `LICENSE`, `UPSTREAM.json`), khớp commit `8462e7e729a93ccd3bd995c0a79a890336cb3a0b` và được kiểm tra checksum SHA-256 tự động trước mỗi phiên chạy.
* **Cấu hình thực thi**:
  * Chế độ lớp: `class_agnostic` (tracker ghép nối không phân biệt nhãn lớp, giữ nhãn gốc từ detector thông qua lớp mở rộng `tracking.ocsort_metadata.ObservedOCSort`).
  * Bộ giải bài toán ghép cặp: `scipy.optimize.linear_sum_assignment` (chế độ `upstream_auto_lap_else_scipy`).
  * Chính sách xuất dự đoán: `native_ocsort` (định dạng `ltwh`, tọa độ pixel ảnh gốc, `frame_id` bắt đầu từ `1`).
* **Các cơ chế cốt lõi được kích hoạt trong OC-SORT**:
  1. **OCM (Observation-Centric Momentum)**: Tính hướng chuyển động từ các quan sát thực tế trong `self.observations` qua `k_previous_obs(..., k=delta_t)` và đưa độ nhất quán hướng vận tốc vào ma trận chi phí ghép với trọng số `inertia`.
  2. **ORU (Observation-Centric Re-Update)**: Khi một track bị mất dấu rồi được ghép lại, dùng hàm `freeze()` / `unfreeze()` trong `kalmanfilter.py` để nội suy quỹ đạo ảo giữa hai quan sát thực ở hai đầu khoảng gián đoạn và cập nhật lại bộ lọc Kalman, triệt tiêu sai số trôi tích lũy.
  3. **OCR (Observation-Centric Recovery)**: Ở bước ghép bổ sung cuối trong `OCSort.update()`, sử dụng quan sát thực cuối cùng (`last_observation`) của các track chưa khớp để nối lại với các detection chưa khớp dựa trên `asso_func` và `iou_threshold`.
  4. **BYTE (2-Stage Association, khi `use_byte=True`)**: Phân tách detection thành nhóm tin cậy cao (`score >= det_thresh`) và nhóm tin cậy thấp (`0.1 < score < det_thresh`), ưu tiên ghép nhóm tin cậy cao ở vòng 1 rồi dùng nhóm tin cậy thấp ở vòng 2 để duy trì track đang có trước khi tạo track mới.

### 1.2. Đầu vào Detector & Chính sách Đánh giá (TrackEval)
* **Nguồn Detection bàn giao**: `yolo26l_full_seed42_img960_E17` (`imgsz=960`, `conf_threshold=0.05`, `nms_iou_threshold=0.7`, `class_agnostic_nms=True`, `min_box_wh=2.0`, `half=True`, `filter_ignored_regions_in_csv=False`). Bốn lớp ánh xạ gồm `0: car`, `1: bus`, `2: van`, `3: others`.
* **Chống trộn dữ liệu**: Hệ thống khóa dấu vân tay `detector_fingerprint.json` (SHA-256 của `detection_handoff_config.json`: `6a9ddca76fe3...`).
* **Giao thức chuẩn bị & chấm điểm (`TrackEval`)**:
  * Không lọc `ignored_regions.csv` trước khi đưa vào tracker; bước `scripts/prepare_evaluation.py` lọc nhất quán các prediction rơi vào vùng ignore và các frame không gán nhãn theo `configs/evaluation.yaml` (`preprocessing.yaml` hash `0f617e51bff8`, `ignored_regions.csv` hash `bef00a593a37`).
  * Tham số đánh giá (`configs/metrics.yaml` hash `ef8872bc89e4`): `clear_iou_threshold = 0.7`, `identity_iou_threshold = 0.7`, `hota_thresholds` gồm 19 mức từ `0.05` đến `0.95` (bước `0.05`).
* **Cấu hình Baseline mặc định** (`dt0.05_mh3_ma30_iou0.30_in0.20_dlt3_af-iou`):
  * `det_thresh = 0.05`, `min_hits = 3`, `max_age = 30`, `iou_threshold = 0.30`, `inertia = 0.20`, `delta_t = 3`, `asso_func = 'iou'`, `use_byte = False`.

### 1.3. Phân hoạch 12 Validation Sequences & Kiểm định Dữ liệu Trước Tuning
Kiểm tra tiền điều kiện (`run_pre_tuning_checks`) trên toàn bộ **Tune-8** và **Hold-out 4** đều đạt `PASSED` với `det_bad_frame = 0`, `det_bad_box = 0`, `det_oob_box = 0`, và đồng nhất 100% các file cấu hình đánh giá:

| Phân tập | Sequence | Kích thước | Số Frame | Ảnh (`img1`) | GT Boxes | GT IDs | Ignore Regions | Tổng Detections (`>=0.05`) | Det `>= 0.10` | Det `>= 0.20` | Khoảng Conf |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Tune-8** | `MVI_20012` | 960×540 | 936 | 936 | 8,608 | 41 | 6 | 8,872 | 8,634 | 8,357 | 0.0501–0.9365 |
| **Tune-8** | `MVI_20051` | 960×540 | 906 | 906 | 8,934 | 51 | 5 | 12,862 | 12,313 | 11,676 | 0.0501–0.9385 |
| **Tune-8** | `MVI_20061` | 960×540 | 800 | 800 | 9,256 | 48 | 6 | 12,613 | 11,874 | 11,120 | 0.0501–0.9380 |
| **Tune-8** | `MVI_39771` | 960×540 | 570 | 570 | 3,605 | 27 | 5 | 2,506 | 2,434 | 2,340 | 0.0501–0.9341 |
| **Tune-8** | `MVI_39781` | 960×540 | 1,865 | 1,865 | 7,647 | 50 | 5 | 9,354 | 8,684 | 7,991 | 0.0501–0.9468 |
| **Tune-8** | `MVI_40991` | 960×540 | 1,820 | 1,820 | 4,482 | 28 | 3 | 4,149 | 4,001 | 3,867 | 0.0501–0.9316 |
| **Tune-8** | `MVI_63521` | 960×540 | 2,055 | 2,055 | 15,088 | 90 | 2 | 16,116 | 15,327 | 14,808 | 0.0501–0.9580 |
| **Tune-8** | `MVI_63554` | 960×540 | 1,445 | 1,445 | 9,847 | 188 | 1 | 12,846 | 12,386 | 11,962 | 0.0501–0.9312 |
| **Tổng Tune-8** | **8 sequences** | — | **10,397** | **10,397** | **67,467** | **523** | **33** | **79,318** | **75,653** | **72,121** | — |
| **Hold-out 4** | `MVI_20052` | 960×540 | 694 | 694 | 8,359 | 43 | 6 | 10,353 | 9,983 | 9,599 | 0.0501–0.9414 |
| **Hold-out 4** | `MVI_39811` | 960×540 | 1,070 | 1,070 | 599 | 9 | 5 | 1,447 | 1,385 | 1,316 | 0.0501–0.9268 |
| **Hold-out 4** | `MVI_40732` | 960×540 | 2,120 | 2,120 | 11,512 | 72 | 0 | 12,299 | 11,909 | 11,699 | 0.0501–0.9277 |
| **Hold-out 4** | `MVI_40871` | 960×540 | 1,720 | 1,720 | 36,625 | 37 | 5 | 42,338 | 39,462 | 36,720 | 0.0501–0.9341 |
| **Tổng Hold-out 4** | **4 sequences** | — | **5,604** | **5,604** | **57,095** | **161** | **16** | **66,437** | **62,739** | **59,334** | — |

> **Nhận xét dữ liệu đầu vào**: Chuỗi `MVI_39771` có tổng số detection từ YOLO26l (`2,506`) thấp hơn đáng kể so với số Ground Truth (`3,605`), chứng tỏ detector bỏ sót sẵn một tỷ lệ lớn phương tiện trên chuỗi này. Ngoài ra, chuỗi `MVI_39811` trong Hold-out 4 có `det_max_frame = 985` trên tổng 1,070 frames (các frame cuối không còn detection ≥ 0.05). Đặc điểm này lý giải trực tiếp sự nhạy cảm với ngưỡng `det_thresh` ở các vòng tuning.

---

## 2. Chiến lược Tuning Phân tầng & Cơ chế Kiểm soát (Guardrail)

Thay vì tìm kiếm lưới toàn phần trên 8 siêu tham số (sẽ bùng nổ tổ hợp), quá trình tối ưu được chia thành **4 vòng sàng lọc nối tiếp (Coarse-to-Fine)** kết hợp **1 nghiên cứu loại trừ/mở rộng (Ablation Study)** cho cơ chế BYTE:

```mermaid
flowchart TD
    S0["Pre-tuning Check (Tune-8: 8 sequences, 0 lỗi)"] --> S1["Vòng 1: Det & Init (9 configs x 5 seq = 45 trials)"]
    S1 -->|"Chốt Top-2: dt=0.05, mh=3 & mh=2"| S2["Vòng 2: Data Association (54 configs x 5 seq = 270 trials)"]
    S2 -->|"Chốt Top-2: ma=30/15, iou=0.40, inertia=0.10"| S3["Vòng 3: Motion & OCR (19 configs x 4 seq = 76 trials)"]
    S3 -->|"Chốt Top-3: dlt=3,1,5 + af=iou"| S4["Vòng 4: Đánh giá Tune-8 đơn luồng (4 configs x 8 seq = 32 trials)"]
    S4 -->|"Chốt Tuned No-BYTE"| S4B["Vòng 4B: Ablation use_byte=True trên Tune-8 (64 + 8 trials)"]
    S4B -->|"Policy prefer_byte_if_close chọn Tuned BYTE"| H4["Kiểm chứng độc lập Hold-out 4 (12 trials --no-video + 4 trials video)"]
    H4 --> FRZ["Đóng băng tham số ocsort-val-frozen-v1 (SHA256SUMS.txt, test_set_touched=False)"]
```

### Các cơ chế kiểm soát chất lượng & công bằng thực nghiệm
1. **Guardrail 2 tầng trên chuỗi đối chứng (`MVI_20012`)** ở Vòng 1–3:
   * *Tầng chặt*: Mức giảm trên chuỗi đối chứng phải thỏa `dHOTA_control >= -1.5%`.
   * *Tầng nới*: Cho phép tụt tối đa `-2.5%` trên đối chứng **chỉ khi** `HOTA_mean` chung tăng tối thiểu `+1.0%` so với Baseline.
2. **Guardrail chống bùng nổ FP/FN ở Vòng 2**: Tổng `FP + FN` không được tăng quá `+5.0%` so với cấu hình nền Vòng 1.
3. **Chuẩn hóa đo hiệu năng FPS**: Toàn bộ các vòng tuning bật cờ `--no-video` để loại bỏ chi phí ghi/kiểm tra file MP4 (`40–55 giây/trial`). Riêng Vòng 4, bước đo FPS Vòng 4B và Hold-out 4 ép `max_workers = 1` để loại bỏ hiện tượng tranh chấp CPU khi benchmark tốc độ.

---

## 3. Kết quả và Phân tích Chi tiết qua từng Vòng Tuning (Trên Tune-8)

### 3.1. Vòng 1 — Tuning Detection Threshold & Track Initialization
* **Không gian tìm kiếm**: `det_thresh` ∈ `{0.05, 0.10, 0.20}` × `min_hits` ∈ `{2, 3, 4}` (9 cấu hình; cố định các tham số association theo Baseline).
* **Tập chuỗi đánh giá (5 sequences)**: `MVI_39771`, `MVI_40991` (Chính); `MVI_39781`, `MVI_20051` (Bổ trợ); `MVI_20012` (Đối chứng). Tổng **45 trials**, hoàn tất 100%, 9/9 cấu hình đạt guardrail.

| Hạng | Config ID | `det_thresh` | `min_hits` | HOTA (%) | ΔHOTA vs Base | DetA (%) | AssA (%) | IDF1 (%) | MOTA (%) | HOTA Chính (%) | Ctrl `MVI_20012` | ΔCtrl (%) | Tổng FP | Tổng FN | FP+FN | Tổng IDSW |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 1 | `dt0.05_mh3_...` *(Baseline)* | **0.05** | **3** | **69.68** | 0.00 | **67.84** | 71.90 | 82.54 | 68.99 | 59.41 | **78.03** | 0.00 | 3,737 | 5,315 | 9,052 | 13 |
| 2 | `dt0.05_mh2_...` | **0.05** | **2** | 69.66 | -0.02 | 67.71 | **72.00** | 82.36 | 68.45 | **59.70** | 77.99 | -0.04 | 4,024 | **5,229** | 9,253 | 15 |
| 3 | `dt0.05_mh4_...` | 0.05 | 4 | 69.60 | -0.08 | 67.82 | 71.77 | **82.65** | 69.36 | 59.12 | 78.02 | -0.01 | 3,529 | 5,399 | 8,928 | 9 |
| 4 | `dt0.10_mh2_...` | 0.10 | 2 | 69.34 | -0.34 | 67.57 | 71.50 | 82.24 | 68.87 | 58.62 | 77.70 | -0.33 | 3,578 | 5,490 | 9,068 | 12 |
| 5 | `dt0.10_mh3_...` | 0.10 | 3 | 69.26 | -0.41 | 67.55 | 71.37 | 82.33 | 69.22 | 58.26 | 77.70 | -0.33 | 3,337 | 5,595 | 8,932 | 10 |
| 6 | `dt0.10_mh4_...` | 0.10 | 4 | 69.14 | -0.54 | 67.44 | 71.23 | 82.38 | **69.44** | 57.92 | 77.64 | -0.39 | 3,164 | 5,690 | 8,854 | 9 |
| 7 | `dt0.20_mh2_...` | 0.20 | 2 | 69.03 | -0.65 | 67.16 | 71.29 | 82.46 | 68.92 | 58.09 | 77.37 | -0.65 | 3,116 | 5,851 | 8,967 | 5 |
| 8 | `dt0.20_mh3_...` | 0.20 | 3 | 68.94 | -0.74 | 67.09 | 71.17 | 82.51 | 69.18 | 57.74 | 77.31 | -0.72 | 2,923 | 5,947 | 8,870 | **5** |
| 9 | `dt0.20_mh4_...` | 0.20 | 4 | 68.78 | -0.90 | 66.94 | 71.01 | 82.52 | 69.35 | 57.38 | 77.24 | -0.79 | **2,772** | 6,038 | **8,810** | **5** |

**Phân tích hiện tượng đánh đổi FP/FN**:
* Khi chưa bật BYTE (`use_byte=False`), việc nâng `det_thresh` từ `0.05 → 0.20` giúp cắt giảm mạnh **FP (`3,737 → 2,772`)** và **IDSW (`13 → 5`)**, cải thiện rõ rệt chuỗi đông xe nhiều nhiễu `MVI_20051` (HOTA tăng từ `73.64%` lên `76.29%` với `mh=4`).
* Tuy nhiên, vứt bỏ hoàn toàn các detection dưới `0.20` làm **FN tăng vọt (`5,315 → 6,038`)**, kéo giảm HOTA trên `MVI_39771` (`58.22% → 55.33%`), `MVI_39781` (`77.89% → 75.62%`) và `MVI_40991` (`60.60% → 59.42%`).
* **Quyết định**: Chốt Top-2 giữ nguyên `det_thresh = 0.05` với `min_hits = 3` (69.68%) và `min_hits = 2` (69.66%, đạt `HOTA_main = 59.70%` cao nhất ở `MVI_39771` và `MVI_40991`) chuyển sang Vòng 2.

---

### 3.2. Vòng 2 — Tuning Data Association
* **Không gian tìm kiếm**: `max_age` ∈ `{15, 30, 45}` × `iou_threshold` ∈ `{0.20, 0.30, 0.40}` × `inertia` ∈ `{0.10, 0.20, 0.30}` trên Top-2 Vòng 1 = **54 cấu hình**.
* **Tập chuỗi đánh giá (5 sequences)**: `MVI_40991`, `MVI_63521`, `MVI_63554` (Chính); `MVI_20051` (Bổ trợ); `MVI_20012` (Đối chứng). Tổng **270 trials**, hoàn tất 100%. (Mốc Baseline trên 5 chuỗi này đạt HOTA trung bình `73.86%`: `60.60`, `80.90`, `76.14`, `73.64`, `78.03`).

| Hạng | Config ID (`dt0.05_..._dlt3_af-iou`) | `mh` | `max_age` | `iou_thresh` | `inertia` | HOTA (%) | ΔHOTA vs Base | AssA (%) | IDF1 (%) | DetA (%) | IDSW | Frag | FP | FN | Δ(FP+FN) vs Parent | ΔCtrl (%) |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **1** | `mh3_ma30_iou0.40_in0.10` | 3 | **30** | **0.40** | **0.10** | **74.15** | **+0.29** | **76.24** | **84.91** | 72.42 | 21 | 409 | 6,232 | 5,799 | -0.55% | -0.07% |
| **2** | `mh3_ma15_iou0.40_in0.10` | 3 | **15** | **0.40** | **0.10** | **74.13** | **+0.26** | 76.19 | 84.87 | 72.42 | **18** | **408** | 6,236 | 5,796 | -0.55% | **+0.02%** |
| 3 | `mh3_ma30_iou0.30_in0.10` | 3 | 30 | 0.30 | 0.10 | 74.07 | +0.21 | 76.16 | 84.83 | 72.34 | 22 | 410 | 6,327 | 5,784 | +0.11% | -0.08% |
| 4 | `mh3_ma15_iou0.40_in0.30` | 3 | 15 | 0.40 | 0.30 | 74.05 | +0.18 | 76.04 | 84.80 | 72.40 | 20 | 409 | 6,241 | 5,799 | -0.48% | +0.02% |
| 5 | `mh3_ma15_iou0.30_in0.10` | 3 | 15 | 0.30 | 0.10 | 74.03 | +0.17 | 76.03 | 84.81 | 72.37 | 19 | 409 | 6,308 | 5,783 | -0.06% | +0.01% |
| 8 | `mh3_ma45_iou0.40_in0.10` | 3 | 45 | 0.40 | 0.10 | 73.99 | +0.13 | 75.90 | 84.74 | **72.44** | 22 | 409 | **6,217** | 5,801 | -0.66% | -0.09% |
| 15 *(Top `mh2`)* | `mh2_ma15_iou0.40_in0.10` | 2 | 15 | 0.40 | 0.10 | 73.91 | +0.04 | 76.13 | 84.44 | 72.04 | 23 | 420 | 6,879 | **5,686** | -0.70% | -0.01% |
| *(Ref)* | `mh3_ma30_iou0.30_in0.20` *(Baseline)* | 3 | 30 | 0.30 | 0.20 | 73.86 | 0.00 | — | — | — | — | — | — | — | — | 0.00% |

**Phân tích Main Effects trên từng siêu tham số**:
* **`inertia = 0.10` tạo đột phá mạnh nhất về AssA**: Hạ trọng số phạt lệch hướng OCM từ `0.20` xuống `0.10` giúp tránh loại nhầm các xe đang chuyển làn hoặc đổi góc phối cảnh khi tiến lại gần camera. Riêng trên `MVI_63521`, chỉ số `AssA` tăng vọt từ `82.20% → 83.56%` (`+1.36%`), `HOTA` tăng từ `80.90% → 81.61%` (`+0.71%`).
* **`iou_threshold = 0.40` tốt hơn `0.30` và `0.20`**: Yêu cầu độ chồng lấn chặt hơn khi mật độ xe dày đặc giúp giảm ghép chéo sai giữa các xe đi sát nhau (`FP` giảm từ `6,327` xuống `6,232`, `AssA` tăng).
* **`max_age` = `30` hoặc `15` vượt trội `45`**: Kéo dài `max_age=45` gây hiệu ứng phụ rõ trên `MVI_40991` (HOTA tụt từ `60.59%` xuống `60.08%`, IDSW tăng gấp đôi từ `1 → 2`) do giữ track mất dấu quá lâu khiến nó ghép nhầm vào xe mới đi qua.
* **Nhánh `min_hits = 3` thắng tuyệt đối nhánh `min_hits = 2`**: Mọi cấu hình `mh=2` đều tạo thêm ~650 FP (`6,879` so với `6,232`) khi `det_thresh=0.05`.
* **Quyết định**: Chốt Top-2 chuyển sang Vòng 3 là `dt0.05_mh3_ma30_iou0.40_in0.10` và `dt0.05_mh3_ma15_iou0.40_in0.10`.

---

### 3.3. Vòng 3 — Tuning Motion & OCR (`delta_t` & `asso_func`)
* **Không gian tìm kiếm**: `delta_t` ∈ `{1, 3, 5}` × `asso_func` ∈ `{'iou', 'giou', 'diou'}` trên Top-2 Vòng 2 + Baseline đối chứng = **19 cấu hình**.
* **Tập chuỗi đánh giá (4 sequences)**: `MVI_40991`, `MVI_63521` (Chính); `MVI_63554` (Bổ trợ); `MVI_20012` (Đối chứng). Tổng **76 trials**, hoàn tất 100%, 19/19 đạt guardrail.

| Hạng | Config ID | `ma` | `dlt` | `asso_func` | HOTA (%) | ΔHOTA vs Base | AssA (%) | IDF1 (%) | DetA (%) | IDSW | Frag | FP | FN | `MVI_40991` | `MVI_63521` | `MVI_63554` | `MVI_20012` |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **1** | `..._ma30_iou0.40_in0.10_dlt3_af-iou` | 30 | **3** | **iou** | **74.12** | **+0.20** | **76.08** | **84.34** | **72.58** | 20 | 385 | 4,209 | 5,368 | 60.59 | 81.61 | 76.31 | 77.96 |
| **2** | `..._ma30_iou0.40_in0.10_dlt1_af-iou` | 30 | **1** | **iou** | 74.11 | +0.20 | 76.07 | **84.34** | **72.58** | 19 | **383** | 4,205 | 5,370 | 60.54 | **81.63** | 76.32 | 77.96 |
| **3** | `..._ma30_iou0.40_in0.10_dlt5_af-iou` | 30 | **5** | **iou** | 74.11 | +0.19 | 76.05 | **84.34** | **72.58** | 22 | **383** | **4,201** | 5,374 | 60.59 | 81.58 | 76.29 | 77.96 |
| 4 | `..._ma15_iou0.40_in0.10_dlt3_af-iou` | 15 | 3 | iou | 74.09 | +0.17 | 76.02 | 84.29 | 72.57 | 17 | 383 | 4,214 | 5,361 | 60.58 | 81.37 | **76.37** | **78.05** |
| 7 | `..._ma15_iou0.40_in0.10_dlt3_af-giou` | 15 | 3 | giou | 73.97 | +0.05 | 75.87 | 84.22 | 72.48 | **16** | 384 | 4,283 | 5,357 | 60.54 | 81.31 | 76.00 | 78.03 |
| 10 | `..._ma15_iou0.40_in0.10_dlt3_af-diou` | 15 | 3 | diou | 73.95 | +0.04 | 75.84 | 84.20 | 72.48 | 17 | 384 | 4,282 | 5,357 | 60.54 | 81.30 | 75.94 | 78.03 |
| 13 | `..._ma30_iou0.40_in0.10_dlt3_af-diou` | 30 | 3 | diou | 73.92 | +0.00 | 75.76 | 84.16 | 72.49 | 19 | 384 | 4,288 | 5,360 | 60.51 | 81.30 | 75.93 | 77.94 |
| 15 | `..._ma30_iou0.30_in0.20_dlt3_af-iou` *(Base)* | 30 | 3 | iou | 73.92 | 0.00 | 75.74 | 84.00 | 72.51 | 21 | 383 | 4,293 | **5,351** | **60.60** | 80.90 | 76.14 | 78.03 |
| 17 | `..._ma30_iou0.40_in0.10_dlt3_af-giou` | 30 | 3 | giou | 73.85 | -0.07 | 75.60 | 84.05 | 72.49 | 19 | 383 | 4,290 | 5,358 | 60.51 | 81.33 | 75.61 | 77.94 |

**Phân tích chuyên sâu**:
* **IoU thuần vượt trội GIoU và DIoU**: Trên bộ dữ liệu giao thông UA-DETRAC, `giou` và `diou` liên tục cho điểm HOTA và AssA thấp hơn `iou` ở mọi `delta_t`. Cụ thể trên chuỗi đông xe giao cắt `MVI_63554`, dùng `giou` làm HOTA giảm từ `76.31% → 75.61%` (`-0.70%`) và tăng FP (`1,599 → 1,648`), vì GIoU/DIoU cho phép bắt cặp các box không giao nhau ở khoảng cách gần, dẫn đến ghép nhầm sang xe kế cận.
* **Ảnh hưởng của `delta_t`**: Ở mức nền 25 FPS, xe di chuyển mượt giữa các frame nên `delta_t` ∈ `{1, 3, 5}` biến thiên rất hẹp (`74.11% – 74.12%`), trong đó `delta_t = 3` đạt đỉnh HOTA (`74.12%`) và AssA (`76.08%`).
* **Quyết định**: Chốt Top-3 (`ma30_iou0.40_in0.10_af-iou` với `delta_t = 3, 1, 5`) chuyển sang Vòng 4 đánh giá đầy đủ trên cả 8 chuỗi `Tune-8`.

---

### 3.4. Vòng 4 — Đánh giá Tổng quát trên 8 Sequences (Tune-8, `max_workers=1`)
Đánh giá đơn luồng (không xuất video) cho Top-3 Vòng 3 + Baseline trên đủ 8 chuỗi `Tune-8` (**32 trials**):

| Hạng | Config ID | HOTA (%) | HOTA Std | HOTA Min | ΔHOTA vs Base | IDF1 (%) | AssA (%) | DetA (%) | MOTA (%) | IDSW | Frag | FP | FN | FPS (`--no-video`) | Wall FPS |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **1** | `dt0.05_mh3_ma30_iou0.40_in0.10_dlt3_af-iou` *(Tuned No-BYTE)* | **72.76** | 8.00 | **58.24** | **+0.32** | **84.36** | **74.89** | **71.00** | **71.90** | 40 | 610 | 7,765 | 9,089 | **146.31** | **121.80** |
| 2 | `dt0.05_mh3_ma30_iou0.40_in0.10_dlt1_af-iou` | 72.69 | 8.00 | **58.24** | +0.25 | 84.21 | 74.75 | **71.00** | 71.89 | **36** | **609** | **7,763** | 9,098 | 142.60 | 118.58 |
| 3 | `dt0.05_mh3_ma30_iou0.40_in0.10_dlt5_af-iou` | 72.61 | 7.95 | **58.24** | +0.17 | 84.15 | 74.62 | 70.97 | 71.84 | 46 | 614 | 7,781 | 9,106 | 144.06 | 118.94 |
| 4 | `dt0.05_mh3_ma30_iou0.30_in0.20_dlt3_af-iou` *(Baseline)* | 72.44 | **7.85** | 58.22 | 0.00 | 83.98 | 74.37 | 70.87 | 71.74 | 50 | 617 | 7,872 | **9,081** | 140.64 | 118.94 |

Cấu hình `dt0.05_mh3_ma30_iou0.40_in0.10_dlt3_af-iou` trở thành **Tuned (No-BYTE)** tốt nhất, cải thiện đều đặn trên 6/8 chuỗi (đặc biệt `MVI_20061` `+0.93%`, `MVI_63521` `+0.71%`, `MVI_20051` `+0.65%`) và giảm `IDSW` từ `50 → 40`.

---

### 3.5. Vòng 4B — Ablation Study: Kích hoạt Ghép 2 Tầng BYTE (`use_byte=True`) trên Tune-8
**Động lực thực nghiệm**: Ở Vòng 1 khi tắt BYTE, ngưỡng `det_thresh=0.05` là bắt buộc để giữ Recall, nhưng lại kéo theo lượng lớn detection nhiễu (`FP = 7,765`, `IDSW = 40`). Khi bật `use_byte=True`, tracker chỉ khởi tạo track mới từ các detection độ tin cậy cao (`>= det_thresh`), đồng thời tận dụng các detection điểm thấp ở tầng ghép thứ 2 để cứu các track đang bị mất dấu/mờ tạm thời.

* **Không gian quét**: Giữ nguyên nền tham số Vòng 4 (`ma=30, iou=0.40, in=0.10, dlt=3, af='iou', use_byte=True`), quét `det_thresh` ∈ `{0.20, 0.30, 0.40, 0.50}` × `min_hits` ∈ `{2, 3}` trên toàn bộ `Tune-8` (**64 trials**, cộng **8 trials** chạy lại đơn luồng `max_workers=1` cho ứng viên Top-1 BYTE).

| Config ID | `use_byte` | `det_thresh` | `min_hits` | HOTA (%) | ΔHOTA vs Base | ΔHOTA vs No-BYTE | DetA (%) | AssA (%) | IDF1 (%) | MOTA (%) | IDSW | Frag | FP | FN |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `dt0.05_mh3...` *(Tuned No-BYTE)* | `False` | 0.05 | 3 | **72.76** | **+0.32** | 0.00 | **71.00** | **74.89** | 84.36 | 71.90 | 40 | 610 | 7,765 | 9,089 |
| **`dt0.40_mh2..._byte1` *(Top-1 BYTE)*** | **`True`** | **0.40** | **2** | **72.72** | **+0.28** | **-0.04** | 70.95 | 74.85 | 84.87 | 72.57 | **7** | 551 | 6,470 | 9,614 |
| `dt0.50_mh2..._byte1` | `True` | 0.50 | 2 | 72.69 | +0.25 | -0.08 | 70.86 | 74.87 | 84.95 | 72.74 | **3** | 544 | 6,008 | 9,874 |
| `dt0.20_mh2..._byte1` | `True` | 0.20 | 2 | 72.65 | +0.21 | -0.11 | 70.92 | 74.73 | 84.55 | 72.09 | 22 | 595 | 7,205 | 9,319 |
| `dt0.20_mh3..._byte1` | `True` | 0.20 | 3 | 72.65 | +0.21 | -0.11 | 70.97 | 74.69 | 84.70 | 72.53 | 19 | 575 | 6,687 | 9,517 |
| `dt0.40_mh3..._byte1` | `True` | 0.40 | 3 | 72.63 | +0.19 | -0.13 | 70.88 | 74.74 | 84.93 | 72.82 | 6 | 532 | 6,090 | 9,817 |
| `dt0.30_mh2..._byte1` | `True` | 0.30 | 2 | 72.60 | +0.16 | -0.16 | 70.89 | 74.67 | 84.57 | 72.30 | 17 | 574 | 6,869 | 9,455 |
| `dt0.30_mh3..._byte1` | `True` | 0.30 | 3 | 72.56 | +0.12 | -0.21 | 70.87 | 74.60 | 84.67 | 72.62 | 13 | 549 | 6,427 | 9,657 |
| `dt0.50_mh3..._byte1` | `True` | 0.50 | 3 | 72.54 | +0.10 | -0.22 | 70.72 | 74.72 | **84.97** | **72.91** | **3** | **524** | **5,666** | 10,101 |
| `dt0.05_mh3...` *(Baseline)* | `False` | 0.05 | 3 | 72.44 | 0.00 | -0.32 | 70.87 | 74.37 | 83.98 | 71.74 | 50 | 617 | 7,872 | **9,081** |

#### Đối chiếu 3 biến thể công bằng trên Tune-8 (`max_workers=1`, `--no-video`)

| Biến thể | HOTA (%) | ΔHOTA vs Base | DetA (%) | AssA (%) | IDF1 (%) | MOTA (%) | IDSW | Frag | FP | FN | FPS (`--no-video`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 1. Baseline (No-BYTE) | 72.44 | 0.00 | 70.87 | 74.37 | 83.98 | 71.74 | 50 | 617 | 7,872 | **9,081** | 140.64 |
| 2. Tuned (No-BYTE) | **72.76** | **+0.32** | **71.00** | **74.89** | 84.36 | 71.90 | 40 | 610 | 7,765 | 9,089 | 146.31 |
| 3. **Tuned (BYTE)** | 72.72 | +0.28 | 70.95 | 74.85 | **84.87** | **72.57** | **7** | **551** | **6,470** | 9,614 | **149.30** |

#### Bảng HOTA (%) chi tiết từng Sequence trên Tune-8 (3 biến thể)

| Sequence | Baseline (No-BYTE) | Tuned (No-BYTE) | Tuned (BYTE) | ΔHOTA (BYTE vs Base) | Ghi nhận thay đổi nổi bật khi dùng BYTE |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `MVI_20012` | **78.03** | 77.96 | 77.26 | -0.77 | IDSW giảm `3 → 1`, FP giảm `413 → 349`, FN tăng `1,043 → 1,179` |
| `MVI_20051` | 73.64 | 74.29 | **75.77** | **+2.13** | IDSW `2 → 0`, FP giảm mạnh `2,017 → 1,638`, IDF1 `87.03% → 89.13%` |
| `MVI_20061` | 74.10 | 75.03 | **76.40** | **+2.30** | IDSW giảm từ `20 → 3`, IDF1 tăng `85.04% → 88.94%` |
| `MVI_39771` | 58.22 | **58.24** | 55.38 | -2.84 | IDSW `0`, FP `173 → 104`, nhưng FN tăng `1,359 → 1,481` |
| `MVI_39781` | 77.89 | **78.07** | 76.64 | -1.25 | IDSW giảm `7 → 2`, FP `402 → 284`, FN tăng `958 → 1,134` |
| `MVI_40991` | 60.60 | 60.59 | **60.82** | **+0.22** | IDSW `1 → 0`, AssA tăng `61.46% → 62.17%` |
| `MVI_63521` | 80.90 | 81.61 | **82.54** | **+1.64** | IDSW giảm `14 → 1`, FP giảm mạnh `1,493 → 946`, IDF1 `88.45% → 91.16%` |
| `MVI_63554` | 76.14 | 76.31 | **76.97** | **+0.83** | IDSW `3 → 0`, AssA `79.34% → 80.11%` |

* **Quy tắc chọn ứng viên (`SELECT_BYTE_POLICY = 'prefer_byte_if_close'`)**: Áp dụng hoàn toàn trên `Tune-8` trước khi mở `Hold-out 4`. Do **Tuned (BYTE)** có HOTA nằm sát trong biên cho phép (`72.72% >= 72.76% - 0.10%`, chênh lệch chỉ `-0.04%`), đồng thời thắng vượt trội cả 3 tiêu chí **MOTA** (`72.57% > 71.90%`), **IDF1** (`84.87% > 84.36%`) và **IDSW** (`7 < 40`, giảm **82.5%**) cùng tốc độ cao hơn (`149.30 > 146.31 FPS`), hệ thống chốt **`tuned_byte`** làm cấu hình khuyến nghị.

---

## 4. Kiểm chứng Độc lập trên Hold-out 4 & Tổng hợp Toàn bộ Tập Validation (12 Sequences)

Sau khi chốt quyết định trên `Tune-8`, cả 3 biến thể được chạy kiểm chứng một lần trên **4 chuỗi Hold-out** hoàn toàn mới ở chế độ `max_workers=1`, `--no-video`.

### 4.1. Chi tiết từng Sequence trên Hold-out 4

| Sequence | HOTA Base | HOTA No-BYTE | HOTA BYTE | ΔHOTA BYTE vs Base | ΔHOTA BYTE vs No-BYTE | IDF1 Base / No-BYTE / BYTE | MOTA Base / No-BYTE / BYTE | IDSW Base / No-BYTE / BYTE | FP Base / No-BYTE / BYTE | FN No-BYTE / BYTE | FPS No-BYTE / BYTE |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `MVI_20052` | 79.74 | 79.63 | **80.74** | **+1.00** | **+1.11** | 90.92 / 90.91 / **92.07** | 80.88 / 80.86 / **83.56** | 0 / 0 / 0 | 1,241 / 1,241 / **994** | 359 / 380 | **120.05** / 107.68 |
| `MVI_39811` | 73.43 | 73.32 | **74.04** | **+0.61** | **+0.71** | 88.64 / 88.55 / **89.17** | 74.79 / 74.62 / **76.13** | 0 / 0 / 0 | 141 / 141 / **133** | 11 / **10** | 211.22 / **269.89** |
| `MVI_40732` | 84.04 | 84.12 | **84.17** | **+0.13** | **+0.04** | 94.79 / 94.86 / **95.09** | 89.93 / 90.09 / **90.64** | 2 / 2 / **1** | 700 / 681 / **504** | 458 / 573 | 142.29 / **155.58** |
| `MVI_40871` | 76.06 | 75.97 | **76.60** | **+0.55** | **+0.64** | 79.67 / 79.56 / **80.75** | 66.72 / 66.75 / **67.07** | 13 / 12 / **11** | 2,746 / 2,739 / **2,258** | 9,425 / 9,792 | 84.88 / **97.66** |

### 4.2. Tổng hợp Trung bình trên Hold-out 4 & Toàn bộ Validation 12 Sequences

| Phạm vi đánh giá | Biến thể | HOTA (%) | Std | DetA (%) | AssA (%) | IDF1 (%) | MOTA (%) | IDSW | Frag | FP | FN | FPS (`--no-video`) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Hold-out 4** (4 seqs) | Baseline (No-BYTE) | 78.32 | 3.99 | 74.93 | 82.09 | 88.50 | 78.08 | 15 | 234 | 4,828 | 10,254 | 139.96 |
| **Hold-out 4** (4 seqs) | Tuned (No-BYTE) | 78.26 | 4.06 | 74.94 | 81.97 | 88.47 | 78.08 | 14 | **232** | 4,802 | **10,253** | 139.61 |
| **Hold-out 4** (4 seqs) | **Tuned (BYTE)** | **78.89** | **3.87** | **75.62** | **82.56** | **89.27** | **79.35** | **12** | 235 | **3,889** | 10,755 | **157.70** |
| **Val-12** (Toàn bộ) | Baseline (No-BYTE) | 74.40 | **7.35** | 72.22 | 76.94 | 85.49 | 73.85 | 65 | 851 | 12,700 | **19,335** | 140.41 |
| **Val-12** (Toàn bộ) | Tuned (No-BYTE) | 74.60 | 7.41 | 72.31 | 77.25 | 85.73 | 73.96 | 54 | 842 | 12,567 | 19,342 | 144.08 |
| **Val-12** (Toàn bộ) | **Tuned (BYTE)** | **74.78** | 8.05 | **72.51** | **77.42** | **86.34** | **74.83** | **19** | **786** | **10,359** | 20,369 | **152.10** |

**Phân tích khả năng khái quát hóa (Generalization)**:
* **Sự phân hóa rõ rệt trên dữ liệu chưa từng thấy**: Trong khi `Tuned (No-BYTE)` chỉ cải thiện trên `Tune-8` (`+0.32%`) nhưng giảm nhẹ trên `Hold-out 4` (`78.32% → 78.26%`, `-0.06%`), thì **`Tuned (BYTE)` thắng tuyệt đối 4/4 chuỗi Hold-out**, nâng HOTA trung bình từ `78.32% → 78.89%` (**+0.57%** so với Baseline, **+0.63%** so với No-BYTE), tăng MOTA **+1.27%**, giảm **19.45%** FP (`-939`) và giảm **20.0%** IDSW (`15 → 12`).
* **Hiệu năng khi có xuất video MP4 minh họa (`val_rem4_final_artifacts`)**: Ở bước lưu artifact đầy đủ cho `Tuned (BYTE)` trên Hold-out 4, tốc độ tính cả chi phí giải mã/vẽ box/mã hóa MP4 đạt `30.0 FPS` (`MVI_20052`), `38.5 FPS` (`MVI_39811`), `68.2 FPS` (`MVI_40732`) và `25.3 FPS` (`MVI_40871`) — trung bình **40.50 FPS**, vẫn vượt tốc độ thời gian thực `25 FPS` của video gốc.

---

## 5. Đóng băng Siêu tham số (Parameter Freeze) & Tái lập Thực nghiệm

Cấu hình chốt đã được đóng băng bất biến ở Cell 53 để phục vụ đánh giá duy nhất một lần trên tập Test:

* **Phiên bản đóng băng**: `ocsort-val-frozen-v1` (thời điểm UTC: `2026-11-21T13:16:12.683743+00:00`)
* **Biến thể & mã cấu hình**: `tuned_byte` — `dt0.40_mh2_ma30_iou0.40_in0.10_dlt3_af-iou_byte1`
* **Chính sách chọn**: `prefer_byte_if_close (tuned_byte)`
* **Trạng thái tập Test**: `test_set_touched = False`, khóa ghi đè `ALLOW_OVERWRITE_FROZEN = False`
* **Kiểm chứng nạp parser**: `FACTORY_PARSE_AND_CREATE_OK OC-SORT use_byte=True`

### Bảng đối chiếu Siêu tham số Baseline vs Đóng băng

| Siêu tham số | Baseline | Frozen (`ocsort-val-frozen-v1`) | Vai trò và lý do thay đổi |
| :--- | :---: | :---: | :--- |
| `det_thresh` | `0.05` | **`0.40`** | Nâng ngưỡng lọc box đầu vào lên 0.40 để loại bỏ nhiễu khi tạo track mới (giảm mạnh FP và IDSW). |
| `min_hits` | `3` | **`2`** | Giảm từ 3 xuống 2 do đầu vào đã có độ tin cậy cao (`>= 0.40`), giúp xác nhận xe thật nhanh hơn. |
| `max_age` | `30` | `30` | Giữ nguyên 30 frames (~1.2s ở 25 FPS); cân bằng tốt giữa giữ vết khi che khuất và tránh ghép nhầm. |
| `iou_threshold` | `0.30` | **`0.40`** | Siết ngưỡng IoU ghép cặp để hạn chế hoán đổi ID ở các cảnh ùn tắc/xe đi sát nhau. |
| `inertia` | `0.20` | **`0.10`** | Giảm phạt lệch hướng chuyển động OCM để thích nghi tốt hơn với xe chuyển làn/đổi góc nhìn. |
| `delta_t` | `3` | `3` | Giữ nguyên bước lùi 3 frames khi ước lượng vector vận tốc từ quan sát thực. |
| `asso_func` | `'iou'` | `'iou'` | Giữ nguyên IoU chuẩn vì GIoU/DIoU làm tăng ghép nhầm ở cảnh mật độ cao. |
| `use_byte` | `False` | **`True`** | Bật ghép 2 tầng BYTE để cứu lại các detection confidence thấp (`< 0.40`) cho các track đang hoạt động. |

### Hồ sơ tệp đóng băng & Checksum SHA-256
Lưu tại `/content/drive/MyDrive/CS331_Colab/results/tuning/ocsort_tuning_v1/frozen_for_test/`:

| Tên tệp | Vai trò | SHA-256 (rút gọn) |
| :--- | :--- | :--- |
| `ocsort_frozen_for_test.yaml` | Cấu hình OC-SORT sạch để chạy tập Test | `a407312598a8005c...655d4f86` |
| `evaluation_frozen_policy.yaml` | Policy lọc ignore regions & unannotated frames | `eb00f0eb8b2559d8...e3292768` |
| `metrics_frozen_policy.yaml` | Tham số chấm điểm TrackEval (`IoU=0.7`) | `ef8872bc89e4a4e4...a0c02397` |
| `classes_frozen.yaml` | Bảng ánh xạ 4 lớp phương tiện UA-DETRAC | `b50686f45c795264...20f6a8b6` |
| `detection_handoff_frozen.json` | Hợp đồng đầu vào detector YOLO26l E17 | `6a9ddca76fe3965b...6487438e` |
| `frozen_ocsort_config.json` | Manifest tổng hợp chỉ số Validation & chữ ký | `4157371515c43aea...64f948c6` |
| `SHA256SUMS.txt` | Bảng đối chiếu checksum toàn bộ gói đóng băng | — |

---

## 6. Thảo luận, Hạn chế & Gợi ý Biểu đồ cho Báo cáo

### 6.1. Thảo luận về Đánh đổi Precision / Recall (Case Study `MVI_39771`)
* Khi bật `use_byte=True` và nâng `det_thresh=0.40`, trên toàn bộ 12 chuỗi Validation, hệ thống cắt giảm được **2,341 False Positives** (`-18.4%`) và **46 ID Switches** (`-70.8%`), nhưng phải đánh đổi bằng việc tăng **1,034 False Negatives** (`+5.3%`).
* Độ trễ về Recall thể hiện rõ nhất ở chuỗi `MVI_39771` (`HOTA` giảm từ `58.22% → 55.38%`, `FN` tăng `1,359 → 1,481`). Nguyên nhân trực tiếp là do chuỗi này vốn đã bị detector bỏ sót nhiều (`2,506` detections so với `3,605` GT boxes), nên nhiều xe mới xuất hiện chỉ đạt confidence dưới `0.40` sẽ không đủ điều kiện khởi tạo track ở tầng 1 của BYTE.
* Tuy nhiên, xét trên phương diện tổng thể và đặc biệt trên **4 chuỗi Hold-out hoàn toàn độc lập**, lợi ích từ việc khử nhiễu nền và chống nhảy ID đã áp đảo hoàn toàn phần FN tăng thêm (giúp cả `HOTA`, `DetA`, `AssA`, `IDF1`, `MOTA` và `FPS` đều tăng đồng loạt).

### 6.2. Lưu ý về tính nhất quán dữ liệu trong Notebook
* Trong `oc_sort.ipynb`, phần output đang lưu ở các cell thăm dò ban đầu (**Cells 29–36**) thuộc một lần chạy baseline trước khi chuẩn hóa danh sách chuỗi (khi đó output lưu từng bao gồm 3 chuỗi `MVI_39811`, `MVI_40732`, `MVI_40871` và thiếu `MVI_39771`, `MVI_63554`), mặc dù phần code ở Cell 29 đã được cập nhật lại đúng danh sách `Tune-8`.
* Toàn bộ số liệu trình bày trong báo cáo này đều được trích xuất từ **quy trình tuning chính thức và cô lập ở Cells 41–53**, nơi `Tune-8` và `Hold-out 4` được tách rời hoàn toàn và kiểm chứng tự động bằng assert.

### 6.3. Danh mục Biểu đồ đã xuất sẵn trên Drive để chèn vào Báo cáo
Các biểu đồ độ phân giải cao (150 DPI) đã được notebook xuất sẵn tại `/content/drive/MyDrive/CS331_Colab/results/tuning/ocsort_tuning_v1/charts/`:

1. **`stage1_det_init.png`** *(Chèn vào mục Vòng 1)*: Heatmap `HOTA_mean`, `DetA_mean` theo `det_thresh × min_hits` và đồ thị phân tán đánh đổi `FP vs FN`.
2. **`stage2_main_effects.png`** *(Chèn vào mục Vòng 2)*: Biểu đồ đường phân tích ảnh hưởng trung bình (Main Effects) của `max_age`, `iou_threshold`, `inertia` lên `HOTA`, `AssA`, `IDF1`.
3. **`stage2_top10.png`** *(Chèn vào mục Vòng 2)*: Biểu đồ cột ngang đối chiếu Top-10 cấu hình Vòng 2 theo `HOTA vs AssA` và `IDSW vs Frag`.
4. **`stage3_motion_ocr.png`** *(Chèn vào mục Vòng 3)*: Heatmap `delta_t × asso_func` so sánh `HOTA_mean` và tổng `IDSW`.
5. **`stage4_val8_comparison.png`** *(Chèn vào mục Vòng 4)*: So sánh HOTA trên từng chuỗi `Tune-8` và heatmap `ΔHOTA` so với Baseline.
6. **`val_remaining4_comparison.png`** *(Chèn vào mục Hold-out 4)*: Biểu đồ đối chiếu 3 biến thể (`Baseline`, `Tuned No-BYTE`, `Tuned BYTE`) trên 3 chỉ số `HOTA`, `IDF1@0.7` và `IDSW` trên 4 chuỗi Hold-out.
