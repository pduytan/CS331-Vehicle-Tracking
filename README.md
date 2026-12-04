# CS331-Vehicle-Tracking — Vehicle Detection & Multi-Object Tracking on UA-DETRAC

Benchmark có kiểm soát cho bài toán **Phát hiện và Theo dõi Đa Phương tiện (Vehicle Detection & Multi-Object Tracking)** trên bộ dữ liệu **UA-DETRAC**, kết hợp bộ phát hiện **YOLO26-L** tinh chỉnh có chủ đích (**`E10-yolo26l-full-masked-rfs`**) với ba thuật toán theo dõi đa hướng tiếp cận trên **cùng một bộ Detection Cache thống nhất**:

- **DeepSORT** (`deep-sort-realtime`, Motion + MobileNetV2 Appearance Embedding GPU FP32)
- **OC-SORT** (`noahcao/OC_SORT`, Observation-Centric Motion, ORU/OCR & DIoU Association)
- **UCMCTrack** (`corfyi/UCMCTrack` + wrapper `zaabinh/CS331-Vehicle-Tracking`, Camera Motion Compensation + Ground-Plane Homography Uncertainty)

---

## 1. Kiến trúc Pipeline Tổng thể

```mermaid
flowchart LR
    D["UA-DETRAC v1.1 / v1.2_masked_rfs<br/>(48 Train / 12 Val / 40 Test, 960x540 @ 25 FPS)"] --> Y["YOLO26-L Detector (E10)<br/>Masked Ignore + Targeted RFS"]
    Y --> C["Shared Detection Cache<br/>(100 CSV, conf=0.05, Class-Agnostic NMS 0.70)"]
    C --> A["Canonical Detection & Adapters<br/>(N x 6 XYXY + Frame Continuity)"]
    A --> T1["DeepSORT<br/>(Kalman + MobileNetV2 GPU FP32)"]
    A --> T2["OC-SORT<br/>(OCM + ORU + DIoU, Tuned No-BYTE)"]
    A --> T3["UCMCTrack<br/>(4-pt Homography + CMC + Mahalanobis)"]
    H["Homography Calibration<br/>(registry_reviewed_h100_4f0dde18.json: 100/100 reviewed)"] --> T3
    T1 --> E["TrackEval Protocol v2<br/>(Filter >=50% Ignore on GT & Pred, Annotated Frames, IoU=0.70)"]
    T2 --> E
    T3 --> E
```

**Ba nguyên tắc tái lập (Strict Protocol)**:
1. **Sequence-level Split (không rò rỉ dữ liệu)**: Tách `60` sequence train chính thức thành **`48` Train / `12` Validation** (gồm `8` Tune + `4` Hold-out) theo từng video sequence; **`40` Official Test** chỉ mở 1 lần sau khi cả Detector và 3 Tracker đã đóng băng cấu hình (`SHA256SUMS.txt`).
2. **Same Detection Cache**: Cả 3 tracker tiêu thụ cùng một bộ `detections_E10-yolo26l-full-masked-rfs_best_nmsTrue` (`filter_ignored_regions_in_csv=false`, giữ nguyên `100` sequences).
3. **Unified TrackEval (Protocol v2)**: Áp dụng đối xứng chính sách lọc vùng ignore (`≥ 50%` overlap trên cả GT và predictions — loại `49.689` GT ignore trên Test-40: `675.774 → 626.085`), reset trạng thái `CLEAR` ở frame rỗng, chỉ đánh giá `annotated frames`, tổng hợp toàn tập bằng `TrackEval.combine_sequences`, quy `class_agnostic` (`evaluation_class_id=1`) và khóa ngưỡng `CLEAR/Identity IoU=0.70` cùng dải `HOTA` chuẩn.

---

## 2. Kết quả Chính đã Xác minh

### 2.1. Bộ Phát hiện YOLO26-L (`E10-yolo26l-full-masked-rfs`, Lean Eval `conf=0.25`, `nms=True`)

> **4 độ đo chính**: `mAP@0.5`, `mAP@0.5:0.95`, `Precision`, `Recall` (phụ trợ tham chiếu UA-DETRAC: `AP@0.7`, `vehicle_AP@0.7`). Chi tiết diễn biến 11 thử nghiệm `E1 → E10` xem tại [`docs/reports/bao_cao_detector_yolo26.md`](docs/reports/bao_cao_detector_yolo26.md).

| Tập đánh giá | Frames / GT Boxes | `mAP@0.5` | `mAP@0.5:0.95` | `Precision` | `Recall` | Phụ trợ: `AP@0.7` / `veh@0.7` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Validation (12 seqs)** | `15.274` / `124.562` | **91,64%** | **74,18%** | **81,88%** | **90,10%** | `84,96%` / `89,54%` |
| **Official Test (40 seqs)** | `56.167` / `675.774` | **84,18%** | **65,98%** | **80,90%** | **83,19%** | `79,96%` / `89,07%` |

**Per-class Test (`40 seqs`, `AP@0.5 / AP@0.5:0.95 / P / R`)**:
- `car` (`548.555` GT): `94,23% / 71,59% / 88,72% / 89,87%`
- `bus` (`71.785` GT): `94,86% / 75,19% / 81,97% / 92,31%`
- `van` (`38.519` GT): `74,13% / 58,72% / 67,67% / 79,72%`
- `others` (`16.915` GT): `73,52% / 58,41% / 85,25% / 70,87%`

### 2.2. Kết quả Tuning & Đóng băng trên Validation (`E10` Detection Cache)

| Tracker | Trạng thái / Phiên bản | Tập đánh giá | `HOTA` | `DetA` | `AssA` | `IDF1` | `MOTA` | `IDSW` | `FPS` (Tracking) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **OC-SORT Baseline** | Đối chứng | Val-12 (`E10`) | `70,55%` | `65,82%` | `76,22%` | `79,65%` | `60,26%` | `150` | `123,81` |
| **OC-SORT Frozen (`No-BYTE`)** | **Đã đóng băng (`ocsort-val-frozen-v1`)** | Val-12 (`E10`) | **75,43%** | **72,79%** | **78,52%** | **86,86%** | **74,87%** | **12** | **179,80** |
| **OC-SORT Frozen (Hold-out 4)** | Kiểm chứng Hold-out | Hold-out 4 (`E10`) | `79,64%` | — | — | `90,84%` | `82,27%` | `3` | `180,67` |
| **DeepSORT Baseline** | Đối chứng | Val-12 (`E10`) | `67,71%` | `65,30%` | `72,61%` | `76,17%` | `52,76%` | `283` | — |
| **DeepSORT Frozen (GPU FP32)** | **Đã đóng băng (`deepsort-val-frozen-v3`)** | Val-12 (`E10`) | `74,74%` | `72,01%` | `76,82%` | `85,82%` | `73,37%` | `58` | — |
| **DeepSORT Frozen (Hold-out 4)** | Kiểm chứng Hold-out (`a30_i3_u0_80_c0_50_dt0_40`) | Hold-out 4 (`E10`) | `78,55%` | `75,90%` | `81,60%` | `89,51%` | `80,89%` | `20` | `11,79` |
| **UCMCTrack (`e10_singleclass_v2`)** | **Đã đóng băng (`ucmctrack-val12-e10-singleclass-v2`)** | Val-12 (`100/100` camera reviewed) | *Chốt cấu hình `a7e561399cb53469` tại [`configs/frozen/ucmctrack/`](configs/frozen/ucmctrack/)* | — | — | — | — | — | — |

### 2.3. Official Test-40 Benchmark (Protocol v2 — `test_eval_run_02_e10_v2`)

> Đánh giá công bằng một lần trên `40` chuỗi Official Test với cùng Detection Cache `E10`, lọc đối xứng vùng ignore (`675.774 → 626.085` GT), `CLEAR` empty-frame reset và `TrackEval.combine_sequences` (`IoU=0.70`, `class_agnostic`).

| Tracker | Cấu hình đóng băng | `HOTA` | `DetA` | `AssA` | `IDF1` | `MOTA` | `IDSW` | Tốc độ Tracking |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **UCMCTrack (`E10 Tuned`)** | `ucmctrack-val12-e10-singleclass-v2` (`a7e561399cb53469`) | **79,02%** | `77,13%` | `81,43%` | **87,74%** | `82,44%` | **296** | — |
| **OC-SORT (`Frozen Val-12`)** | `ocsort-val-frozen-v1` (`No-BYTE`, `dt=0.50`, `diou=0.40`) | `78,26%` | — | — | `86,91%` | **82,49%** | `305` | **124,54 FPS** (CPU) |
| **DeepSORT (`Frozen Val-12`)** | `deepsort-val-frozen-v3` (`MobileNetV2 GPU FP32`, `dt=0.40`) | `77,94%` | — | — | `86,10%` | `81,99%` | `858` | `6,20 FPS` (T4 GPU) |

---

## 3. Cấu trúc Thư mục Dự án

```text
CS331-Vehicle-Tracking/
├── README.md                          # Tổng quan kiến trúc, kết quả & hướng dẫn dự án
├── LICENSE                            # Giấy phép MIT (giữ riêng license vendor OC-SORT)
├── .gitignore                         # Loại trừ .zip (~3 GB), trọng số .pt, video & backups
├── requirements.txt                   # Dependencies cốt lõi + DeepSORT 1.3.2
├── requirements-ocsort.txt            # Dependencies riêng OC-SORT (filterpy, scipy, ...)
├── requirements-metrics.txt           # TrackEval 1.3.0 (tương thích NumPy 2.x)
├── colab_source_manifest.json         # Manifest & SHA-256 dùng cho sync_colab_code.py
│
├── notebooks/                         # Pipeline Colab thực nghiệm theo thứ tự 01 -> 04
│   ├── 01_detector_yolo26.ipynb       # Chuẩn bị v1.2_masked_rfs, train E1-E10, Lean Eval & CSV Export
│   ├── 02_deepsort_tuning.ipynb       # Grid Search DeepSORT (GPU FP32 Opt 2) & parameter freeze
│   ├── 03_ocsort_tuning.ipynb         # Tuning 4 vòng OC-SORT trên E10 (Tune-8 + Hold-out 4 + freeze)
│   └── 04_multi_tracker_test.ipynb    # Benchmark 3 tracker đóng băng trên 40 seq Test chính thức
│
├── src/                               # Thư viện Python dùng chung (Data, Datasets, Tracking, Eval)
│   ├── data/                          # Parser UA-DETRAC XML, split, ignore regions, YOLO/MOT export
│   ├── datasets/                      # SequenceReader đọc khung hình, seqinfo.ini & GT thống nhất
│   ├── tracking/                      # DetectionCache, Factory, Adapters, Visualization & vendor OC-SORT
│   └── evaluation/                    # Prepare evaluation, TrackEval adapter & protocol runner
│
├── scripts/                           # CLI scripts chạy chuẩn bị dữ liệu, tracking & đánh giá
├── configs/                           # YAML chuẩn của project + các gói cấu hình đóng băng Test
│   ├── data/                          # classes.yaml, official_sequences.yaml, preprocessing.yaml, split.yaml
│   ├── calibration/ucmctrack/         # registry_reviewed_h100_4f0dde18.json (100/100 camera reviewed)
│   ├── deepsort.yaml                  # Baseline DeepSORT config
│   ├── ocsort.yaml                    # Baseline OC-SORT config
│   ├── evaluation.yaml / metrics.yaml # Policy đánh giá chuẩn
│   └── frozen/
│       ├── deepsort/                  # Gói đóng băng deepsort-val-frozen-v3 (6 files + SHA256SUMS.txt)
│       ├── ocsort/                    # Gói đóng băng ocsort-val-frozen-v1 (6 files + SHA256SUMS.txt)
│       └── ucmctrack/                 # Gói đóng băng ucmctrack-val12-e10-singleclass-v2 (6 files + SHA256SUMS.txt)
│
├── demo_hf/                           # Ứng dụng Gradio ZeroGPU demo 3 tracker & so sánh side-by-side
│   ├── app.py                         # Giao diện Gradio (Single Tracker + Compare 2 Trackers)
│   ├── pipeline.py                    # YOLO26-L FP16 GPU + CPU tracking, ignore mask, H.264, MOT/CSV export
│   ├── ucmc_runner.py                 # GroundMapper, LK+RANSAC GMC & homography resolver cho UCMCTrack
│   ├── prepare_space.py               # Đóng gói Space bundle độc lập để deploy lên Hugging Face Spaces
│   ├── calibration/                   # registry_reviewed_h100_4f0dde18.json & ignored_regions.csv (95 seqs)
│   ├── vendor/ucmctrack/              # Mã nguồn UCMCTrack (corfyi/UCMCTrack) cô lập theo request
│   └── README.md                      # Hướng dẫn cài đặt, biến môi trường & deploy ZeroGPU
│
├── calibration/ucmctrack/             # Ma trận Homography v1 & tứ giác draft tham chiếu ban đầu
│   ├── cameras_approved_h_v1.json     # 12/12 Val + 10/40 Test reviewed homographies
│   ├── test_camera_drafts.json        # 30/40 Test road-plane quadrilaterals (draft auto-fit)
│   └── README_CALIBRATION.txt
│
├── splits/                            # Danh sách 48 train / 12 val / 40 test sequences
├── experiments/                       # Log & metrics nhẹ đã trích xuất (không chứa .pt/.zip)
│   ├── detector/                      # E1..E10 args.yaml, results.csv, val/test_metrics_new.json
│   └── tracking/ocsort_e10_val12/     # Toàn bộ CSV/JSON tổng hợp 4 vòng tuning OC-SORT trên E10
│
└── docs/
    ├── reports/                       # Báo cáo thực nghiệm & cẩm nang thuyết trình/phản biện
    │   ├── bao_cao_detector_yolo26.md
    │   ├── bao_cao_tune_oc_sort.md    # Báo cáo lưu trữ lịch sử phiên tuning OC-SORT trên E17 (2026-11-21)
    │   └── YOLO26_Defense_Presentation_Guide.md
    └── specs/                         # Đặc tả hợp đồng dữ liệu, hướng dẫn setup & UCMC patches
        ├── diagrams/
        ├── DATA_DESCRIPTION.md
        ├── DETECTION_TRACKING_CONTRACT_VI.md
        ├── COLAB_DETECTOR_DEEPSORT_VI.md
        ├── OCSORT_SETUP_VI.md
        ├── TRACKING_VIDEO_METADATA_VI.md
        ├── TEAM_USAGE_GUIDE.md
        └── UCMC_LOCAL_PATCHES.md
```

---

## 4. Phân chia Dữ liệu & Lưu trữ Artifact nặng

- **Dữ liệu gốc & Split (`splits/`)**: `48` Train (`train_stride=5`, `13.376` ảnh) / `12` Validation (`val_stride=1`, `15.274` ảnh, gồm `8` Tune Nhóm A+B và `4` Hold-out) / `40` Official Test (`test_stride=1`, `56.167` ảnh, `675.774` GT boxes).
- **Artifacts nặng giữ trên Google Drive** *(không đẩy trực tiếp lên GitHub nhằm giữ repo nhẹ và tuân thủ giới hạn dung lượng)*:
  - Dataset tarballs (`ua_detrac_detection_v1.1.tar`, `ua_detrac_tracking_gt_v1.1.tar`, `ua_detrac_metadata_v1.1.tar`).
  - Trọng số `.pt` (`E1–E10`, checkpoint chốt `E10-yolo26l-full-masked-rfs/weights/best.pt` – `50,54 MB`, SHA-256 `8c5bd98d...`).
  - Toàn bộ thư mục `.zip` raw detector runs (`detector-experiments/`) và thư mục Detection Cache CSV (`100` sequences, `4.1M+` boxes).

---

## 5. Cài đặt & Quy trình Chạy Thực nghiệm

### Cài đặt môi trường Python (khuyến nghị Colab GPU L4 / T4 hoặc Python 3.10+)

```bash
pip install -r requirements.txt -r requirements-ocsort.txt
```

### Thứ tự chạy Notebook trên Google Colab

1. [`notebooks/01_detector_yolo26.ipynb`](notebooks/01_detector_yolo26.ipynb): Tạo dữ liệu `v1.2_masked_rfs` (tô xám vùng ignore + Targeted RFS), huấn luyện `E10-yolo26l-full-masked-rfs`, chạy Lean Evaluation (`val_metrics_new.json` / `test_metrics_new.json`) và xuất Detection Cache `100` sequence.
2. [`notebooks/02_deepsort_tuning.ipynb`](notebooks/02_deepsort_tuning.ipynb): Chạy Grid Search Stage 1A (`max_age`, `n_init`, `max_iou_distance`) → Stage 1B (`max_cosine_distance`) → Nhóm B → Hold-out 4 với MobileNetV2 GPU FP32 và đóng băng `deepsort_frozen_for_test.yaml`.
3. [`notebooks/03_ocsort_tuning.ipynb`](notebooks/03_ocsort_tuning.ipynb): Chạy tuning 4 vòng OC-SORT + BYTE ablation trên `E10`, đóng băng `configs/frozen/ocsort/ocsort_frozen_for_test.yaml`.
4. [`notebooks/04_multi_tracker_test.ipynb`](notebooks/04_multi_tracker_test.ipynb): Nạp `3` gói frozen config + `SHA256SUMS.txt` + `calibration/ucmctrack/`, chạy đồng thời DeepSORT, OC-SORT, UCMCTrack trên `40` Official Test sequences với cùng Detection Cache và đánh giá qua `TrackEval`.

### Ví dụ chạy CLI cục bộ trên 1 sequence

```bash
python scripts/run_tracking.py --config path/to/tracking_sequence.yaml
python scripts/prepare_evaluation.py --config path/to/eval_sequence.yaml
python scripts/evaluate_tracking.py --config path/to/metrics_sequence.yaml
```

### Chạy Demo Gradio (`demo_hf/`)

Xem chi tiết tại [`demo_hf/README.md`](demo_hf/README.md). Để chạy cục bộ (yêu cầu đặt `best.pt` vào `demo_hf/weights/best.pt` hoặc cấu hình `HF_MODEL_REPO`):

```bash
pip install -r demo_hf/requirements.txt gradio
python demo_hf/app.py
```

Hoặc đóng gói thành thư mục độc lập để deploy lên Hugging Face Spaces (ZeroGPU):

```bash
python demo_hf/prepare_space.py --output ../space_bundle
```

---

## 6. Nguồn tham khảo & Upstream Credits

- **Dataset**: [UA-DETRAC Benchmark](https://detrac-db.rit.albany.edu/)
- **Detector**: [Ultralytics YOLO26](https://github.com/ultralytics/ultralytics)
- **Trackers**:
  - [deep-sort-realtime](https://github.com/levan92/deep_sort_realtime)
  - [noahcao/OC_SORT](https://github.com/noahcao/OC_SORT) (`src/tracking/_vendor/ocsort/`)
  - [corfyi/UCMCTrack](https://github.com/corfyi/UCMCTrack) & calibration/wrapper repo [zaabinh/CS331-Vehicle-Tracking](https://github.com/zaabinh/CS331-Vehicle-Tracking)
- **Evaluator**: [JonathonLuiten/TrackEval](https://github.com/JonathonLuiten/TrackEval) (`trackeval==1.3.0`)
