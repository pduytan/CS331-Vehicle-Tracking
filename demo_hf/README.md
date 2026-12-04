---
title: YOLO26-L Vehicle Detection & Tracking
emoji: 🚗
colorFrom: blue
colorTo: indigo
sdk: gradio
sdk_version: 5.29.0
app_file: app.py
suggested_hardware: zero-a10g
short_description: YOLO26-L + OC-SORT / DeepSORT / UCMCTrack on ZeroGPU
---

# YOLO26-L Vehicle Detection & Tracking Demo (Hugging Face Spaces / ZeroGPU)

Ứng dụng demo Gradio cho bài toán phát hiện và theo dõi đa phương tiện (`car`, `bus`, `van`, `others`), tái sử dụng trực tiếp logic inference và tracker adapters từ codebase chính (`src/tracking/` & `configs/`).

## Kết quả Benchmark trên UA-DETRAC Test-40 (Protocol v2)

| Thuật toán Tracker | HOTA | IDF1 | MOTA | IDSW | Tốc độ Tracking |
|---|---|---|---|---|---|
| **UCMCTrack (E10 Tuned)** | **79.02%** | **87.74%** | 82.44% | **296** | — |
| **OC-SORT (Frozen Val-12)** | 78.26% | 86.91% | **82.49%** | 305 | **124.54 FPS** (CPU) |
| **DeepSORT (Frozen Val-12 · MobileNetV2)** | 77.94% | 86.10% | 81.99% | 858 | 6.20 FPS (T4 GPU) |

## Tính năng chính
- **Detector:** `YOLO26-L` (`E10-yolo26l-full-masked-rfs`, `imgsz=960`, class-agnostic NMS, tự động đồng bộ ngưỡng `conf` chuẩn theo tracker: `0.40` cho UCMCTrack & DeepSORT, `0.50` cho OC-SORT Frozen Val-12).
- **Trackers (Frozen E10):**
  - `UCMCTrack (E10 Tuned · HOTA 79.02%)` — cấu hình E10 single-class v2 (`a7e561399cb53469`) từ `configs/frozen/ucmctrack/ucmctrack_frozen_for_test.yaml`, đi kèm bộ calibration 100/100 camera đã review (`demo_hf/calibration/registry_reviewed_h100_4f0dde18.json`), tùy chọn Camera Motion Compensation (CMC) và lớp phủ **Ground-Plane Calibration Overlay**.
  - `OC-SORT (Frozen Val-12 · HOTA 78.26% · 125 FPS)` — cấu hình đóng băng `configs/frozen/ocsort/ocsort_frozen_for_test.yaml`, tự động điều chỉnh `max_age` theo `frame_stride`.
  - `DeepSORT (Frozen Val-12 · HOTA 77.94% · MobileNetV2)` — cấu hình đóng băng `configs/frozen/deepsort/deepsort_frozen_for_test.yaml`, tách riêng MobileNetV2 GPU FP32 embedder và state Kalman cô lập theo từng request.
- **Chất lượng hiển thị & phân tích CV nâng cao:**
  - **Ổn định nhãn lớp theo Track ID:** luôn dùng biểu quyết đa số có trọng số độ tin cậy theo toàn bộ vòng đời track để triệt tiêu nhấp nháy nhãn/màu giữa các frame.
  - **Vẽ quỹ đạo thông minh:** lọc jitter cho xe đứng yên, tách đoạn khi có bước nhảy tọa độ lớn (ID switch/occlusion) và vẽ nét mờ dần theo thời gian.
  - **Hộp nhãn tương phản cao, chống rung & HUD bán trong suốt:** làm mượt bbox hiển thị thích ứng theo tốc độ (display-only, không làm sai lệch tọa độ MOT/CSV), khóa vị trí nhãn bằng hysteresis để tránh nhảy lên/xuống khi hai xe chồng lấn, hỗ trợ tùy chọn hiển thị `conf`.
  - **Tô che & lọc Ignored Regions UA-DETRAC (Chế độ 1):** tự động nhận diện sequence `MVI_xxxxx` từ `demo_hf/calibration/ignored_regions.csv`, tô xám bán trong suốt và lọc hậu kỳ các track giao vùng ignore `>= 50%` (giữ nguyên video ngoài UA-DETRAC).
  - **Tab So sánh trực tiếp 2 Trackers (1 lần GPU):** chạy YOLO26-L duy nhất 1 lần rồi xuất video ghép song song (side-by-side H.264), bảng chỉ số đối chiếu và biểu đồ độ ổn định Track ID.
  - **Xuất dữ liệu & Biểu đồ:** xuất video **H.264 (`libx264`, `yuv420p`)**, file chuẩn **MOT `.txt`**, bảng **`_details.csv`** đầy đủ `class_id`/`class_name` và biểu đồ **Matplotlib** lưu lượng theo thời gian.

---

## Cách cấu hình Weights (`best.pt`)

`pipeline.py` tự động tìm checkpoint theo thứ tự ưu tiên:
1. Biến môi trường `MODEL_WEIGHTS_PATH`
2. File cục bộ `demo_hf/weights/best.pt` (hoặc `weights/best.pt`)
3. Tải tự động từ Hugging Face Model Hub bằng `huggingface_hub.hf_hub_download` theo biến môi trường:
   - `HF_MODEL_REPO` (ví dụ: `<username>/<model-repo>`)
   - `HF_MODEL_FILENAME` (mặc định: `best.pt`)
   - `HF_TOKEN` *(tùy chọn nếu repo Model ở chế độ private)*

---

## Cách Deploy lên Hugging Face Spaces (ZeroGPU)

Vì mã nguồn demo nằm gọn trong `demo_hf/` để tách biệt với phần train/eval, dùng script đi kèm để gom các file cần thiết thành một thư mục Space độc lập (chỉ gồm `demo_hf/` + `src/tracking/` + các file YAML cần thiết trong `configs/`):

```bash
python demo_hf/prepare_space.py --output ../space_bundle
```

Sau đó đẩy toàn bộ nội dung `../space_bundle` lên repository Hugging Face Space của bạn (chọn **Gradio + ZeroGPU**), và thiết lập **Space Variable** `HF_MODEL_REPO=<username>/<model-repo>` trong phần **Settings -> Variables and secrets** của Space.

---

## Chạy thử ở Local hoặc Google Colab

### 1. Chạy Local
Đặt `best.pt` vào `demo_hf/weights/best.pt` (hoặc set `HF_MODEL_REPO`), rồi chạy:
```bash
pip install -r demo_hf/requirements.txt gradio
python demo_hf/app.py
```

### 2. Chạy trên Google Colab
```bash
pip install -r demo_hf/requirements.txt gradio
GRADIO_SHARE=1 HF_MODEL_REPO="<username>/<model-repo>" python demo_hf/app.py
```
Mở đường dẫn `*.gradio.live` hiển thị trong output để dùng trực tiếp trên trình duyệt.
