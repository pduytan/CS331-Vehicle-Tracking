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

## Tính năng chính
- **Detector:** `YOLO26-L` (`E10-yolo26l-full-masked-rfs`, `imgsz=960`, class-agnostic NMS, mặc định `conf=0.40`).
- **Trackers (Frozen E10):**
  - `UCMCTrack (E10 Tuned · HOTA 79.02%)` — cấu hình E10 single-class v2 (`a7e561399cb53469`) từ `configs/frozen/ucmctrack/ucmctrack_frozen_for_test.yaml`, đi kèm bộ calibration 100/100 camera đã review (`demo_hf/calibration/registry_reviewed_h100_4f0dde18.json`) và tùy chọn Camera Motion Compensation (CMC). Tự động nhận diện tên sequence `MVI_xxxxx` trong tên file video UA-DETRAC; với video ngoài UA-DETRAC sẽ dùng homography phối cảnh mặc định kèm cảnh báo trên UI.
  - `OC-SORT (Frozen Val-12)` — cấu hình đã tuning & đóng băng từ `configs/frozen/ocsort/ocsort_frozen_for_test.yaml`.
  - `DeepSORT (Frozen Val-12 · MobileNetV2)` — cấu hình đóng băng `configs/frozen/deepsort/deepsort_frozen_for_test.yaml`, tách riêng MobileNetV2 GPU FP32 embedder và state Kalman cô lập theo từng request.
- **Xử lý video chuẩn trình duyệt:** tự động giới hạn & cảnh báo khi video vượt `30s / 750 frames`, re-encode đầu ra sang **H.264 (`libx264`, `yuv420p`)**, vẽ quỹ đạo + Track ID tùy chọn, bảng thống kê phương tiện duy nhất theo lớp và xuất file chuẩn **MOT `.txt`**.

---

## Cách cấu hình Weights (`best.pt`)

`pipeline.py` tự động tìm checkpoint theo thứ tự ưu tiên:
1. Biến môi trường `MODEL_WEIGHTS_PATH`
2. File cục bộ `demo_hf/weights/best.pt` (hoặc `weights/best.pt`)
3. Tải tự động từ Hugging Face Model Hub bằng `huggingface_hub.hf_hub_download` theo biến môi trường:
   - `HF_MODEL_REPO` (ví dụ: `<username>/<model-repo>`)
   - `HF_MODEL_FILENAME` (mặc định: `best.pt`)
   - `HF_TOKEN` *(tùy chọn nếu repo Model ở chế độ private)*

*(Bạn cũng có thể điền trực tiếp `<username>/<model-repo>` vào `DEFAULT_HF_MODEL_REPO` trong `demo_hf/pipeline.py`.)*

---

## Cách Deploy lên Hugging Face Spaces (ZeroGPU)

Vì mã nguồn demo nằm gọn trong `demo_hf/` để tách biệt với phần train/eval, dùng script đi kèm để gom các file cần thiết thành một thư mục Space độc lập (chỉ gồm `demo_hf/` + `src/tracking/` + 3 file YAML cần thiết trong `configs/`):

```bash
python demo_hf/prepare_space.py --output ../space_bundle
```

Sau đó đẩy toàn bộ nội dung `../space_bundle` lên repository Hugging Face Space của bạn (chọn **Gradio + ZeroGPU**), và thiết lập **Space Variable** `HF_MODEL_REPO=<username>/<model-repo>` trong phần **Settings -> Variables and secrets** của Space.

---

## Chạy thử ở Local hoặc Google Colab

### 1. Chạy Local
Đặt `best.pt` vào `demo_hf/weights/best.pt` (hoặc set `HF_MODEL_REPO`), rồi chạy:
```bash
pip install -r demo_hf/requirements.txt
python demo_hf/app.py
```
*(Nếu môi trường chưa có PyTorch/Gradio, cài thêm `pip install torch torchvision gradio`.)*

### 2. Chạy trên Google Colab
```bash
pip install -r demo_hf/requirements.txt gradio
GRADIO_SHARE=1 HF_MODEL_REPO="<username>/<model-repo>" python demo_hf/app.py
```
Mở đường dẫn `*.gradio.live` hiển thị trong output để dùng trực tiếp trên trình duyệt.
