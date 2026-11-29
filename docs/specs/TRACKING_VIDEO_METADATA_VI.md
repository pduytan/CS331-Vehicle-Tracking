# Video tracking: class, detection confidence và ignore regions

Cập nhật **18/11/2026**. Đây là giai đoạn hoàn thiện metadata/hiển thị, trước
phân tích hoặc tuning. Không thêm grid search hay cell phân tích; hai notebook
giữ 14 cell. Kiểm tra đã chạy local trên fixture, chưa review video thật trên Colab.

## 1. Ý nghĩa thông tin trên video

```text
ID 17 | car (class=0) | det_conf=0.87
ID 18 | class=N/A | det_conf=N/A
```

- ID/box là kết quả tracker; class là dự đoán detector tại frame hiện tại.
- `det_conf` là confidence detection đã xác minh liên kết với track, không phải
  xác suất tracker giữ đúng danh tính. Không lấy IoU/Kalman hoặc hằng số làm score.
- Chưa có voting class theo quỹ đạo; class có thể đổi theo frame.
- Metadata chưa biết để N/A; dữ liệu lưu dùng None/ô rỗng, score MOT là -1 nếu thiếu.
- Ignore tô đỏ mờ, viền đỏ, nhãn `IGNORE (display only)`. Đây là overlay để review,
  không loại detection/track. Evaluation vẫn lọc prediction theo policy cũ.

## 2. Nguồn class và score

DeepSORT nhận metadata của detection được ghép trong frame hiện tại từ API
`deep-sort-realtime`. OC-SORT native chỉ trả xyxy+ID, nên project có extension
`ocsort_metadata.py`: lớp track kế thừa lưu bản sao observation truyền vào
constructor và update, kể cả track vừa sinh trong warm-up.

Extension chạy **nguyên bytecode update** của commit đã pin với dictionary globals
riêng, thay constructor bằng lớp ghi trace. Không monkey-patch module upstream,
không đổi assignment, Kalman state, thời điểm xuất hay ID counter. Ba file thuật
toán vendored và checksum giữ nguyên. Chỉ hỗ trợ update() class-agnostic; không
dùng update_public(). Các instance chạy tuần tự như giới hạn ID counter hiện tại.

Adapter lấy observation theo ID native và đối chiếu **chính xác xyxy+score** với
input của frame, không chạy IoU/Hungarian lần hai để đoán detection. Một candidate:
lấy class/score/index. Nhiều candidate cùng box+score: confidence vẫn là score quan
sát thật, class chỉ được lấy khi mọi candidate cùng class; nếu khác class thì
class để N/A. Index mơ hồ để trống. Không có trace xác minh thì để metadata thiếu.

## 3. File và đầu ra

| File | Chức năng |
|---|---|
| `src/tracking/ocsort_metadata.py` | Thu observation trace riêng, không sửa upstream |
| `src/tracking/ocsort_adapter.py` | Liên kết observation thực với detection input |
| `src/tracking/deepsort_adapter.py` | Đánh dấu nguồn metadata detection đã ghép |
| `src/tracking/types.py` | Track có nguồn metadata và detection index tùy chọn |
| `src/tracking/export_mot.py` | Giữ MOT 10 cột; thêm provenance vào CSV chi tiết |
| `src/tracking/visualization.py` | Vẽ nhãn/ignore trên bản sao ảnh, tùy chọn hiển thị |
| `src/data/ignore_regions.py` | Đọc vùng đúng sequence cho overlay; filter evaluation giữ nguyên |
| `scripts/run_tracking.py`, `src/tracking/factory.py` | Truyền mapping/ignore, ghi nguồn score và report |

CSV chi tiết giữ các cột cũ và thêm `metadata_source`, `source_detection_index` ở
cuối. Index bắt đầu từ 0 trong danh sách detection của frame đó, không phải số
dòng toàn CSV. Các nguồn:

| metadata_source | Ý nghĩa |
|---|---|
| `matched_detection` | Metadata từ API DeepSORT của detection đã ghép |
| `ocsort_observation_exact` | Observation khớp duy nhất một detection |
| `ocsort_observation_ambiguous` | Detection trùng năm giá trị, không chọn tùy ý index/class |
| `unknown` | Không có liên kết xác minh được |

MOT vẫn 10 cột, ba cột cuối -1; không chèn class/visibility. Score có thể được
bổ sung bằng confidence detection thật, nên hash TXT run mới có thể khác. Geometry,
ID và metric input không đổi vì thêm metadata; evaluator không lọc thêm score.
Giữ baseline cũ để đối chiếu. Video/CSV cũ không tự có metadata mới.

## 4. Chạy trên Colab

```yaml
visualization:
  show_class: true
  show_confidence: true
  show_ignore_regions: true
  ignored_regions_file: /content/.../canonical/ignored_regions.csv
```

Cell 6 của hai notebook tự điền đường dẫn từ dataset đã stage. Cell 9 kiểm tra
trạng thái/hash nguồn ignore và thống kê metadata. Bỏ kiểm tra cũ của OC-SORT
vốn yêu cầu mọi confidence phải thiếu.

1. Lưu code, chờ watcher và Google Drive đồng bộ.
2. Cập nhật Cell 6 và Cell 9 trên tab Colab đang mở, hoặc mở bản notebook mới.
3. Chạy Cell 4 tạo run mới → 5 → 6 → 7–14 theo các điểm review.
4. Xem video và kiểm tra `visualization`, `metadata_sources`,
   `track_rows_with_class`, `counts.track_rows_without_confidence` trong report.

Standalone YAML với đường dẫn ignore null ghi `not_configured`; không tự suy
vùng ignore. Header-only CSV hợp lệ khi không có vùng; file sai/mất sẽ báo lỗi.
Các boolean chỉ điều khiển hiển thị. Không đưa ảnh đã tô vào DeepSORT để trích
đặc trưng; không thay class-agnostic association, GT/frame mask hay ignore policy.

Muốn metadata OC-SORT đầy đủ cần chạy lại tracking với trace mới. Không ghi đè
video/MOT baseline. Không dùng GT class để lấp class thiếu.

## 5. Kiểm tra

`tests/test_tracking_metadata.py` so output và Kalman state với native trên clutter,
gap và BYTE bật/tắt; kiểm tra birth, detection trùng, N/A, overlay không sửa ảnh/
Track và metric input không đổi. Bộ kiểm thử gốc đạt 107 tests; sáu test metadata
đạt sau thay đổi nhãn nền tối. Đã xem ảnh frame giải mã từ video fixture 960×540
tại `outputs/metadata_visual_demo/metadata_demo_2f7098d2/preview.png`: thấy class,
det_conf và vùng ignore; video đủ sáu frame. Đây là kết quả local, chưa xác nhận
dataset thật trên Colab sau cập nhật này.
