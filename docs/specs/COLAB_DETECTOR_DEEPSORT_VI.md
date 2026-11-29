# Colab: sửa code trong VS Code rồi chạy lại, không upload ZIP

Notebook: [DeepSORT_Detector_Validation.ipynb](../notebooks/tracking/DeepSORT_Detector_Validation.ipynb).
Luồng chính: CSV detector + ảnh → DeepSORT → preparation → TrackEval.

Notebook hiện có **14 cell code baseline**: chuẩn bị dữ liệu, tracking,
evaluation và sao lưu. Phần phân tích FN/FP Cell 15–21 đã được hoàn tác.
Phần grid search cũng đã gỡ theo yêu cầu ngày 17/11/2026.

Cập nhật 18/11/2026: video thêm class, `det_conf` và vùng ignore; thiếu metadata
hiển thị N/A. Cập nhật Cell 6/9 hoặc mở notebook mới rồi chạy run mới từ Cell 4.
Xem [nguồn metadata và cách hiển thị](TRACKING_VIDEO_METADATA_VI.md).

## 1. Thiết lập trên Windows một lần

Máy phải có **Google Drive for desktop** đăng nhập đúng tài khoản dùng ở Colab.
Địa chỉ `https://drive.google.com/drive/my-drive` là trang web, không phải đường
dẫn ổ đĩa. Mở File Explorer để tìm ổ/thư mục Drive thực tế, ví dụ `G:\My Drive`.
Nếu chưa có ổ Drive, cài ứng dụng từ [Google Drive](https://www.google.com/drive/download/)
và chờ mount trước. Không tự tạo thư mục tên `G:` trên ổ C.

Giữ thư mục project đang mở trong VS Code làm **bản nguồn duy nhất**. Không cần
chuyển repo, `.git`, dataset hay `.venv` sang Drive. Công cụ sẽ chỉ copy code,
cấu hình, requirements, notebook và tài liệu vào một thư mục Drive riêng.

Trong terminal PowerShell tại project root, chạy (thay ổ Drive đúng của bạn):

```powershell
.\.venv\Scripts\python.exe -X utf8 scripts/sync_colab_code.py `
  --destination "G:\My Drive\CS331_Colab\code\CS331-Vehicle-Tracking" --watch
```

- Lần đầu dùng thư mục đích mới/rỗng. Công cụ từ chối trộn với thư mục không do nó quản lý.
- Giữ terminal chạy: mỗi 2 giây kiểm tra và copy file đã đổi; Ctrl+C để dừng.
- Code xóa ở bản nguồn cũng được gỡ khỏi bản mirror nếu nằm trong manifest cũ.
  File riêng ngoài manifest không bị xóa. Không sửa bản mirror trực tiếp.
- `Synced` chỉ xác nhận copy tới ổ Drive trên Windows; vẫn phải chờ ứng dụng
  Drive hoàn tất upload. Nếu công cụ báo lỗi, sửa đường dẫn trước.
- Không dùng `--watch` nếu chỉ muốn đồng bộ một lần.

Manifest chứa hash từng file, không chứa `.git`, `.venv`, data, detections,
weights hay output. Công cụ không thay đổi code gốc hoặc dữ liệu dataset.

## 2. Thiết lập notebook Colab một lần

1. Mở/upload phiên bản notebook mới nhất này lên Colab (một lần khi đổi bố cục cell).
2. Cell 1 mount Drive.
3. Cell 2 sửa `DRIVE_PROJECT_ROOT` thành thư mục code đã đồng bộ, mặc định:
   `/content/drive/MyDrive/CS331_Colab/code/CS331-Vehicle-Tracking`.
4. Cell 3 cài dependencies cho runtime. Chỉ cần cài lại khi đổi requirements
   hoặc dùng runtime mới. Nếu được yêu cầu restart, chạy lại Cell 1–2.
5. Cell 4 điền detection/artifact paths, chọn sequence.

Không có cell upload ZIP. Các URL trình duyệt và đường dẫn `G:\...` không dùng
trong Python Colab; Colab dùng đường dẫn `/content/drive/MyDrive/...`.

### Kết nối đã kiểm tra trên máy này — 13/11/2026

- Drive for desktop đã mount tại `G:\My Drive`.
- Code đã đồng bộ vào `G:\My Drive\CS331_Colab\code\CS331-Vehicle-Tracking`;
  manifest hợp lệ. Đường dẫn Colab mặc định ở Cell 2 khớp thư mục này.
- Tiến trình `--watch` đã được bật chạy ẩn cho phiên Windows hiện tại. Log và
  PID được lưu trong `outputs/colab_sync/`; chưa thiết lập tự chạy khi khởi động máy.
- Bản nguồn vẫn là project đang mở trong VS Code. Chỉ cần Ctrl+S và chờ Drive
  upload; không chạy thêm watcher nếu tiến trình cũ còn hoạt động.

Trong `CS331_Colab`, `detections_v1.1.lnk` và `artifacts.lnk` là shortcut Windows,
không phải shortcut thư mục Drive mà Colab đọc được. Dữ liệu đích trên ổ Drive
truy cập được, nhưng cần thêm shortcut thực trên **Drive web**:

1. Mở thư mục detection được chia sẻ → Sắp xếp → Thêm lối tắt vào Drive.
2. Chọn `Drive của tôi/CS331_Colab`, giữ tên `detections_v1.1`.
3. Làm tương tự cho thư mục `artifacts`.
4. Mount Drive trong Colab và kiểm tra hai đường dẫn ở Cell 4. Các file `.lnk`
   không được dùng làm đường dẫn dataset. Không cần copy toàn bộ dữ liệu.

Kiểm tra/dừng watcher từ terminal tại project root nếu cần:

```powershell
$connection = Get-Content outputs/colab_sync/connection.json -Raw | ConvertFrom-Json
Get-Process -Id $connection.process_id
# Chỉ dừng khi đã đối chiếu đúng tiến trình của sync_colab_code.py:
# Stop-Process -Id $connection.process_id
```

## 3. Sửa code rồi chạy lại thế nào?

```text
Sửa bản nguồn trong VS Code → Ctrl+S
    → terminal watch copy sang Drive → đợi Drive upload hoàn tất
    → Cell 4 tạo run mới → Cell 5 → Cell 6 lấy snapshot code mới
    → các cell tracking/evaluation tiếp theo
```

**Cell 6 tự copy code về `/content` và lưu manifest/hash cho run.** Snapshot
được kiểm tra khớp manifest Drive để tránh dùng code đang đồng bộ dở. Sau đó
một run chỉ dùng snapshot này; bạn tiếp tục sửa ở VS Code không làm thay đổi
run đang chạy. Run tiếp theo mới nhận các thay đổi mới.

- Chỉ sửa `.py`/config: không cần upload code hoặc restart runtime.
- Đổi requirements: chạy lại Cell 3 trước run mới. Cài dependencies và copy
  code là hai thao tác khác nhau.
- Nếu chỉ đổi nội dung cell notebook: sửa notebook đang mở hoặc mở lại bản mới;
  đồng bộ file `.ipynb` không tự cập nhật cell đã nạp trong tab Colab.
- Run cũ đang chạy không tự chạy lại khi lưu file. Muốn áp dụng sửa đổi phải
  tạo run mới, không chạy lẫn các cell của hai run.
- Source đã đổi nhưng điểm số không đổi chưa chắc là lỗi: kiểm tra manifest
  và cấu hình trong `detector_input` trước.

## 4. Dữ liệu và vị trí chạy

| Thành phần | Nơi lưu |
|---|---|
| Code nguồn đang sửa | Project gốc trên Windows |
| Code mirror | MyDrive/CS331_Colab/code/CS331-Vehicle-Tracking |
| Code snapshot mỗi run | /content/cs331_detector_work/code/<run_name> |
| Ảnh và metadata stage | /content/ua_detrac_detector/<sequence> |
| CSV đầu vào và output đang chạy | /content/cs331_detector_work/outputs/… |
| Kết quả sao lưu | MyDrive/CS331_Colab/results/<run_name> |

Các biến dataset tại Cell 4:

| Biến | Trỏ tới |
|---|---|
| `DETECTIONS_DRIVE` | Có CSV sequence và `detection_handoff_config.json` |
| `ARTIFACTS_DRIVE` | Có `ua_detrac_tracking_gt_v1.1.tar`, `ua_detrac_metadata_v1.1.tar` |
| `EXTRACTED_DATA_DRIVE` | Nếu `DATA_MODE='folder'`: dataset đã giải nén có tracking/, metadata/, canonical/ |
| `RESULTS_DRIVE` | Nơi backup |

Cell 5 trích một sequence, không cần toàn bộ 100 sequence. Stage được tái sử
dụng ở run tiếp theo nếu nguồn stage không đổi và có marker hoàn thành;
Cell 7 vẫn kiểm tra ảnh/CSV. Nếu stage lỗi dở dang, dùng `DATA_CACHE_NAME` mới
ở Cell 4 hoặc kiểm tra thư mục cũ trước khi dọn; không xóa dataset trên Drive.
Nếu đổi ảnh/GT/metadata nguồn phải stage lại, không trộn version.

## 5. Phần baseline — Cell 1–14

### Trước khi chạy: dùng phiên bản notebook mới

Notebook Colab đang mở **không tự thay nội dung cell** khi file `.ipynb` trên
Drive được đồng bộ. Mở phiên bản mới từ thư mục code trên Drive:

```text
CS331_Colab/code/CS331-Vehicle-Tracking/notebooks/tracking/
DeepSORT_Detector_Validation.ipynb
```

Có thể tải file notebook local lên Colab một lần để thay bản cũ. Đây chỉ là
cập nhật notebook; các lần sửa `.py` sau không cần upload. Nên lưu bản notebook
đang thao tác vào thư mục Colab Notebooks riêng, không sửa code mirror.
Không ghép cell của bản ZIP cũ với cell của bản Drive mới.

### Cell 1 — Kết nối Drive

Chạy nguyên cell và đăng nhập đúng tài khoản Drive đang đồng bộ ở Windows.
Đầu ra mong đợi: mount thành công tại `/content/drive`. Cell nạp các biến/import
cơ bản, nên sau restart kernel cần chạy lại cell này.

### Cell 2 — Kiểm tra thư mục code

Giữ đường dẫn đã kết nối trên máy bạn:

```python
DRIVE_PROJECT_ROOT = Path('/content/drive/MyDrive/CS331_Colab/code/CS331-Vehicle-Tracking')
```

Cell kiểm tra script, config và manifest; in số file/hash. Không upload ZIP.
Nếu thiếu file hoặc manifest sai, chờ watcher/Drive đồng bộ hoàn tất rồi chạy lại.
Hash xác định đúng nội dung nguồn, không thay thế bước review kết quả.

### Cell 3 — Cài dependencies

Chạy ở runtime mới hoặc sau khi sửa requirements. Không cần cài lại mỗi lần
sửa Python. Cell gọi pip và kiểm tra import trong tiến trình mới. Nếu Colab
yêu cầu restart, chạy lại Cell 1–2 rồi tiếp tục Cell 4.

### Cell 4 — Chọn sequence, đường dẫn và tạo tên run

Mặc định chạy `MVI_20012`. Kiểm tra các biến ở đầu cell:

```python
SEQUENCE = 'MVI_20012'
DETECTIONS_DRIVE = Path('/content/drive/MyDrive/CS331_Colab/detections_v1.1')
ARTIFACTS_DRIVE = Path('/content/drive/MyDrive/CS331_Colab/artifacts')
DATA_MODE = 'archives'
```

Dùng `folder` chỉ khi dataset đã giải nén và đã sửa `EXTRACTED_DATA_DRIVE`.
Coverage phải được xác nhận từ Detection, không suy từ dòng cuối CSV.

Cell phải in **PATH CHECK PASSED**, tên run, nơi lưu cache/snapshot/output/backup.
Nếu phát hiện `.lnk`, thêm lối tắt thực trên Drive web như mục 2 rồi chạy lại;
không chuyển sang Cell 5 khi đường dẫn còn lỗi. Chạy lại Cell 4 tạo run mới:
không làm vậy giữa một run nếu muốn tiếp tục kết quả cũ.

### Cell 5 — Chuẩn bị hoặc tái sử dụng dataset

Không cần sửa code. Lần đầu trích riêng sequence từ TAR hoặc copy từ thư mục
nguồn. Lần sau dùng lại cache nếu nguồn và marker hoàn tất khớp nhau.

Đầu ra: `Stage dataset hoàn tất`; run sau có thêm `Tái sử dụng dataset đã stage`.
Thiếu GT/INI/metadata, kể cả `preprocessing.yaml`, sẽ dừng. Nếu cache dở dang hoặc
nguồn đã đổi, đổi `DATA_CACHE_NAME` ở Cell 4 để stage riêng, không xóa dữ liệu Drive.

### Cell 6 — Lấy code mới và tạo cấu hình tracking

Không cần ZIP hay chỉnh đường dẫn output. Cell tự:

1. Kiểm tra code Drive khớp manifest và copy snapshot vào `/content`.
2. Chuyển `PROJECT_ROOT` sang snapshot của run; code của run từ đây được cố định.
3. Copy CSV/JSON bàn giao, kiểm tra mapping/version và tạo `tracking.yaml`.
4. Lưu provenance, checksum CSV/manifest; in **CODE SNAPSHOT READY**.

Nếu Drive đang sync dở, chờ rồi thử lại; nếu thư mục snapshot đã tạo dở, tạo run
mới từ Cell 4. Không chạy lại Cell 6 để ghi đè snapshot đã chạy.

### Cell 7 — Kiểm tra ảnh và detection

Không cần sửa code. Cell duyệt toàn bộ timeline, kiểm tra CSV/box/kích thước
ảnh và hiển thị ba frame mẫu. Chỉ chuyển bước khi có **INPUT CHECK PASSED**
và box nằm đúng vị trí xe. Frame không có dòng CSV vẫn được xử lý.

### Cell 8 — Review ảnh rồi chạy DeepSORT

Sau khi xem ảnh Cell 7, đổi:

```python
DETECTION_REVIEW_PASSED = True
```

Chạy cell; chờ script hoàn tất. Nếu box sai, giữ False và xử lý đầu vào trước.
Không chỉnh thêm confidence/NMS để che lỗi tọa độ. Không chạy lại cell này với
run đã tồn tại; dùng run mới khi muốn thử lại.

### Cell 9 — Kiểm tra report tracking

Không cần sửa code. Cần `status=passed`, đủ số frame theo INI và video validation
passed. Số track rows có thể ít hơn detection rows do policy xác nhận track.
Giữ report để đối chiếu; status passed không có nghĩa quỹ đạo hoàn hảo.

### Cell 10 — Xem video

Xem đầu/giữa/cuối và các đoạn che khuất, mất track/đổi ID. Nếu trình duyệt không
phát codec MP4, bỏ dấu `#` ở dòng `files.download(str(VIDEO_PATH))` để tải xem.
Cell đã import `files`, không còn phụ thuộc cell upload ZIP cũ.

### Cell 11 — Sao lưu tracking sớm

Không cần sửa code. Cell copy tracking và đầu vào lên `SAVE_DIR`, sau khi xong
mới ghi `tracking_backup_complete.json`. Không tạo lại thư mục đã có. Nếu copy
lỗi, giữ dữ liệu local và dùng đích backup mới sau khi kiểm tra bản dở dang.

### Cell 12 — Review video, chuẩn bị evaluation

Sau khi xem video/report, đổi:

```python
TRACKING_REVIEW_PASSED = True
```

Cell tạo evaluation config dùng prediction của đúng run, GT và metadata đúng
sequence; gọi preparation. Đầu ra cần `status=prepared` và counts trước/sau lọc
hợp lý. GT chỉ làm đáp án. Policy hiện chỉ lọc prediction theo ignore, giữ GT;
đây là điều cần ghi rõ khi giải thích FN.

### Cell 13 — Chạy TrackEval

Không cần sửa code. Dùng bundle vừa tạo, nguồn `detector_predictions`, CLEAR/
Identity IoU 0.7 và HOTA dải chuẩn; không lọc ignore lần hai.
Đầu ra cần `status=evaluated` và bảng summary. `_percent` là phần trăm;
FP/FN/IDSW/Frag là số đếm. Chưa phải PR-* chính thức UA-DETRAC.

### Cell 14 — Sao lưu evaluation và code của run

Không cần sửa code. Cell bổ sung bundle/metrics/config, GT/metadata tham chiếu
và snapshot code vào cùng backup ở Cell 11. `code_used.zip` được tạo tự động để
lưu bằng chứng, không phải gói upload cập nhật. Hoàn tất khi có
`evaluation_backup_complete.json` và thông báo đường dẫn lưu.

### Lần chạy tiếp theo sau khi sửa Python/config

```text
Ctrl+S trong VS Code → chờ watcher + Drive đồng bộ
    → Cell 4 tạo run mới → 5 (dùng lại cache) → 6 (snapshot code mới)
    → 7–14 theo các điểm review
```

Không cần chạy lại Cell 1–3 nếu runtime vẫn còn và requirements không đổi.
Nếu chỉ sửa cell notebook, mở lại bản mới hoặc cập nhật cell đang mở; watcher
không thay nội dung notebook đã nạp trong tab Colab.

## 6. Giới hạn và kết quả đã có

Người dùng đã cung cấp run `MVI_20012_detector_20261113_135447`: HOTA 70,59%,
IDF1@0.7 80,93%, MOTA@0.7 75,71%. Xem [review](../review_deepsort.md).
Đây là kết quả một sequence theo protocol project, chưa phải PR-* UA-DETRAC.

Đồng bộ/snapshot được kiểm thử local bằng fixture. Đã kiểm tra ổ Drive Windows
và copy code vào đó; trạng thái đọc từ runtime Colab còn cần xác nhận bằng Cell 2.
`Synced` không tự chứng minh Drive đã upload xong; chờ biểu tượng đồng bộ hoàn tất.
