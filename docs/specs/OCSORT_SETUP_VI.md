# OC-SORT — Bước 4: notebook Colab với detection thật

Cập nhật: **18/11/2026**. Đã tạo [OCSORT_Detector_Validation.ipynb](../notebooks/tracking/OCSORT_Detector_Validation.ipynb)
gồm **14 cell code**. Backend, adapter, runner và luồng evaluation/backup đã
kiểm tra bằng fixture nhỏ local. Người dùng đã cung cấp bảng baseline OC-SORT
từ Colab; bản cập nhật metadata/overlay mới chưa được chạy trên dữ liệu thật.
Xem [hướng dẫn từng cell](#7-chạy-14-cell-trên-colab).

Video mới có class, `det_conf` và vùng ignore. Metadata từ observation trace
được xác minh, không tự tạo score; xem [hướng dẫn metadata/video](TRACKING_VIDEO_METADATA_VI.md).
Cập nhật Cell 6/9 trên Colab và tạo run mới để dùng đầu ra này.

## 1. Nguồn code và lý do chọn cách tích hợp

Nguồn chính thức: [noahcao/OC_SORT](https://github.com/noahcao/OC_SORT), cố định
ở commit [8462e7e729a93ccd3bd995c0a79a890336cb3a0b](https://github.com/noahcao/OC_SORT/commit/8462e7e729a93ccd3bd995c0a79a890336cb3a0b).
Đây là mốc tích hợp được chọn, không phải cam kết phiên bản tốt nhất trên UA-DETRAC.

Project giữ bản sao tối thiểu của phần tracking trong `src/tracking/_vendor/ocsort/`.
Ba file thuật toán được tải theo commit, giữ nguyên bytes; không clone toàn bộ
YOLOX/detector, không tải model. Backend đi cùng code snapshot, tránh việc mỗi
runtime lấy một bản master khác nhau. Thuật toán được kiểm tra trực tiếp qua
`tracking._vendor.ocsort.ocsort.OCSort` trong giai đoạn này.

| File | Chức năng |
|---|---|
| `src/tracking/_vendor/ocsort/ocsort.py` | Quản lý track, dự đoán, association và xuất ID |
| `src/tracking/_vendor/ocsort/association.py` | Hình học box và ghép detection–track |
| `src/tracking/_vendor/ocsort/kalmanfilter.py` | Kalman Filter với cơ chế cập nhật của OC-SORT |
| `src/tracking/_vendor/ocsort/LICENSE` | Giấy phép MIT nguyên bản của repository |
| `src/tracking/_vendor/ocsort/UPSTREAM.json` | Repository, commit, ngày lấy và SHA256 từng file nguồn |
| `configs/ocsort.yaml` | Cấu hình OC-SORT; điền đường dẫn sequence/CSV khi chạy dữ liệu thật |
| `src/tracking/ocsort_adapter.py` | Kiểm tra YAML, tạo backend và chuyển Detection → N×5 → Track |
| `src/tracking/__init__.py` | Cho phép import adapter/config qua package tracking, chưa import backend thật |
| `requirements-ocsort.txt` | Dependency bổ sung riêng cho OC-SORT |
| `scripts/sync_colab_code.py` | Đưa backend và dependency vào mirror/snapshot hiện có |
| `tests/test_ocsort_backend.py` | Kiểm tra checksum, API, tọa độ và frame rỗng |
| `tests/test_ocsort_adapter.py` | Kiểm tra hợp đồng, lỗi/reset, lazy import và đối chiếu output native |
| `src/tracking/factory.py` | Đọc tên tracker, chọn adapter và metadata/dependency tương ứng |
| `scripts/run_tracking.py` | Đọc sequence, chạy tracker đã chọn và ghi MOT/CSV/video/report |
| `tests/test_tracker_factory.py`, `tests/test_tracking_output.py` | Kiểm tra chọn backend và điều phối đầu ra |
| `notebooks/tracking/OCSORT_Detector_Validation.ipynb` | Chạy độc lập một sequence detector thật trên Colab, tracking → metrics → backup |
| `tests/test_colab_ocsort_notebook.py` | Kiểm tra cell, điểm review, protocol và luồng snapshot → backup trên fixture local |

Các file `__init__.py` được project thêm để tổ chức package, không phải file
thuật toán upstream. `kalmanfilter.py` giữ thông báo bản quyền FilterPy trong
header. Không sửa trực tiếp code vendored khi viết adapter.

## 2. Dependency và kiểm tra môi trường

Cài phần project và phần bổ sung trong cùng môi trường:

```bash
python -m pip install -r requirements.txt -r requirements-ocsort.txt
```

FilterPy cố định `1.4.5`; NumPy/SciPy/Matplotlib/PyYAML dùng khoảng phiên bản
khai báo trong file. Đây chưa phải lock toàn bộ môi trường. Khi chạy thực nghiệm
cần ghi các phiên bản thực tế cùng backend commit.

Upstream thử dùng `lap` nếu có, nếu không sẽ dùng SciPy cho linear assignment.
File requirements này không cài `lap`; môi trường kiểm tra local dùng SciPy.
Nếu Colab đã có `lap`, backend có thể chọn solver khác: phải kiểm tra và ghi lại,
không tự coi hai môi trường tương đương. Chưa thêm ép chọn solver vào thuật toán.

Từ project root, kiểm tra backend:

```bash
python -X utf8 -m unittest discover -s tests -p test_ocsort_backend.py -v
python -X utf8 -m unittest discover -s tests -p test_colab_code_sync.py -v
```

Kiểm tra đã đạt local: checksum nguyên bản; cấu hình khớp constructor; một box
di chuyển qua ba frame giữ ID và tọa độ; frame rỗng `(0,5)` vẫn tăng frame count;
backend/giấy phép/provenance/dependency được mirror rồi đóng snapshot đúng bytes.
Môi trường kiểm tra: Python 3.13, NumPy 2.5.4, SciPy 1.18.1, FilterPy 1.4.5.
Chưa xác nhận runtime Colab hoặc chạy sequence thật.

Bộ kiểm thử gốc `python -X utf8 -m unittest discover -s tests -v` đạt **78 tests**
sau thay đổi Bước 1 (không bao gồm suite riêng `tests/data/`). Hai kiểm tra backend
cần FilterPy và sẽ được skip nếu chưa cài dependency bổ sung; lần kiểm tra nêu
trên đã cài FilterPy và chạy đủ. Dùng `-X utf8` trên Windows để các test cũ đọc
YAML tiếng Việt đúng encoding.

Upstream có thể phát `SyntaxWarning` về `\Delta` trong docstring trên Python mới;
không sửa bytes nguồn để xóa cảnh báo này. Kiểm thử thực tế vẫn phải thành công.

## 3. Cấu hình khởi đầu, chưa tuning

`configs/ocsort.yaml` giữ hợp đồng CSV và dữ liệu chung. Các đường dẫn sequence
còn `null` có chủ đích; ở bước sau sẽ điền bằng notebook/cấu hình của run.

| Tham số | Giá trị | Ý nghĩa khi chuẩn bị |
|---|---:|---|
| `det_thresh` | 0.05 | Điểm khởi đầu theo threshold CSV detector đã bàn giao |
| `max_age` | 30 | Tham số tuổi mất quan sát của backend |
| `min_hits` | 3 | Điều kiện xuất track của backend, có ngoại lệ warm-up đầu sequence |
| `iou_threshold` | 0.3 | Ngưỡng association, không thay IoU evaluation 0.7 |
| `delta_t` | 3 | Khoảng lịch sử dùng khi ước lượng hướng chuyển động |
| `asso_func` | iou | Chọn hàm association được hỗ trợ |
| `inertia` | 0.2 | Trọng số thông tin hướng chuyển động |
| `use_byte` | false | Chưa bật nhánh ghép detection confidence thấp |

Ngoại trừ `det_thresh` bắt buộc truyền vào constructor, các giá trị trên theo
default constructor của commit đã chọn. `det_thresh=0.05` là lựa chọn khởi đầu
của project, không phải default chính thức hoặc tham số đã tối ưu. Backend dùng
so sánh **score > det_thresh**, nên score đúng 0.05 không đi vào nhánh chính.
CSV gốc không bị sửa; cần ghi nhận số detection được backend sử dụng ở bước sau.

`output_policy: native_ocsort` được loader OC-SORT kiểm tra và adapter giữ nguyên
danh sách output native. Không ép OC-SORT theo `n_init` hay policy
của DeepSORT. Chế độ là class-agnostic; class/score đầu ra không được tự bịa.

## 4. Luồng adapter đã triển khai ở Bước 2

1. Đọc cùng CSV bằng bộ đọc hiện tại; GT chỉ dùng evaluation.
2. Chuyển `Detection` thành **bản sao float64 N×5** gồm xyxy và confidence;
   tránh backend chia tọa độ tại chỗ làm thay đổi dữ liệu dùng chung.
3. Với pixel ảnh gốc, truyền kích thước `(height,width)` sao cho scale = 1.
4. Cập nhật mọi frame, kể cả mảng rỗng; reset ở đầu sequence.
5. Chuyển output N×5 về `Track`; lấy metadata từ trace đã xác minh, thiếu thì để `None`.
6. Ghi MOT 10 cột qua writer chung, giữ protocol preparation/TrackEval hiện tại.

Adapter kiểm tra frame BGR uint8 để thống nhất giao diện hiện có; backend chỉ
nhận kích thước, không nhận pixel ảnh. Frame phải liên tục từ 1; box input phải
nằm trong ảnh. Không áp điều kiện crop 1 pixel của DeepSORT. Box output không
tự clip vào ảnh; tọa độ hữu hạn, diện tích dương và ID nguyên dương được kiểm tra.
Không lọc confidence/NMS thêm hoặc matching lại để suy metadata.

Loader chỉ đọc phần `tracking`, kiểm tra algorithm, implementation, commit,
backend module, class mode và output policy. YAML có trường tracking/tham số
không được hỗ trợ sẽ báo lỗi; phần dataset vẫn do loader sequence chung kiểm tra.
Đường dẫn tương đối tính từ project root, không phụ thuộc CWD. Không cần điền
đường dẫn dataset chỉ để đọc cấu hình tracker. Import package/đọc YAML không
import FilterPy hoặc khởi tạo backend.

Điều kiện tham số: `max_age>=0`, `min_hits>=1`, `delta_t>=1` là số nguyên;
`det_thresh` trong [0,1], `iou_threshold` trong (0,1], `inertia>=0`, các số hữu hạn;
`use_byte` là bool và `asso_func` thuộc các lựa chọn upstream được hỗ trợ.

Khi input lỗi trước update, có thể sửa và gọi lại đúng frame. Nếu backend/output
lỗi sau khi trạng thái có thể đã đổi, adapter buộc reset rồi chạy lại sequence.
Reset cũng tạo backend mới; reset lỗi không cho tiếp tục dùng trạng thái cũ.

Kiểm tra riêng adapter:

```bash
python -X utf8 -m unittest discover -s tests -p test_ocsort_adapter.py -v
```

Fixture thật đối chiếu adapter với backend native chạy tuần tự: track sinh sau
warm-up, frame rỗng, xuất hiện lại, ngưỡng score đúng 0.05 và reset ID. Đây là
kiểm tra kỹ thuật local, chưa phải benchmark hoặc đánh giá sequence UA-DETRAC.
Sau Bước 2: **11 tests adapter đạt**, bộ kiểm thử gốc đạt **89 tests**, gồm
kiểm tra checksum backend nguyên bản và các test DeepSORT/evaluation hiện có.

OC-SORT có biến đếm ID cấp lớp, được reset khi tạo tracker. Bước đầu chạy từng
sequence tuần tự; không khởi tạo nhiều instance chạy xen kẽ trong cùng tiến trình
khi chưa có biện pháp cách ly và kiểm thử.

## 5. Chạy runner ở Bước 3

Kiểm tra kỹ thuật bằng fixture tạm, không dùng GT và không tính metrics:

```bash
python -X utf8 scripts/run_tracking.py --synthetic --tracker OC-SORT --run-name oc_smoke_001
```

Chọn tên run mới nếu thư mục đã tồn tại. Mặc định `--synthetic` không có
`--tracker` vẫn chọn DeepSORT để tương thích lệnh cũ. Fixture OC-SORT dùng tham
số khởi đầu cố định, sáu frame, năm detection và không có detection ở frame 4.
Đầu ra native OC-SORT: một ID ở frame 1–3; frame 4–6 không xuất do gap/hit streak.
DeepSORT có kỳ vọng riêng: một ID ở frame 3,5,6. Đây là khác biệt hành vi, không
phải bằng chứng tracker nào tốt hơn. Fixture tạm được xóa sau CLI; kết quả giữ lại.

Với dữ liệu thật, tạo bản YAML cho run từ `configs/ocsort.yaml`, điền
`dataset.sequence.directory`, `dataset.sequence.detections_file` và vị trí output,
giữ các trường hợp đồng chung, sau đó:

```bash
python -X utf8 scripts/run_tracking.py --config path/to/filled_ocsort.yaml --run-name oc_sequence_001
```

Không dùng `--tracker` kèm `--config`: YAML là nguồn chọn thuật toán duy nhất
cho run thật. Tên thuật toán không hỗ trợ sẽ báo lỗi trước khi tạo thư mục run.
Đường dẫn tương đối trong YAML tính từ project root. Notebook Colab tự tạo
bản cấu hình riêng cho run tại Cell 6; không cần chạy sequence thật local.

Đầu ra:

```text
outputs/ocsort/<run_name>/
├── config.yaml
├── predictions/<sequence>.txt
├── tracks/<sequence>.csv
├── videos/<sequence>.mp4
└── run_report.json
```

Report giữ các trường cũ (`counts`, `tracker_config`, `output_policy`, `files`...)
và thêm `tracker`: algorithm, implementation, class mode. OC-SORT ghi commit và
backend module, nhánh solver runtime; package ghi NumPy/SciPy/OpenCV/PyYAML/
FilterPy, thêm LAP/lapx nếu có, không yêu cầu Torch/DeepSORT để thu thập report.
DeepSORT vẫn ghi các dependency của chính nó và nguồn score detection đã ghép.

Solver được upstream tự chọn LAP nếu import được, nếu không dùng SciPy. Trường
`association_solver_reporting=runtime_branch_not_per_match_trace` làm rõ đây
là nhánh có sẵn trong môi trường; frame ghép được ngay có thể không gọi solver.
Không có trace từng lần gọi solver hoặc ép solver trong code gốc. Metadata
detection nay được thu qua observation trace riêng, không suy lại bằng IoU.
Chưa xác minh được thì score MOT là -1, confidence/class CSV để trống.

Report có `running`/`failed`/`passed`; backend lỗi vẫn để lại report failed. Không
ghi đè run cũ. Video được giải mã kiểm tra đủ frame/FPS/kích thước. CLI này không
chuẩn bị bundle hoặc tính TrackEval; evaluation tiếp tục chạy riêng như trước.

Kiểm tra local Bước 3: **97 tests đạt** trong suite gốc, gồm factory, report,
chống ghi đè và runner OC-SORT thật. CLI synthetic đã chạy thành công tại
`outputs/ocsort/step3_smoke_1862d665/`: sáu frame video, ba dòng track, một ID,
score chưa biết, solver runtime SciPy. Đây không phải kết quả trên UA-DETRAC.

## 6. Đồng bộ và bước tiếp theo

Backend nằm trong `src/`, cấu hình trong `configs/`, tài liệu trong `docs/` nên
được allowlist hiện tại nhận. `requirements-ocsort.txt` đã được bổ sung vào danh
sách file gốc cho phép. Snapshot chứa `UPSTREAM.json` và LICENSE cùng code.
Không cần mở rộng sang cả thư mục tải về hoặc chứa model/dataset.

Notebook DeepSORT vẫn giữ nguyên 14 cell baseline và tiếp tục dùng YAML DeepSORT.
Notebook OC-SORT là file riêng, không thêm phân tích FN/FP hoặc tuning. Cả hai
notebook nằm trong allowlist snapshot. Tiếp theo là người dùng chạy OC-SORT
trên cùng sequence/detection thật trong Colab rồi gửi report để review.

## 7. Chạy 14 cell trên Colab

### Chuẩn bị và mở đúng notebook

1. Lưu file mới trong VS Code và chờ watcher cùng Drive đồng bộ hoàn tất.
2. Mở **OCSORT_Detector_Validation.ipynb** trên Colab: dùng file đã đồng bộ
   trong `CS331_Colab/code/CS331-Vehicle-Tracking/notebooks/tracking/`, hoặc
   copy các cell từ file này. Không dùng tab notebook DeepSORT cũ.
3. Dùng cùng CSV `MVI_20012.csv`, `detection_handoff_config.json`, ảnh/GT/metadata
   dataset v1.1 với baseline DeepSORT. Notebook không chạy YOLO hoặc dùng GT
   làm detection. Các đường dẫn mẫu phải được kiểm tra với Drive thực tế.

| Cell | Cần làm gì? | Điều kiện chuyển tiếp |
|---|---|---|
| 1 | Mount Drive đúng tài khoản | Đọc được MyDrive |
| 2 | Sửa `DRIVE_PROJECT_ROOT` nếu cần | Có manifest, config, adapter và đủ backend OC-SORT |
| 3 | Cài requirements chung + OC-SORT trong runtime mới | Khởi tạo được backend, in version và solver runtime |
| 4 | Điền đường dẫn detection/artifact/dataset, chọn sequence và chế độ dữ liệu | `PATH CHECK PASSED`; tên run mới chưa có output/backup |
| 5 | Stage sequence và metadata vào `/content` | Cache đủ INI, GT và metadata; toàn bộ ảnh kiểm ở Cell 7 |
| 6 | Tự đóng băng code, copy CSV/handoff, tạo YAML OC-SORT | `BACKEND CHECK PASSED`, algorithm/commit/checksum đúng |
| 7 | Kiểm tra toàn bộ CSV/ảnh; xem ảnh detection đầu/giữa/cuối | `INPUT CHECK PASSED`; box khớp xe |
| 8 | Đổi `DETECTION_REVIEW_PASSED=True` sau khi xem ảnh, chạy tracking | CLI thành công, tạo output OC-SORT |
| 9 | Đọc report và các assert | Đủ frame/video, algorithm OC-SORT, policy native, nguồn metadata/ignore đúng |
| 10 | Xem video; tải xuống nếu trình duyệt không phát codec | Review đầu/giữa/cuối, che khuất và thay đổi ID |
| 11 | Sao lưu tracking và detector input ngay | Có `tracking_backup_complete.json` trên Drive |
| 12 | Sau review video/report, đổi `TRACKING_REVIEW_PASSED=True` | Bundle `prepared`; đúng frame mask và ignore policy |
| 13 | Chạy TrackEval | `evaluated`, `detector_predictions`; xem summary/config metric |
| 14 | Sao lưu evaluation, metrics, GT/metadata tham chiếu và code snapshot | Có `evaluation_backup_complete.json` |

Cell 4 có các biến cần chú ý:

- `DETECTIONS_DRIVE`: thư mục có CSV và handoff JSON. Dùng đường dẫn thư mục
  mount thực tế, kể cả khi tên thư mục có `.lnk`; file shortcut Windows không
  thay thế được thư mục Drive. Cell kiểm tra `is_dir()` trước khi chẩn đoán link.
- `DATA_MODE='archives'`: điền `ARTIFACTS_DRIVE` chứa hai TAR tracking/metadata.
- `DATA_MODE='folder'`: điền `EXTRACTED_DATA_DRIVE` chứa `tracking/`, `metadata/`,
  `canonical/`. Không cần cả hai chế độ cùng lúc.
- `DETECTOR_PROCESSED_ALL_FRAMES`: chỉ giữ True với xác nhận coverage đầy đủ.
  Frame CSV không có dòng vẫn có thể là frame hợp lệ không có detection.
- Mặc định sequence `MVI_20012` thuộc validation. Run có tiền tố
  `<sequence>_ocsort_detector_...`, khác run DeepSORT. Code/output tạm nằm trong
  `/content/cs331_ocsort_work`; ảnh cache dùng lại `/content/ua_detrac_detector`.

Cell 6 kiểm tra handoff: class mapping đúng, version v1.1, CSV chưa lọc ignore.
Sau snapshot, subprocess mới kiểm tra loader, SHA256 backend và khởi tạo đúng
OC-SORT. Provenance giữ hash CSV/handoff/code manifest/requirements, commit và
version package. Không thêm lọc confidence hoặc ignore trước tracker; backend
áp ngưỡng riêng đã ghi trong cấu hình. Cell 7 cho phép box subpixel hợp lệ vì
OC-SORT không crop embedding như DeepSORT.

Cell 9 kiểm tra nguồn score, thống kê metadata và nguồn/hash file ignore. Không
còn yêu cầu mọi row thiếu confidence; trường hợp chưa xác minh vẫn để thiếu.
Số ID không phải vehicle count và chưa thể dùng một report để kết luận chất lượng.

Cell 12–13 dùng cùng code preparation/metrics của notebook DeepSORT: class-agnostic,
GT giữ nguyên, mask frame thiếu nhãn, ignore chỉ lọc prediction một lần ở 50%,
CLEAR/Identity IoU 0.7, HOTA dải chuẩn. Kết quả là protocol project, không phải
benchmark UA-DETRAC PR-* chính thức.

Cell 14 tiếp tục thư mục đã tạo ở Cell 11, không tạo lại cả run. Trước khi đưa
source vào ZIP, cell kiểm tra checksum từng file theo snapshot manifest. ZIP
được tạo tự động để lưu bằng chứng, không phải upload ZIP mỗi lần sửa code.
Backup gồm `tracking/`, `detector_input/`, `evaluation/`, `metrics/`,
`dataset_reference/`, `code_used.zip` và hai completion marker.

### Chạy lại và gửi kết quả

- Sửa Python/config: lưu và chờ đồng bộ, chạy Cell 4 tạo run mới → 5 → 6 → 7–14
  theo các điểm review. Không thay snapshot của run đang chạy.
- Runtime mới: chạy từ Cell 1; requirements thay đổi thì chạy lại Cell 3 và làm
  theo yêu cầu restart của runtime nếu có. Cache `/content` có thể đã mất.
- Sửa cell notebook không tự thay tab Colab đã mở: mở bản mới hoặc copy cell mới.
- Nếu stage dở dang, dùng `DATA_CACHE_NAME` mới; nếu backup dở dang, dùng đích mới,
  không coi thư mục có sẵn là backup hoàn chỉnh. Không xóa baseline cũ.

Sau Cell 14 gửi `tracking/run_report.json`, `evaluation/preparation_report.json`,
`metrics/evaluation_report.json` và `metrics/summary.csv` từ cùng backup; kèm
`detector_input/provenance.json` để kiểm tra cùng nguồn detection với DeepSORT.
Chỉ sau khi review kết quả thật mới quyết định bước so sánh hoặc tuning.

Các cell đã được kiểm tra cú pháp/điểm review; luồng Cell 6–9, 11–14 đã chạy
với ảnh/detection/GT fixture độc lập local, không mount Drive hoặc cài pip trong
test. Đây là kiểm tra kỹ thuật, chưa xác nhận dữ liệu thực hay runtime Colab.
Sau Bước 4, bộ kiểm thử gốc đạt **101 tests**, gồm bốn kiểm tra notebook OC-SORT.
