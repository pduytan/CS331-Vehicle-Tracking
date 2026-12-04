# Vai trò các thư mục mã nguồn

Luồng hiện tại: **ảnh + detection CSV → tracking → prediction → evaluation**.

| Thư mục | Trách nhiệm |
|---|---|
| `data/` | Parse/export dataset, thống kê, split và tiện ích ignore/checksum |
| `datasets/` | Đọc sequence, INI và ảnh liên tục, ghép detection đúng frame |
| `tracking/` | Kiểu dữ liệu, bộ đọc CSV, adapter DeepSORT/OC-SORT, factory, xuất prediction và video |
| `evaluation/` | Chuẩn bị GT/prediction theo policy và gọi TrackEval |

GT chỉ là đáp án evaluation. Đầu vào tracking là CSV do detector bàn giao;
DeepSORT còn cần ảnh đúng frame để trích đặc trưng. GT nguồn có 9 cột;
prediction tracker có 10 cột, hai định dạng không thay thế nhau.

Xem [tổng quan kiến trúc & kết quả](../README.md),
[notebook DeepSORT](../notebooks/02_deepsort_tuning.ipynb) và
[notebook OC-SORT](../notebooks/03_ocsort_tuning.ipynb)
để hiểu thứ tự chạy và đầu vào/đầu ra. Dùng artifact dataset v1.1 đã bàn giao.
