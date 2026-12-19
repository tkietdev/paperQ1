# Dữ liệu & Quy tắc chia tập

## 1. Bộ dữ liệu chính

### 1.1. Siêu âm: Ultrasound Nerve Segmentation (Kaggle)
- **Nguồn:** Cuộc thi [Ultrasound Nerve Segmentation](https://www.kaggle.com/c/ultrasound-nerve-segmentation/data) trên Kaggle — ảnh siêu âm vùng cổ xác định cấu trúc thần kinh (đã xác nhận trên trang cuộc thi).
- **Quy mô & Định dạng** *(theo kiến thức sẵn có, cần đối chiếu chính xác khi tải về)*:
  - Khoảng 5.600 ảnh huấn luyện có mặt nạ, kích thước `580 × 420`.
  - Tên tệp mã hóa ID bệnh nhân và số thứ tự khung hình.
- **Quy tắc sử dụng & Chia tập:**
  - Chỉ sử dụng tập huấn luyện có mặt nạ (tập test của cuộc thi không công khai nhãn nên không dùng để đánh giá).
  - **Bắt buộc chia `train / val / test` theo bệnh nhân (patient-level split)**, tuyệt đối không chia ngẫu nhiên theo ảnh vì các khung hình liên tiếp của cùng một bệnh nhân rất giống nhau và sẽ gây rò rỉ dữ liệu (data leakage).
- **Đặc thù cần xử lý:**
  - Cấu trúc thần kinh nhỏ và tương phản thấp.
  - Nhiều ảnh có mặt nạ rỗng (không có thần kinh) và nhãn giữa các khung hình kề nhau có thể không nhất quán.
  - Cần thống kê tỷ lệ ảnh mặt nạ rỗng và **báo cáo Dice riêng** cho nhóm ảnh có đối tượng và nhóm không có đối tượng.
- **Điều khoản pháp lý:** Cần kiểm tra kỹ quy định cuộc thi Kaggle về quyền sử dụng cho nghiên cứu và công bố khoa học trước khi chạy thí nghiệm chính thức.

### 1.2. Nội soi: Kvasir-SEG (Simula)
- **Nguồn:** Bộ dữ liệu Kvasir-SEG của Simula (1.000 ảnh polyp kèm mặt nạ, trích từ Kvasir v2).
- **Định dạng:**
  - Độ phân giải thay đổi từ `332 × 487` đến `1920 × 1072`.
  - Ảnh JPEG và mặt nạ 1-bit cùng tên tệp nằm trong hai thư mục riêng; kèm tệp JSON chứa bounding box của polyp.
- **Gán nhãn:** Mặt nạ vẽ bằng Labelbox và được xác nhận bởi bác sĩ tiêu hóa giàu kinh nghiệm; hộp đánh dấu đầu dò ScopeGuide ở góc ảnh đã được che đen.
- **Cách chia đề xuất:** `800` ảnh train / `100` val / `100` test, cố định seed và dùng chung bản chia này cho mọi phương pháp so sánh.
- **Điều khoản pháp lý:** Chỉ dùng cho mục đích nghiên cứu và giáo dục; cấm thương mại nếu chưa có văn bản cho phép; mọi công bố phải trích dẫn bài báo gốc **Kvasir-SEG (Jha et al., MMM 2020)**.

---

## 2. Bộ dữ liệu bổ sung (Mở rộng khi còn thời gian)

Vì mỗi modality hiện chỉ có một bộ dữ liệu chính, việc kiểm tra chéo (cross-dataset evaluation) sẽ sử dụng dữ liệu bổ sung và ghi rõ là đánh giá khác miền (cross-domain):
- **Nội soi:** `CVC-ClinicDB`
- **Siêu âm:** `BUSI` (siêu âm vú) hoặc `BUSIS` / `BUS-UCLM` / `BUSI_WHU`

---

## 3. Checklist kiểm soát chất lượng dữ liệu (bắt buộc trước khi chạy E1)

- [ ] Đối chiếu số lượng ảnh và kích thước thực tế sau khi tải về với tài liệu gốc.
- [ ] Kiểm tra trùng lặp ảnh (image hashing / perceptual hash + similarity) giữa các tập `train`, `val`, `test` để đảm bảo không rò rỉ dữ liệu.
- [ ] Lưu danh sách chia tập cố định tại `data/splits/` để mọi baseline và mô hình đề xuất dùng chung 100%.
- [ ] Kiểm tra và lưu lại điều khoản sử dụng / trích dẫn bắt buộc của từng bộ dữ liệu.
