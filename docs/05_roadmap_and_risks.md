# Kế hoạch 5 tháng, Sản phẩm dự kiến & Quản trị rủi ro

## 1. Lộ trình thực hiện (5 tháng)

| Giai đoạn | Nội dung công việc chính | Mốc đầu ra (Milestone) |
| :--- | :--- | :--- |
| **Tháng 1** | Khảo sát tài liệu 2025–2026 để kiểm chứng khoảng trống; tải & kiểm tra dữ liệu; dựng pipeline chia tập không rò rỉ và baseline | Hoàn tất `data/splits/`, chạy được baseline Supervised & Mean Teacher |
| **Tháng 2** | Chạy **E1, E2** trên siêu âm (`Ultrasound Nerve Segmentation`); **đánh giá cổng quyết định** | Bảng phân loại kiểu lỗi & báo cáo tương quan nhiễu–lỗi |
| **Tháng 3** | Thiết kế bộ lọc nhận biết nhiễu; chạy **E3, E4** trên siêu âm; mở rộng quy trình sang nội soi (`Kvasir-SEG`) | Hoàn thiện mô-đun `src/filtering/` và kết quả ablation |
| **Tháng 4** | Chạy **E5, E6** trên cả hai modality; hoàn thiện bản demo ứng dụng (`app/`) | Bảng kết quả đầy đủ 3 seeds & demo tải ảnh/hiển thị mask |
| **Tháng 5** | Viết bài báo, vẽ biểu đồ, bổ sung thí nghiệm phản biện nếu cần, chuẩn bị nộp bài | Bản thảo hoàn chỉnh & mã nguồn sẵn sàng công bố |

---

## 2. Sản phẩm dự kiến

1. Bảng phân loại kiểu lỗi nhãn giả (error taxonomy) và phân tích tương quan định lượng với nhiễu ảnh.
2. Bộ lọc nhãn giả nhận biết nhiễu mã nguồn mở, dễ tích hợp vào khung SSL.
3. Kết quả thực nghiệm so sánh toàn diện trên 2 modality (siêu âm & nội soi).
4. Bản demo ứng dụng: tải ảnh, hiển thị mặt nạ phân đoạn kèm điểm tin cậy.
5. Một bài báo khoa học.

---

## 3. Quản trị rủi ro

| Rủi ro | Phương án xử lý |
| :--- | :--- |
| Tương quan giữa nhiễu và lỗi yếu tại E2 | Kích hoạt cổng quyết định: chuyển hướng sang bài phân tích & benchmark, báo cáo trung thực |
| Bộ lọc chỉ cải thiện rõ ở một modality | Nêu rõ giới hạn phạm vi; coi modality còn lại là thí nghiệm mở rộng / đối chứng |
| Trùng lặp ý tưởng với công trình mới công bố | Cập nhật khảo sát tài liệu hàng tháng; nhấn mạnh chiều sâu phân tích nhiễu |
| Thiếu thời gian chạy toàn bộ baselines | Ưu tiên chạy lại 3 baseline mạnh nhất; các phương pháp khác ghi rõ trích nguồn số liệu |
| Dữ liệu trùng lặp hoặc rò rỉ giữa train/val/test | Kiểm tra hash ảnh, độ tương đồng và chia theo bệnh nhân trước khi chạy bất kỳ thí nghiệm nào |

---

## 4. Nơi gửi bài tham khảo

- **Hội nghị (lấy phản hồi sớm):** ISBI, hoặc các workshop thuộc MICCAI.
- **Tạp chí:** *Computers in Biology and Medicine*, *Biomedical Signal Processing and Control*, *IEEE Access*.
- *Lưu ý:* Cần tự kiểm tra xếp hạng, phạm vi (scope) và lệ phí công bố hiện tại trước khi chốt nơi nộp.
