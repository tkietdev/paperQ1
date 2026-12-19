# Thiết kế thực nghiệm (E1–E6) & Chỉ số đánh giá

## 1. Cấu hình chung

- **Tỷ lệ nhãn (Labeled ratios):** `1%`, `5%`, `10%`, `20%`.
- **Số seed:** `3` seeds cố định cho mỗi cấu hình (báo cáo trung bình $\pm$ độ lệch chuẩn).
- **Tài nguyên phần cứng dự kiến:** GPU `12–16 GB` VRAM (đáp ứng tốt với SAM `ViT-B` và chiến lược sinh nhãn giả offline một lần).

---

## 2. Danh sách Baselines so sánh

| Nhóm | Phương pháp | Ghi chú |
| :--- | :--- | :--- |
| Cận dưới / Cận trên | Supervised-only (chỉ nhãn thật) / Full-supervised (100% nhãn) | Mốc tham chiếu |
| SSL kinh điển | Mean Teacher, UniMatch | Khung nền gắn bộ lọc |
| SSL + Foundation Model | SamDSK, SemiSAM+, SynFoC, SC-SAM | Ghi rõ chạy lại mã nguồn hay trích số từ bài gốc |
| SSL theo Modality | UnCoL, ProPL (siêu âm); LoCo (nội soi) | Ghi rõ nếu không có mã nguồn công khai |

---

## 3. Chỉ số đánh giá (Metrics)

- **Chất lượng phân đoạn:** `Dice`, `IoU`, `HD95` (95th percentile Hausdorff Distance).
- **Chất lượng nhãn giả:** `Dice` của nhãn giả so với ground truth.
- **Độ hiệu chuẩn tin cậy:** `ECE` (Expected Calibration Error).
- **Hiệu quả chọn lọc:** Tỷ lệ nhãn giả được giữ lại (`Retention Rate`).

---

## 4. Ma trận thí nghiệm (E1–E6)

| Thí nghiệm | Nội dung thực hiện | Trả lời |
| :--- | :--- | :--- |
| **E1** | Sinh nhãn giả bằng SAM, MedSAM, SAM 2; đo chất lượng; lập phân loại kiểu lỗi (lệch biên, sót, tràn, nhầm đối tượng) | RQ1 |
| **E2** | Tính điểm nhiễu cho từng ảnh; phân tích tương quan và hồi quy giữa điểm nhiễu và lỗi nhãn giả | RQ1, H1 |
| **E3** | So sánh bộ lọc đề xuất với lọc theo độ bất định và lọc theo ngưỡng tin cậy ở **cùng tỷ lệ giữ lại** | RQ2, H2 |
| **E4** | Ablation study: chỉ nhiễu, chỉ bất định, chỉ nhất quán, kết hợp; phân tích ảnh hưởng của từng loại nhiễu | RQ2 |
| **E5** | Huấn luyện bán giám sát đầy đủ với bộ lọc gắn vào 2 khung nền (Mean Teacher, UniMatch), so sánh với baselines | RQ3, H3 |
| **E6** | Đánh giá chi phí tính toán; kiểm tra chéo trên dữ liệu bổ sung (`CVC-ClinicDB`, `BUSI`) nếu còn thời gian | RQ3 |

---

## 5. Cổng quyết định (Decision Gate sau E2)

> [!IMPORTANT]
> **Quy tắc cổng quyết định:** Nếu kết quả **E2** cho thấy mối tương quan giữa điểm nhiễu và lỗi nhãn giả là yếu (không có ý nghĩa thống kê hoặc hệ số tương quan thấp), **dừng đầu tư vào bộ lọc**, chuyển trọng tâm bài báo sang hướng **phân tích lỗi có hệ thống và benchmark** mô hình nền tảng trên ảnh siêu âm & nội soi, báo cáo trung thực kết quả âm tính.
