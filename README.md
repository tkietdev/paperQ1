# Artifact-Aware Pseudo-Label Filtering for Foundation Model-Assisted Semi-Supervised Segmentation

> **Tên tiếng Việt:** Nghiên cứu và ứng dụng mô hình nền tảng thị giác trong phân đoạn bán giám sát ảnh siêu âm và nội soi: lọc nhãn giả nhận biết nhiễu ảnh  
> **Trạng thái:** Bản nháp đề cương, chưa có kết quả thực nghiệm  
> **Ngày cập nhật:** 19/12/2026

## 1. Tổng quan dự án

Dự án nghiên cứu hai vấn đề cốt lõi khi dùng mô hình nền tảng (SAM, MedSAM, SAM 2, SAMUS) để sinh nhãn giả cho bài toán phân đoạn bán giám sát trên ảnh siêu âm và nội soi:
1. **Phân tích lỗi có hệ thống (E1–E2):** Xác định kiểu lỗi của nhãn giả (lệch biên, sót, tràn, nhầm đối tượng) và định lượng mối liên hệ với các loại nhiễu đặc thù của từng modality (bóng cản âm, speckle, viền mờ trên siêu âm; chói sáng, mờ nhòe, tương phản thấp trên nội soi).
2. **Bộ lọc nhãn giả nhận biết nhiễu (E3–E6):** Kết hợp điểm nhiễu với độ nhất quán (đa prompt) và độ bất định để lọc hoặc gán trọng số cho nhãn giả trước khi đưa vào các khung bán giám sát (Mean Teacher, UniMatch).

## 2. Cấu trúc thư mục

```text
paperQ1/
├── README.md                     # Tài liệu tổng quan dự án
├── pyproject.toml                # Khai báo thư viện và cấu hình môi trường Python
├── .gitignore                    # Loại trừ dữ liệu, checkpoint, output khỏi git
├── docs/                         # Tài liệu đề cương & thiết kế nghiên cứu chi tiết
│   ├── 01_proposal.md            # Đặt vấn đề, RQ1-RQ3, H1-H3, mục tiêu, phạm vi
│   ├── 02_method_and_artifacts.md# Quy trình 5 bước, 6 chỉ số nhiễu, bộ lọc, SSL
│   ├── 03_datasets.md            # Thông tin bộ dữ liệu, chia tập, kiểm tra rò rỉ & bản quyền
│   ├── 04_experiments.md         # Thiết kế thí nghiệm E1-E6, baselines, metrics, decision gate
│   ├── 05_roadmap_and_risks.md   # Tiến độ 5 tháng, sản phẩm, rủi ro, nơi gửi bài
│   └── 06_references.md          # Danh mục 14 tài liệu tham khảo
├── configs/                      # File cấu hình YAML cho dữ liệu và thí nghiệm
├── data/                         # Dữ liệu thô, đã xử lý và file chia tập (gitignored)
├── src/                          # Mã nguồn mô-đun (datasets, foundation, artifacts, filtering, ssl, evaluation)
├── scripts/                      # Script thực thi tuần tự cho E1–E6
├── app/                          # Mã nguồn bản demo tải ảnh & hiển thị mặt nạ + điểm tin cậy
├── notebooks/                    # Jupyter notebooks phân tích & trực quan hóa
├── checkpoints/                  # Trọng số SAM/MedSAM/SAM2 và mô hình huấn luyện (gitignored)
├── outputs/                      # Log, bảng kết quả, hình ảnh minh họa (gitignored)
└── tests/                        # Kiểm thử đơn vị (chống rò rỉ dữ liệu, công thức nhiễu, bộ lọc)
```

## 3. Tài liệu chi tiết

- [Đề cương, Câu hỏi & Giả thuyết](docs/01_proposal.md)
- [Phương pháp đề xuất & Điểm nhiễu](docs/02_method_and_artifacts.md)
- [Dữ liệu & Quy tắc chia tập](docs/03_datasets.md)
- [Thiết kế thí nghiệm (E1–E6) & Metrics](docs/04_experiments.md)
- [Kế hoạch 5 tháng & Quản trị rủi ro](docs/05_roadmap_and_risks.md)
- [Tài liệu tham khảo](docs/06_references.md)

## 4. Quy trình chạy dự kiến

1. Chuẩn bị dữ liệu và tạo các bản chia cố định seed (`1%`, `5%`, `10%`, `20%` có nhãn): `scripts/01_prepare_splits.py`
2. Sinh nhãn giả offline một lần từ SAM / MedSAM / SAM 2 (trên GPU 12–16 GB): `scripts/02_generate_pseudo_labels.py`
3. Tính điểm nhiễu & phân tích tương quan lỗi nhãn giả (E1–E2, kiểm tra cổng quyết định): `scripts/03_compute_artifacts_e1_e2.py`
4. Huấn luyện & đánh giá bộ lọc nhận biết nhiễu (E3–E4): `scripts/04_train_filter_e3_e4.py`
5. Huấn luyện bán giám sát (Mean Teacher, UniMatch) và kiểm tra chéo (E5–E6): `scripts/05_train_ssl_e5_e6.py`
