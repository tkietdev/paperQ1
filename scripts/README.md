# Pipeline Scripts (`scripts/`)

Thứ tự thực thi theo thiết kế thực nghiệm E1–E6:

1. `01_prepare_splits.py` — Kiểm tra hash trùng lặp, chia tập theo bệnh nhân (siêu âm) / cố định seed (nội soi) cho tỷ lệ `1%`, `5%`, `10%`, `20%`.
2. `02_generate_pseudo_labels.py` — Sinh nhãn giả offline một lần bằng SAM / MedSAM / SAM 2 với nhiều prompt nhiễu động.
3. `03_compute_artifacts_e1_e2.py` — Thực hiện **E1 & E2**: phân loại kiểu lỗi, tính điểm nhiễu và kiểm tra tương quan (Decision Gate).
4. `04_train_filter_e3_e4.py` — Thực hiện **E3 & E4**: huấn luyện bộ lọc (Logistic Regression / Decision Tree) và chạy ablation study.
5. `05_train_ssl_e5_e6.py` — Thực hiện **E5 & E6**: huấn luyện Mean Teacher / UniMatch với bộ lọc và đánh giá chéo.
