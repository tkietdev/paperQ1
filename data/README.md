# Hướng dẫn quản lý dữ liệu (`data/`)

> **Lưu ý:** Toàn bộ `data/raw/` và `data/processed/` được loại trừ khỏi Git (`.gitignore`). Chỉ lưu các file danh sách chia tập (`data/splits/*.json`) để đảm bảo tính tái lập.

## Cấu trúc thư mục

```text
data/
├── raw/
│   ├── ultrasound_nerve/   # Tập train từ Kaggle Ultrasound Nerve Segmentation
│   ├── kvasir_seg/         # Kvasir-SEG (images/, masks/, kavsir_bboxes.json)
│   ├── busi/               # (Tùy chọn mở rộng E6)
│   └── cvc_clinicdb/       # (Tùy chọn mở rộng E6)
├── processed/              # Ảnh đã chuẩn hóa nếu cần
└── splits/                 # File JSON chia train/val/test và 1%/5%/10%/20% cố định seed
```

## Quy tắc bắt buộc
1. **Không rò rỉ dữ liệu:** Chạy kiểm tra trùng lặp hash ảnh và chia theo bệnh nhân đối với `ultrasound_nerve` trước khi huấn luyện.
2. **Bản quyền & Điều khoản:** Kiểm tra điều khoản Kaggle cho `ultrasound_nerve`; trích dẫn **Jha et al. (MMM 2020)** khi dùng `kvasir_seg`.
