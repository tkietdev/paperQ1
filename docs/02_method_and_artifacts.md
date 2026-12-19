# Phương pháp đề xuất & Điểm nhiễu theo Modality

## 1. Tổng quan quy trình (5 bước)

1. **Chia dữ liệu:** Chia tập huấn luyện thành tập có nhãn (`1%`, `5%`, `10%`, `20%`) và tập chưa nhãn (cố định seed, chia theo bệnh nhân đối với siêu âm).
2. **Sinh nhãn giả offline:** Dùng mô hình nền tảng sinh nhãn giả cho ảnh chưa nhãn một lần duy nhất (tiết kiệm chi phí tính toán, phù hợp GPU 12–16 GB).
3. **Trích xuất đặc trưng chất lượng:** Tính điểm nhiễu đặc thù modality, độ nhất quán đa prompt và độ bất định cho từng nhãn giả.
4. **Lọc / Gán trọng số nhãn giả:** Bộ lọc nhận biết nhiễu gán cho mỗi nhãn giả một điểm tin cậy $w_i \in [0, 1]$ để giữ lại (hard filtering) hoặc làm trọng số (soft weighting).
5. **Huấn luyện bán giám sát:** Huấn luyện mô hình phân đoạn gọn nhẹ (ví dụ U-Net) bằng nhãn thật kết hợp nhãn giả đã lọc trên các khung nền bán giám sát.

---

## 2. Sinh nhãn giả từ mô hình nền tảng

- **Mô hình ứng viên:** SAM (ưu tiên ViT-B cho GPU 12–16 GB), MedSAM, SAM 2 (và SAMUS cho siêu âm nếu có trọng số công khai).
- **Cơ chế tạo Prompt:**
  - Hộp bao (bounding box) suy ra từ mô hình sơ bộ huấn luyện trên tập có nhãn nhỏ.
  - Tạo **nhiều hộp nhiễu động (perturbed boxes)** quanh vùng nghi ngờ để sinh nhiều mặt nạ cho mỗi ảnh, phục vụ đo độ nhất quán đa prompt.

---

## 3. Điểm nhiễu theo từng Modality

Các chỉ số dưới đây đều **không cần huấn luyện (training-free)**, tính trực tiếp từ ảnh và/hoặc mặt nạ nhãn giả.

> [!WARNING]
> **Nguy cơ vòng tròn (Circularity risk):** Các điểm nhiễu phụ thuộc vào mặt nạ nhãn giả có thể bị sai lệch nếu chính mặt nạ đó sai hoàn toàn. Do đó, cần bổ sung và ưu tiên các **điểm nhiễu mức ảnh (image-level)** không phụ thuộc vào mặt nạ.

| Modality | Loại nhiễu | Cách đo gợi ý | Mức độ phụ thuộc mặt nạ |
| :--- | :--- | :--- | :--- |
| **Siêu âm** | Bóng cản âm (Acoustic Shadow) | Tỷ lệ cường độ trung bình vùng ngay dưới tổn thương so với vùng hai bên cùng độ sâu | Phụ thuộc mặt nạ |
| **Siêu âm** | Nhiễu hạt (Speckle) | Hệ số biến thiên cục bộ ($\sigma / \mu$) trong cửa sổ trượt | Mức ảnh (không phụ thuộc mặt nạ) |
| **Siêu âm** | Viền mờ (Blurred Boundary) | Độ lớn gradient trung bình dọc biên mặt nạ | Phụ thuộc mặt nạ |
| **Nội soi** | Chói sáng (Specular Highlight) | Tỷ lệ điểm ảnh bão hòa sáng cao, độ bão hòa màu (saturation) thấp trong và quanh mặt nạ | Mức ảnh / vùng lân cận |
| **Nội soi** | Mờ nhòe (Motion/Defocus Blur) | Phương sai Laplacian của ảnh ($\text{Var}(\nabla^2 I)$) | Mức ảnh (không phụ thuộc mặt nạ) |
| **Nội soi** | Tương phản thấp (Low Contrast) | Khoảng cách màu giữa vùng trong mặt nạ và vành đai bên ngoài (ring) | Phụ thuộc mặt nạ |

---

## 4. Bộ lọc nhận biết nhiễu (Artifact-Aware Filter)

Với mỗi nhãn giả $i$, xây dựng vector đặc trưng $\mathbf{x}_i$ gồm:
- Các điểm nhiễu đặc thù của modality.
- **Độ nhất quán (Consistency):** IoU trung bình giữa các mặt nạ sinh ra từ nhiều prompt nhiễu động.
- **Độ bất định (Uncertainty):** Entropy dự đoán hoặc độ lệch giữa mô hình giáo viên và mô hình mô phỏng.

**Mô hình bộ lọc:**
- Sử dụng tập có nhãn nhỏ để huấn luyện một bộ dự đoán đơn giản (**Logistic Regression** hoặc **Shallow Decision Tree**) cho xác suất nhãn giả có $\text{Dice} \ge \tau$ (ngưỡng chất lượng).
- **Lý do chọn mô hình đơn giản:** Dễ giải thích (đọc trực tiếp trọng số/luật rẽ nhánh để biết loại nhiễu nào quyết định lỗi), ít tham số, tránh overfitting khi số lượng mẫu có nhãn rất ít (`1%–5%`).

---

## 5. Huấn luyện bán giám sát (SSL)

Gắn bộ lọc vào **2 khung nền độc lập** để chứng minh tính tổng quát (architecture-agnostic):
1. **Mean Teacher**
2. **UniMatch**

**Hàm mất mát tổng hợp:**

$$\mathcal{L} = \mathcal{L}_{\text{sup}}(\mathcal{D}_L) + \lambda \sum_{i \in \mathcal{D}_U} w_i \, \mathcal{L}_{\text{unsup}}(\hat{y}_i, p_i)$$

Trong đó $w_i$ là điểm tin cậy từ bộ lọc (hoặc $w_i \in \{0, 1\}$ nếu lọc cứng theo ngưỡng).
