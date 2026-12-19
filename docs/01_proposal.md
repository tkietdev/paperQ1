# Đề cương nghiên cứu: Tóm tắt, Đặt vấn đề, Câu hỏi & Mục tiêu

- **Tiêu đề tiếng Anh:** Artifact-Aware Pseudo-Label Filtering for Foundation Model-Assisted Semi-Supervised Segmentation of Ultrasound and Endoscopic Images
- **Tiêu đề tiếng Việt:** Nghiên cứu và ứng dụng mô hình nền tảng thị giác trong phân đoạn bán giám sát ảnh siêu âm và nội soi: lọc nhãn giả nhận biết nhiễu ảnh
- **Tác giả:** [Họ tên] · **Ngày:** 19/12/2026 · **Trạng thái:** Bản nháp đề cương, chưa có kết quả thực nghiệm

---

## 1. Tóm tắt

Phân đoạn tổn thương trên ảnh siêu âm và ảnh nội soi đòi hỏi nhiều mặt nạ vẽ tay ở mức điểm ảnh bởi bác sĩ chuyên khoa, vừa tốn thời gian vừa đắt đỏ. Học bán giám sát (semi-supervised learning) giải quyết bài toán này bằng cách tận dụng một phần nhỏ ảnh có nhãn và gán nhãn giả cho phần ảnh chưa nhãn.

Gần đây, các mô hình nền tảng (SAM, MedSAM, SAM 2) được dùng để sinh nhãn giả gần như miễn phí, nhưng chúng thường **sai mà vẫn rất tự tin (overconfident)**, đặc biệt trên ảnh có nhiễu đặc thù của từng modality.

Đề tài tập trung vào hai đóng góp chính:
1. **Phân tích có hệ thống:** Khi nào và vì sao nhãn giả từ mô hình nền tảng bị sai, gắn trực tiếp với các loại nhiễu ảnh (bóng cản âm, speckle, viền mờ trên siêu âm; chói sáng, mờ nhòe, tương phản thấp trên nội soi).
2. **Bộ lọc nhãn giả nhận biết nhiễu (Artifact-Aware Pseudo-Label Filter):** Kết hợp điểm nhiễu với độ nhất quán và độ bất định để lọc hoặc gán trọng số cho nhãn giả đáng ngờ trước khi huấn luyện. Bộ lọc được thiết kế dạng mô-đun (plug-and-play) gắn vào các khung bán giám sát có sẵn và đánh giá trên cả siêu âm lẫn nội soi.

---

## 2. Đặt vấn đề và tính cấp thiết

- **Chi phí gán nhãn cao:** Gán nhãn phân đoạn mức điểm ảnh cần bác sĩ chuyên khoa, khiến tập dữ liệu có nhãn thường nhỏ, nhất là tại các bệnh viện tuyến dưới.
- **Lệch miền của mô hình nền tảng:** SAM/SAM 2 được huấn luyện chủ yếu trên ảnh tự nhiên nên dễ suy giảm chất lượng trên ảnh y tế.
- **Tích lũy lỗi & bẫy quá tự tin:** Nhãn giả sai làm mô hình học sinh tích lũy lỗi qua các vòng huấn luyện. Cách xử lý phổ biến là lọc theo ngưỡng độ tin cậy (confidence thresholding), nhưng mô hình nền tảng thường quá tự tin nên độ tin cậy không phản ánh đúng chất lượng thực tế.
- **Đặc thù nhiễu bị bỏ qua:** Siêu âm và nội soi có đặc thù nhiễu rất khác CT/MRI, và nhiễu này có thể là nguyên nhân gốc rễ gây lỗi nhãn giả. Việc phân tích định lượng mối liên hệ này ít được thực hiện một cách hệ thống.

---

## 3. Tổng quan & Khoảng trống nghiên cứu

| Nhóm công trình | Ví dụ | Hạn chế đối với đề tài này |
| :--- | :--- | :--- |
| Mô hình nền tảng trong bán giám sát phân đoạn | SemiSAM+, SamDSK | Thử chủ yếu trên CT/MRI hoặc dùng SAM như nguồn nhãn giả, ít phân tích lỗi theo nhiễu |
| Hai mô hình hỗ trợ lẫn nhau khi lệch miền | SynFoC, SC-SAM | Xử lý hiện tượng quá tự tin bằng cấu trúc huấn luyện, không dùng đặc trưng nhiễu của ảnh |
| Siêu âm bán giám sát | ProPL, UnCoL, khung VLM-teacher cho siêu âm vú | Lọc/hiệu chỉnh nhãn giả theo độ bất định thống kê |
| Nội soi bán giám sát | LoCo, PedSemiSeg | Lọc theo độ tin cậy theo lớp hoặc học tương phản, chưa gắn với nhiễu đặc thù |

> [!NOTE]
> **Khoảng trống đề xuất** *(giả thuyết cần kiểm chứng bằng khảo sát tài liệu đầy đủ trước khi chốt)*: Các phương pháp hiện có chủ yếu dựa vào độ bất định của mô hình để chọn nhãn giả, ít bài giải thích nhãn giả sai vì nhiễu ảnh nào và chưa dùng điểm nhiễu trực tiếp như một tín hiệu lọc, đặc biệt khi đánh giá đồng thời trên cả siêu âm và nội soi.

---

## 4. Câu hỏi nghiên cứu, Giả thuyết & Mục tiêu

### Câu hỏi nghiên cứu (Research Questions)
- **RQ1:** Nhãn giả từ SAM/MedSAM/SAM 2 sai theo những kiểu nào trên ảnh siêu âm và nội soi, và mức sai có liên quan thế nào đến từng loại nhiễu?
- **RQ2:** Thêm điểm nhiễu vào tiêu chí lọc có giúp chọn nhãn giả tốt hơn so với chỉ dùng độ bất định không?
- **RQ3:** Một khung lọc chung với bộ đo nhiễu riêng cho từng modality có cải thiện phân đoạn bán giám sát ở tỷ lệ nhãn thấp không?

### Giả thuyết (Hypotheses)
- **H1:** Chất lượng nhãn giả giảm có hệ thống khi điểm nhiễu tăng.
- **H2:** Bộ lọc kết hợp nhiễu và độ bất định chọn nhãn giả có Dice cao hơn bộ lọc chỉ dùng độ bất định ở cùng tỷ lệ giữ lại (retention rate).
- **H3:** Cải thiện thể hiện rõ nhất ở tỷ lệ nhãn 1% đến 5% và khi kiểm tra chéo trên dữ liệu bổ sung.

### Mục tiêu
1. Xây dựng phân loại kiểu lỗi của nhãn giả (error taxonomy) và định lượng mối liên hệ với nhiễu ảnh.
2. Đề xuất bộ lọc nhãn giả nhận biết nhiễu, gắn được vào khung bán giám sát có sẵn.
3. Đánh giá trên **Ultrasound Nerve Segmentation** (siêu âm) và **Kvasir-SEG** (nội soi), kèm thí nghiệm mở rộng trên dữ liệu bổ sung nếu còn thời gian.
4. Xây dựng bản demo ứng dụng: tải ảnh, hiển thị mặt nạ phân đoạn kèm điểm tin cậy.

---

## 5. Đối tượng và Phạm vi

- **Đối tượng:** Ảnh siêu âm vùng cổ (cấu trúc thần kinh) và ảnh nội soi đại tràng (polyp), bài toán phân đoạn nhị phân (tổn thương vs. nền).
- **Trong phạm vi:** Dữ liệu công khai, ảnh 2D, mô hình nền tảng dùng ở chế độ đóng băng (frozen) hoặc điều chỉnh nhẹ (lightweight adaptation). Không huấn luyện mô hình nền tảng từ đầu, không thực hiện chẩn đoán lâm sàng.
- **Ngoài phạm vi:** Ảnh 3D, video nội soi theo chuỗi thời gian, dữ liệu bệnh viện riêng (chỉ mở rộng nếu được cấp phép đạo đức).

---

## 6. Abstract tiếng Anh (Bản mẫu)

> Semi-supervised segmentation increasingly relies on foundation models to generate pseudo-labels, yet little is known about why these pseudo-labels fail in imaging modalities dominated by acquisition artifacts. We present a systematic failure-mode analysis of pseudo-labels produced by SAM-family models on ultrasound and endoscopic images, and show that errors are associated with [artifact types, to be filled from E2]. Motivated by this finding, we propose an artifact-aware pseudo-label filter that combines image-quality cues with prompt consistency and uncertainty, and can be plugged into existing semi-supervised frameworks. Experiments on [N] datasets under 1% to 20% labeled data show [results to be filled]. Code will be released.

**Keywords:** semi-supervised learning; pseudo-label filtering; foundation models; medical image segmentation; ultrasound; endoscopy; image artifacts.
