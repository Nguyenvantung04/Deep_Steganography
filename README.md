# 🔒 Deep Steganography — Hệ thống Giấu & Khôi phục Ảnh bằng Mạng Học sâu

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Nguyenvantung04/Deep_Steganography/blob/main/GIAU_VA_KHOI_PHUC_ANH_COLAB.ipynb)

Mã nguồn chính thức của Đồ án tốt nghiệp ngành **An toàn thông tin** (*Học viện Kỹ thuật Mật mã*): **Nghiên cứu xây dựng hệ thống giấu ảnh trong ảnh bằng mạng học sâu (Deep Steganography)**.

Hệ thống thực hiện giấu trọn vẹn một bức ảnh màu bí mật (*Secret Image*) vào trong một bức ảnh màu phủ (*Cover Image*) trên **100% độ phân giải gốc**, đối sánh trực tiếp giữa **3 phương pháp** và kiểm định khả năng tàng hình trước công cụ phân tích giấu tin **StegExpose**:

1. 🌟 **DeepSteg / DDH (*Dependent Deep Hiding*)**: Kiến trúc 3 giai đoạn nối tiếp (`PrepNetwork` – `HidingNetwork` – `RevealNetwork`) tích hợp các khối **ResNet**, học phần dư vi mô thích ứng theo kết cấu ảnh phủ và lượng tử hóa giả lập 8-bit (`Straight-Through Estimator`).
2. 🔷 **UDH (*Universal Deep Hiding*)**: Kiến trúc **U-Net Encoder + ResNet Decoder** sinh mẫu nhiễu tần số cao vạn năng $S_e$ độc lập với ảnh phủ.
3. 🔶 **LSB Truyền thống (*4-bit Keyed Replacement*)**: Nhúng 4 bit cao của ảnh bí mật vào 4 bit thấp của ảnh phủ kết hợp khóa dòng giả ngẫu nhiên XOR (`seed=42`) làm mốc đối chứng (Baseline).

- **Sinh viên thực hiện**: Nguyễn Văn Tùng — Lớp `AT19E`
- **Giảng viên hướng dẫn**: ThS. Hoàng Thu Phương

---

## 📂 Cấu trúc Mã nguồn

| Tệp / Thư mục | Mô tả |
| :--- | :--- |
| [`GIAU_VA_KHOI_PHUC_ANH_COLAB.ipynb`](./GIAU_VA_KHOI_PHUC_ANH_COLAB.ipynb) | **Notebook Google Colab trọn gói**: Gồm mã nguồn kiến trúc & vòng lặp huấn luyện 1.200 epochs của DeepSteg và UDH, 3 ô thực thi giấu/khôi phục ảnh giữ nguyên kích thước gốc, ô quét thám mã `StegExpose` và bảng đối sánh trực quan. |
| [`src/models.py`](./src/models.py) | Định nghĩa kiến trúc PyTorch cho `DeepSteganography` (DDH), `UniversalDeepHiding` (UDH), hàm lượng tử hóa 8-bit `to_8bit_ste` và thuật toán `lsb_4bit_hide_and_reveal`. |
| [`src/losses.py`](./src/losses.py) | Bộ hàm mất mát đa tầng (`ssim_loss`, `SobelEdgeLoss`) và các hàm đo lường chất lượng ảnh (`calc_mse`, `calc_psnr`, `calc_ssim`). |
| [`src/train_deepsteg.py`](./src/train_deepsteg.py) | Script huấn luyện mô hình DeepSteg (1.200 epochs, Adam + `CosineAnnealingLR`). |
| [`src/train_udh.py`](./src/train_udh.py) | Script huấn luyện mô hình Universal Deep Hiding (1.200 epochs). |
| [`src/inference.py`](./src/inference.py) | Script chạy suy luận, xuất ảnh giấu/khôi phục và đánh giá đồng thời cả 3 phương pháp + quét `StegExpose` trên máy cục bộ. |
| [`best_deepsteg_model.pth`](./best_deepsteg_model.pth) | Trọng số mô hình **DeepSteg (DDH)** đã huấn luyện hoàn tất 1.200 epochs. |
| [`best_udh_model.pth`](./best_udh_model.pth) | Trọng số mô hình **Universal Deep Hiding (UDH)** đã huấn luyện hoàn tất 1.200 epochs. |
| [`StegExpose.jar`](./StegExpose.jar) | Công cụ Steganalysis thống kê (tổ hợp *RS Analysis, Sample Pairs, Chi-Square, Primary Sets*) kiểm định độ tàng hình của ảnh Stego. |
| [`dataset_images/`](./dataset_images/) | Tập ảnh mẫu độ nét cao dùng để kiểm thử nhanh quá trình giấu và khôi phục ảnh. |

---

## 🧠 Điểm nhấn Kỹ thuật của Mô hình DeepSteg (DDH)

- **Học phần dư vi mô có kiểm soát biên độ (`Residual Scaling ±0.08`)**: `HidingNetwork` tiếp nhận đồng thời ảnh phủ $C$ (3 kênh) và đặc trưng ảnh bí mật `s_feat` (64 kênh) qua 4 khối `ResBlock` và hàm `Tanh()`, tự động điều tiết phần dư thích ứng theo từng vùng sáng/tối và kết cấu phức tạp của ảnh phủ:
  $$C' = \text{clamp}(C + 0.08 \cdot \tanh(F(C, P(S))), 0, 1)$$
- **Lượng tử hóa giả lập 8-bit (`to_8bit_ste`)**: Mô phỏng sai số làm tròn khi lưu file ảnh `.png` 8-bit ngay trong quá trình lan truyền tiến và giữ nguyên gradient khi lan truyền ngược, kết hợp nhiễu Gaussian nhẹ (`0.01`) giúp `RevealNetwork` khôi phục chính xác ảnh bí mật từ file ảnh thực tế.
- **Hàm mất mát đa thành phần (`Multi-Component Loss`)**:
  $$\mathcal{L} = 1.0 \cdot \mathcal{L}_{\text{Cover}} + 3.0 \cdot \mathcal{L}_{\text{Secret}}$$
  Kết hợp `MSE`, `L1`, `SSIM Loss` và bộ lọc đạo hàm biên **`SobelEdgeLoss`** giúp ảnh phủ đạt độ tàng hình cao (`PSNR > 31–36 dB`, vượt qua 100% `StegExpose`) đồng thời tái tạo sắc nét chi tiết biên của ảnh bí mật (`PSNR > 41–46 dB`, `SSIM > 0.99`).

---

## 🚀 Hướng dẫn Chạy nhanh

### Cách 1: Chạy trực tiếp trên Google Colab (Khuyên dùng)
1. Bấm nút **[Open in Colab](https://colab.research.google.com/github/Nguyenvantung04/Deep_Steganography/blob/main/GIAU_VA_KHOI_PHUC_ANH_COLAB.ipynb)** ở đầu trang (chọn Runtime `T4 GPU`).
2. Chạy **Ô 1** để tải cặp ảnh *Cover* & *Secret* từ máy tính (hoặc dùng ảnh mẫu).
3. Chạy lần lượt **Ô 2 (DeepSteg)** $\rightarrow$ **Ô 3 (UDH)** $\rightarrow$ **Ô 4 (LSB)** $\rightarrow$ **Ô 5 (StegExpose)** $\rightarrow$ **Ô 6 (Bảng tổng hợp đối sánh)** và nạp 2 file trọng số [`best_deepsteg_model.pth`](./best_deepsteg_model.pth), [`best_udh_model.pth`](./best_udh_model.pth).

### Cách 2: Chạy bằng Python CLI trên máy cục bộ
```bash
pip install -r requirements.txt
python src/inference.py --cover dataset_images/01_cover_cau_ha_noi_ban_dem.png --secret dataset_images/02_secret_ban_do_dia_hinh.png
```
