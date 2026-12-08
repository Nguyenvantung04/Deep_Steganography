# 🔐 Deep Steganography — Hệ thống Giấu ảnh trong ảnh bằng Mạng Học sâu

Dự án **Nghiên cứu xây dựng hệ thống giấu ảnh trong ảnh bằng mạng học sâu (Deep Steganography)** — Đồ án tốt nghiệp ngành An toàn thông tin (Học viện Kỹ thuật Mật mã).  
Hệ thống sử dụng mạng nơ-ron tích chập (CNN) để giấu toàn bộ một bức ảnh bí mật (*Secret Image*) vào bên trong một bức ảnh vỏ (*Cover Image*) sao cho mắt thường không thể phân biệt và vượt qua được các công cụ thám mã thống kê như **StegExpose**, đồng thời đối chiếu trực tiếp với phương pháp giấu tin cổ điển **LSB (Least Significant Bit)**.

- **Sinh viên thực hiện**: Nguyễn Văn Tùng (MSSV: `AT190557`)
- **Giảng viên hướng dẫn**: ThS. Hoàng Thu Phương

---

## 📂 Cấu trúc Repository (Đầy đủ các tệp)

| Tệp tin | Vai trò & Mô tả chi tiết |
| :--- | :--- |
| [`README.md`](./README.md) | Tài liệu tổng quan dự án, kiến trúc mô hình, mô tả chi tiết từng tệp và hướng dẫn sử dụng. |
| [`dataset.py`](./dataset.py) | Module PyTorch `SteganographyDataset` và `get_dataloader`: đọc ảnh từ thư mục `data/`, tự động tải ảnh mẫu nếu thiếu, ghép cặp *(Cover, Secret)*, resize và chuẩn hóa Tensor về khoảng `[0, 1]`. |
| [`build_final_nb.py`](./build_final_nb.py) | Script tự động lắp ghép các cell thành Google Colab Notebook hoàn chỉnh (`DeepSteg_HoanHao_Final.ipynb`) gồm 4 bước: AI giấu tin, LSB đối chứng, quét StegExpose và AI khôi phục ảnh. |
| [`create_lsb_stego.py`](./create_lsb_stego.py) | Script độc lập tạo ảnh giấu tin bằng phương pháp LSB cổ điển (`stego_lsb_detected.png`) từ `data/sample_100.jpg` với tỷ lệ giấu 100% để kiểm thử khả năng phát hiện của StegExpose. |
| [`steg_model.pth`](./steg_model.pth) | Trọng số mô hình Deep Steganography (PyTorch) đã được huấn luyện sẵn (~1.25 MB), sẵn sàng nạp để suy luận (giấu và tách ảnh). |
| [`StegExpose.jar`](./StegExpose.jar) | Công cụ thám mã ảnh (Steganalysis) viết bằng Java, kết hợp các thuật toán thống kê (RS Analysis, Chi-Square, Sample Pairs, Primary Sets) để phát hiện ảnh giấu tin. |
| [`So_Do_Kien_Truc.html`](./So_Do_Kien_Truc.html) | Trang HTML tương tác (dùng Mermaid.js) minh họa **Mô hình Tổng quát** và **Mô hình Chi tiết** của mạng Prep, Hiding, Reveal và luồng kiểm định StegExpose. |
| [`Nguyễn Văn Tùng - Báo cáo lần 1 (1).docx`](./Nguy%E1%BB%85n%20V%C4%83n%20T%C3%B9ng%20-%20B%C3%A1o%20c%C3%A1o%20l%E1%BA%A7n%201%20(1).docx) | Báo cáo đồ án tốt nghiệp chi tiết: cơ sở lý thuyết Steganography/Steganalysis, thiết kế kiến trúc, hàm mất mát, kết quả thực nghiệm và đánh giá bằng MSE, PSNR, SSIM, StegExpose. |

---

## 🧠 Kiến trúc Mô hình Deep Steganography

Theo thiết kế trong [`So_Do_Kien_Truc.html`](./So_Do_Kien_Truc.html), hệ thống gồm 3 mạng con phối hợp theo kiến trúc Encoder–Decoder:

1. **Mạng Tiền Xử Lý (`Prep Network`)**:
   - Đầu vào: Ảnh bí mật (*Secret Image*, 3 kênh RGB).
   - Cấu trúc: 4 lớp `Conv2d(kernel=3x3, 50 kênh) + ReLU` giúp trích xuất và biến đổi đặc trưng ảnh bí mật thành tensor `50 × H × W`.
2. **Mạng Giấu Tin (`Hiding Network`)**:
   - Đầu vào: Ghép kênh (*Concat*) giữa Ảnh Vỏ (`3 kênh`) và đầu ra của Prep Network (`50 kênh`) → tổng cộng `53 kênh`.
   - Cấu trúc: 4 lớp `Conv2d(3x3, 50 kênh) + ReLU` + 1 lớp tuyến tính `Conv2d(3x3, 3 kênh)` tạo đầu ra phần dư (*Residual*).
   - **Cầu nối phần dư (Skip Connection)**: Cộng trực tiếp ảnh vỏ ban đầu với phần dư và kẹp giá trị về `[0, 1]` (*Clamp*) để tạo ra **Ảnh Tàng Hình (`Container Image`)**.
3. **Lớp Thêm Nhiễu (`Noise Layer`) & Mạng Khôi Phục (`Reveal Network`)**:
   - Giả lập nhiễu đường truyền trong quá trình huấn luyện nhằm tránh mô hình chỉ giấu dữ liệu thuần túy vào bit LSB.
   - `Reveal Network` nhận `Container Image` (`3 kênh`), đi qua 4 lớp `Conv2d(3x3, 50 kênh) + ReLU` và lớp cuối `Conv2d(3x3, 3 kênh) + Sigmoid` để tái tạo lại **Ảnh Bí Mật (`Revealed Image`)**.
4. **Hàm mất mát (`Total Loss`)**:
   - Kết hợp `Loss Cover` (giữa Cover Image và Container Image để giữ ảnh tàng hình giống ảnh gốc) và `Loss Secret` (giữa Secret Image và Revealed Image để khôi phục ảnh bí mật sắc nét).

---

## 🔄 Quy trình Thực nghiệm & Kiểm định (`build_final_nb.py`)

Pipeline kiểm thử trên Google Colab được xây dựng trong [`build_final_nb.py`](./build_final_nb.py) gồm 4 bước trực quan:

1. **AI Giấu Tin (`ai_stego.png`)**: Nạp [`steg_model.pth`](./steg_model.pth), chuẩn hóa ảnh Cover & Secret về kích thước `512 × 512` và sinh ảnh tàng hình.
2. **Giấu Tin LSB Đối Chứng (`lsb_stego.png`)**: Dùng OpenCV nhúng bit có xáo trộn nhiễu ngẫu nhiên (`seed=42`) vào bit thấp nhất (`& 0xFE`) để mô phỏng công cụ giấu tin cổ điển.
3. **Kiểm định Thám mã (`StegExpose.jar`)**: Quét ảnh đầu vào ở ngưỡng khắt khe (`0.05`) bằng lệnh `java -jar StegExpose.jar test_scan default 0.05`. Ảnh LSB bị phát hiện (`is suspicious`), trong khi ảnh do AI tạo ra vượt qua kiểm định an toàn.
4. **AI Khôi Phục (`ai_revealed.png`)**: Đưa `ai_stego.png` qua `model.reveal(stego_img)` để tách và tải về ảnh bí mật ban đầu.

---

## ⚙️ Hướng dẫn Sử dụng

### 1. Chuẩn bị môi trường Python
```bash
pip install torch torchvision pillow numpy opencv-python matplotlib
```
*(Yêu cầu cài đặt **Java Runtime Environment (JRE)** nếu chạy `StegExpose.jar` trên máy cục bộ).*

### 2. Kiểm tra DataLoader (`dataset.py`)
```bash
python dataset.py
```
Nếu thư mục `data/` có ít hơn 2 ảnh, script sẽ tự động tải 10 ảnh mẫu vào `data/` và in kích thước batch `(Cover, Secret)`.

### 3. Tạo ảnh LSB mẫu để kiểm thử (`create_lsb_stego.py`)
Đảm bảo có tệp `data/sample_100.jpg`, sau đó chạy:
```bash
python create_lsb_stego.py
```
Kết quả sinh ra tệp `stego_lsb_detected.png`.

### 4. Quét phát hiện giấu tin với `StegExpose.jar`
Đặt các ảnh cần kiểm tra vào một thư mục (ví dụ `test_scan/`) rồi chạy:
```bash
java -jar StegExpose.jar test_scan default 0.05
```

### 5. Xem sơ đồ kiến trúc trực quan
Mở trực tiếp tệp [`So_Do_Kien_Truc.html`](./So_Do_Kien_Truc.html) bằng trình duyệt web bất kỳ để xem sơ đồ tổng quát và chi tiết từng lớp mạng.

### 6. Dựng lại Notebook Colab (`build_final_nb.py`)
Chỉnh sửa đường dẫn tệp `.ipynb` đầu vào/đầu ra trong [`build_final_nb.py`](./build_final_nb.py) và chạy:
```bash
python build_final_nb.py
```
Sau đó tải Notebook kết quả cùng [`steg_model.pth`](./steg_model.pth) lên Google Colab để chạy demo tương tác.

---

## 📊 Đánh giá Thực nghiệm

Chi tiết kết quả thực nghiệm, biểu đồ và bảng đối chiếu các chỉ số chất lượng ảnh (**MSE**, **PSNR**, **SSIM**) cùng kết quả kiểm định khả năng chống thám mã bằng **StegExpose** được trình bày đầy đủ trong [`Nguyễn Văn Tùng - Báo cáo lần 1 (1).docx`](./Nguy%E1%BB%85n%20V%C4%83n%20T%C3%B9ng%20-%20B%C3%A1o%20c%C3%A1o%20l%E1%BA%A7n%201%20(1).docx).
