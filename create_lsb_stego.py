import numpy as np
from PIL import Image
import os

def create_lsb_stego():
    input_path = 'data/sample_100.jpg'
    output_path = 'stego_lsb_detected.png'
    
    # Đọc ảnh
    img = Image.open(input_path).convert('RGB')
    arr = np.array(img)
    
    # Tạo ma trận nhiễu ngẫu nhiên (chỉ thay đổi bit cuối cùng - LSB)
    # Để chắc chắn StegExpose phát hiện dễ dàng, ta giấu ngẫu nhiên vào toàn bộ ảnh (tỷ lệ giấu 100%)
    noise = np.random.randint(0, 2, size=arr.shape, dtype=np.uint8)
    
    # Xóa bit cuối cùng của ảnh gốc và cộng với nhiễu
    stego_arr = (arr & 0xFE) | noise
    
    # Lưu dưới dạng PNG để không bị nén mất dữ liệu (lossless)
    stego_img = Image.fromarray(stego_arr)
    stego_img.save(output_path)
    print(f"Đã tạo thành công ảnh LSB Stego: {output_path}")

if __name__ == '__main__':
    create_lsb_stego()
