import os
import urllib.request
from PIL import Image
import torch
from torch.utils.data import Dataset
import torchvision.transforms as transforms
import glob

class SteganographyDataset(Dataset):
    def __init__(self, data_dir, transform=None):
        self.data_dir = data_dir
        self.image_paths = glob.glob(os.path.join(data_dir, '*.jpg')) + glob.glob(os.path.join(data_dir, '*.png'))
        self.transform = transform
        
        # Đảm bảo có ít nhất 2 ảnh để ghép cặp (cover và secret)
        if len(self.image_paths) < 2:
            self.download_sample_images(self.data_dir)
            self.image_paths = glob.glob(os.path.join(data_dir, '*.jpg'))

    def __len__(self):
        # Mỗi lần lấy ta cần 2 ảnh: 1 cover, 1 secret
        return len(self.image_paths) // 2

    def __getitem__(self, idx):
        cover_path = self.image_paths[idx * 2]
        secret_path = self.image_paths[idx * 2 + 1]
        
        cover_img = Image.open(cover_path).convert('RGB')
        secret_img = Image.open(secret_path).convert('RGB')
        
        if self.transform:
            cover_img = self.transform(cover_img)
            secret_img = self.transform(secret_img)
            
        return cover_img, secret_img

    def download_sample_images(self, data_dir, num_images=10):
        print(f"Downloading {num_images} sample images to {data_dir}...")
        os.makedirs(data_dir, exist_ok=True)
        for i in range(num_images):
            try:
                url = f"https://picsum.photos/256/256?random={i}"
                urllib.request.urlretrieve(url, os.path.join(data_dir, f"sample_{i}.jpg"))
            except Exception as e:
                print(f"Failed to download image {i}: {e}")
        print("Download complete.")

def get_dataloader(data_dir='data', batch_size=2, img_size=256):
    transform = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(), # Chuyển đổi thành tensor và scale về [0, 1]
    ])
    
    dataset = SteganographyDataset(data_dir=data_dir, transform=transform)
    dataloader = torch.utils.data.DataLoader(dataset, batch_size=batch_size, shuffle=True)
    return dataloader

if __name__ == '__main__':
    # Test dataloader
    dataloader = get_dataloader(batch_size=2)
    for cover, secret in dataloader:
        print("Cover batch shape:", cover.shape)
        print("Secret batch shape:", secret.shape)
        break
