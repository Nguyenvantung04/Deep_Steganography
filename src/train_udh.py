import argparse
import glob
import os
import torch
import torch.nn as nn
import torch.optim as optim
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms

from losses import ssim_loss, SobelEdgeLoss
from models import UniversalDeepHiding


class UDHDataset(Dataset):
    def __init__(self, paths, tf):
        self.paths = paths
        self.tf = tf

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        p1 = self.paths[idx]
        p2 = self.paths[(idx + 137) % len(self.paths)]
        return self.tf(Image.open(p1).convert("RGB")), self.tf(Image.open(p2).convert("RGB"))


def train_udh(data_dir: str, epochs: int = 1200, batch_size: int = 16, lr: float = 2e-4, save_path: str = "best_udh_model.pth"):
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    paths = sorted(glob.glob(os.path.join(data_dir, "*.*")))
    if len(paths) < 2:
        raise RuntimeError(f"Cần ít nhất 2 ảnh trong thư mục {data_dir} để huấn luyện.")

    tf_train = transforms.Compose([
        transforms.Resize((256, 256)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.ToTensor(),
    ])
    tf_val = transforms.Compose([transforms.Resize((256, 256)), transforms.ToTensor()])

    train_loader = DataLoader(UDHDataset(paths, tf_train), batch_size=batch_size, shuffle=True, num_workers=2, pin_memory=True)
    val_loader = DataLoader(UDHDataset(paths[: min(100, len(paths))], tf_val), batch_size=batch_size, shuffle=False)

    model = UniversalDeepHiding().to(dev)
    opt = optim.Adam(model.parameters(), lr=lr, betas=(0.9, 0.999), weight_decay=1e-5)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=5e-6)
    c_mse, c_l1 = nn.MSELoss(), nn.L1Loss()
    edge_loss_fn = SobelEdgeLoss().to(dev)

    best_val_score = float("inf")
    for ep in range(1, epochs + 1):
        model.train()
        train_loss = 0.0
        for c, s in train_loader:
            c, s = c.to(dev), s.to(dev)
            opt.zero_grad()
            cont, rev, se = model(c, s)
            loss_c = c_mse(cont, c) + 0.5 * c_l1(se, torch.zeros_like(se)) + 0.3 * ssim_loss(cont, c)
            loss_s = c_mse(rev, s) + 1.5 * c_l1(rev, s) + 0.8 * ssim_loss(rev, s) + 0.3 * edge_loss_fn(rev, s)
            loss = 1.0 * loss_c + 3.0 * loss_s
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            opt.step()
            train_loss += loss.item()

        scheduler.step()
        if ep % 5 == 0 or ep == 1 or ep == epochs:
            model.eval()
            val_loss_c, val_loss_s = 0.0, 0.0
            with torch.no_grad():
                for vc, vs in val_loader:
                    vc, vs = vc.to(dev), vs.to(dev)
                    v_cont, v_rev, _ = model(vc, vs)
                    val_loss_c += c_mse(v_cont, vc).item()
                    val_loss_s += c_mse(v_rev, vs).item()
            val_loss_c /= len(val_loader)
            val_loss_s /= len(val_loader)
            val_score = val_loss_c + 2.0 * val_loss_s
            if val_score < best_val_score:
                best_val_score = val_score
                torch.save(model.state_dict(), save_path)
            print(f"Epoch [{ep:4d}/{epochs}] | Train Loss: {train_loss / len(train_loader):.4f} | Val Score: {val_score:.6f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Huấn luyện mô hình Universal Deep Hiding (UDH)")
    parser.add_argument("--data_dir", type=str, default="dataset_images")
    parser.add_argument("--epochs", type=int, default=1200)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--save_path", type=str, default="best_udh_model.pth")
    args = parser.parse_args()
    train_udh(args.data_dir, args.epochs, args.batch_size, save_path=args.save_path)
