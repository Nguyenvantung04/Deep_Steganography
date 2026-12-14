import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def ssim_loss(x: torch.Tensor, y: torch.Tensor, win: int = 11, sigma: float = 1.5) -> torch.Tensor:
    """Hàm mất mát cấu trúc SSIM khả vi dùng trong huấn luyện DeepSteg và UDH."""
    C1, C2 = 0.01 ** 2, 0.03 ** 2
    ch = x.shape[1]
    g = torch.arange(win, dtype=x.dtype, device=x.device) - win // 2
    g = torch.exp(-(g ** 2) / (2 * sigma ** 2))
    g = g / g.sum()
    k = (g[:, None] * g[None, :]).expand(ch, 1, win, win).contiguous()
    mx = F.conv2d(x, k, padding=win // 2, groups=ch)
    my = F.conv2d(y, k, padding=win // 2, groups=ch)
    sxx = F.conv2d(x * x, k, padding=win // 2, groups=ch) - mx * mx
    syy = F.conv2d(y * y, k, padding=win // 2, groups=ch) - my * my
    sxy = F.conv2d(x * y, k, padding=win // 2, groups=ch) - mx * my
    s = ((2 * mx * my + C1) * (2 * sxy + C2)) / ((mx * mx + my * my + C1) * (sxx + syy + C2) + 1e-8)
    return 1.0 - s.mean()


class SobelEdgeLoss(nn.Module):
    """Hàm mất mát đạo hàm biên Sobel giúp bảo toàn độ sắc nét của ảnh bí mật khôi phục."""

    def __init__(self):
        super().__init__()
        kx = torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=torch.float32).view(1, 1, 3, 3)
        ky = torch.tensor([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], dtype=torch.float32).view(1, 1, 3, 3)
        self.register_buffer("kx", kx)
        self.register_buffer("ky", ky)

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        c = pred.shape[1]
        kx = self.kx.repeat(c, 1, 1, 1).to(pred.device, pred.dtype)
        ky = self.ky.repeat(c, 1, 1, 1).to(pred.device, pred.dtype)
        gx_p = F.conv2d(pred, kx, padding=1, groups=c)
        gy_p = F.conv2d(pred, ky, padding=1, groups=c)
        gx_t = F.conv2d(target, kx, padding=1, groups=c)
        gy_t = F.conv2d(target, ky, padding=1, groups=c)
        return F.l1_loss(gx_p, gx_t) + F.l1_loss(gy_p, gy_t)


def calc_mse(img1: np.ndarray, img2: np.ndarray) -> float:
    return float(np.mean((img1.astype(np.float64) - img2.astype(np.float64)) ** 2))


def calc_psnr(img1: np.ndarray, img2: np.ndarray) -> float:
    mse = calc_mse(img1, img2)
    return 100.0 if mse == 0 else float(20 * np.log10(255.0 / np.sqrt(mse)))


def calc_ssim(img1: np.ndarray, img2: np.ndarray) -> float:
    try:
        from skimage.metrics import structural_similarity as _ssim_fn
        return float(_ssim_fn(img1, img2, channel_axis=2, data_range=255))
    except Exception:
        C1, C2 = (0.01 * 255) ** 2, (0.03 * 255) ** 2
        i1, i2 = img1.astype(np.float64), img2.astype(np.float64)
        mu1, mu2 = i1.mean(), i2.mean()
        sigma1_sq = ((i1 - mu1) ** 2).mean()
        sigma2_sq = ((i2 - mu2) ** 2).mean()
        sigma12 = ((i1 - mu1) * (i2 - mu2)).mean()
        return float(((2 * mu1 * mu2 + C1) * (2 * sigma12 + C2)) / ((mu1 ** 2 + mu2 ** 2 + C1) * (sigma1_sq + sigma2_sq + C2)))
