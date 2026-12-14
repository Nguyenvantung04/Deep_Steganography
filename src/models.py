import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def to_8bit_ste(x: torch.Tensor) -> torch.Tensor:
    """Straight-Through Estimator (STE) mô phỏng lượng tử hóa ảnh PNG 8-bit khả vi."""
    return x + (torch.round(x.clamp(0.0, 1.0) * 255.0) / 255.0 - x).detach()


class ResBlock(nn.Module):
    def __init__(self, c: int):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(c, c, 3, 1, 1, bias=False),
            nn.BatchNorm2d(c),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(c, c, 3, 1, 1, bias=False),
            nn.BatchNorm2d(c),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.leaky_relu(x + self.conv(x), 0.2)


# =============================================================================
# 1. PHƯƠNG PHÁP 1: DEEPSTEG / DEPENDENT DEEP HIDING (DDH)
# =============================================================================
class PrepNetwork(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(3, 64, 3, 1, 1),
            nn.LeakyReLU(0.2, inplace=True),
            ResBlock(64),
            ResBlock(64),
            nn.Conv2d(64, 64, 3, 1, 1),
            nn.LeakyReLU(0.2, inplace=True),
        )

    def forward(self, s: torch.Tensor) -> torch.Tensor:
        return self.conv(s)


class HidingNetwork(nn.Module):
    def __init__(self):
        super().__init__()
        self.in_conv = nn.Sequential(nn.Conv2d(3 + 64, 64, 3, 1, 1), nn.LeakyReLU(0.2, inplace=True))
        self.res = nn.Sequential(ResBlock(64), ResBlock(64), ResBlock(64), ResBlock(64))
        self.out_conv = nn.Sequential(nn.Conv2d(64, 3, 3, 1, 1), nn.Tanh())

    def forward(self, c: torch.Tensor, s_feat: torch.Tensor) -> torch.Tensor:
        x = torch.cat([c, s_feat], dim=1)
        residual = self.out_conv(self.res(self.in_conv(x))) * 0.08
        return torch.clamp(c + residual, 0.0, 1.0)


class RevealNetwork(nn.Module):
    def __init__(self):
        super().__init__()
        self.in_conv = nn.Sequential(nn.Conv2d(3, 64, 3, 1, 1), nn.LeakyReLU(0.2, inplace=True))
        self.res = nn.Sequential(ResBlock(64), ResBlock(64), ResBlock(64), ResBlock(64), ResBlock(64))
        self.out_conv = nn.Sequential(nn.Conv2d(64, 3, 3, 1, 1), nn.Sigmoid())

    def forward(self, cont: torch.Tensor) -> torch.Tensor:
        return self.out_conv(self.res(self.in_conv(cont)))


class DeepSteganography(nn.Module):
    def __init__(self):
        super().__init__()
        self.prep = PrepNetwork()
        self.hide = HidingNetwork()
        self.reveal = RevealNetwork()

    def forward(self, c: torch.Tensor, s: torch.Tensor):
        s_feat = self.prep(s)
        cont = self.hide(c, s_feat)
        cont_8bit = to_8bit_ste(cont)
        if self.training:
            cont_noisy = (cont_8bit + torch.randn_like(cont_8bit) * 0.01).clamp(0.0, 1.0)
        else:
            cont_noisy = cont_8bit
        rev = self.reveal(cont_noisy)
        return cont, rev


# =============================================================================
# 2. PHƯƠNG PHÁP 2: UNIVERSAL DEEP HIDING (UDH - U-NET + RESNET)
# =============================================================================
class HideNetUDH(nn.Module):
    def __init__(self, nf: int = 64):
        super().__init__()
        self.down1 = nn.Sequential(nn.Conv2d(3, nf, 4, 2, 1), nn.LeakyReLU(0.2, True))
        self.down2 = nn.Sequential(nn.Conv2d(nf, nf * 2, 4, 2, 1, bias=False), nn.BatchNorm2d(nf * 2), nn.LeakyReLU(0.2, True))
        self.down3 = nn.Sequential(nn.Conv2d(nf * 2, nf * 4, 4, 2, 1, bias=False), nn.BatchNorm2d(nf * 4), nn.LeakyReLU(0.2, True))
        self.bottleneck = nn.Sequential(ResBlock(nf * 4), ResBlock(nf * 4))
        self.up3 = nn.Sequential(nn.ConvTranspose2d(nf * 4, nf * 2, 4, 2, 1, bias=False), nn.BatchNorm2d(nf * 2), nn.ReLU(True))
        self.up2 = nn.Sequential(nn.ConvTranspose2d(nf * 4, nf, 4, 2, 1, bias=False), nn.BatchNorm2d(nf), nn.ReLU(True))
        self.up1 = nn.Sequential(nn.ConvTranspose2d(nf * 2, 3, 4, 2, 1), nn.Tanh())

    def forward(self, s: torch.Tensor) -> torch.Tensor:
        d1 = self.down1(s)
        d2 = self.down2(d1)
        d3 = self.down3(d2)
        b = self.bottleneck(d3)
        u3 = self.up3(b)
        u2 = self.up2(torch.cat([u3, d2], dim=1))
        se = self.up1(torch.cat([u2, d1], dim=1)) * 0.08
        return se


class RevealNetUDH(nn.Module):
    def __init__(self, nf: int = 64):
        super().__init__()
        self.in_conv = nn.Sequential(nn.Conv2d(3, nf, 3, 1, 1), nn.LeakyReLU(0.2, True))
        self.res = nn.Sequential(ResBlock(nf), ResBlock(nf), ResBlock(nf), ResBlock(nf), ResBlock(nf))
        self.out_conv = nn.Sequential(nn.Conv2d(nf, 3, 3, 1, 1), nn.Sigmoid())

    def forward(self, cont: torch.Tensor) -> torch.Tensor:
        return self.out_conv(self.res(self.in_conv(cont)))


class UniversalDeepHiding(nn.Module):
    def __init__(self):
        super().__init__()
        self.hide = HideNetUDH()
        self.reveal = RevealNetUDH()

    def forward(self, c: torch.Tensor, s: torch.Tensor):
        se = self.hide(s)
        cont = torch.clamp(c + se, 0.0, 1.0)
        cont_8bit = to_8bit_ste(cont)
        rev = self.reveal(cont_8bit)
        return cont, rev, se


# =============================================================================
# 3. PHƯƠNG PHÁP 3: LSB TRUYỀN THỐNG (4-BIT KEYED REPLACEMENT)
# =============================================================================
def lsb_4bit_hide_and_reveal(cover_np: np.ndarray, secret_aligned_np: np.ndarray, seed: int = 42):
    """Nhúng 4 bit cao (MSB) của ảnh bí mật vào 4 bit thấp (LSB) của ảnh phủ kết hợp khóa dòng XOR."""
    rng = np.random.RandomState(seed)
    key_noise = rng.randint(0, 16, cover_np.shape, dtype=np.uint8)

    cover_bg = cover_np & 0xF0
    secret_fg = (secret_aligned_np >> 4) ^ key_noise
    stego_lsb = (cover_bg | secret_fg).astype(np.uint8)

    recovered_bits = (stego_lsb & 0x0F) ^ key_noise
    revealed_lsb = ((recovered_bits << 4) | 0x08).astype(np.uint8)
    return stego_lsb, revealed_lsb
