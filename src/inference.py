import argparse
import os
import shutil
import subprocess
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms

from losses import calc_mse, calc_psnr, calc_ssim
from models import DeepSteganography, UniversalDeepHiding, lsb_4bit_hide_and_reveal


def run_all_methods(cover_path: str, secret_path: str, out_dir: str = "outputs",
                    ds_weight: str = "best_deepsteg_model.pth", udh_weight: str = "best_udh_model.pth"):
    os.makedirs(out_dir, exist_ok=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    cover_pil = Image.open(cover_path).convert("RGB")
    secret_pil = Image.open(secret_path).convert("RGB")
    w_c, h_c = cover_pil.size
    orig_secret_size = secret_pil.size

    secret_aligned_pil = secret_pil.resize((w_c, h_c), Image.Resampling.LANCZOS)
    to_t = transforms.ToTensor()
    to_pil = transforms.ToPILImage()

    c_t = to_t(cover_pil).unsqueeze(0).to(dev)
    s_t = to_t(secret_aligned_pil).unsqueeze(0).to(dev)
    c_np = np.array(cover_pil)
    s_np = np.array(secret_pil)

    # 1. DeepSteg (DDH)
    ds = DeepSteganography().to(dev)
    ck_ds = torch.load(ds_weight, map_location=dev)
    ds.load_state_dict(ck_ds["model_state"] if isinstance(ck_ds, dict) and "model_state" in ck_ds else ck_ds)
    ds.eval()

    with torch.no_grad():
        ds_cont = ds.hide(c_t, ds.prep(s_t))
        ds_rev = ds.reveal(ds_cont)

    stego_ds_pil = to_pil(ds_cont.squeeze().cpu().clamp(0, 1))
    rev_ds_pil = to_pil(ds_rev.squeeze().cpu().clamp(0, 1))
    if rev_ds_pil.size != orig_secret_size:
        rev_ds_pil = rev_ds_pil.resize(orig_secret_size, Image.Resampling.LANCZOS)
    stego_ds_pil.save(os.path.join(out_dir, "03_deepsteg_stego.png"))
    rev_ds_pil.save(os.path.join(out_dir, "05_deepsteg_revealed.png"))

    # 2. Universal Deep Hiding (UDH)
    udh = UniversalDeepHiding().to(dev)
    ck_u = torch.load(udh_weight, map_location=dev)
    udh.load_state_dict(ck_u["model_state"] if isinstance(ck_u, dict) and "model_state" in ck_u else ck_u)
    udh.eval()

    pad_h = (8 - h_c % 8) % 8
    pad_w = (8 - w_c % 8) % 8
    c_pad = F.pad(c_t, (0, pad_w, 0, pad_h), mode="reflect")
    s_pad = F.pad(s_t, (0, pad_w, 0, pad_h), mode="reflect")

    with torch.no_grad():
        u_se = udh.hide(s_pad)
        u_cont_pad = torch.clamp(c_pad + u_se, 0.0, 1.0)
        u_rev_pad = udh.reveal(u_cont_pad)

    stego_u_pil = to_pil(u_cont_pad[:, :, :h_c, :w_c].squeeze().cpu().clamp(0, 1))
    rev_u_pil = to_pil(u_rev_pad[:, :, :h_c, :w_c].squeeze().cpu().clamp(0, 1))
    if rev_u_pil.size != orig_secret_size:
        rev_u_pil = rev_u_pil.resize(orig_secret_size, Image.Resampling.LANCZOS)
    stego_u_pil.save(os.path.join(out_dir, "04_udh_stego.png"))
    rev_u_pil.save(os.path.join(out_dir, "06_udh_revealed.png"))

    # 3. LSB 4-bit
    stego_lsb_np, rev_lsb_aligned = lsb_4bit_hide_and_reveal(c_np, np.array(secret_aligned_pil))
    stego_lsb_pil = Image.fromarray(stego_lsb_np)
    rev_lsb_pil = Image.fromarray(rev_lsb_aligned)
    if rev_lsb_pil.size != orig_secret_size:
        rev_lsb_pil = rev_lsb_pil.resize(orig_secret_size, Image.Resampling.LANCZOS)
    stego_lsb_pil.save(os.path.join(out_dir, "07_lsb_stego.png"))
    rev_lsb_pil.save(os.path.join(out_dir, "08_lsb_revealed.png"))

    for name, st_pil, rv_pil in [
        ("DeepSteg (DDH)", stego_ds_pil, rev_ds_pil),
        ("UDH (U-Net)   ", stego_u_pil, rev_u_pil),
        ("LSB (4-bit)   ", stego_lsb_pil, rev_lsb_pil),
    ]:
        st_np, rv_np = np.array(st_pil), np.array(rv_pil)
        print(
            f"[{name}] Cover: PSNR={calc_psnr(c_np, st_np):.2f}dB, SSIM={calc_ssim(c_np, st_np):.4f}, MSE={calc_mse(c_np, st_np):.2f} | "
            f"Secret: PSNR={calc_psnr(s_np, rv_np):.2f}dB, SSIM={calc_ssim(s_np, rv_np):.4f}, MSE={calc_mse(s_np, rv_np):.2f}"
        )

    if os.path.exists("StegExpose.jar") and shutil.which("java"):
        res = subprocess.run(["java", "-jar", "StegExpose.jar", out_dir, "default", "0.2"], capture_output=True, text=True)
        print("\n[StegExpose Scan Output]\n" + (res.stdout.strip() or "Tất cả ảnh sạch / không phát hiện bất thường."))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Chạy giấu và khôi phục ảnh trên cả 3 phương pháp")
    parser.add_argument("--cover", type=str, default="dataset_images/01_cover_cau_ha_noi_ban_dem.png")
    parser.add_argument("--secret", type=str, default="dataset_images/02_secret_ban_do_dia_hinh.png")
    parser.add_argument("--out_dir", type=str, default="outputs")
    args = parser.parse_args()
    run_all_methods(args.cover, args.secret, args.out_dir)
