"""Smaller copies of the SDXL weights for a 16 GB / 6 GB machine: the matrices of the UNet and of the ControlNets in fp8 (e4m3fn, what
--fp8_e4m3fn-unet does at load time anyway), biases and norms stay fp16; CLIP-Vision fp32 -> fp16.

    python lite_weights.py <src.safetensors> <dst.safetensors> unet|cn|fp16
        unet: an SDXL checkpoint (only the UNet in fp8; CLIP and VAE fp16); cn: a ControlNet; fp16: everything in fp16
"""
import sys
import torch
from safetensors.torch import load_file, save_file

src, dst, mode = sys.argv[1], sys.argv[2], sys.argv[3]
sd = load_file(src)
out = {}
for k, v in sd.items():
    if not v.is_floating_point():
        out[k] = v
    elif mode == "fp16":
        out[k] = v.to(torch.float16)
    elif mode == "unet" and not k.startswith("model.diffusion_model."):
        out[k] = v.to(torch.float16)          # CLIP and VAE of the checkpoint
    elif v.ndim >= 2:
        out[k] = v.to(torch.float8_e4m3fn)
    else:
        out[k] = v.to(torch.float16)
save_file(out, dst)
print(dst, sum(t.numel() * t.element_size() for t in out.values()) / 1e9, "GB")
