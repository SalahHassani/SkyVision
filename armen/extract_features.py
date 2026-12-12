"""Extract frozen pretrained embeddings for all images.

usage: python extract_features.py <timm_name> <size> [rotations e.g. 0,90,180,270]
Saves features/<short>_<size>_r<rot>.npy per rotation (manifest order).
"""
import sys
import time
from pathlib import Path

import numpy as np
import timm
import torch
import torch.nn.functional as F

torch.set_num_threads(4)
DEV = "cuda" if torch.cuda.is_available() else "cpu"
HERE = Path(__file__).resolve().parent
name, size = sys.argv[1], int(sys.argv[2])
rots = [int(r) for r in (sys.argv[3] if len(sys.argv) > 3 else "0").split(",")]
short = name.split(".")[0]
(HERE / "features").mkdir(exist_ok=True)

kw = dict(img_size=size) if "vit" in name else {}
model = timm.create_model(name, pretrained=True, num_classes=0, **kw).eval().to(DEV)
cfg = model.pretrained_cfg
mean = torch.tensor(cfg["mean"]).view(1, 3, 1, 1)
std = torch.tensor(cfg["std"]).view(1, 3, 1, 1)
X = np.load(HERE / "cache" / "cache_384.npy", mmap_mode="r")

for rot in rots:
    out = HERE / "features" / f"{short}_{size}_r{rot}.npy"
    if out.exists():
        print("skip", out.name)
        continue
    feats, t0 = [], time.time()
    with torch.inference_mode():
        for s in range(0, len(X), 64):
            x = torch.from_numpy(np.ascontiguousarray(X[s:s + 64])).permute(0, 3, 1, 2).float() / 255
            x = F.interpolate(x, size=(size, size), mode="bilinear", antialias=True, align_corners=False)
            x = torch.rot90(x, rot // 90, dims=(2, 3))
            x = x.to(DEV)
            with torch.autocast(DEV, dtype=torch.bfloat16, enabled=DEV == "cuda"):
                f = model((x - mean.to(DEV)) / std.to(DEV))
            feats.append(f.float().cpu().numpy())
            if s % 320 == 0:
                print(short, rot, s, f"{time.time() - t0:.0f}s", flush=True)
    np.save(out, np.concatenate(feats).astype(np.float32))
    print("saved", out.name, f"{time.time() - t0:.0f}s", flush=True)
