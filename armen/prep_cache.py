"""Build a resized RGB cache (mask applied, outside circle = black) in manifest order."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

DATA = Path(__file__).resolve().parent.parent / "skyclass-dataset"
OUT = Path(__file__).resolve().parent / "cache"
SIZE = int(sys.argv[1]) if len(sys.argv) > 1 else 384

OUT.mkdir(exist_ok=True)
m = pd.read_csv(DATA / "manifest.csv")
arr = np.empty((len(m), SIZE, SIZE, 3), np.uint8)
for i, p in enumerate(m.path):
    im = np.array(Image.open(DATA / p))
    rgb = im[..., :3] * (im[..., 3:4] > 0)
    arr[i] = np.array(Image.fromarray(rgb.astype(np.uint8)).resize((SIZE, SIZE), Image.BICUBIC))
    if i % 200 == 0:
        print(i, flush=True)
np.save(OUT / f"cache_{SIZE}.npy", arr)
m[["image_id", "split", "label"]].to_csv(OUT / "index.csv", index_label="idx")
print("saved", arr.shape)
