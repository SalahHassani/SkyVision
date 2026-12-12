"""Shared helpers for Armen's SkyVision solution: data index, groups, CV, metrics, physics features."""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedGroupKFold

HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "skyclass-dataset"
CACHE = HERE / "cache"
FEATS = HERE / "features"
N_CLASSES = 7
SEED = 42


def load_index():
    idx = pd.read_csv(CACHE / "index.csv")
    classes = pd.read_json(DATA / "classes.json", typ="series").tolist()
    return idx, classes


def macro_f1(y, p):
    return f1_score(y, p, labels=range(N_CLASSES), average="macro", zero_division=0)


def near_duplicate_groups(thumbs, threshold=0.95):
    """Union-find over pairs with cosine similarity > threshold (mean-subtracted 32px thumbnails)."""
    S = thumbs @ thumbs.T
    parent = np.arange(len(S))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i, j in zip(*np.where(np.triu(S, 1) > threshold)):
        parent[find(i)] = find(j)
    return np.array([find(i) for i in range(len(S))])


def cv_folds(y, groups, n_splits=5, seed=SEED):
    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    return list(sgkf.split(np.zeros(len(y)), y, groups))


def rgba_to_cache(rgba, size=384):
    """Same preprocessing as prep_cache.py: apply alpha mask, bicubic-resize to `size`."""
    from PIL import Image
    rgb = (rgba[..., :3] * (rgba[..., 3:4] > 0)).astype(np.uint8)
    return np.array(Image.fromarray(rgb).resize((size, size), Image.BICUBIC))


BACKBONES = {  # short name -> (timm name, input size)
    "efficientnet": ("efficientnet_b0.ra_in1k", 256),
    "convnext": ("convnext_tiny.fb_in22k", 224),
    "dinov2": ("vit_small_patch14_dinov2.lvd142m", 224),
    "dinov2b": ("vit_base_patch14_dinov2.lvd142m", 224),
    "dinov2l": ("vit_large_patch14_dinov2.lvd142m", 224),
    "convnextb": ("convnext_base.fb_in22k", 224),
    "eva02b": ("eva02_base_patch14_224.mim_in22k", 224),
}


class Embedder:
    """Frozen pretrained backbone -> pooled embedding (same pipeline as extract_features.py)."""

    def __init__(self, short):
        import timm
        import torch
        self.torch = torch
        name, self.size = BACKBONES[short]
        kw = dict(img_size=self.size) if "vit" in name else {}
        self.dev = "cuda" if torch.cuda.is_available() else "cpu"
        self.model = timm.create_model(name, pretrained=True, num_classes=0, **kw).eval().to(self.dev)
        cfg = self.model.pretrained_cfg
        self.mean = torch.tensor(cfg["mean"]).view(1, 3, 1, 1)
        self.std = torch.tensor(cfg["std"]).view(1, 3, 1, 1)

    def __call__(self, x384, rot=0, batch=16):
        torch, F = self.torch, self.torch.nn.functional
        out = []
        with torch.inference_mode():
            for s in range(0, len(x384), batch):
                x = torch.from_numpy(np.array(x384[s:s + batch])).permute(0, 3, 1, 2).float() / 255
                x = F.interpolate(x, size=(self.size, self.size), mode="bilinear", antialias=True, align_corners=False)
                x = torch.rot90(x, rot // 90, dims=(2, 3))
                out.append(self.model(((x - self.mean) / self.std).to(self.dev)).float().cpu().numpy())
        return np.concatenate(out).astype(np.float32)


def physics_features(img):
    """Hand-crafted sky features from one RGB uint8 image (black outside the fisheye circle)."""
    h, w, _ = img.shape
    yy, xx = np.mgrid[:h, :w]
    r = np.hypot(yy - (h - 1) / 2, xx - (w - 1) / 2) / (h / 2)
    mask = r < 0.98
    f = img.astype(np.float32)
    R, G, B = f[..., 0], f[..., 1], f[..., 2]
    bright = f.mean(-1)
    rb = (R + 1) / (B + 1)
    mx, mn = f.max(-1), f.min(-1)
    sat = (mx - mn) / (mx + 1)
    gy, gx = np.gradient(bright)
    grad = np.hypot(gx, gy)
    feats = {}
    for name, ch in [("bright", bright), ("rb", rb), ("sat", sat), ("grad", grad), ("R", R), ("G", G), ("B", B)]:
        v = ch[mask]
        q = np.quantile(v, [0.05, 0.25, 0.5, 0.75, 0.95])
        feats.update({f"{name}_mean": v.mean(), f"{name}_std": v.std(),
                      **{f"{name}_q{int(p * 100)}": x for p, x in zip([0.05, 0.25, 0.5, 0.75, 0.95], q)}})
    for k, (a, b) in enumerate([(0, 0.33), (0.33, 0.66), (0.66, 0.98)]):  # zenith -> horizon rings
        ring = (r >= a) & (r < b)
        feats[f"ring{k}_bright"] = bright[ring].mean()
        feats[f"ring{k}_rb"] = rb[ring].mean()
        feats[f"ring{k}_grad"] = grad[ring].mean()
        feats[f"ring{k}_bstd"] = bright[ring].std()
    feats["sat_frac"] = (mx[mask] > 250).mean()  # sun / glare
    feats["cloud_frac_rb"] = (rb[mask] > 0.8).mean()  # common R/B cloud threshold heuristic
    hist, _ = np.histogram(np.clip(rb[mask], 0.4, 1.2), bins=8, range=(0.4, 1.2))
    feats.update({f"rbhist{i}": v / mask.sum() for i, v in enumerate(hist)})
    return feats


def physics_table(x384):
    from PIL import Image
    rows = [physics_features(np.array(Image.fromarray(np.asarray(x)).resize((192, 192), Image.BILINEAR))) for x in x384]
    return pd.DataFrame(rows)
