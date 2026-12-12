"""Live inference for the final ensemble: raw RGBA images -> class probabilities.

Members (see final_ensemble.json):
  ft_<tag>              fine-tuned timm models, 5 fold checkpoints each, 8-view dihedral TTA
  fr_<backbone>_C.._nocw frozen backbone + logistic regression trained on 4 rotations, 4-rotation TTA
Ensemble = unweighted mean of member probabilities (identical to how final_test.npy was produced).
"""
import json
import re

import numpy as np
import timm
import torch
import torch.nn.functional as F
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from common import BACKBONES, CACHE, FEATS, HERE, N_CLASSES, Embedder, load_index, rgba_to_cache

DEV = "cuda" if torch.cuda.is_available() else "cpu"
ROTS = (0, 90, 180, 270)


class FineTuned:
    def __init__(self, tag):
        cfg = json.loads((FEATS / f"ft_{tag}_log.json").read_text())["args"]
        self.size, self.cache = cfg["size"], cfg.get("cache", 384)
        kw = dict(img_size=self.size) if ("vit" in cfg["model"] or "eva" in cfg["model"]) else {}
        self.models = []
        for k in range(5):
            m = timm.create_model(cfg["model"], pretrained=False, num_classes=N_CLASSES, **kw)
            m.load_state_dict(torch.load(HERE / "checkpoints" / f"{tag}_fold{k}.pt", map_location="cpu"))
            self.models.append(m.eval().to(DEV))
        pc = self.models[0].pretrained_cfg
        self.mean = torch.tensor(pc["mean"], device=DEV).view(1, 3, 1, 1)
        self.std = torch.tensor(pc["std"], device=DEV).view(1, 3, 1, 1)

    @torch.no_grad()
    def __call__(self, caches):
        x = torch.from_numpy(np.stack(caches[self.cache])).to(DEV).permute(0, 3, 1, 2).float() / 255
        x = F.interpolate(x, size=(self.size, self.size), mode="bilinear", antialias=True, align_corners=False)
        x = (x - self.mean) / self.std
        p = 0
        for m in self.models:
            for k in range(4):
                for fl in (False, True):
                    v = torch.rot90(x, k, dims=(2, 3))
                    v = v.flip(3) if fl else v
                    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=DEV == "cuda"):
                        p = p + m(v).float().softmax(1)
        return (p / (8 * len(self.models))).cpu().numpy()


class Frozen:
    def __init__(self, short, C, class_weight):
        self.embed = Embedder(short)
        name, size = BACKBONES[short]
        idx, _ = load_index()
        tr = (idx.split == "train").values
        y = idx.label.values[tr].astype(int)
        Xr = [np.load(FEATS / f"{name.split('.')[0]}_{size}_r{r}.npy")[tr] for r in ROTS]
        self.clf = make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=3000, class_weight=class_weight))
        self.clf.fit(np.vstack(Xr), np.tile(y, len(ROTS)))

    def __call__(self, caches):
        x = np.stack(caches[384])
        return np.mean([self.clf.predict_proba(self.embed(x, rot=r)) for r in ROTS], axis=0)


def build_member(name):
    if name.startswith("ft_"):
        return FineTuned(name[3:])
    m = re.match(r"fr_(\w+?)_C([\d.]+)(_nocw)?$", name)
    return Frozen(m.group(1), float(m.group(2)), None if m.group(3) else "balanced")


class EnsemblePredictor:
    def __init__(self, spec=HERE / "final_ensemble.json"):
        self.names = json.loads(spec.read_text())["members"]
        self.members = [build_member(n) for n in self.names]

    def predict_proba(self, rgba_batch):
        caches = {s: [rgba_to_cache(im, s) for im in rgba_batch] for s in (384, 512)}
        return np.mean([m(caches) for m in self.members], axis=0)

    def predict(self, rgba_batch):
        return self.predict_proba(rgba_batch).argmax(1).astype(np.int64)
