"""Amaan: fine-tune a timm backbone with grouped 5-fold CV on Armen's folds.

Adapted from armen/finetune.py (same folds, same recipe, same output format) with:
  * stronger brightness/contrast jitter (--jit, default +-20 % instead of +-10 %)
  * CLIP backbones, and round-2 pseudo-labels from the team's 7-model ensemble
  * reads Armen's caches read-only, writes only to ~/amaan

Augmentation is applied to TRAINING images only: rotation by any angle (0-360 deg, so 30/45/90/180 are covered),
mirror flip, +-7.5 % zoom, brightness and contrast. Prediction averages 8 fixed views (4 x 90 deg rotations x mirror).

usage: python finetune_v2.py --tag clip_b16_224 --model vit_base_patch16_clip_224.openai --size 224 --epochs 15 --lr 2e-5
Outputs: blend_out/ft_amaan_<tag>_{oof,test}.npy (+ _log.json)
  oof  : (1381, 7) out-of-fold probabilities, train rows of Armen's index.csv
  test : (352, 7) hidden-image probabilities, mean of the 5 fold models
"""
import argparse
import json
import math
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import timm
import torch
import torch.nn.functional as F
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedGroupKFold

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="convnext_tiny.fb_in22k")
ap.add_argument("--size", type=int, default=288)
ap.add_argument("--epochs", type=int, default=20)
ap.add_argument("--bs", type=int, default=32)
ap.add_argument("--lr", type=float, default=1e-4)
ap.add_argument("--wd", type=float, default=0.05)
ap.add_argument("--smooth", type=float, default=0.1)
ap.add_argument("--drop_path", type=float, default=0.1)
ap.add_argument("--folds", default="0,1,2,3,4")
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--tag", required=True)
ap.add_argument("--cache", type=int, default=384)
ap.add_argument("--jit", type=float, default=0.4, help="brightness/contrast range width (0.4 = +-20 %)")
ap.add_argument("--zoom", type=float, default=0.15, help="zoom range width (0.15 = +-7.5 %)")
ap.add_argument("--pseudo", default="", help="npy of hidden-image probabilities for pseudo-labels")
ap.add_argument("--pseudo_thr", type=float, default=0.9)
args = ap.parse_args()
dev = "cuda"
torch.manual_seed(args.seed)
np.random.seed(args.seed)
K = 7

ARMEN = Path(os.environ.get("ARMEN_DIR", Path.home() / "SkyVision/armen"))   # read-only
OUT = Path(__file__).resolve().parent / "blend_out"
OUT.mkdir(exist_ok=True)
macro_f1 = lambda y, p: f1_score(y, p, labels=range(K), average="macro", zero_division=0)

idx = pd.read_csv(ARMEN / "cache/index.csv")
tr_mask = (idx.split == "train").values
tr_idx, hd_idx = np.where(tr_mask)[0], np.where(~tr_mask)[0]
y = idx.label.fillna(-1).values.astype(int)[tr_idx]
groups = np.load(ARMEN / "cache/groups.npy")
groups = groups[tr_idx] if len(groups) == len(idx) else groups
# identical to armen/common.cv_folds
folds = list(StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42).split(np.zeros(len(y)), y, groups))

X = torch.from_numpy(np.load(ARMEN / f"cache/cache_{args.cache}.npy")).to(dev)   # (N, S, S, 3) uint8, masked sky
VIT_KW = dict(img_size=args.size) if "vit" in args.model or "eva" in args.model else {}
probe = timm.create_model(args.model, pretrained=True, num_classes=0, **VIT_KW)
cfg = probe.pretrained_cfg
del probe
MEAN = torch.tensor(cfg["mean"], device=dev).view(1, 3, 1, 1)
STD = torch.tensor(cfg["std"], device=dev).view(1, 3, 1, 1)


def to_input(ids, train):
    x = X[ids].permute(0, 3, 1, 2).float() / 255
    B = len(ids)
    x = F.interpolate(x, size=(args.size, args.size), mode="bilinear", antialias=True, align_corners=False)
    if train:  # training-only augmentation
        ang = torch.rand(B, device=dev) * 2 * math.pi                       # any rotation angle
        scale = 1 + (torch.rand(B, device=dev) - 0.5) * args.zoom
        cos, sin = torch.cos(ang) / scale, torch.sin(ang) / scale
        flip = torch.where(torch.rand(B, device=dev) < 0.5, -1.0, 1.0)      # mirror
        theta = torch.stack([torch.stack([cos * flip, -sin, torch.zeros_like(cos)], 1),
                             torch.stack([sin * flip, cos, torch.zeros_like(cos)], 1)], 1)
        grid = F.affine_grid(theta, (B, 3, args.size, args.size), align_corners=False)
        x = F.grid_sample(x, grid, mode="bilinear", padding_mode="zeros", align_corners=False)
        b = 1 + (torch.rand(B, 1, 1, 1, device=dev) - 0.5) * args.jit       # brightness
        c = 1 + (torch.rand(B, 1, 1, 1, device=dev) - 0.5) * args.jit       # contrast
        m = x.mean((1, 2, 3), keepdim=True)
        x = (((x - m) * c + m) * b).clamp(0, 1)
    return (x - MEAN) / STD


@torch.no_grad()
def predict(model, ids, bs=64):
    model.eval()
    out = []
    for s in range(0, len(ids), bs):
        x = to_input(ids[s:s + bs], train=False)
        p = 0
        for k in range(4):
            for fl in (False, True):
                v = torch.rot90(x, k, dims=(2, 3))
                v = v.flip(3) if fl else v
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    p = p + model(v).float().softmax(1)
        out.append((p / 8).cpu().numpy())
    return np.concatenate(out)


counts = np.bincount(y, minlength=K)
cls_w = torch.tensor(len(y) / (K * counts), dtype=torch.float32, device=dev) ** 0.5   # softened class balancing

oof = np.zeros((len(y), K), np.float32)
test = np.zeros((len(hd_idx), K), np.float32)
log = {"args": vars(args), "folds": []}
fold_ids = [int(f) for f in args.folds.split(",")]
T0 = time.time()
for k in fold_ids:
    a, b = folds[k]
    pool_g, pool_y = tr_idx[a], y[a]
    if args.pseudo:
        P_ps = np.load(args.pseudo)
        keep = P_ps.max(1) >= args.pseudo_thr
        pool_g = np.concatenate([pool_g, hd_idx[keep]])
        pool_y = np.concatenate([pool_y, P_ps.argmax(1)[keep]])
        if k == fold_ids[0]:
            print(f"pseudo-labels: {keep.sum()} hidden images, per class "
                  f"{np.bincount(P_ps.argmax(1)[keep], minlength=K).tolist()}", flush=True)
    model = timm.create_model(args.model, pretrained=True, num_classes=K, drop_path_rate=args.drop_path, **VIT_KW)
    model = model.to(dev).to(memory_format=torch.channels_last)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
    steps = args.epochs * math.ceil(len(pool_g) / args.bs)
    warm = max(1, steps // 20)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / (steps - warm))))
    t0 = time.time()
    for ep in range(args.epochs):
        model.train()
        perm = np.random.permutation(len(pool_g))
        tot = 0.0
        for s in range(0, len(perm) - args.bs + 1, args.bs):
            ids = perm[s:s + args.bs]
            x = to_input(torch.as_tensor(pool_g[ids], device=dev), train=True).contiguous(memory_format=torch.channels_last)
            t = torch.as_tensor(pool_y[ids], device=dev)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = F.cross_entropy(model(x).float(), t, weight=cls_w, label_smoothing=args.smooth)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            tot += loss.item()
        if k == fold_ids[0] and ep == 0:
            est = (time.time() - t0) * args.epochs * len(fold_ids) / 60
            print(f"epoch 1 took {time.time() - t0:.0f}s -> projected training time {est:.1f} min", flush=True)
        if ep % 5 == 4 or ep == args.epochs - 1:
            pv = predict(model, torch.as_tensor(tr_idx[b], device=dev)).argmax(1)
            print(f"fold {k} ep {ep + 1} loss {tot / (len(perm) // args.bs):.3f} "
                  f"holdout F1 {macro_f1(y[b], pv):.4f} ({time.time() - t0:.0f}s)", flush=True)
    oof[b] = predict(model, torch.as_tensor(tr_idx[b], device=dev))
    test += predict(model, torch.as_tensor(hd_idx, device=dev)) / len(fold_ids)
    log["folds"].append({"fold": k, "macro_f1": macro_f1(y[b], oof[b].argmax(1))})
    del model, opt
    torch.cuda.empty_cache()

done = np.concatenate([folds[k][1] for k in fold_ids])
log["oof_macro_f1"] = macro_f1(y[done], oof[done].argmax(1))
log["oof_acc"] = float((oof[done].argmax(1) == y[done]).mean())
log["minutes"] = round((time.time() - T0) / 60, 1)
print(f"[{args.tag}] OOF Macro-F1 {log['oof_macro_f1']:.4f} acc {log['oof_acc']:.4f} in {log['minutes']} min", flush=True)
if len(fold_ids) == 5:
    np.save(OUT / f"ft_amaan_{args.tag}_oof.npy", oof)
    np.save(OUT / f"ft_amaan_{args.tag}_test.npy", test)
    (OUT / f"ft_amaan_{args.tag}_log.json").write_text(json.dumps(log, indent=1))
