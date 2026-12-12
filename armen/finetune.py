"""Fine-tune a timm backbone with grouped 5-fold CV on the GPU.

usage: python finetune.py --model convnext_tiny.fb_in22k --size 288 --epochs 25 --tag cnxt288
Outputs (features/ft_<tag>_*.npy):
  oof  : out-of-fold probabilities for the labelled train images (TTA: 8 dihedral views)
  test : hidden-image probabilities averaged over the 5 fold models (TTA)
Checkpoints go to checkpoints/<tag>_fold<k>.pt.
"""
import argparse
import json
import math
import time

import numpy as np
import timm
import torch
import torch.nn.functional as F

from common import CACHE, FEATS, HERE, N_CLASSES, cv_folds, load_index, macro_f1

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="convnext_tiny.fb_in22k")
ap.add_argument("--size", type=int, default=288)
ap.add_argument("--epochs", type=int, default=25)
ap.add_argument("--bs", type=int, default=32)
ap.add_argument("--lr", type=float, default=1e-4)
ap.add_argument("--wd", type=float, default=0.05)
ap.add_argument("--smooth", type=float, default=0.1)
ap.add_argument("--drop_path", type=float, default=0.1)
ap.add_argument("--folds", default="0,1,2,3,4")
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--tag", required=True)
ap.add_argument("--cache", type=int, default=384)
ap.add_argument("--pseudo", default="", help="npy of hidden-image probabilities for pseudo-labels")
ap.add_argument("--pseudo_thr", type=float, default=0.9)
args = ap.parse_args()
dev = "cuda"
torch.manual_seed(args.seed)
np.random.seed(args.seed)

idx, _ = load_index()
tr_mask = (idx.split == "train").values
tr_idx, hd_idx = np.where(tr_mask)[0], np.where(~tr_mask)[0]
y_all = idx.label.fillna(-1).values.astype(int)
y = y_all[tr_idx]
groups = np.load(CACHE / "groups.npy")[tr_idx]
folds = cv_folds(y, groups)

X = torch.from_numpy(np.load(CACHE / f"cache_{args.cache}.npy")).to(dev)  # (N,384,384,3) uint8 on GPU
VIT_KW = dict(img_size=args.size) if "vit" in args.model or "eva" in args.model else {}
probe = timm.create_model(args.model, pretrained=True, num_classes=0, **VIT_KW)
cfg = probe.pretrained_cfg
del probe
MEAN = torch.tensor(cfg["mean"], device=dev).view(1, 3, 1, 1)
STD = torch.tensor(cfg["std"], device=dev).view(1, 3, 1, 1)


def to_input(ids, train):
    x = X[ids].permute(0, 3, 1, 2).float() / 255
    B = len(ids)
    if train:
        # random rotation (all-sky images have no canonical orientation), flip, mild scale
        ang = torch.rand(B, device=dev) * 2 * math.pi
        scale = 1 + (torch.rand(B, device=dev) - 0.5) * 0.15
        cos, sin = torch.cos(ang) / scale, torch.sin(ang) / scale
        flip = torch.where(torch.rand(B, device=dev) < 0.5, -1.0, 1.0)
        theta = torch.stack([torch.stack([cos * flip, -sin, torch.zeros_like(cos)], 1),
                             torch.stack([sin * flip, cos, torch.zeros_like(cos)], 1)], 1)
        grid = F.affine_grid(theta, (B, 3, args.size, args.size), align_corners=False)
        x = F.interpolate(x, size=(args.size, args.size), mode="bilinear", antialias=True, align_corners=False)
        x = F.grid_sample(x, grid, mode="bilinear", padding_mode="zeros", align_corners=False)
        # mild photometric jitter (keep colour physics roughly intact)
        b = 1 + (torch.rand(B, 1, 1, 1, device=dev) - 0.5) * 0.2
        c = 1 + (torch.rand(B, 1, 1, 1, device=dev) - 0.5) * 0.2
        m = x.mean((1, 2, 3), keepdim=True)
        x = ((x - m) * c + m) * b
        x = x.clamp(0, 1)
    else:
        x = F.interpolate(x, size=(args.size, args.size), mode="bilinear", antialias=True, align_corners=False)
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


counts = np.bincount(y, minlength=N_CLASSES)
cls_w = torch.tensor(len(y) / (N_CLASSES * counts), dtype=torch.float32, device=dev) ** 0.5  # softened balancing

oof = np.zeros((len(y), N_CLASSES), np.float32)
test = np.zeros((len(hd_idx), N_CLASSES), np.float32)
(HERE / "checkpoints").mkdir(exist_ok=True)
log = {"args": vars(args), "folds": []}
fold_ids = [int(f) for f in args.folds.split(",")]
for k in fold_ids:
    a, b = folds[k]
    pool_g, pool_y = tr_idx[a], y[a]  # global cache indices + labels used for training
    if args.pseudo:
        P_ps = np.load(args.pseudo)
        keep = P_ps.max(1) >= args.pseudo_thr
        pool_g = np.concatenate([pool_g, hd_idx[keep]])
        pool_y = np.concatenate([pool_y, P_ps.argmax(1)[keep]])
        print(f"fold {k}: + {keep.sum()} pseudo-labelled hidden images", flush=True)
    model = timm.create_model(args.model, pretrained=True, num_classes=N_CLASSES, drop_path_rate=args.drop_path, **VIT_KW).to(dev)
    model = model.to(memory_format=torch.channels_last)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
    steps = args.epochs * math.ceil(len(pool_g) / args.bs)
    warm = steps // 20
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
        if ep % 5 == 4 or ep == args.epochs - 1:
            pv = predict(model, torch.as_tensor(tr_idx[b], device=dev)).argmax(1)
            print(f"fold {k} ep {ep + 1} loss {tot / (len(perm) // args.bs):.3f} "
                  f"holdout F1 {macro_f1(y[b], pv):.4f} ({time.time() - t0:.0f}s)", flush=True)
    oof[b] = predict(model, torch.as_tensor(tr_idx[b], device=dev))
    test += predict(model, torch.as_tensor(hd_idx, device=dev)) / len(fold_ids)
    f1 = macro_f1(y[b], oof[b].argmax(1))
    log["folds"].append({"fold": k, "macro_f1": f1})
    torch.save(model.state_dict(), HERE / "checkpoints" / f"{args.tag}_fold{k}.pt")
    del model, opt
    torch.cuda.empty_cache()

done = np.concatenate([folds[k][1] for k in fold_ids])
log["oof_macro_f1"] = macro_f1(y[done], oof[done].argmax(1))
log["oof_acc"] = float((oof[done].argmax(1) == y[done]).mean())
print(f"[{args.tag}] OOF Macro-F1 {log['oof_macro_f1']:.4f} acc {log['oof_acc']:.4f}", flush=True)
np.save(FEATS / f"ft_{args.tag}_oof.npy", oof)
np.save(FEATS / f"ft_{args.tag}_test.npy", test)
(FEATS / f"ft_{args.tag}_log.json").write_text(json.dumps(log, indent=1))
