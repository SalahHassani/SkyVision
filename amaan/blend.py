"""Amaan: frozen DINOv2 (ViT-g/L/B, 224/448, cls+mean, 8-view TTA) + logreg on Armen's grouped folds,
saved in Armen's format (OOF = train order of his index.csv, hidden = his non-train rows order), then greedy blend
with his saved candidates (read-only)."""
import sys, json, time
from pathlib import Path
import numpy as np, pandas as pd, torch, torch.nn.functional as F
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import f1_score
t0 = time.time(); D = "cuda"; K = 7
A = Path.home() / "SkyVision/armen"; OUT = Path.home() / "amaan/outputs/blend"; OUT.mkdir(parents=True, exist_ok=True)
SUB = Path.home() / "amaan/outputs/submissions"; SUB.mkdir(parents=True, exist_ok=True)
log = open(OUT / "blend.log", "a")
def P(*a):
    s = " ".join(str(x) for x in a); print(s, flush=True); log.write(s + "\n"); log.flush()
mf = lambda y, p: f1_score(y, p, labels=range(K), average="macro", zero_division=0)

idx = pd.read_csv(A / "cache/index.csv"); tr = (idx.split == "train").values
y = idx.label.values[tr].astype(int); groups = np.load(A / "cache/groups.npy")
if len(groups) == len(idx): groups = groups[tr]
folds = list(StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42).split(np.zeros(len(y)), y, groups))  # == common.cv_folds
ens = np.load(A / "features/ensemble_oof.npy"); P("check: Armen ensemble OOF F1 with this order =", round(mf(y, ens.argmax(1)), 4))

man = pd.read_csv(Path.home() / "amaan/outputs/clean_manifest.csv")      # my feature rows = manifest order
pos = dict(zip(man.image_id, man.cache_index))
r_tr = np.array([pos[i] for i in idx.image_id[tr]]); r_hid = np.array([pos[i] for i in idx.image_id[~tr]])

def fit(X, yy, C, V):
    mu, sd = X.mean(0, keepdim=True), X.std(0, keepdim=True) + 1e-6; Xs = (X - mu) / sd
    cnt = torch.bincount(yy, minlength=K).float(); sw = (len(yy) / (K * cnt.clamp(min=1)))[yy]
    W = torch.zeros(X.shape[1], K, device=D, requires_grad=True); b = torch.zeros(K, device=D, requires_grad=True)
    opt = torch.optim.LBFGS([W, b], lr=1, max_iter=400, history_size=20, line_search_fn="strong_wolfe")
    n_img = len(yy) / V
    def cl():
        opt.zero_grad()
        l = (sw * F.cross_entropy(Xs @ W + b, yy, reduction="none")).mean() + 0.5 * (W ** 2).sum() / (C * n_img)
        l.backward(); return l
    opt.step(cl); W_, b_ = W.detach(), b.detach()
    return lambda Q: torch.softmax(((Q - mu) / sd) @ W_ + b_, 1)
def run(X, C, aug):  # X (N_all, 8, d) on GPU, manifest order
    def one(tri, tei):
        Xt = X[tri]; yt = torch.as_tensor(y_all[tri], device=D)
        f = fit(Xt.reshape(-1, Xt.shape[-1]), yt.repeat_interleave(8), C, 8) if aug else fit(Xt[:, 0], yt, C, 1)
        Q = X[tei]; return f(Q.reshape(-1, Q.shape[-1])).reshape(len(Q), 8, K).mean(1).cpu().numpy()
    oof = np.zeros((len(y), K))
    for a, b in folds: oof[b] = one(r_tr[a], r_tr[b])
    return oof, one(r_tr, r_hid)
y_all = np.full(len(man), -1); y_all[r_tr] = y

mine = {}
for key in sys.argv[1:] or ["vitg14_448", "vitl14_448", "vitg14_224", "vitb14_448"]:
    f = np.load(Path.home() / f"amaan/outputs/features/dinov2_{key}.npz")
    X = torch.from_numpy(np.concatenate([f["cls"], f["mean"]], -1)).to(D)
    best = None
    for aug in [False, True]:
        for C in [0.03, 0.1, 0.3]:
            oof, hid = run(X, C, aug); s = mf(y, oof.argmax(1))
            P(f"{key} aug={aug} C={C}: CV {s:.4f}  ({time.time()-t0:.0f}s)")
            if best is None or s > best[0]: best = (s, oof, hid, aug, C)
    s, oof, hid, aug, C = best; name = f"fr_amaan_dinov2_{key}"
    np.save(OUT / f"{name}_oof.npy", oof); np.save(OUT / f"{name}_test.npy", hid)
    mine[name] = (oof, hid); P(f"BEST {name}: CV {s:.4f} (aug={aug}, C={C}) saved")
    del X; torch.cuda.empty_cache()

# greedy blend: Armen's candidates (read-only) + mine
cands = {}
for f in sorted((A / "features").glob("f[rt]_*_oof.npy")):
    t = A / "features" / (f.name[:-8] + "_test.npy")
    if t.exists(): cands[f.name[:-8]] = (np.load(f), np.load(t))
def greedy(c, maxm=10):
    chosen, best, Pm = [], -1, 0
    for _ in range(maxm):
        trial = {k: mf(y, (Pm * len(chosen) + v[0]).argmax(1)) for k, v in c.items()}
        k = max(trial, key=trial.get)
        if trial[k] <= best + 1e-4: break
        chosen.append(k); best = trial[k]; Pm = np.mean([c[x][0] for x in chosen], 0)
    return chosen, best
ca, sa = greedy(cands); P("Armen only greedy:", round(sa, 4), ca)
mine_only, sm = greedy(mine); P("Amaan only greedy:", round(sm, 4), mine_only)
both = {**cands, **mine}; cb, sb = greedy(both); P("COMBINED greedy:", round(sb, 4), cb)
T = np.mean([both[c][1] for c in cb], 0)
sub = pd.DataFrame({"image_id": idx.image_id.values[~tr], "prediction": T.argmax(1).astype(int)})
assert len(sub) == 352 and sub.prediction.between(0, 6).all()
sub.to_csv(SUB / "submission_blend_armen_amaan.csv", index=False)
Tm = np.mean([mine[c][1] for c in mine_only], 0)
pd.DataFrame({"image_id": sub.image_id, "prediction": Tm.argmax(1).astype(int)}).to_csv(SUB / "submission_amaan_dinov2.csv", index=False)
json.dump({"armen_only": [sa, ca], "amaan_only": [sm, mine_only], "combined": [sb, cb]}, open(OUT / "blend_results.json", "w"), indent=1)
P(f"done in {time.time()-t0:.0f}s; submissions written")
