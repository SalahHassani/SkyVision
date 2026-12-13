import numpy as np, pandas as pd, json
from pathlib import Path
from sklearn.metrics import f1_score
A=Path.home()/"SkyVision/armen"; B=Path.home()/"amaan/blend_out"; K=7
idx=pd.read_csv(A/"cache/index.csv"); tr=(idx.split=="train").values; y=idx.label.values[tr].astype(int)
mf=lambda p: f1_score(y,p.argmax(1),labels=range(K),average="macro",zero_division=0)
L=lambda d,n:(np.load(d/f"{n}_oof.npy").astype(float),np.load(d/f"{n}_test.npy").astype(float))
M7=json.load(open(A/"final_ensemble.json"))["members"]
c={m:L(A/"features",m) for m in M7+["fr_dinov2_C0.3","ft_dino_b448"]}
for n in ["clip_l14_224","clip_l14_224_s1","cnxt_t448_ps2","clip_b16_224"]: c[n]=L(B,"ft_amaan_"+n)
def show(name,ms):
    P=np.mean([c[m][0] for m in ms],0); print(f"{mf(P):.4f} acc {(P.argmax(1)==y).mean():.4f} errors {(P.argmax(1)!=y).sum():3d}  {name}")
    return np.mean([c[m][1] for m in ms],0)
show("Armen final 7 (fixed list)",M7)
show("final 7 + CLIP-L x2",M7+["clip_l14_224","clip_l14_224_s1"])
T9=show("final 7 + CLIP-L x2 + ps2",M7+["clip_l14_224","clip_l14_224_s1","cnxt_t448_ps2"])
show("final 7 + all 4 new",M7+["clip_l14_224","clip_l14_224_s1","cnxt_t448_ps2","clip_b16_224"])
show("uploaded greedy 3",["ft_cnxt_t448_ps","fr_dinov2_C0.3","ft_dino_b448"])
Tn=show("new greedy 3",["ft_cnxt_t448_ps","fr_dinov2_C0.3","clip_l14_224"])
show("greedy 3 + CLIP-L s1",["ft_cnxt_t448_ps","fr_dinov2_C0.3","clip_l14_224","clip_l14_224_s1"])
Tu=np.mean([c[m][1] for m in ["ft_cnxt_t448_ps","fr_dinov2_C0.3","ft_dino_b448"]],0)
h=idx[~tr].reset_index(drop=True); d=np.where(Tu.argmax(1)!=Tn.argmax(1))[0]
print("differing hidden images (new greedy vs uploaded):")
for i in d: print("  ",h.split[i],"uploaded",Tu[i].argmax(),f"({Tu[i].max():.2f})","-> new",Tn[i].argmax(),f"({Tn[i].max():.2f})")
print("final7+3 vs uploaded differ:",int((T9.argmax(1)!=Tu.argmax(1)).sum()),"| vs new greedy:",int((T9.argmax(1)!=Tn.argmax(1)).sum()))
