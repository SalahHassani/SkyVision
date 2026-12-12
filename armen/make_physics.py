import numpy as np, pandas as pd
from PIL import Image
from common import CACHE, FEATS, physics_features, near_duplicate_groups
X = np.load(CACHE / "cache_384.npy", mmap_mode="r")
rows = [physics_features(np.array(Image.fromarray(x).resize((192, 192), Image.BILINEAR))) for x in X]
FEATS.mkdir(exist_ok=True)
pd.DataFrame(rows).to_csv(FEATS / "physics.csv", index=False)
g = near_duplicate_groups(np.load(CACHE / "thumb32c.npy"))
np.save(CACHE / "groups.npy", g)
print(len(rows), "physics rows;", len(set(g)), "groups")
