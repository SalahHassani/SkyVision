#!/bin/sh
# Build cache + physics + all backbone embeddings at 4 rotations (GPU server).
cd "$(dirname "$0")"; mkdir -p logs
[ -f cache/cache_384.npy ] || .venv/bin/python prep_cache.py 384
[ -f cache/thumb32c.npy ] || .venv/bin/python -c "
import numpy as np; from PIL import Image
X=np.load('cache/cache_384.npy',mmap_mode='r')
t=np.stack([np.array(Image.fromarray(x).resize((32,32))).ravel() for x in X]).astype(np.float32)
t-=t.mean(0); t/=np.linalg.norm(t,axis=1,keepdims=True)+1e-6; np.save('cache/thumb32c.npy',t)"
[ -f features/physics.csv ] || .venv/bin/python make_physics.py
for b in "efficientnet_b0.ra_in1k 256" "convnext_tiny.fb_in22k 224" "vit_small_patch14_dinov2.lvd142m 224" \
         "vit_base_patch14_dinov2.lvd142m 224" "convnext_base.fb_in22k 224" "vit_large_patch14_dinov2.lvd142m 224" \
         "eva02_base_patch14_224.mim_in22k 224"; do
  .venv/bin/python extract_features.py $b 0,90,180,270 2>&1 | grep -e saved -e Error
done
echo ALLDONE
