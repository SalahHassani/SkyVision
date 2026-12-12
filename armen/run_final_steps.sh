#!/bin/sh
# Final steps that produced the submitted ensemble (run after run_extract_all.sh and the fine-tuning queues).
# Set CUDA_VISIBLE_DEVICES to a free GPU / MIG slice before running.
set -e
cd "$(dirname "$0")"; mkdir -p logs

# 1. Frozen DINOv2 / EVA02 + logistic regression without class weights (better for these backbones)
NOCW=1 CS=0.05 .venv/bin/python frozen_eval.py dinov2l dinov2b eva02b

# 2. Pseudo-labels: hidden-image probabilities of the v3 ensemble -> retrain ConvNeXt-T 448 with confident (>=0.9) ones
.venv/bin/python ensemble.py 10            # writes features/ensemble_test.npy (greedy blend of everything so far)
cp features/ensemble_test.npy features/pseudo_v3.npy
.venv/bin/python -u finetune.py --tag cnxt_t448_ps --model convnext_tiny.fb_in22k --size 448 --cache 512 \
    --epochs 20 --bs 16 --pseudo features/pseudo_v3.npy --pseudo_thr 0.9 > logs/ft_cnxt_t448_ps.log 2>&1

# 3. Final 7-model average (members listed in final_ensemble.json) -> submission_final.csv
.venv/bin/python - <<'EOF'
import json, numpy as np, pandas as pd
from common import FEATS, HERE, load_index, macro_f1
idx, _ = load_index(); tr = (idx.split == "train").values; y = idx.label.values[tr].astype(int)
M = json.loads((HERE / "final_ensemble.json").read_text())["members"]
P = np.mean([np.load(FEATS / f"{m}_oof.npy") for m in M], 0)
T = np.mean([np.load(FEATS / f"{m}_test.npy") for m in M], 0)
np.save(FEATS / "final_oof.npy", P); np.save(FEATS / "final_test.npy", T)
pd.DataFrame({"image_id": idx.image_id.values[~tr], "prediction": T.argmax(1)}).to_csv(HERE / "submission_final.csv", index=False)
print("final OOF Macro-F1", round(macro_f1(y, P.argmax(1)), 4))
EOF
