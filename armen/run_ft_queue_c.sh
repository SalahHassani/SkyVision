#!/bin/sh
# Extra fine-tuning queue on a second MIG slice.
cd "$(dirname "$0")"; mkdir -p logs
export CUDA_VISIBLE_DEVICES=MIG-08ffcb8b-de8a-5362-a31a-de01e0442524 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
run() { tag=$1; shift; [ -f features/ft_${tag}_oof.npy ] && return; .venv/bin/python -u finetune.py --tag $tag "$@" 2>&1 | grep --line-buffered -v -e Warning -e HF_TOKEN > logs/ft_$tag.log; }
run dino_b224 --model vit_base_patch14_dinov2.lvd142m --size 224 --epochs 15 --lr 2e-5 --bs 32
run cnxt_b224 --model convnext_base.fb_in22k --size 224 --epochs 20 --lr 5e-5
echo QUEUE C DONE >> logs/queues.log
