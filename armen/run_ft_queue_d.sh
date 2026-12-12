#!/bin/sh
# High-resolution fine-tuning queue on the third MIG slice.
cd "$(dirname "$0")"; mkdir -p logs
export CUDA_VISIBLE_DEVICES=MIG-5569a90a-1cfc-5065-b89f-fde3a6cdd44a PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
run() { tag=$1; shift; [ -f features/ft_${tag}_oof.npy ] && return; .venv/bin/python -u finetune.py --tag $tag "$@" 2>&1 | grep --line-buffered -v -e Warning -e HF_TOKEN > logs/ft_$tag.log; }
run dino_b448 --model vit_base_patch14_dinov2.lvd142m --size 448 --cache 512 --epochs 15 --lr 2e-5 --bs 16
run cnxt_t448 --model convnext_tiny.fb_in22k --size 448 --cache 512 --epochs 20 --bs 16
echo QUEUE D DONE >> logs/queues.log
