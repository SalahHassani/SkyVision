#!/bin/sh
# usage: run_ft_queue.sh A|B  — sequential fine-tuning experiments (GPU server)
cd "$(dirname "$0")"; mkdir -p logs
run() { tag=$1; shift; [ -f features/ft_${tag}_oof.npy ] && return; .venv/bin/python finetune.py --tag $tag "$@" 2>&1 | grep -v -e Warning -e HF_TOKEN > logs/ft_$tag.log; }
if [ "$1" = A ]; then
  run cnxt_t224 --model convnext_tiny.fb_in22k --size 224 --epochs 20
  run cnxt_t288 --model convnext_tiny.fb_in22k --size 288 --epochs 20
  run cnxt_s288 --model convnext_small.fb_in22k --size 288 --epochs 20
else
  run effb3_288 --model efficientnet_b3.ra2_in1k --size 288 --epochs 25 --lr 3e-4
  run dino_s224 --model vit_small_patch14_dinov2.lvd142m --size 224 --epochs 20 --lr 3e-5 --wd 0.05
  run eva02b224 --model eva02_base_patch14_224.mim_in22k --size 224 --epochs 20 --lr 3e-5
fi
echo QUEUE $1 DONE >> logs/queues.log
