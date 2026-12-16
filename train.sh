#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/code_twospace_1"
dataset=${1:-ACDC}
case "$dataset" in
  ACDC) classes=4; labeled=${2:-3}; batch=8 ;;
  Synapse) classes=9; labeled=${2:-4}; batch=24 ;;
  *) echo 'Usage: bash train.sh {ACDC|Synapse} [labeled_cases]' >&2; exit 2 ;;
esac
case "$dataset:$labeled" in ACDC:1|ACDC:3|ACDC:7|Synapse:2|Synapse:4) ;; *) echo "Unsupported label count: $dataset $labeled" >&2; exit 2 ;; esac
data="${DATA_DIR:-../data}/$dataset"
case "$dataset" in ACDC) lists=(train_slices.list val.list);; Synapse) lists=(train.txt test_vol.txt);; esac
for f in "${lists[@]}"; do [[ -s "$data/$f" ]] || { echo "Missing $data/$f (see README)" >&2; exit 1; }; done
[[ -s pretrained_ckpt/swin_tiny_patch4_window7_224.pth ]] || { echo "Missing Swin-Tiny checkpoint (see README)" >&2; exit 1; }
exec "${PYTHON:-python}" acm_mm_v7_proto5_confi_consistency_main_test3_warm200_proto5.py \
  --root_path "$data" --exp "$dataset/proto5" --model unet --num_classes "$classes" \
  --labeled_num "$labeled" --batch_size "$batch" --labeled_bs "$((batch / 2))" \
  --base_lr 0.0005 --max_iterations 40000
