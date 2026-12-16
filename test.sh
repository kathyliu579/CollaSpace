#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/code_twospace_1"
dataset=${1:-ACDC}
case "$dataset" in
  ACDC) classes=4; labeled=${2:-3}; list=test.list ;;
  Synapse) classes=9; labeled=${2:-4}; list=test_vol.txt ;;
  *) echo 'Usage: bash test.sh {ACDC|Synapse} [labeled_cases]' >&2; exit 2 ;;
esac
case "$dataset:$labeled" in ACDC:1|ACDC:3|ACDC:7|Synapse:2|Synapse:4) ;; *) echo "Unsupported label count: $dataset $labeled" >&2; exit 2 ;; esac
data="${DATA_DIR:-../data}/$dataset"
[[ -s "$data/$list" ]] || { echo "Missing $data/$list (see README)" >&2; exit 1; }
for part in model1 classifier1 model2 classifier2; do
  f="../model/$dataset/proto5_${labeled}_labeled/unet/unet_best_$part.pth"
  [[ -s "$f" ]] || { echo "Missing trained checkpoint: $f" >&2; exit 1; }
done
exec "${PYTHON:-python}" test_2D_synapse_acdc_contra_swinunet_mean.py \
  --root_path "$data" --exp "$dataset/proto5" --model unet --num_classes "$classes" --labeled_num "$labeled"
