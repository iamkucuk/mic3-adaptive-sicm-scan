#!/bin/sh
# Real run (PREREGISTRATION.md): train folds 0, 1, 2 once each, then evaluate. Resumes at fold boundaries.
# Usage: K3_PACK=<k3_pack.npz> K3_SCAR=<scar.py> WEIGHTS_DIR=<folder outside the repo> SCRATCH=<empty temp folder> sh run_all.sh
set -eu
cd "$(dirname "$0")"
export PYTHONDONTWRITEBYTECODE=1
mkdir -p logs
for k in 0 1 2; do
  python3 run_k3_pconv.py train --fold "$k" --pack "$K3_PACK" --weights-dir "$WEIGHTS_DIR" >> "logs/train_fold_$k.log" 2>&1
done
python3 run_k3_pconv.py eval --pack "$K3_PACK" --scar "$K3_SCAR" --weights-dir "$WEIGHTS_DIR" --scratch "$SCRATCH" >> logs/eval_stdout.log 2>&1
echo ALL_DONE >> logs/eval_stdout.log
