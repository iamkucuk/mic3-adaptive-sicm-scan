#!/bin/bash
# Local driver (no local compute): create one Colab GPU VM (A100 -> L4 -> G4 fallback), upload code + pack,
# run a smoke test, then the full K=3 run with nohup; poll, download each fold as it finishes,
# and ALWAYS stop the VM on exit (success, error or interrupt).
# Usage: run_colab.sh <work_dir> <repo_spike_dir> <scar.py>
set -u
WORK=$1; SPIKE=$2; SCAR=$3
S=mic3-102-dfk3
COLAB="$WORK/colab"
# T <seconds> cmd...: run cmd in its own process group and kill the WHOLE group on timeout
# (a plain perl alarm killed only uvx and left its Python child holding the pipe open).
T() { perl -e '$t=shift; $p=fork; if(!$p){setpgrp(0,0); exec @ARGV or exit 127} $SIG{ALRM}=sub{kill "KILL",-$p; print STDERR "TIMEOUT after ${t}s\n"; exit 124}; alarm $t; waitpid($p,0); exit($?>>8)' "$@"; }
STOPPED=0
stop_vm() { [ $STOPPED = 1 ] && return; STOPPED=1; echo "=== STOPPING ALL VMs $(date +%T) ==="
  for i in 1 2 3; do T 180 "$COLAB" stop --all 2>&1 | tail -2; T 90 "$COLAB" usage 2>&1 | grep -q "Active assignments: 0" && break; done
  T 60 "$COLAB" sessions 2>&1; T 90 "$COLAB" usage 2>&1; }
trap stop_vm EXIT
trap 'echo "SIGNAL"; exit 130' INT TERM HUP
mkdir -p "$WORK/out"
ok=0
[ "${REUSE:-0}" = 1 ] && ok=1 && echo "REUSING session $S"
[ "${REUSE:-0}" = 1 ] || for g in ${GPUS:-A100 L4 G4}; do  # one attempt per GPU type, capped at NEW_TIMEOUT s each
  echo "=== colab new --gpu $g $(date '+%F %T %Z') ==="
  if T ${NEW_TIMEOUT:-300} "$COLAB" new -s "$S" --gpu "$g" 2>&1 | tee "$WORK/new_$g.log" | tail -3 && grep -q "READY" "$WORK/new_$g.log"; then ok=1; echo "GPU=$g"; break; fi
  echo "ALLOC_FAIL $g $(date '+%F %T %Z')"
  T 120 "$COLAB" stop --all >/dev/null 2>&1
done
[ $ok = 1 ] || { echo "NO_GPU"; exit 3; }
printf 'import os\nos.makedirs("/content/code", exist_ok=True)\nprint("MKDIR_OK")\n' > "$WORK/mkdir_remote.py"
T 120 "$COLAB" exec -s "$S" -f "$WORK/mkdir_remote.py" --timeout 60 2>&1 | grep -q MKDIR_OK || { echo "MKDIR_FAIL"; exit 4; }
for f in "$SPIKE/drunet_fwsp_k3/colab_drunet_fwsp_k3.py" "$SPIKE/kalman_rts.py" "$SPIKE/metrics_utils.py" "$SCAR" "$WORK/k3_pack.npz"; do
  up=$(T 900 "$COLAB" upload -s "$S" "$f" "/content/code/$(basename "$f")" 2>&1); echo "$up" | tail -1
  echo "$up" | grep -qi "fail\|error" && { echo "UPLOAD_FAIL $(basename "$f")"; exit 4; }
done
cat > "$WORK/setup_remote.py" <<'PY'
import subprocess, sys
r = subprocess.run([sys.executable, "-m", "pip", "install", "-q", "deepinv==0.5.0"], capture_output=True, text=True)
print("PIP_RC", r.returncode, r.stderr[-300:])
print(subprocess.run("nvidia-smi --query-gpu=name,memory.total --format=csv; free -g | head -2; nproc; ls -la /content/code; python -c 'import torch,deepinv;print(torch.__version__, deepinv.__version__)'", shell=True, capture_output=True, text=True).stdout)
PY
T 600 "$COLAB" exec -s "$S" -f "$WORK/setup_remote.py" --timeout 500 2>&1 | tee "$WORK/out/setup.log" | tail -20
grep -q "PIP_RC 0" "$WORK/out/setup.log" || exit 5

launch() {  # $1 = out dir, $2 = extra args
  cat > "$WORK/launch_remote.py" <<PY
import subprocess
subprocess.Popen("cd /content/code && nohup python -u colab_drunet_fwsp_k3.py --pack /content/code/k3_pack.npz --scar /content/code/scar.py --out $1 $2 > $1.stdout 2>&1 &", shell=True)
print("LAUNCHED $1")
PY
  T 120 "$COLAB" exec -s "$S" -f "$WORK/launch_remote.py" --timeout 60 2>&1 | tail -1
}
poll() {  # $1 = out dir, $2 = local dst, $3 = deadline seconds
  cat > "$WORK/poll_remote.py" <<PY
import subprocess
print(subprocess.run("tail -n 6 $1.stdout; ls $1/fold_*/DONE 2>/dev/null; nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader", shell=True, capture_output=True, text=True).stdout)
PY
  local end=$(( $(date +%s) + $3 )); mkdir -p "$2"; local fails=0
  while [ "$(date +%s)" -lt "$end" ]; do
    out=$(T 150 "$COLAB" exec -s "$S" -f "$WORK/poll_remote.py" --timeout 120 2>&1)
    echo "=== poll $(date +%T) ==="; echo "$out" | tail -9
    if echo "$out" | grep -q "MiB"; then fails=0; else fails=$((fails+1)); echo "POLL_FAIL $fails"; fi
    [ $fails -ge 4 ] && { echo "VM_LOST"; return 4; }
    for k in 0 1 2; do
      if echo "$out" | grep -q "fold_$k/DONE" && [ ! -f "$2/fold_$k/DONE" ]; then
        mkdir -p "$2/fold_$k"
        for f in metrics_fold_$k.json timing_fold_$k.json nan_test_fold_$k.json summary_fold_$k.json drunet_fold_${k}_fp16.pt DONE; do
          T 600 "$COLAB" download -s "$S" "$1/fold_$k/$f" "$2/fold_$k/$f" >/dev/null 2>&1 || echo "DL_FAIL $f"
        done
        echo "PULLED fold $k"
      fi
    done
    if echo "$out" | grep "MiB" >/dev/null && echo "$out" | grep -q "FATAL\|Traceback"; then
      T 300 "$COLAB" download -s "$S" "$1.stdout" "$2/stdout.log" >/dev/null 2>&1; echo "REMOTE_ERROR"; return 2; fi
    if echo "$out" | grep -q "ALL_DONE"; then
      for f in summary_all.json run_header.json run.log; do T 300 "$COLAB" download -s "$S" "$1/$f" "$2/$f" >/dev/null 2>&1; done
      T 300 "$COLAB" download -s "$S" "$1.stdout" "$2/stdout.log" >/dev/null 2>&1
      echo "RUN_DONE $1"; return 0; fi
    sleep 90
  done
  echo "DEADLINE"; return 3
}
if [ "${SKIP_SMOKE:-0}" != 1 ]; then
  launch /content/smoke "--smoke --n-nan-test 2"
  poll /content/smoke "$WORK/out/smoke" 1800 || exit 6
fi
[ "${SMOKE_ONLY:-0}" = 1 ] && exit 0
launch /content/full "--epochs ${EPOCHS:-15} --fold-train-budget-s ${FOLD_BUDGET:-900}"
poll /content/full "$WORK/out/full" ${FULL_DEADLINE:-5400} || exit 7
echo "DRIVER_DONE"
