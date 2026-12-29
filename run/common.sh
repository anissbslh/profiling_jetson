# sourced by every run/*.sh
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
cd "$ROOT" || exit 1
VENV=${VENV:-$HOME/venvs/mixscope}
# shellcheck disable=SC1091
source "$VENV/bin/activate"
export CUDA_HOME=${CUDA_HOME:-$(ls -d /usr/local/cuda-1* 2>/dev/null | sort -V | tail -1)}
export PATH=$CUDA_HOME/bin:$PATH
export PYTHONUNBUFFERED=1
export TRITON_CACHE_DIR=${TRITON_CACHE_DIR:-$ROOT/.triton_cache}   # shared by the sudo (ncu) runs
export MIXSCOPE_ATTN=${MIXSCOPE_ATTN:-sdpa}                         # fa2 if setup/02b succeeded
[ -f results/peak_bw.sh ] && source results/peak_bw.sh
mkdir -p results
# mixers that passed run/10_check.sh (default: all but Mamba-3 MIMO, which needs TileLang)
OPS=${OPS:-$(cat results/jetson_ops.txt 2>/dev/null || echo gqa,swa,mamba2,mamba3,gdn,kda,gdn2)}
BENCH="python jetson/jetson_bench.py"
ATTN_TAG=$MIXSCOPE_ATTN

log() { echo "[$(date '+%F %T')] $*" | tee -a results/RUNS_jetson.log; }

has_op() { [[ ",$OPS," == *",$1,"* ]]; }

# Re-run a resumable command until it exits 0 (bench.py skips points already in its CSV). A process killed by the
# Linux OOM killer (exit 137) has its unfinished point recorded as 'oom' on the next start (jetson_patch journal).
resume() {
  local rc=1 n=0
  export MIXSCOPE_LAST_RC=""
  while [ $n -lt "${MAX_RESTARTS:-25}" ]; do
    "$@"; rc=$?
    [ $rc -eq 0 ] && return 0
    n=$((n + 1)); export MIXSCOPE_LAST_RC=$rc
    log "exit $rc (restart $n): $*"
    sleep 5
  done
  log "GAVE UP after $n restarts: $*"
  return $rc
}

clocks() {   # fixed max clocks before measuring (not persistent across reboots)
  if sudo -n true 2>/dev/null; then sudo jetson_clocks && sudo jetson_clocks --fan; else
    echo "NOTE: run 'sudo jetson_clocks' before measuring (no passwordless sudo here)"; fi
  nvpmodel -q 2>/dev/null | tail -1
}
