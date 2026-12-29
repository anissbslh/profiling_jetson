#!/usr/bin/env bash
# Every experiment, in order, resumable (each step skips what is already done). Start inside tmux:
#   tmux new -s mix
#   sudo -v && bash run/run_all.sh            (detach: Ctrl-b d; come back: tmux attach -t mix)
# Steps can also be run one by one (run/10_check.sh ... run/18_figures.sh).
source "$(dirname "$0")/common.sh"
STEPS=${STEPS:-"10_check 11_main 12_iso 13_dse 14_nsys 15_ncu 16_validate 17_breakdown 18_figures"}
# keep sudo alive for jetson_clocks and ncu
( while true; do sudo -n true 2>/dev/null; sleep 120; done ) &
KEEP=$!
trap 'kill $KEEP 2>/dev/null' EXIT
for s in $STEPS; do
  log "===== $s"
  bash "run/$s.sh" || log "$s exited $?"
done
TAR=mixscope_jetson_results_$(hostname)_$(date +%Y%m%d).tar.gz
tar czf "$TAR" --exclude='*.ncu-rep' --exclude='*.nsys-rep' results
log "all done -> $TAR (bring this back; the .ncu-rep / .nsys-rep files stay in results/ if you want them too)"
