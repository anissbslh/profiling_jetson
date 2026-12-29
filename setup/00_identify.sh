#!/usr/bin/env bash
# Step 0: what board, JetPack, CUDA, memory and power modes this is. No changes are made.
#   bash setup/00_identify.sh            (asks for sudo once, to read the memory-controller clock)
# Writes results/device.txt and prints which setup path to follow (A = JetPack 7.2, B = JetPack 6.2).
cd "$(dirname "$0")/.." || exit 1
mkdir -p results
{
echo "== date";            date
echo "== model";           tr -d '\0' < /proc/device-tree/model; echo
echo "== L4T";             cat /etc/nv_tegra_release 2>/dev/null || echo "no /etc/nv_tegra_release"
echo "== JetPack package"; dpkg-query -W -f='${Package} ${Version}\n' nvidia-jetpack nvidia-l4t-core 2>/dev/null
echo "== OS";              . /etc/os-release && echo "$PRETTY_NAME"; uname -r
echo "== CUDA toolkits";   ls -d /usr/local/cuda* 2>/dev/null
echo "== nvcc";            (/usr/local/cuda/bin/nvcc --version 2>/dev/null || nvcc --version 2>/dev/null) | tail -2
echo "== python";          python3 --version; ls /usr/bin/python3.1* 2>/dev/null
echo "== memory";          free -h; swapon --show
echo "== disk";            df -h / "$HOME" | sort -u
echo "== power mode";      nvpmodel -q 2>/dev/null
echo "== power modes available"; grep -E "POWER_MODEL" /etc/nvpmodel.conf 2>/dev/null
echo "== GPU clock (Hz)";  for f in cur_freq min_freq max_freq; do printf "%s " "$f"; cat /sys/class/devfreq/17000000.gpu/$f 2>/dev/null || echo "?"; done
echo "== EMC (memory) max clock, Hz (root)"; sudo cat /sys/kernel/debug/bpmp/debug/clk/emc/max_rate 2>/dev/null || echo "not readable"
echo "== Nsight tools";    ls -d /opt/nvidia/nsight-systems/* /opt/nvidia/nsight-compute/* 2>/dev/null; command -v nsys ncu
echo "== INA3221 power rails"; python3 jetson/jetson_energy.py --list 2>&1 | head -8
} 2>&1 | tee results/device.txt

REL=$(head -1 /etc/nv_tegra_release 2>/dev/null | sed -n 's/^# R\([0-9]*\).*/\1/p')
MEMKB=$(awk '/MemTotal/ {print $2}' /proc/meminfo)
EMC=$(sudo cat /sys/kernel/debug/bpmp/debug/clk/emc/max_rate 2>/dev/null)
echo
echo "================ summary"
if [ -n "$EMC" ]; then
  # LPDDR5: 2 transfers per EMC clock; 128-bit bus on the 8 GB module, 64-bit on the 4 GB module
  BYTES=16; [ "$MEMKB" -lt 6000000 ] && BYTES=8
  BW=$(python3 -c "print(round($EMC * 2 * $BYTES / 1e9, 1))")
  echo "peak memory bandwidth from the EMC clock: $BW GB/s   (8 GB Super: 102.4, 8 GB original: 68, 4 GB Super: 51.2)"
  echo "export MIXSCOPE_PEAK_BW_GBS=$BW" > results/peak_bw.sh
else
  echo "EMC clock not readable: set MIXSCOPE_PEAK_BW_GBS by hand (8 GB Super 102.4, 8 GB original 68, 4 GB Super 51.2)"
fi
case "$REL" in
  39|38) echo "L4T R$REL -> JetPack 7.x: good: continue with step 3 of README.md (CUDA 13, Python 3.12)" ;;
  36)    echo "L4T R36 -> JetPack 6.x: works (CUDA 12.6, Python 3.10): continue with step 3, or reflash to JetPack 7.2 if allowed" ;;
  35)    echo "L4T R35 -> JetPack 5: too old for this stack (Triton 3.8 / fla 0.6.2); reflash to JetPack 7.2" ;;
  *)     echo "could not read the L4T release; check /etc/nv_tegra_release" ;;
esac
echo "full report: results/device.txt"
