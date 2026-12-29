#!/usr/bin/env bash
# Step 1: system preparation (needs sudo). Run once, then reboot if it says so.
#   sudo bash setup/01_system.sh
# 1. build tools and Python headers   2. a 16 GB swap file (compiling causal-conv1d / flash-attn needs it)
# 3. CUDA paths in ~/.bashrc           4. desktop off at boot (frees about 0.8-1 GB of the shared 8 GB)
# 5. power mode MAXN SUPER (or the highest the board offers) and fixed max clocks (jetson_clocks)
set -u
[ "$(id -u)" -eq 0 ] || { echo "run with sudo"; exit 1; }
USER_HOME=$(getent passwd "${SUDO_USER:-root}" | cut -d: -f6)
REL=$(head -1 /etc/nv_tegra_release | sed -n 's/^# R\([0-9]*\).*/\1/p')

echo "== 1. packages"
apt-get update
if [ "${REL:-0}" -ge 38 ]; then PYV=3.12; else PYV=3.10; fi
apt-get install -y python${PYV} python${PYV}-venv python${PYV}-dev build-essential ninja-build git cmake pkg-config \
                   libopenblas-dev curl htop tmux
# JetPack SDK components (CUDA toolkit, cuDNN, TensorRT, Nsight Systems / Compute) if the image lacks them
dpkg -s nvidia-jetpack >/dev/null 2>&1 || apt-get install -y nvidia-jetpack

echo "== 2. swap file (16 GB)"
if ! swapon --show | grep -q /swapfile; then
  fallocate -l 16G /swapfile && chmod 600 /swapfile && mkswap /swapfile && swapon /swapfile
  grep -q "^/swapfile" /etc/fstab || echo "/swapfile none swap sw 0 0" >> /etc/fstab
fi
swapon --show

echo "== 3. CUDA paths"
CUDA_DIR=$(ls -d /usr/local/cuda-1* 2>/dev/null | sort -V | tail -1)
[ -n "$CUDA_DIR" ] || CUDA_DIR=/usr/local/cuda
if ! grep -q "MIXSCOPE CUDA" "$USER_HOME/.bashrc"; then
  cat >> "$USER_HOME/.bashrc" <<EOF
# MIXSCOPE CUDA
export CUDA_HOME=$CUDA_DIR
export PATH=\$CUDA_HOME/bin:\$PATH
export LD_LIBRARY_PATH=\$CUDA_HOME/lib64:\${LD_LIBRARY_PATH:-}
EOF
fi
echo "CUDA_HOME=$CUDA_DIR"

echo "== 4. boot without the desktop (undo: systemctl set-default graphical.target)"
systemctl set-default multi-user.target

echo "== 5. power mode and clocks"
nvpmodel -q
ID=$(grep -E "POWER_MODEL" /etc/nvpmodel.conf | grep -i "MAXN" | sed -n 's/.*ID=\([0-9]*\).*/\1/p' | head -1)
if [ -n "$ID" ]; then
  echo "setting power mode $ID (MAXN)"; nvpmodel -m "$ID" || true
else
  echo "no MAXN mode listed: keep the highest-wattage mode shown above (sudo nvpmodel -m <ID>)"
fi
jetson_clocks --store /root/jetson_clocks_default.conf 2>/dev/null || true
jetson_clocks && jetson_clocks --fan
jetson_clocks --show | head -20
echo
echo "done. Reboot now if the power mode or the boot target changed (sudo reboot), then run: sudo jetson_clocks"
echo "(jetson_clocks does not persist across reboots: run/run_all.sh re-applies it before measuring)"
