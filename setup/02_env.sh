#!/usr/bin/env bash
# Step 2: Python environment with the same stack as Jean Zay (v2): torch 2.14.1, Triton 3.8.0, fla 0.6.2,
# causal-conv1d 1.7.0, mamba-ssm (git e9594ce, Mamba-3), transformers 5.27.1. No sudo.
#   bash setup/02_env.sh 2>&1 | tee results/setup_env.log          (30-90 min: causal-conv1d compiles on the board)
# Environment variables you can set first:
#   VENV=~/venvs/mixscope   TORCH_VERSION=2.14.1   TORCH_CUDA=cu130   MAX_JOBS=2
set -uo pipefail
cd "$(dirname "$0")/.." || exit 1
mkdir -p results
REL=$(head -1 /etc/nv_tegra_release | sed -n 's/^# R\([0-9]*\).*/\1/p')
if [ "${REL:-0}" -ge 38 ]; then PATH_ID=A; PY=${PY:-python3.12}; DEF_CUDA=cu130; else PATH_ID=B; PY=${PY:-python3.10}; DEF_CUDA=jp6; fi
VENV=${VENV:-$HOME/venvs/mixscope}
TORCH_VERSION=${TORCH_VERSION-2.14.1}   # TORCH_VERSION= (empty): newest on the index
TORCH_CUDA=${TORCH_CUDA:-$DEF_CUDA}
export MAX_JOBS=${MAX_JOBS:-2} NVCC_THREADS=${NVCC_THREADS:-1}
export CUDA_HOME=${CUDA_HOME:-$(ls -d /usr/local/cuda-1* 2>/dev/null | sort -V | tail -1)}
export PATH=$CUDA_HOME/bin:$PATH LD_LIBRARY_PATH=$CUDA_HOME/lib64:${LD_LIBRARY_PATH:-}
echo "path $PATH_ID | python $PY | venv $VENV | torch $TORCH_VERSION ($TORCH_CUDA) | CUDA_HOME $CUDA_HOME | MAX_JOBS $MAX_JOBS"

# --system-site-packages: JetPack's TensorRT / OpenCV bindings stay visible (not used by MixScope, harmless)
[ -x "$VENV/bin/python" ] || $PY -m venv --system-site-packages "$VENV"
source "$VENV/bin/activate"
python -m pip install -U pip setuptools wheel packaging ninja

verify_torch() {
python - <<'EOF'
import warnings, sys
warnings.filterwarnings("ignore", message=r".*compute capability.*")
import torch
assert torch.cuda.is_available(), "CUDA not available"
cc = torch.cuda.get_device_capability(); arch = torch.cuda.get_arch_list()
a = torch.randn(1024, 1024, device="cuda", dtype=torch.bfloat16)
b = (a @ a).float().sum().item(); torch.cuda.synchronize()       # a real kernel launch: a wrong-arch wheel fails here
assert any(x in arch for x in ("sm_80", "sm_86", "sm_87")), f"no Ampere code in this wheel: {arch}"
print(f"torch {torch.__version__}  CUDA {torch.version.cuda}  device {torch.cuda.get_device_name(0)}  cc {cc}  arch {arch}  OK")
EOF
}

echo "== torch"
if python -c "import torch" 2>/dev/null && verify_torch; then
  echo "torch already installed and working"
else
  if [ "$PATH_ID" = A ]; then
    # same build as Jean Zay (2.14.1+cu130); its sm_80 code runs on the Orin (sm_87, same major version)
    pip uninstall -y torch 2>/dev/null
    SPEC="torch"; [ -n "$TORCH_VERSION" ] && SPEC="torch==${TORCH_VERSION}+${TORCH_CUDA}"
    # PyTorch's index only (it also serves torch's dependencies): PyPI's default aarch64 torch is built for other GPUs
    pip install "$SPEC" --index-url "https://download.pytorch.org/whl/${TORCH_CUDA}"
    if ! verify_torch; then
      echo "pinned build failed the kernel test: trying the cu132 index that NVIDIA staff recommend for JetPack 7.2"
      pip uninstall -y torch
      pip install --pre torch --index-url https://download.pytorch.org/whl/cu132
      verify_torch || { echo "torch does not run on this board: see 'Troubleshooting' in README.md"; exit 1; }
    fi
  else
    # JetPack 6.2: Jetson AI Lab index (NVIDIA's Jetson builds of upstream torch, CUDA 12.6, Python 3.10)
    pip install torch --index-url https://pypi.jetson-ai-lab.io/jp6/cu126 --extra-index-url https://pypi.org/simple
    verify_torch || { echo "torch does not run: see 'Troubleshooting' in README.md"; exit 1; }
  fi
fi
python -c "import torch; print('torch wants triton:', [r for r in (__import__('importlib.metadata').metadata.requires('torch') or []) if r.startswith('triton')])"

echo "== Triton (comes with torch; pin to the Jean Zay version if torch allows it)"
python -c "import triton; print('triton', triton.__version__)" || pip install "triton==3.8.0" || pip install triton

echo "== pure-Python / Triton packages (same versions as Jean Zay)"
pip install "flash-linear-attention==0.6.2" "fla-core==0.6.2" "transformers==5.27.1" einops \
            "numpy<3" pandas matplotlib huggingface_hub safetensors accelerate

echo "== causal-conv1d 1.7.0 (CUDA extension, compiled here; Mamba-2's short convolution)"
python -c "import causal_conv1d_cuda" 2>/dev/null || \
CAUSAL_CONV1D_FORCE_BUILD=TRUE TORCH_CUDA_ARCH_LIST="8.7" \
  pip install --no-build-isolation --no-cache-dir -v "causal-conv1d==1.7.0" 2>&1 | tail -5

echo "== mamba-ssm at the Jean Zay commit (Mamba-3 reference module; Triton / CuTe kernels, no CUDA extension)"
python -c "from mamba_ssm.modules.mamba3 import Mamba3" 2>/dev/null || \
MAMBA_SKIP_CUDA_BUILD=TRUE MAMBA_FORCE_BUILD=TRUE \
  pip install --no-build-isolation --no-deps --no-cache-dir "git+https://github.com/state-spaces/mamba.git@e9594ce"

echo "== Mamba-3 kernel back-ends (best effort: aarch64 wheels may be missing; check_env.py says what works)"
pip install "nvidia-cutlass-dsl==4.9.0" || echo "WARN nvidia-cutlass-dsl 4.9.0 not installable: Mamba-3 decode (CuTe step kernel) will be unavailable"
pip install --no-deps "quack-kernels==0.6.5" || echo "WARN quack-kernels not installable"
pip install "tilelang==0.1.16" || echo "WARN tilelang not installable: Mamba-3 MIMO prefill unavailable (it was also skipped on the A100)"

echo "== record the environment"
pip freeze > results/jetson_pip_freeze.txt
python - <<'EOF'
import importlib, warnings
warnings.filterwarnings("ignore")
for m in ("torch", "triton", "fla", "causal_conv1d", "mamba_ssm", "transformers", "cutlass", "quack", "tilelang", "flash_attn"):
    try:
        mod = importlib.import_module(m); print(f"{m:14s} OK   {getattr(mod, '__version__', '')}")
    except Exception as e:
        print(f"{m:14s} --   {type(e).__name__}: {str(e)[:90]}")
EOF
echo "next: (optional) bash setup/02b_flash_attn.sh, then bash run/10_check.sh"
