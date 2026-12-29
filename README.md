# MixScope on a Jetson Orin Nano

- Measures latency, memory, energy and kernel-level memory traffic of 7 LLM token mixers on a Jetson Orin Nano.
- The mixers are GQA, sliding-window attention, Mamba-2, Mamba-3, Gated DeltaNet, KDA and Gated DeltaNet-2.
- It is the same benchmark that already ran on A100 and H100 GPUs. `harness/` is that code, unchanged. `jetson/` adapts it to the Jetson at run time.
- Everything runs from scripts. Total time is about 2–3 days, mostly unattended.

## What you need

- A Jetson Orin Nano (8 GB preferred), with sudo, internet and SSH access.
- About 40 GB free disk. Use the NVMe drive if there is one, not the microSD card.

## 1. Get the code

- `git clone <repo-url> ~/mixscope && cd ~/mixscope`

## 2. Identify the board (2 min)

- `bash setup/00_identify.sh`
- It saves everything to `results/device.txt`.
- The last lines say what to do:
  - **L4T R39 (JetPack 7.2):** continue.
  - **L4T R36 (JetPack 6.2):** continue. It works, but reflashing to JetPack 7.2 is better if allowed.
  - **L4T R35 or older:** reflash to JetPack 7.2 first, following NVIDIA's Jetson Orin Nano instructions.

## 3. Prepare the system (once, 10 min)

- `sudo bash setup/01_system.sh`
- `sudo reboot`
- After the reboot, work over SSH: the desktop is turned off to free memory.
- What it does: installs build tools, adds a 16 GB swap file, sets the max power mode and fixes clocks at maximum.

## 4. Install the Python environment (30–90 min)

- `bash setup/02_env.sh 2>&1 | tee results/setup_env.log`
- It should print a torch line ending in `OK`, then one line per package.
- If it stops with "torch does not run", see Troubleshooting below.
- Optional, several hours: `bash setup/02b_flash_attn.sh`
  - If it ends with `flash_attn OK`, run `export MIXSCOPE_ATTN=fa2` before step 6.
  - Otherwise skip it. The default backend is fine.

## 5. Check that everything works (5–15 min)

- `source ~/venvs/mixscope/bin/activate`
- `bash run/10_check.sh`
- The last lines list the mixers that work and the checks that failed.
- If anything failed, send `results/check_env.log` and `results/jetson_capabilities.json` before continuing.

## 6. Run all experiments (2–3 days)

- `tmux new -s mix`
- `source ~/venvs/mixscope/bin/activate`
- `sudo -v && bash run/run_all.sh`
- Detach with `Ctrl-b d`. Come back with `tmux attach -t mix`.
- Follow progress with `tail -f results/RUNS_jetson.log`.
- If it stops (reboot, crash, power loss), run the same command again. Finished points are skipped.
- Steps can also be run one at a time:
  - `run/11_main.sh`: main sweep, 1–2 days.
  - `run/12_iso.sh`: same-parameter control, a few hours.
  - `run/13_dse.sh`: design-space sweep, 5–10 h.
  - `run/14_nsys.sh`: Nsight Systems timelines, 1–2 h.
  - `run/15_ncu.sh`: Nsight Compute counters, needs sudo, 6–24 h.
  - `run/16_validate.sh`: released Hugging Face models, a few hours, about 12 GB of downloads.
  - `run/17_breakdown.sh`: time and memory breakdown, minutes.
  - `run/18_figures.sh`: all figures into `results/figures/`, 1 minute.

## 7. Send the results back

- At the end, `run_all.sh` creates `~/mixscope/mixscope_jetson_results_<host>_<date>.tar.gz`. Send that file.
- If the run could not finish, send `tar czf partial.tar.gz results` instead.

## Figures

- Drawn automatically at the end of `run_all.sh`, into `results/figures/` (18 PNG files).
- To redraw them: `bash run/18_figures.sh`.
- To compare with other GPUs, add their main folders:
  - `python analysis/figures.py --prefix jetson --label "Orin Nano" --mem-gb 7.4 --compare H100=/path/h100_main2 --compare A100=/path/a100_main2 --out results/figures`
- A figure whose data is missing is skipped with a message.

## Settings (optional, set before running)

- `MIXSCOPE_ATTN=fa2`: use the compiled FlashAttention-2 library. The default `sdpa` uses PyTorch's built-in FlashAttention-2 kernels.
- `OPS=gqa,gdn`: run only some mixers. The default is the list written by step 5.
- `MIXSCOPE_RAIL=VDD_IN`: power rail used for the energy column (`VDD_IN`, `VDD_CPU_GPU_CV` or `VDD_SOC`).
- `MIXSCOPE_PEAK_BW_GBS=102.4`: peak memory bandwidth, if step 2 could not read it. Use 102.4 for the 8 GB Super, 68 for the original 8 GB, 51.2 for the 4 GB Super.
- `MIXSCOPE_MEM_MARGIN_GB=1.0`: memory left free for the system.

## Constraints

- **Memory:** 8 GB shared by CPU and GPU, about 5.5–6 GB usable. The full model at its longest contexts does not fit; those points are recorded as `oom` and skipped.
- **Attention:** FlashAttention-3 and -4 do not exist for this GPU. FlashAttention-2 kernels are used.
- **Not run on Jetson:**
  - Mamba-3 MIMO needs TileLang; it was not run on the A100 either.
  - The cuDNN kernel comparison is Hopper-only.
- **Mamba-3 SISO:** runs only if step 5 says it works.
- **Energy:** comes from the module's power monitor. There is no GPU-only rail, and the CPU is included.
- **Nsight Compute:** needs sudo. This GPU has no DRAM byte counter, so L2 misses are used instead.
- **Model size:** only released models of 2B parameters or fewer fit.
- **Background load:** nothing else should run during measurements. The CPU shares the memory bus with the GPU.
- **Builds:** causal-conv1d and flash-attn compile on the board. They are slow and need the swap file.

## Troubleshooting

- **"torch does not run" or `no kernel image is available`:**
  - Run `TORCH_CUDA=cu132 TORCH_VERSION= bash setup/02_env.sh`.
  - Still failing: send `results/setup_env.log`.
- **`ImportError: libcudss.so` or `libnvpl*.so` when importing torch:**
  - Add NVIDIA's ubuntu2404 sbsa CUDA repository (`cuda-keyring`).
  - Run `sudo apt install libcudss0-cuda-13 nvpl`, then `sudo ldconfig`.
- **Triton errors (`ptxas`, `sm_87`):** send `results/check_env.log`. All linear mixers depend on Triton.
- **Build killed or out of memory:**
  - Check that `swapon --show` lists `/swapfile`.
  - Keep `MAX_JOBS=1`.
  - Close other programs.
- **Looks stuck:** a long-context prefill can take minutes per point. Check `results/RUNS_jetson.log` and `tegrastats`.

## Layout

- `harness/`: benchmark code, identical to the A100/H100 runs.
- `jetson/`: Jetson adaptations (attention backend, power rails, memory cap, environment check).
- `setup/`: steps 2–4.
- `run/`: steps 5–6.
- `analysis/time_breakdown.py`: step 6's breakdown.
- `analysis/figures.py`: the 18 result figures (prefill, decode, full model, hybrids, launches, sub-op breakdown, traffic, memory, what fits, energy, devices, fastest mixer, released models, cost model, attention libraries, same-size control).
- `results/`: created by the scripts; not tracked by git.
