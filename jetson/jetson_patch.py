"""MixScope v2 on Jetson Orin: patches applied on top of the UNCHANGED v2 harness (harness/bench.py, mixers.py).

Nothing in the harness is edited, so every number keeps the meaning it has on the A100 / H100. What changes:

1. Attention backend "sdpa" (default on Jetson unless FlashAttention-2 was built, then use --attn fa2):
   PyTorch's scaled_dot_product_attention restricted to its FlashAttention-2 kernels (MIXSCOPE_SDPA=flash,
   default; the run fails loudly rather than silently falling back to another kernel). GQA via enable_gqa.
   Prefill: causal FA2 kernel. Decode: RoPE kernel + cache write + FA2 kernel over the cache (the "fa4" path of
   mixers.Attention). SWA prefill longer than the window: one memory-efficient SDPA call per W-row query block with
   a boolean band mask (FA2 inside PyTorch has no sliding window) -> recorded as attn=sdpa, see README.md.
2. Rotary shim: when flash_attn is not installed, flash_attn.layers.rotary.apply_rotary_emb is provided by a
   plain-PyTorch version with the same contract (fp32 math, non-interleaved).
3. Energy: NVML does not exist on Jetson; bench.Energy is replaced by JetsonEnergy (INA3221 rails, jetson_energy.py).
   The CSV energy column uses rail MIXSCOPE_RAIL (default VDD_IN = whole module); every rail is also written to
   <out>/energy_rails_<level>_<op><tag>.csv for each point.
4. Memory: CPU and GPU share 8 GB. The PyTorch allocator is capped below what Linux has free, so a too-large point
   raises torch.cuda.OutOfMemoryError (recorded 'oom' by bench.py) instead of waking the kernel OOM killer.
5. Journal: the point being measured is written to results/.point_in_progress.json; if the process is killed anyway
   (SIGKILL, exit 137), the next start writes an 'oom' row for that point, so the resume loop moves on.
6. env json: Jetson identity (L4T, JetPack, model, power mode, GPU/EMC clocks, rails, memory cap).
"""
import csv
import importlib
import importlib.machinery
import importlib.util
import json
import math
import os
import socket
import subprocess
import sys
import time
import types
import warnings

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
HARNESS = os.path.join(ROOT, "harness")
for p in (HERE, HARNESS):
    if p not in sys.path:
        sys.path.insert(0, p)

# upstream aarch64 wheels carry sm_80 code, which runs on the Orin's sm_87: the "compute capability" warning is harmless
warnings.filterwarnings("ignore", message=r".*Found GPU.*compute capability.*")
warnings.filterwarnings("ignore", message=r".*sm_87.*")

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

CURRENT = {}
JOURNAL = os.environ.get("MIXSCOPE_JOURNAL") or os.path.join(ROOT, "results", ".point_in_progress.json")
SDPA_MODE = os.environ.get("MIXSCOPE_SDPA", "flash")   # flash | any
NOTES = {}


# ---------------------------------------------------------------------------------------------------- rotary shim
def apply_rotary_emb(x, cos, sin, interleaved=False, inplace=False, seqlen_offsets=0, cu_seqlens=None,
                     max_seqlen=None):
    """flash_attn.layers.rotary.apply_rotary_emb contract: x (B, S, H, D); cos, sin (S_ro, rd/2); rotary on the
    first rd channels, rotate-half (GPT-NeoX) layout; seqlen_offsets int or (B,) tensor; math in fp32."""
    if interleaved or cu_seqlens is not None:
        raise NotImplementedError("rotary shim: interleaved / varlen layouts are not used by mixers.py")
    S, rd = x.shape[1], 2 * cos.shape[-1]
    if torch.is_tensor(seqlen_offsets):
        idx = seqlen_offsets.view(-1, 1).long() + torch.arange(S, device=x.device)
        c, s = cos[idx][:, :, None, :], sin[idx][:, :, None, :]
    else:
        o = int(seqlen_offsets)
        c, s = cos[o:o + S][None, :, None, :], sin[o:o + S][None, :, None, :]
    c, s = c.float(), s.float()
    x1, x2 = x[..., : rd // 2].float(), x[..., rd // 2: rd].float()
    out = torch.cat((x1 * c - x2 * s, x1 * s + x2 * c), dim=-1).to(x.dtype)
    if rd < x.shape[-1]:
        out = torch.cat((out, x[..., rd:]), dim=-1)
    if inplace:
        x.copy_(out)
        return x
    return out


def install_rotary_shim():
    """Use the real flash_attn rotary when it imports; otherwise register a minimal flash_attn package that only
    provides layers.rotary. Called after fla / transformers are imported, so their availability checks are
    unaffected."""
    try:
        importlib.import_module("flash_attn.layers.rotary")
        NOTES["rotary"] = "flash_attn (Triton fused)"
        return False
    except Exception:
        for k in [m for m in sys.modules if m == "flash_attn" or m.startswith("flash_attn.")]:
            del sys.modules[k]
    MS = importlib.machinery.ModuleSpec
    pkg = types.ModuleType("flash_attn")
    pkg.__spec__, pkg.__path__, pkg.MIXSCOPE_SHIM = MS("flash_attn", None, is_package=True), [], True
    lay = types.ModuleType("flash_attn.layers")
    lay.__spec__, lay.__path__ = MS("flash_attn.layers", None, is_package=True), []
    rot = types.ModuleType("flash_attn.layers.rotary")
    rot.__spec__, rot.apply_rotary_emb = MS("flash_attn.layers.rotary", None), apply_rotary_emb
    pkg.layers, lay.rotary = lay, rot
    sys.modules.update({"flash_attn": pkg, "flash_attn.layers": lay, "flash_attn.layers.rotary": rot})
    NOTES["rotary"] = "jetson_patch shim (PyTorch elementwise, fp32)"
    return True


# ---------------------------------------------------------------------------------------------------- SDPA backend
_BANDS = {}


def _sdpa(q, k, v, causal):
    """q (B, H, Sq, D), k/v (B, Hk, Sk, D)."""
    from torch.nn.attention import SDPBackend, sdpa_kernel
    gqa = q.shape[1] != k.shape[1]
    if SDPA_MODE == "flash":
        with sdpa_kernel([SDPBackend.FLASH_ATTENTION]):
            return F.scaled_dot_product_attention(q, k, v, is_causal=causal, enable_gqa=gqa)
    return F.scaled_dot_product_attention(q, k, v, is_causal=causal, enable_gqa=gqa)


def _banded(q, k, v, W):
    """Causal sliding window of W tokens (a token sees itself and the W-1 before it) for prefill (Sq == Sk):
    query rows [qs, qs+W) attend to keys [qs-W, qs+W) under a boolean band mask (the extra key keeps the key length
    a multiple of 16, as the memory-efficient kernel wants); one memory-efficient SDPA call per block."""
    from torch.nn.attention import SDPBackend, sdpa_kernel
    B, H, S, D = q.shape
    out = torch.empty_like(q)
    with sdpa_kernel([SDPBackend.EFFICIENT_ATTENTION]):
        for qs in range(0, S, W):
            qe, ks = min(S, qs + W), max(0, qs - W)
            key = (qs - ks, qe - qs, qe - ks, W, str(q.device))
            m = _BANDS.get(key)
            if m is None:
                i = torch.arange(qs - ks, qe - ks, device=q.device)[:, None]
                j = torch.arange(0, qe - ks, device=q.device)[None, :]
                m = _BANDS[key] = (j <= i) & (j > i - W)
            out[:, :, qs:qe] = F.scaled_dot_product_attention(q[:, :, qs:qe], k[:, :, ks:qe], v[:, :, ks:qe],
                                                              attn_mask=m, enable_gqa=q.shape[1] != k.shape[1])
    return out


def sdpa_func(q, k, v, causal=False, window_size=(-1, -1), **kw):
    """flash_attn_func-like signature: q (B, S, H, D), k/v (B, Sk, Hk, D) -> (B, S, H, D)."""
    qt, kt, vt = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
    left = -1 if window_size is None or window_size[0] is None else int(window_size[0])
    S = q.shape[1]
    if causal and left >= 0 and S > left + 1:
        o = _banded(qt, kt, vt, left + 1)
    else:
        o = _sdpa(qt, kt, vt, causal and S > 1)
    return o.transpose(1, 2)


def patch_mixers(MX):
    orig = MX.attn_fns

    def attn_fns(backend):
        if backend == "sdpa":
            return sdpa_func, None     # no kvcache entry point: mixers.Attention takes its RoPE + cache-write path
        return orig(backend)
    MX.attn_fns = attn_fns
    if SDPA_MODE == "flash":           # only FlashAttention-2 kernels for SDPA (the banded SWA path re-enables its own)
        torch.backends.cuda.enable_flash_sdp(True)
        torch.backends.cuda.enable_mem_efficient_sdp(False)
        torch.backends.cuda.enable_math_sdp(False)
        try:
            torch.backends.cuda.enable_cudnn_sdp(False)
        except AttributeError:
            pass


# ---------------------------------------------------------------------------------------------------- energy
def make_energy_class(bench):
    class JetsonEnergy(bench.Energy):
        """bench.Energy interface (ok, mj, idle_w, of) on the Jetson INA3221 rails."""

        def __init__(self):
            self.ok, self.idle_all = False, {}
            try:
                from jetson_energy import PowerRails
                self.pr = PowerRails(period=float(os.environ.get("MIXSCOPE_POWER_PERIOD_MS", "5")) / 1e3)
                self.rail = os.environ.get("MIXSCOPE_RAIL", "VDD_IN")
                if self.rail not in self.pr.names:
                    raise RuntimeError(f"rail {self.rail!r} not found; rails: {self.pr.names}")
                self.i = self.pr.names.index(self.rail)
                self.ok = True
                print(f"Jetson power rails {self.pr.names}; energy column = {self.rail}", flush=True)
            except Exception as e:
                print(f"Jetson energy unavailable: {type(e).__name__}: {e}", flush=True)

        def mj(self):
            return self.pr.mj()[self.i]

        def idle_w(self, seconds=3.0):
            torch.cuda.synchronize()
            a, t0 = self.pr.mj(), time.perf_counter()
            time.sleep(seconds)
            b, dt = self.pr.mj(), time.perf_counter() - t0
            self.idle_all = {n: (y - x) / 1e3 / dt for n, x, y in zip(self.pr.names, a, b)}
            return self.idle_all[self.rail]

        def of(self, fn, seconds):
            fn()
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            fn()
            torch.cuda.synchronize()
            est = time.perf_counter() - t0
            n = max(2, math.ceil(seconds / max(est, 1e-7)))
            a, t0 = self.pr.mj(), time.perf_counter()
            for _ in range(n):
                fn()
            torch.cuda.synchronize()
            b, dt = self.pr.mj(), time.perf_counter() - t0
            self._log(n, dt, a, b)
            e = b[self.i] - a[self.i]
            if e <= 0:
                return None
            return e / n, e / 1e3 / dt, dt

        def _log(self, n, dt, a, b):
            if not CURRENT.get("out"):
                return
            path = os.path.join(CURRENT["out"], f"energy_rails_{CURRENT['level']}_{CURRENT['op']}{CURRENT['tag']}.csv")
            row = {k: CURRENT.get(k) for k in ("level", "op", "layout", "attn", "tag", "phase", "ctx", "batch")}
            row.update(calls=n, seconds=round(dt, 4), time=time.strftime("%Y-%m-%d %H:%M:%S"))
            for name, x, y in zip(self.pr.names, a, b):
                row[f"{name}_mj_call"] = (y - x) / n
                row[f"{name}_w"] = (y - x) / 1e3 / dt
                row[f"{name}_idle_w"] = self.idle_all.get(name)
            new = not os.path.exists(path)
            with open(path, "a", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(row))
                if new:
                    w.writeheader()
                w.writerow(row)
    return JetsonEnergy


# ---------------------------------------------------------------------------------------------------- memory cap
def meminfo(key):
    for line in open("/proc/meminfo"):
        if line.startswith(key + ":"):
            return int(line.split()[1]) * 1024
    return None


def cap_memory():
    total = torch.cuda.get_device_properties(0).total_memory
    avail = meminfo("MemAvailable") or total
    margin = float(os.environ.get("MIXSCOPE_MEM_MARGIN_GB", "1.0")) * 2 ** 30
    frac = float(os.environ.get("MIXSCOPE_MEM_FRACTION", "0") or 0) or max(0.2, min(0.95, (avail - margin) / total))
    torch.cuda.set_per_process_memory_fraction(frac, 0)
    NOTES["memory"] = dict(fraction=round(frac, 3), cap_gb=round(frac * total / 2 ** 30, 2),
                           mem_available_gb=round(avail / 2 ** 30, 2), total_gb=round(total / 2 ** 30, 2),
                           margin_gb=round(margin / 2 ** 30, 2))
    print(f"allocator capped at {frac * total / 2 ** 30:.2f} GB ({frac:.2f} of {total / 2 ** 30:.2f} GB; "
          f"{avail / 2 ** 30:.2f} GB available)", flush=True)


# ---------------------------------------------------------------------------------------------------- journal
def _journal_write(rec):
    os.makedirs(os.path.dirname(JOURNAL), exist_ok=True)
    tmp = JOURNAL + ".tmp"
    with open(tmp, "w") as f:
        json.dump(rec, f)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, JOURNAL)


def _journal_clear():
    try:
        os.remove(JOURNAL)
    except FileNotFoundError:
        pass


def recover_journal(bench):
    """A point that was running when the previous process died gets its row now: 'oom' if it was SIGKILLed
    (exit 137, the Linux OOM killer; also assumed when the exit code is unknown), else 'crash:killed rc=..'."""
    if not os.path.exists(JOURNAL):
        return
    try:
        rec = json.load(open(JOURNAL))
    except Exception:
        _journal_clear()
        return
    rc = os.environ.get("MIXSCOPE_LAST_RC", "")
    status = "oom" if rc in ("", "137", "-9") else f"crash:killed rc={rc}"
    path = os.path.join(rec["out"], f"{rec['level']}_{rec['op']}{rec['tag']}.csv")
    row = {k: rec.get(k) for k in ("level", "op", "layout", "attn", "tag", "phase", "ctx", "batch")}
    row.update(device=rec.get("dev"), status=status, host=socket.gethostname(), time=time.strftime("%Y-%m-%d %H:%M:%S"))
    new = not os.path.exists(path) or os.path.getsize(path) == 0
    with open(path, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=bench.FIELDS, extrasaction="ignore")
        if new:
            w.writeheader()
        w.writerow(row)
    with open(os.path.join(rec["out"], "os_kills.log"), "a") as f:
        f.write(f"{row['time']} {rec['level']} {rec['layout']} {rec['attn']} {rec['phase']} L={rec['ctx']} "
                f"B={rec['batch']} previous exit code {rc or 'unknown'} -> {status}\n")
    print(f"[journal] previous process died during {rec['layout']} {rec['phase']} L={rec['ctx']} B={rec['batch']} "
          f"(exit {rc or 'unknown'}): recorded as {status}", flush=True)
    _journal_clear()


def _wrap_point(fn, phase):
    def point(*a, **k):
        if len(a) < 5 or not CURRENT.get("layout"):
            return fn(*a, **k)
        _journal_write(dict(CURRENT, phase=phase, ctx=int(a[4]), batch=int(a[3]), pid=os.getpid(), t=time.time()))
        CURRENT.update(phase=phase, ctx=int(a[4]), batch=int(a[3]))
        try:
            return fn(*a, **k)
        finally:
            _journal_clear()
    point.__wrapped__ = fn
    return point


# ---------------------------------------------------------------------------------------------------- env info
def _read(p, n=400):
    try:
        return open(p, "rb").read().decode(errors="replace").strip("\x00\n ")[:n]
    except OSError:
        return None


def _run(cmd):
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=10).stdout.strip()[:600]
    except Exception:
        return None


def jetson_info():
    d = dict(nv_tegra_release=_read("/etc/nv_tegra_release"), model=_read("/proc/device-tree/model"),
             jetpack=_run(["dpkg-query", "-W", "-f=${Version}", "nvidia-jetpack"]),
             l4t_core=_run(["dpkg-query", "-W", "-f=${Version}", "nvidia-l4t-core"]),
             nvpmodel=_run(["nvpmodel", "-q"]), kernel=_run(["uname", "-r"]))
    for g in ("/sys/class/devfreq/17000000.gpu", "/sys/class/devfreq/gpu-gpc-0"):
        if os.path.isdir(g):
            d.update(gpu_cur_hz=_read(g + "/cur_freq"), gpu_min_hz=_read(g + "/min_freq"), gpu_max_hz=_read(g + "/max_freq"))
            break
    d["emc_hz"] = _read("/sys/kernel/debug/bpmp/debug/clk/emc/rate")           # root only
    d["emc_max_hz"] = _read("/sys/kernel/debug/bpmp/debug/clk/emc/max_rate")   # root only
    d["peak_bw_gbs"] = float(os.environ["MIXSCOPE_PEAK_BW_GBS"]) if os.environ.get("MIXSCOPE_PEAK_BW_GBS") else None
    try:
        from jetson_energy import find_rails, update_interval_ms
        d["rails"], d["ina3221_update_ms"] = list(find_rails()), update_interval_ms()
    except Exception:
        pass
    d["mem_total_gb"] = round((meminfo("MemTotal") or 0) / 2 ** 30, 2)
    d["swap_total_gb"] = round((meminfo("SwapTotal") or 0) / 2 ** 30, 2)
    d.update(NOTES)
    return d


# ---------------------------------------------------------------------------------------------------- apply
def apply(bench_mode=True):
    """Import the harness with every patch in place; returns the bench module."""
    for mod in ("fla.layers", "fla.modules", "fla.models", "transformers"):  # before the shim (their checks unaffected)
        try:
            importlib.import_module(mod)
        except Exception as e:
            NOTES.setdefault("import_errors", {})[mod] = f"{type(e).__name__}: {str(e)[:200]}"
    install_rotary_shim()
    import mixers as MX
    patch_mixers(MX)
    if not bench_mode:
        return MX
    import bench
    bench.Energy = make_energy_class(bench)
    orig_run_layout = bench.run_layout

    def run_layout(level, op, name, kinds, cfg, args, w, kw, done, dev, attn):
        CURRENT.clear()
        CURRENT.update(level=level, op=op, layout=name, attn=attn, tag=args.tag, out=args.out, dev=dev)
        try:
            return orig_run_layout(level, op, name, kinds, cfg, args, w, kw, done, dev, attn)
        finally:
            CURRENT.clear()
    bench.run_layout = run_layout
    bench.prefill_point = _wrap_point(bench.prefill_point, "prefill")
    bench.decode_point = _wrap_point(bench.decode_point, "decode")
    orig_env = bench.env_info

    def env_info():
        info = orig_env()
        info["jetson"] = jetson_info()
        info["attn_backend_note"] = ("sdpa = torch SDPA restricted to its FlashAttention-2 kernels (MIXSCOPE_SDPA="
                                     f"{SDPA_MODE}); SWA prefill beyond the window = banded memory-efficient SDPA")
        return info
    bench.env_info = env_info
    return bench
