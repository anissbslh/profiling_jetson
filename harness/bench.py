"""MixScope v2 -- sweep one op at one level over phase x context x batch. One CSV row per point.

  python bench.py --level op    --ops gdn --out results/a100_main
  python bench.py --level block --ops gqa --attn fa2,fa3 --out results/h100_main
  python bench.py --level model --ops gdn --out results/a100_main          # layouts: pure, 1:1, 3:1, 7:1 with GQA
  python bench.py --level block --ops gdn --set lin_heads=8 --set lin_head_dim=256 --tag _h8d256 --out results/a100_dse
  python bench.py --ncu   --level block --ops gdn --phases decode --ctx 16384 --batch 1      # run under ncu
  python bench.py --trace --level block --ops gdn --ctx 1024,16384 --batch 1,8              # run under nsys

Prefill: one forward over L tokens from an empty state, writing the KV cache / recurrent state.
         Timed eager (ms, as in v1) and as a CUDA graph (ms_graph; graph_prefill says whether capture worked).
Decode : one token attending to a cache of L tokens (attention) or reading the fixed-size state (linear);
         timed eager and as a CUDA graph; ms = graph time when capture worked (as in v1).
Memory : weights, input, KV cache, recurrent+conv state, transient activations (= peak - base - state),
         allocator reserve (max reserved - max allocated); all per unit at op/block level except act/reserve.
Kernels: torch.profiler table per point (kernels, memcpy, memset) -> kernels_*.csv; busy_us = GPU time per call,
         n_launch = kernel+memory-op launches per call (both per unit).
Energy : --energy SEC: NVML board energy over a separate >= SEC s loop of the same call, after timing.
"""
import argparse
import csv
import dataclasses
import gc
import json
import math
import os
import platform
import socket
import statistics
import subprocess
import time

import torch

import mixers as MX
from mixers import (ATTN, LAYER_NOTES, OPS, Cfg, InferState, build, cfg_set, layout, make_input, mixer_param_bytes,
                    param_bytes, state_bytes)

MB = 2 ** 20


def ev():
    return torch.cuda.Event(enable_timing=True)


def summarize(ts):
    ts = sorted(ts)
    q = lambda f: ts[min(len(ts) - 1, int(f * len(ts)))]
    return statistics.median(ts), q(0.1), q(0.9), len(ts)


def time_eager(fn, budget, warmup=2, min_reps=3, max_reps=200):
    for _ in range(warmup):  # first call also compiles / autotunes the Triton kernels
        fn()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    fn()
    torch.cuda.synchronize()
    est = time.perf_counter() - t0
    reps = int(max(min_reps, min(max_reps, budget / max(est, 1e-6))))
    evs = [(ev(), ev()) for _ in range(reps)]
    for s, e in evs:
        s.record()
        fn()
        e.record()
    torch.cuda.synchronize()
    return summarize([s.elapsed_time(e) for s, e in evs])


_SIDE = []  # one warm-up stream for every capture: PyTorch keeps a 32 MB cuBLAS workspace per stream used, so a new
           # stream per point left up to 32 x 32 MB allocated (fix4)


def capture(fn):
    if not _SIDE:
        _SIDE.append(torch.cuda.Stream())
    side = _SIDE[0]
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        for _ in range(3):
            fn()
    torch.cuda.current_stream().wait_stream(side)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        fn()
    g.replay()
    torch.cuda.synchronize()
    return g


def time_graph(fn, budget, trials=5):
    """-> (median, p10, p90, n), graph (kept so the energy loop can replay the same graph)."""
    g = capture(fn)
    t0 = time.perf_counter()
    g.replay()
    torch.cuda.synchronize()
    est = time.perf_counter() - t0
    n = int(max(3, min(2000, 0.5 * budget / trials / max(est, 1e-7))))
    out = []
    for _ in range(trials):
        s, e = ev(), ev()
        s.record()
        for _ in range(n):
            g.replay()
        e.record()
        torch.cuda.synchronize()
        out.append(s.elapsed_time(e) / n)
    return summarize(out), g


def try_graph(fn, budget):
    """(timing or None, graph or None, status string). A failed capture leaves the eager result intact."""
    try:
        t, g = time_graph(fn, budget)
        return t, g, "yes"
    except Exception as e:
        try:
            torch.cuda.synchronize()
        except Exception:
            pass
        oom = isinstance(e, torch.cuda.OutOfMemoryError) or "out of memory" in str(e).lower()
        free()
        return None, None, "fail:OOM" if oom else f"fail:{type(e).__name__}:{str(e)[:60]}"


class Energy:
    """GPU board energy from NVML's cumulative counter (mJ, Volta and newer). ok=False if unavailable."""

    def __init__(self):
        self.ok, self.h = False, None
        try:
            import pynvml as nv
            nv.nvmlInit()
            hs = [nv.nvmlDeviceGetHandleByIndex(i) for i in range(nv.nvmlDeviceGetCount())]
            want = str(getattr(torch.cuda.get_device_properties(0), "uuid", "") or "").lower()
            match = []
            for h in hs:
                u = nv.nvmlDeviceGetUUID(h)
                u = (u.decode() if isinstance(u, bytes) else u).lower()
                if want and want in u:
                    match.append(h)
            if len(match) == 1:
                self.h = match[0]
            elif len(hs) == 1:
                self.h = hs[0]
            else:  # several GPUs visible to NVML and none matched: refuse rather than read the wrong one
                raise RuntimeError(f"cannot match the CUDA device among {len(hs)} NVML devices")
            self.nv = nv
            self.mj()
            self.ok = True
        except Exception as e:
            print(f"NVML energy unavailable: {type(e).__name__}: {e}", flush=True)

    def mj(self):
        return self.nv.nvmlDeviceGetTotalEnergyConsumption(self.h)

    def idle_w(self, seconds=3.0):
        torch.cuda.synchronize()
        e0, t0 = self.mj(), time.perf_counter()
        time.sleep(seconds)
        return (self.mj() - e0) / 1e3 / (time.perf_counter() - t0)

    def of(self, fn, seconds):
        """Run fn back-to-back for >= seconds (at least 2 calls) -> (mJ per call, mean W, s) or None."""
        fn()
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        fn()
        torch.cuda.synchronize()
        est = time.perf_counter() - t0
        n = max(2, math.ceil(seconds / max(est, 1e-7)))
        e0, t0 = self.mj(), time.perf_counter()
        for _ in range(n):
            fn()
        torch.cuda.synchronize()
        e1, dt = self.mj(), time.perf_counter() - t0
        if e1 <= e0:
            return None
        return (e1 - e0) / n, (e1 - e0) / 1e3 / dt, dt


EN = None  # set in main() when --energy > 0


def kernel_table(fn, n_calls=3):
    """[(name, calls per call, device us per call)] for kernels AND memcpy/memset (eager)."""
    from torch.profiler import ProfilerActivity, profile
    fn()
    torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        for _ in range(n_calls):
            fn()
        torch.cuda.synchronize()
    rows = []
    for e in prof.key_averages():
        us = getattr(e, "self_device_time_total", None)
        if us is None:
            us = getattr(e, "self_cuda_time_total", 0)
        if us and us > 0:
            rows.append((e.key, e.count / n_calls, us / n_calls))
    return rows


def free():
    gc.collect()
    torch.cuda.empty_cache()


def mem_snapshot(fn):
    """Run fn once from a clean allocator state -> (fn's output, dict of byte counts)."""
    free()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    base = torch.cuda.memory_allocated()
    out = fn()
    torch.cuda.synchronize()
    return out, dict(base=base, peak=torch.cuda.max_memory_allocated(), peak_res=torch.cuda.max_memory_reserved(),
                     after=torch.cuda.memory_allocated())


def nbytes(t):
    return t.numel() * t.element_size()


def prefill_point(model, cfg, level, B, L, args):
    x = make_input(level, cfg, B, L)
    run = lambda: model(x, InferState(L))
    t = time_eager(run, args.budget)
    st = InferState(L)
    _, m = mem_snapshot(lambda: model(x, st))
    kvb, recb = state_bytes(st)
    del st
    row = dict(ms_eager=t[0], ms_eager_p10=t[1], ms_eager_p90=t[2], reps=t[3],
               kv_b=kvb, rec_b=recb, input_b=nbytes(x), base_b=m["base"], peak_b=m["peak"],
               act_b=max(m["peak"] - m["base"] - kvb - recb, 0), reserve_b=max(m["peak_res"] - m["peak"], 0))
    row.update(ms=t[0], ms_p10=t[1], ms_p90=t[2])
    if EN is not None and EN.ok:
        e = EN.of(run, args.energy)
        if e:
            row.update(energy_mj=e[0], power_w=e[1], energy_s=e[2])
    if not args.no_graph:
        tg, g, status = try_graph(run, args.budget)
        row["graph"] = status
        if tg:
            row.update(ms_graph=tg[0], ms_graph_p10=tg[1], ms_graph_p90=tg[2])
        del g
        free()
    prof = kernel_table(run) if args.profile else None
    return row, prof, run


def decode_point(model, cfg, level, B, L, args):
    st = InferState(L)
    with torch.no_grad():
        model(make_input(level, cfg, B, 16), st)  # creates recurrent states and KV caches of capacity L+1
        for kc, vc, _ in st.kv.values():           # pretend the cache holds L tokens
            kc.normal_()
            vc.normal_()
    x1 = make_input(level, cfg, B, 1)
    step = lambda: model(x1, st)
    te = time_eager(step, args.budget)
    _, m = mem_snapshot(step)
    kvb, recb = state_bytes(st)
    row = dict(ms_eager=te[0], ms_eager_p10=te[1], ms_eager_p90=te[2], reps=te[3],
               kv_b=kvb, rec_b=recb, input_b=nbytes(x1), base_b=m["base"], peak_b=m["peak"],
               act_b=max(m["peak"] - m["base"], 0), reserve_b=max(m["peak_res"] - m["peak"], 0), graph="no")
    tg, g = None, None
    if not args.no_graph:
        tg, g, row["graph"] = try_graph(step, args.budget)
        if tg:
            row.update(ms_graph=tg[0], ms_graph_p10=tg[1], ms_graph_p90=tg[2])
    t = tg or te
    row.update(ms=t[0], ms_p10=t[1], ms_p90=t[2])
    if EN is not None and EN.ok:  # energy of the same execution mode as the reported time
        e = EN.of(g.replay if g is not None else step, args.energy)
        if e:
            row.update(energy_mj=e[0], power_w=e[1], energy_s=e[2])
    del g
    prof = kernel_table(step) if args.profile else None
    return row, prof, step


def versions():
    out = {}
    import importlib
    import importlib.metadata as md
    for dist in ("torch", "triton", "flash-linear-attention", "fla-core", "flash_attn", "flash-attn", "flash_attn_3",
                 "flash-attn-4", "mamba_ssm", "mamba-ssm", "causal_conv1d", "causal-conv1d", "transformers",
                 "tilelang", "quack-kernels", "nvidia-cutlass-dsl", "nvidia-cudnn-frontend", "nvidia-cudnn-cu13",
                 "nvidia-ml-py"):
        try:
            out[dist] = md.version(dist)
        except Exception:
            pass
    out["cudnn"] = torch.backends.cudnn.version()
    return out


def env_info():
    info = dict(host=socket.gethostname(), python=platform.python_version(), torch=torch.__version__,
                cuda=torch.version.cuda, gpu=torch.cuda.get_device_name(0), versions=versions(),
                slurm_job=os.environ.get("SLURM_JOB_ID"), slurm_array=os.environ.get("SLURM_ARRAY_TASK_ID"))
    p = torch.cuda.get_device_properties(0)
    info.update(sm=p.multi_processor_count, mem_gb=round(p.total_memory / 2 ** 30, 1),
                l2_mb=round(getattr(p, "L2_cache_size", 0) / MB, 1), cc=f"{p.major}.{p.minor}")
    try:
        info["nvidia_smi"] = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,uuid,driver_version,clocks.max.sm,clocks.sm,clocks.mem,power.limit,temperature.gpu",
             "--format=csv,noheader", "-i", os.environ.get("CUDA_VISIBLE_DEVICES", "0").split(",")[0]],
            capture_output=True, text=True, timeout=20).stdout.strip()
    except Exception:
        info["nvidia_smi"] = None
    return info


FIELDS = ["device", "level", "op", "layout", "attn", "tag", "n_units", "n_attn", "phase", "ctx", "batch", "status",
          "ms", "ms_p10", "ms_p90", "reps", "ms_eager", "ms_eager_p10", "ms_eager_p90",
          "ms_graph", "ms_graph_p10", "ms_graph_p90", "graph", "tok_s",
          "param_mb", "mixer_param_mb", "kv_mb", "rec_mb", "state_mb", "input_mb", "base_mb", "act_mb", "peak_mb",
          "reserve_mb", "busy_us", "n_launch",
          "energy_mj", "power_w", "mj_tok", "energy_s", "idle_w", "host", "time"]
KFIELDS = ["device", "level", "op", "layout", "attn", "tag", "phase", "ctx", "batch", "kernel", "calls", "us"]


_OPEN = []  # result files, flushed before a CUDA fault ends the process


def open_csv(path, fields):
    """Append to path. An older file keeps its own header (new columns are then dropped, with a warning)."""
    new = not os.path.exists(path) or os.path.getsize(path) == 0
    if not new:
        with open(path, newline="") as f:
            old = next(csv.reader(f), None) or fields
        missing = [c for c in fields if c not in old]
        if missing:
            print(f"WARN {path}: existing header lacks {missing}; these columns are not written. "
                  f"Use a new --out folder to keep them.", flush=True)
        fields = old
    f = open(path, "a", newline="")
    _OPEN.append(f)
    w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
    if new:
        w.writeheader()
    return f, w


def done_keys(path):
    """Points already measured (ok / oom / known limit / crash) -> skipped on rerun, so a killed job can simply be
    resubmitted."""
    if not os.path.exists(path):
        return set()
    with open(path) as f:
        return {(r["layout"], r.get("attn", ""), r["phase"], int(r["ctx"]), int(r["batch"]), r["status"])
                for r in csv.DictReader(f)
                if r["ctx"] and (r["status"] in ("ok", "oom", "skip_oom", "skip_int32") or r["status"].startswith("crash"))}


INT32_KINDS = ("mamba2", "mamba3")


def int32_limit(kinds, cfg, phase, B, L):
    """mamba_ssm's Triton chunked-scan prefill kernels (Mamba-2 through fla, Mamba-3 SISO) fault with an illegal memory
    access once a tensor reaches 2^31 elements, as 32-bit element offsets overflow; the fault kills the CUDA context.
    Such points are recorded as skip_int32. Observed on the H100, 21 Dec: x = (B, L, d_inner) for both (B=8 at 64K,
    d_inner 4096, every level); for Mamba-3 also B*L*nheads*N/2 (design-space variants head_dim 32 and state 256 fault
    at B=8, 32K, the base config at 64K) -- the per-head rotary angles. Mamba-3 MIMO (TileLang) is not affected."""
    if phase != "prefill":
        return False
    d_inner = cfg.ssm_expand * cfg.d_model
    if any(k in INT32_KINDS for k in kinds) and B * L * d_inner >= 2 ** 31:
        return True
    nheads = d_inner // cfg.ssm_head_dim
    return "mamba3" in kinds and B * L * nheads * (cfg.ssm_state // 2) >= 2 ** 31


def fatal(e):
    """A sticky CUDA fault: the context is lost and every later call fails."""
    s = str(e).lower()
    return type(e).__name__ == "AcceleratorError" or any(
        k in s for k in ("illegal memory access", "device-side assert", "unspecified launch failure", "misaligned address"))


def units_for(level, op, cfg, args):
    """Copies needed so a unit's weights are not L2-resident (>= 2x L2), capped at 8."""
    if level == "model":
        return 1
    if args.copies is not None:
        return args.copies
    l2 = getattr(torch.cuda.get_device_properties(0), "L2_cache_size", 40 * MB) or 40 * MB
    probe = build(level, [op], cfg)
    n = max(1, min(8, math.ceil(2 * l2 / param_bytes(probe))))
    del probe
    free()
    return n


def run_layout(level, op, name, kinds, cfg, args, w, kw, done, dev, attn):
    n = len(kinds)
    try:
        model = build(level, kinds, cfg)
    except Exception as e:
        print(f"[{name}/{attn}] build failed: {type(e).__name__}: {e}", flush=True)
        w.writerow(dict(device=dev, level=level, op=op, layout=name, attn=attn, tag=args.tag,
                        status=f"err_build:{type(e).__name__}:{str(e)[:150]}"))
        return
    pb, mpb = param_bytes(model), mixer_param_bytes(model)
    div = n if level != "model" else 1
    oom_from = {}
    for (lay, at, ph, L, B, stt) in done:  # an OOM seen in an earlier run still blocks longer contexts
        if lay == name and at == attn and stt == "oom":
            oom_from[(ph, B)] = min(L, oom_from.get((ph, B), 1 << 62))
    done = {k[:5] for k in done}
    for phase in args.phases:
        for B in (args.batch if phase == "prefill" else args.decode_batch):
            for L in args.ctx:
                if (name, attn, phase, L, B) in done:
                    continue
                row = dict(device=dev, level=level, op=op, layout=name, attn=attn, tag=args.tag, n_units=n,
                           n_attn=sum(k in ATTN for k in kinds), phase=phase, ctx=L, batch=B,
                           param_mb=pb / div / MB, mixer_param_mb=mpb / div / MB,
                           host=socket.gethostname(), time=time.strftime("%Y-%m-%d %H:%M:%S"))
                if L >= oom_from.get((phase, B), 1 << 62):
                    row["status"] = "skip_oom"
                    w.writerow(row)
                    continue
                if int32_limit(kinds, cfg, phase, B, L):
                    row["status"] = "skip_int32"
                    w.writerow(row)
                    print(f"{level:5s} {name:12s} {attn:4s} {phase:7s} L={L:6d} B={B:2d} skip_int32 (B*L*d_inner >= 2^31)",
                          flush=True)
                    continue
                prof = None
                try:
                    with torch.inference_mode():
                        fn = prefill_point if phase == "prefill" else decode_point
                        # keep only (row, kernel table): the third value is the point's closure, which holds its
                        # input and, in decode, its KV cache / states; kept alive it was counted in the next point's
                        # base and peak memory (fix4)
                        res, prof = fn(model, cfg, level, B, L, args)[:2]
                    for k in ("ms", "ms_p10", "ms_p90", "ms_eager", "ms_eager_p10", "ms_eager_p90",
                              "ms_graph", "ms_graph_p10", "ms_graph_p90", "energy_mj"):
                        if k in res:
                            res[k] = res[k] / div
                    kvb, recb = res.pop("kv_b"), res.pop("rec_b")
                    res["kv_mb"], res["rec_mb"] = kvb / div / MB, recb / div / MB
                    res["state_mb"] = res["kv_mb"] + res["rec_mb"]
                    res["input_mb"] = res.pop("input_b") / MB
                    res["base_mb"] = res.pop("base_b") / MB
                    res["peak_mb"] = res.pop("peak_b") / MB
                    res["act_mb"] = res.pop("act_b") / MB      # transient: not divided (units run one after another)
                    res["reserve_mb"] = res.pop("reserve_b") / MB
                    tokens = B * L if phase == "prefill" else B
                    res["tok_s"] = tokens / (res["ms"] / 1e3)  # per unit (op/block level) or whole model
                    if "energy_mj" in res:
                        res["mj_tok"] = res["energy_mj"] / tokens
                        res["idle_w"] = args.idle_w
                    if prof:
                        res["busy_us"] = sum(us for _, _, us in prof) / div
                        res["n_launch"] = sum(c for _, c, _ in prof) / div
                    row.update(res, status="ok")
                except Exception as e:
                    if isinstance(e, torch.cuda.OutOfMemoryError) or "out of memory" in str(e).lower():
                        row["status"] = "oom"
                        oom_from[(phase, B)] = L
                    elif fatal(e):  # record it, keep every row written so far, and stop: the context is gone
                        row["status"] = f"crash:{type(e).__name__}:{str(e)[:150]}"
                        w.writerow(row)
                        for fh in _OPEN:
                            fh.flush()
                        print(f"[{name}/{attn} {phase} L={L} B={B}] {row['status']} -- CUDA context lost, exiting; "
                              f"a rerun skips this point", flush=True)
                        os._exit(3)
                    else:
                        row["status"] = f"err:{type(e).__name__}:{str(e)[:150]}"
                        print(f"[{name}/{attn} {phase} L={L} B={B}] {row['status']}", flush=True)
                free()
                w.writerow(row)
                if prof:
                    for k, calls, us in prof:
                        kw.writerow(dict(device=dev, level=level, op=op, layout=name, attn=attn, tag=args.tag,
                                         phase=phase, ctx=L, batch=B, kernel=k, calls=calls / div, us=us / div))
                print(f"{level:5s} {name:12s} {attn:4s} {phase:7s} L={L:6d} B={B:2d} {row['status'][:8]:8s} "
                      f"{row.get('ms', float('nan')):9.4f} ms/unit  graph={row.get('graph', '-')}", flush=True)
    del model
    free()


def kinds_for(args, cfg, op):
    if args.level == "model":
        return layout(op, args.ratios[0], cfg.n_layers)
    return [op] * (args.copies or 1)


def setup_point(model, cfg, level, phase, B, L):
    if phase == "prefill":
        x = make_input(level, cfg, B, L)
        return lambda: model(x, InferState(L))
    st = InferState(L)
    model(make_input(level, cfg, B, 16), st)
    for kc, vc, _ in st.kv.values():
        kc.normal_()
        vc.normal_()
    x1 = make_input(level, cfg, B, 1)
    return lambda: model(x1, st)


def ncu_point(args, cfg):
    """One config, one call inside NVTX range 'measure' (warm-up outside) -> run under ncu --nvtx-include measure/."""
    level, op, phase = args.level, args.ops[0], args.phases[0]
    L, B = args.ctx[0], args.batch[0]
    cfg = dataclasses.replace(cfg, attn_backend=args.attn[0])
    model = build(level, kinds_for(args, cfg, op), cfg)
    MX.enable_nvtx(model)
    with torch.inference_mode():
        fn = setup_point(model, cfg, level, phase, B, L)
        for _ in range(3):
            fn()
        torch.cuda.synchronize()
        torch.cuda.nvtx.range_push("measure")
        fn()
        torch.cuda.synchronize()
        torch.cuda.nvtx.range_pop()


def trace_points(args, cfg):
    """Nsight Systems mode: for each point, warm up, then 5 eager calls and 5 graph replays, each call inside an
    NVTX range 'pt|<phase>|<ctx>|<batch>|<mode>|<i>' (sub-op ranges nested inside the eager calls)."""
    op = args.ops[0]
    for attn in args.attn:
        c = dataclasses.replace(cfg, attn_backend=attn)
        model = build(args.level, kinds_for(args, c, op), c)
        MX.enable_nvtx(model)
        for phase in args.phases:
            for B in (args.batch if phase == "prefill" else args.decode_batch):
                for L in args.ctx:
                    tagp = f"pt|{op}|{attn}|{phase}|{L}|{B}"
                    try:
                        with torch.inference_mode():
                            fn = setup_point(model, c, args.level, phase, B, L)
                            for _ in range(3):
                                fn()
                            torch.cuda.synchronize()
                            for i in range(5):
                                torch.cuda.nvtx.range_push(f"{tagp}|eager|{i}")
                                fn()
                                torch.cuda.synchronize()
                                torch.cuda.nvtx.range_pop()
                            MX.set_nvtx(False)   # no CPU ranges recorded inside the captured graph
                            try:
                                g = capture(fn)
                                for i in range(5):
                                    torch.cuda.nvtx.range_push(f"{tagp}|graph|{i}")
                                    g.replay()
                                    torch.cuda.synchronize()
                                    torch.cuda.nvtx.range_pop()
                                del g
                            except Exception as e:
                                print(f"{tagp} graph fail {type(e).__name__}: {e}", flush=True)
                            MX.set_nvtx(True)
                        print(f"{tagp} ok", flush=True)
                    except Exception as e:
                        MX.set_nvtx(True)
                        print(f"{tagp} {type(e).__name__}: {str(e)[:200]}", flush=True)
                    free()
        del model
        free()


def iso_cfg(op, cfg):
    """Same-parameter-count control: shrink (or grow) the SwiGLU MLP of op's blocks so that one block has as many
    parameters as a GQA block (MLP = 3 * d_model * d_ff), rounded to a multiple of 128."""
    if op in ATTN:
        return cfg
    pg, po = (param_bytes(build("op", [k], cfg)) for k in ("gqa", op))
    free()
    delta = (po - pg) / 2  # bf16 bytes -> parameters
    d_ff = int(round((cfg.d_ff - delta / (3 * cfg.d_model)) / 128) * 128)
    return dataclasses.replace(cfg, d_ff=d_ff)


def ints(s):
    return [int(v) for v in s.split(",")] if s else []


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--level", choices=["op", "block", "model"], required=True)
    ap.add_argument("--ops", default=",".join(OPS))
    ap.add_argument("--phases", default="prefill,decode")
    ap.add_argument("--ctx", default=",".join(str(128 << i) for i in range(10)))  # 128 .. 65536
    ap.add_argument("--batch", default="1,2,4,8", help="prefill batch sizes")
    ap.add_argument("--decode-batch", default=None, help="decode batch sizes (default: same as --batch)")
    ap.add_argument("--ratios", default="0,1,3,7", help="model level: linear:GQA ratios, 0 = pure")
    ap.add_argument("--attn", default="fa2", help="attention backends to run for layouts with attention: fa2,fa3,fa4")
    ap.add_argument("--copies", type=int, default=None, help="op/block level: override L2-based copy count")
    ap.add_argument("--budget", type=float, default=1.0, help="seconds of timed reps per point")
    ap.add_argument("--window", type=int, default=2048)
    ap.add_argument("--set", action="append", default=[], help="Cfg override key=value (repeatable)")
    ap.add_argument("--tag", default="", help="suffix of output file names (design-space points)")
    ap.add_argument("--no-graph", action="store_true")
    ap.add_argument("--no-profile", action="store_true", help="skip the per-point torch.profiler kernel table")
    ap.add_argument("--ncu", action="store_true")
    ap.add_argument("--trace", action="store_true", help="Nsight Systems mode (see trace_points)")
    ap.add_argument("--iso-params", action="store_true",
                    help="resize the MLP of linear mixers so each block has the parameter count of a GQA block "
                         "(block level, and model level pure layouts only); use a separate --out folder")
    ap.add_argument("--energy", type=float, default=0.0,
                    help="seconds of an extra loop per point for NVML board energy (0 = off; 3 is a good value)")
    ap.add_argument("--out", default="results/a100_main")
    args = ap.parse_args()
    args.ops, args.phases, args.attn = args.ops.split(","), args.phases.split(","), args.attn.split(",")
    args.ctx, args.batch, args.ratios = ints(args.ctx), ints(args.batch), ints(args.ratios)
    args.decode_batch = ints(args.decode_batch) if args.decode_batch else args.batch
    args.profile = not args.no_profile

    cfg = cfg_set(Cfg(window=args.window), args.set)
    if args.ncu:
        return ncu_point(args, cfg)
    if args.trace:
        return trace_points(args, cfg)

    os.makedirs(args.out, exist_ok=True)
    global EN
    args.idle_w = None
    if args.energy > 0:
        torch.cuda.init()
        EN = Energy()
        if EN.ok:
            args.idle_w = EN.idle_w()
            print(f"NVML energy on; idle board power {args.idle_w:.1f} W", flush=True)
    info = env_info()
    info["idle_w"] = args.idle_w
    dev = info["gpu"].replace(" ", "_")
    print(json.dumps(info, indent=1), flush=True)
    if args.iso_params and args.level == "op":
        print("--iso-params changes only the MLP: it has no effect at op level", flush=True)
    for op in args.ops:
        cfg_op = iso_cfg(op, cfg) if args.iso_params else cfg
        if args.iso_params:
            print(f"[iso-params] {op}: d_ff {cfg.d_ff} -> {cfg_op.d_ff}", flush=True)
        path = os.path.join(args.out, f"{args.level}_{op}{args.tag}.csv")
        f, w = open_csv(path, FIELDS)
        kf, kw = open_csv(os.path.join(args.out, f"kernels_{args.level}_{op}{args.tag}.csv"), KFIELDS)
        done = done_keys(path)
        if args.level == "model":
            ratios = [0] if (op in ATTN or args.iso_params) else args.ratios  # hybrids would resize GQA layers too
            jobs = [(op if r == 0 else f"{op}:{r}", layout(op, r, cfg.n_layers)) for r in ratios]
        else:
            jobs = [(op, None)]
        for name, kinds in jobs:
            has_attn = op in ATTN or (kinds is not None and any(k in ATTN for k in kinds))
            for attn in (args.attn if has_attn else ["-"]):
                c = dataclasses.replace(cfg_op, attn_backend=attn if attn != "-" else cfg_op.attn_backend)
                ks = kinds if kinds is not None else [op] * units_for(args.level, op, c, args)
                run_layout(args.level, op, name, ks, c, args, w, kw, done, dev, attn)
                f.flush()
                kf.flush()
        with open(os.path.join(args.out, f"env_{args.level}_{op}{args.tag}.json"), "w") as jf:
            json.dump(dict(info, cfg=vars(cfg_op), args=vars(args), layers=LAYER_NOTES), jf, indent=1, default=str)
        f.close()
        kf.close()


if __name__ == "__main__":
    main()
