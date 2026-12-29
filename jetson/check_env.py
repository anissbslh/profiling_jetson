"""Step 3 of the Jetson guide: what works on this board, checked numerically. Writes results/jetson_capabilities.json.

  python jetson/check_env.py                 # all checks (about 5-15 min, first Triton compilations included)
  python jetson/check_env.py --ops gdn,gqa   # only some mixers

Checks
  1. device, capability, torch arch list, a real matmul (a wrong-architecture wheel fails here, not at import)
  2. Triton compiles and runs a kernel for sm_87
  3. memory bandwidth: device-to-device copy of 512 MiB (reported as read+write GB/s) -> the practical peak
  4. SDPA FlashAttention-2 kernels: GQA prefill (causal) and decode vs an fp32 reference
  5. banded SWA path vs an fp32 reference with an explicit sliding-window mask
  6. rotary: shim (or flash_attn's) vs the closed-form rotate-half reference
  7. every mixer at block level: builds, prefill of L tokens then one decode step == prefill of L+1 tokens (last
     position), relative error <= 2e-2 in bf16; decode-step time (eager). This is the Jetson version of the smoke
     test: chunked prefill kernels and recurrent decode kernels must agree.
"""
import argparse
import json
import os
import sys
import time
import traceback

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import jetson_patch as JP  # noqa: E402

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

REPORT = {}


def section(name):
    def deco(f):
        def g(*a, **k):
            t0 = time.time()
            try:
                r = f(*a, **k)
                REPORT[name] = dict(ok=True, **(r or {}), seconds=round(time.time() - t0, 1))
            except Exception as e:
                REPORT[name] = dict(ok=False, error=f"{type(e).__name__}: {str(e)[:400]}",
                                    seconds=round(time.time() - t0, 1))
                traceback.print_exc()
            print(f"[{'ok ' if REPORT[name]['ok'] else 'FAIL'}] {name}: "
                  f"{ {k: v for k, v in REPORT[name].items() if k != 'ok'} }", flush=True)
        return g
    return deco


def rel(a, b):
    a, b = a.float(), b.float()
    return ((a - b).norm() / b.norm().clamp_min(1e-12)).item()


@section("device")
def device():
    p = torch.cuda.get_device_properties(0)
    a = torch.randn(2048, 2048, device="cuda", dtype=torch.bfloat16)
    torch.cuda.synchronize()
    c = a @ a
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(20):
        c = a @ a
    torch.cuda.synchronize()
    dt = (time.perf_counter() - t0) / 20
    return dict(name=p.name, cc=f"{p.major}.{p.minor}", sms=p.multi_processor_count, mem_gb=round(p.total_memory / 2 ** 30, 2),
                l2_mb=round(getattr(p, "L2_cache_size", 0) / 2 ** 20, 2), torch=torch.__version__, cuda=torch.version.cuda,
                arch_list=torch.cuda.get_arch_list(), bf16_matmul_tflops=round(2 * 2048 ** 3 / dt / 1e12, 2),
                matmul_finite=bool(torch.isfinite(c).all().item()))


@section("triton")
def triton_check():
    import triton
    import triton.language as tl

    @triton.jit
    def add(x, y, o, n, BLOCK: tl.constexpr):
        i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        m = i < n
        tl.store(o + i, tl.load(x + i, mask=m) + tl.load(y + i, mask=m), mask=m)
    x = torch.randn(1 << 20, device="cuda")
    y = torch.randn_like(x)
    o = torch.empty_like(x)
    add[(triton.cdiv(x.numel(), 1024),)](x, y, o, x.numel(), BLOCK=1024)
    torch.cuda.synchronize()
    return dict(version=triton.__version__, max_err=(o - x - y).abs().max().item())


@section("bandwidth")
def bandwidth():
    n = 512 * 2 ** 20
    a = torch.empty(n, dtype=torch.uint8, device="cuda")
    b = torch.empty_like(a)
    for _ in range(3):
        b.copy_(a)
    torch.cuda.synchronize()
    best = 0.0
    for _ in range(10):
        t0 = time.perf_counter()
        b.copy_(a)
        torch.cuda.synchronize()
        best = max(best, 2 * n / (time.perf_counter() - t0) / 1e9)
    return dict(copy_read_plus_write_gbs=round(best, 1),
                note="practical peak; the analysis uses the datasheet peak (MIXSCOPE_PEAK_BW_GBS) unless told otherwise")


def ref_attn(q, k, v, mask):
    """fp32 reference; q (B, H, Sq, D), k/v (B, Hk, Sk, D), mask (Sq, Sk) bool."""
    r = q.shape[1] // k.shape[1]
    k, v = k.repeat_interleave(r, 1).float(), v.repeat_interleave(r, 1).float()
    s = (q.float() @ k.transpose(-1, -2)) / q.shape[-1] ** 0.5
    s = s.masked_fill(~mask, float("-inf"))
    return (s.softmax(-1) @ v)


@section("sdpa_flash")
def sdpa_check():
    B, H, Hk, D, S = 2, 16, 8, 128, 1024
    q = torch.randn(B, S, H, D, device="cuda", dtype=torch.bfloat16)
    k = torch.randn(B, S, Hk, D, device="cuda", dtype=torch.bfloat16)
    v = torch.randn_like(k)
    o = JP.sdpa_func(q, k, v, causal=True)
    m = torch.ones(S, S, dtype=torch.bool, device="cuda").tril()
    e1 = rel(o.transpose(1, 2), ref_attn(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), m))
    q1 = torch.randn(B, 1, H, D, device="cuda", dtype=torch.bfloat16)
    o1 = JP.sdpa_func(q1, k, v, causal=False)
    e2 = rel(o1.transpose(1, 2), ref_attn(q1.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2),
                                           torch.ones(1, S, dtype=torch.bool, device="cuda")))
    assert e1 < 2e-2 and e2 < 2e-2, (e1, e2)
    return dict(prefill_rel_err=round(e1, 5), decode_rel_err=round(e2, 5), mode=JP.SDPA_MODE)


@section("swa_banded")
def banded_check():
    B, H, Hk, D, S, W = 1, 16, 8, 128, 2048, 512
    q = torch.randn(B, S, H, D, device="cuda", dtype=torch.bfloat16)
    k = torch.randn(B, S, Hk, D, device="cuda", dtype=torch.bfloat16)
    v = torch.randn_like(k)
    o = JP.sdpa_func(q, k, v, causal=True, window_size=(W - 1, 0))
    i = torch.arange(S, device="cuda")[:, None]
    j = torch.arange(S, device="cuda")[None, :]
    e = rel(o.transpose(1, 2), ref_attn(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), (j <= i) & (j > i - W)))
    assert e < 2e-2, e
    return dict(rel_err=round(e, 5))


@section("rotary")
def rotary_check():
    from flash_attn.layers.rotary import apply_rotary_emb  # real one or the shim, whichever jetson_patch installed
    from mixers import rope_tables
    x = torch.randn(2, 64, 8, 128, device="cuda", dtype=torch.bfloat16)
    cos, sin = rope_tables(128, 256, 1e6, x.device, x.dtype)
    y = apply_rotary_emb(x, cos, sin, seqlen_offsets=5)
    c, s = cos[5:69].float()[None, :, None], sin[5:69].float()[None, :, None]
    x1, x2 = x[..., :64].float(), x[..., 64:].float()
    ref = torch.cat((x1 * c - x2 * s, x1 * s + x2 * c), -1)
    e = rel(y, ref)
    assert e < 1e-2, e
    return dict(rel_err=round(e, 5), impl=JP.NOTES.get("rotary"))


def mixer_check(op, L):
    import mixers as MX
    cfg = MX.Cfg(attn_backend=os.environ.get("MIXSCOPE_ATTN", "sdpa"))
    torch.manual_seed(0)
    model = MX.build("block", [op], cfg)
    x = MX.make_input("block", cfg, 1, L + 1)
    with torch.inference_mode():
        full = model(x, MX.InferState(L + 1))[:, -1]
        st = MX.InferState(L)
        model(x[:, :L], st)
        step = model(x[:, L:L + 1], st)[:, -1]
        e = rel(step, full)
        # decode-step time, eager, with the cache / state of L tokens
        x1 = x[:, L:L + 1]
        for _ in range(3):
            model(x1, st)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(10):
            model(x1, st)
        torch.cuda.synchronize()
        ms = (time.perf_counter() - t0) / 10 * 1e3
    del model
    torch.cuda.empty_cache()
    return e, ms


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ops", default="gqa,swa,mamba2,mamba3,mamba3_mimo,gdn,kda,gdn2")
    ap.add_argument("--out", default=os.path.join(JP.ROOT, "results", "jetson_capabilities.json"))
    a = ap.parse_args()
    JP.apply(bench_mode=False)
    JP.cap_memory()
    for f in (device, triton_check, bandwidth, sdpa_check, banded_check, rotary_check):
        f()
    import mixers as MX
    for op in a.ops.split(","):
        for L in ((300, 2100) if op == "swa" else (300,)):   # SWA: also beyond its 2048-token window
            name = f"mixer_{op}" + ("" if L == 300 else f"_L{L}")

            @section(name)
            def one(op=op, L=L):
                e, ms = mixer_check(op, L)
                assert e < 2e-2, f"prefill+decode vs prefill disagree: rel err {e:.4f}"
                return dict(rel_err=round(e, 5), decode_ms_eager=round(ms, 3), layer=MX.LAYER_NOTES.get(op, {}).get("cls"))
            one()
    import importlib.metadata as md
    vers = {}
    for dist in ("torch", "triton", "flash-linear-attention", "fla-core", "mamba-ssm", "causal-conv1d", "flash-attn",
                 "transformers", "tilelang", "quack-kernels", "nvidia-cutlass-dsl", "numpy", "pandas"):
        try:
            vers[dist] = md.version(dist)
        except Exception:
            pass
    rep = dict(checks=REPORT, versions=vers, jetson=JP.jetson_info(), time=time.strftime("%Y-%m-%d %H:%M:%S"))
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    json.dump(rep, open(a.out, "w"), indent=1, default=str)
    ok_ops = [k[6:] for k, v in REPORT.items() if k.startswith("mixer_") and v["ok"] and "_L" not in k]
    print("\nmixers that work here:", ",".join(ok_ops))
    print("failed:", [k for k, v in REPORT.items() if not v["ok"]])
    with open(os.path.join(os.path.dirname(a.out), "jetson_ops.txt"), "w") as f:
        f.write(",".join(ok_ops) + "\n")
    print(f"report -> {a.out}; working mixers -> results/jetson_ops.txt (read by the run scripts)")


if __name__ == "__main__":
    main()
