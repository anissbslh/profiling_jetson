"""MixScope v2 -- measure released checkpoints (TTFT, TPOT, peak memory). Real weights, random input ids.

Modes:
  eager         HF generate() with its default (dynamic) cache: every step launched from Python.
  static_graph  HF generate() with cache_implementation="static": transformers compiles the decode step with
                torch.compile(mode="reduce-overhead") = CUDA graphs. Prefill stays eager. Models whose cache cannot
                be static (most hybrids) are recorded as unsupported.
HF generate(): a logits processor timestamps every token -> TTFT = first token, TPOT = median gap.
Models with their own decoding loop (Nemotron-Flash: generate_with_cache) -> TTFT = T(1 token),
TPOT = (T(N) - T(1)) / (N - 1).

Run ONE model, ONE impl, ONE mode per process (the Slurm script loops): a kernel crash poisons the CUDA context,
so the process records it and exits; finished points are skipped on rerun.

  python validate.py --models Qwen/Qwen3-1.7B --impl flash_attention_2 --mode eager --out results/a100_val
"""
import argparse
import csv
import gc
import json
import os
import socket
import statistics
import time

import torch

FIELDS = ["model", "impl", "impl_used", "mode", "compiled", "phase", "ctx", "batch", "status", "ttft_ms", "tpot_ms",
          "tpot_p10", "tpot_p90", "decode_tok_s", "prefill_tok_s", "param_mb", "peak_mb", "host", "time"]


class Stamp:
    """Logits processor: synchronized timestamp each time a token is produced."""

    def __init__(self):
        self.t = []

    def __call__(self, input_ids, scores):
        torch.cuda.synchronize()
        self.t.append(time.perf_counter())
        return scores


def fatal(e):
    s = str(e).lower()
    return type(e).__name__ == "AcceleratorError" or any(
        k in s for k in ("illegal memory access", "device-side assert", "unspecified launch failure", "misaligned address"))


def load(name, impl):
    import transformers as tf
    tf.logging.set_verbosity_error()
    order = [impl] + [i for i in ("sdpa", None) if i != impl]
    # transformers' own implementation first, the repository's code only as a fallback (fix5): with transformers 5.x
    # Phi-4-mini's repo code fails to import and Nemotron-Nano-9B-v2's repo code ignores its cache in generate()
    # (every new token re-runs the whole context); for models without repo code both are the same
    tries = [("AutoModelForCausalLM", i, False) for i in order]
    tries += [(c, None, False) for c in ("AutoModelForImageTextToText", "AutoModelForMultimodalLM")]
    tries += [("AutoModelForCausalLM", i, True) for i in order]
    errors = []
    for cls_name, i, remote in tries:
        cls = getattr(tf, cls_name, None)
        if cls is None:
            continue
        kw = {"trust_remote_code": remote, "dtype": torch.bfloat16}
        if i:
            kw["attn_implementation"] = i
        try:
            m = cls.from_pretrained(name, **kw)
            print(f"[{name}] loaded {type(m).__module__}.{type(m).__name__} ({'repository code' if remote else 'transformers'})",
                  flush=True)
            return m.to("cuda", torch.bfloat16).eval(), i or "default"
        except Exception as e:  # keep every reason, the first one is usually the real one
            errors.append(f"{cls_name}/{i}/remote={remote}: {type(e).__name__}: {str(e)[:300]}")
    raise RuntimeError(" || ".join(errors))


def hf_generate(model, ids, n, static):
    from transformers import LogitsProcessorList
    stamp = Stamp()
    kw = dict(cache_implementation="static") if static else {}
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    model.generate(input_ids=ids, attention_mask=torch.ones_like(ids), max_new_tokens=n, min_new_tokens=n,
                   do_sample=False, logits_processor=LogitsProcessorList([stamp]), pad_token_id=0, **kw)
    torch.cuda.synchronize()
    return (stamp.t[0] - t0) * 1e3, [(b - a) * 1e3 for a, b in zip(stamp.t[:-1], stamp.t[1:])]


def custom_generate(model, ids, n, static):
    """Own decoding loop: time 1 token and n tokens, decode time per token from the difference."""
    def total(k):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        out = model.generate_with_cache(input_ids=ids, max_new_tokens=k, temperature=0, eos_token_id=-1)
        torch.cuda.synchronize()
        return (time.perf_counter() - t0) * 1e3, out.shape[1] - ids.shape[1]
    t1, g1 = total(1)
    tn, gn = total(n)
    return t1, [(tn - t1) / max(gn - g1, 1)]


def _busy_ms(prof):
    """Union of GPU activity (kernels, memcpy, memset) recorded by the profiler, in ms."""
    from torch.autograd import DeviceType
    iv = sorted((e.time_range.start, e.time_range.end) for e in prof.events()
                if e.device_type == DeviceType.CUDA and e.time_range.end > e.time_range.start)
    tot, cs, ce = 0.0, None, None
    for a, b in iv:
        if ce is None or a > ce:
            if ce is not None:
                tot += ce - cs
            cs, ce = a, b
        else:
            ce = max(ce, b)
    if ce is not None:
        tot += ce - cs
    return tot / 1e3


def gpu_busy_generate(model, ids, n, static):
    """GPU-busy time (CUPTI) of generate() with the default cache: first token = busy(1); per decode token =
    (busy(n) - busy(1)) / (n - 1). Launch gaps and host work are excluded, which is the time a CUDA graph of the
    same kernels approaches. The model and its kernels are those of eager mode."""
    from torch.profiler import ProfilerActivity, profile
    from transformers import LogitsProcessorList

    def busy(k):
        torch.cuda.synchronize()
        with profile(activities=[ProfilerActivity.CUDA]) as p:
            model.generate(input_ids=ids, attention_mask=torch.ones_like(ids), max_new_tokens=k, min_new_tokens=k,
                           do_sample=False, logits_processor=LogitsProcessorList([]), pad_token_id=0)
            torch.cuda.synchronize()
        return _busy_ms(p)
    b1, bn = busy(1), busy(n)
    return b1, [(bn - b1) / (n - 1)]


def done_points(path, name, impl, mode):
    if not os.path.exists(path):
        return set()
    with open(path) as f:
        return {(int(r["ctx"]), int(r["batch"])) for r in csv.DictReader(f)
                if r["model"] == name and r["impl"] == impl and r["mode"] == mode and r["ctx"]
                and (r["status"] in ("ok", "oom", "skip_oom", "unsupported") or r["status"].startswith("crash"))}


def default_models():
    p = os.path.expandvars("$WORK/mixscope2/env/hf_models.json")
    if os.path.exists(p):
        return [k for k, v in json.load(open(p)).items() if v.get("status") == "downloaded"]
    return ["Qwen/Qwen3-1.7B"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default=None)
    ap.add_argument("--impl", default="flash_attention_2", help="flash_attention_2 | flash_attention_3 | sdpa")
    ap.add_argument("--mode", default="eager", choices=["eager", "static_graph", "gpu_busy"])
    ap.add_argument("--ctx", default=",".join(str(128 << i) for i in range(10)))
    ap.add_argument("--batch", default="1,2,4,8")
    ap.add_argument("--new-tokens", type=int, default=64)
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    ctxs, batches = [int(v) for v in args.ctx.split(",")], [int(v) for v in args.batch.split(",")]
    models = args.models.split(",") if args.models else default_models()
    static = args.mode == "static_graph"
    os.makedirs(args.out, exist_ok=True)
    path = os.path.join(args.out, "validate.csv")
    new = not os.path.exists(path)
    f = open(path, "a", newline="")
    w = csv.DictWriter(f, fieldnames=FIELDS, extrasaction="ignore")
    if new:
        w.writeheader()

    for name in models:
        todo = [(B, L) for B in batches for L in ctxs if (L, B) not in done_points(path, name, args.impl, args.mode)]
        if not todo:
            continue
        try:
            model, impl_used = load(name, args.impl)
        except Exception as e:
            print(f"[{name}] load failed:\n  " + str(e).replace(" || ", "\n  "), flush=True)
            w.writerow(dict(model=name, impl=args.impl, mode=args.mode, status=f"err_load:{str(e)[:400]}"))
            f.flush()
            continue
        custom = hasattr(model, "generate_with_cache")
        timer = custom_generate if custom else hf_generate
        if args.mode == "gpu_busy" and not custom:
            timer = gpu_busy_generate
        if (static or args.mode == "gpu_busy") and custom:
            for B, L in todo:
                w.writerow(dict(model=name, impl=args.impl, impl_used=impl_used, mode=args.mode, phase="e2e", ctx=L,
                                batch=B, status="unsupported", host=socket.gethostname()))
            f.flush()
            del model
            continue
        import transformers
        with open(os.path.join(args.out, f"config_{name.replace('/', '__')}.json"), "w") as cf:
            json.dump(dict(model.config.to_dict(), _transformers=transformers.__version__, _impl=impl_used,
                           _custom=custom, _torch=torch.__version__), cf, indent=1, default=str)
        cfg = model.config.to_dict()
        vocab = cfg.get("vocab_size") or cfg.get("text_config", {}).get("vocab_size", 32000)
        pmb = sum(p.numel() * p.element_size() for p in model.parameters()) / 2 ** 20
        oom_at = {}
        for B, L in todo:
            row = dict(model=name, impl=args.impl, impl_used=impl_used, mode=args.mode, phase="e2e", ctx=L, batch=B,
                       param_mb=pmb, host=socket.gethostname(), time=time.strftime("%Y-%m-%d %H:%M:%S"))
            if L >= oom_at.get(B, 1 << 62):
                row["status"] = "skip_oom"
                w.writerow(row)
                continue
            try:
                ids = torch.randint(100, vocab - 100, (B, L), device="cuda")
                with torch.inference_mode():
                    timer(model, ids, 4, static)  # warm-up (static: compiles the decode step for this shape)
                    gc.collect()
                    torch.cuda.reset_peak_memory_stats()
                    ttft, tpot = [], []
                    for _ in range(args.reps):
                        a, g = timer(model, ids, args.new_tokens, static)
                        ttft.append(a)
                        tpot += g
                tpot.sort()
                row.update(status="ok", ttft_ms=statistics.median(ttft), tpot_ms=statistics.median(tpot),
                           tpot_p10=tpot[int(0.1 * len(tpot))], tpot_p90=tpot[int(0.9 * len(tpot))],
                           peak_mb=torch.cuda.max_memory_allocated() / 2 ** 20,
                           compiled=bool(getattr(model, "_compiled_call", None)) if static else False)
                row["decode_tok_s"] = B / (row["tpot_ms"] / 1e3)
                row["prefill_tok_s"] = B * L / (row["ttft_ms"] / 1e3)
            except Exception as e:
                if fatal(e):
                    row["status"] = f"crash:{type(e).__name__}:{str(e)[:150]}"
                    w.writerow(row)
                    f.flush()
                    print(f"{name} L={L} B={B} CRASH (CUDA context lost, exiting): {e}", flush=True)
                    os._exit(3)
                oom = isinstance(e, torch.cuda.OutOfMemoryError) or "out of memory" in str(e).lower()
                if oom:
                    row["status"] = "oom"
                    oom_at[B] = L
                elif static and any(k in str(e).lower() for k in ("static", "cache_implementation", "compile")):
                    row["status"] = "unsupported"
                else:
                    row["status"] = f"err:{type(e).__name__}:{str(e)[:150]}"
            try:  # an asynchronous kernel fault can surface here instead
                gc.collect()
                torch.cuda.empty_cache()
            except Exception as e:
                row["status"] = f"crash:{type(e).__name__}:{str(e)[:150]}"
                w.writerow(row)
                f.flush()
                print(f"{name} L={L} B={B} CRASH (CUDA context lost, exiting): {e}", flush=True)
                os._exit(3)
            w.writerow(row)
            f.flush()
            print(f"{name:34s} {args.impl[:18]:18s} {args.mode:12s} L={L:6d} B={B} {row['status'][:40]:8s} "
                  f"ttft={row.get('ttft_ms', float('nan')):9.2f} tpot={row.get('tpot_ms', float('nan')):8.3f} ms",
                  flush=True)
            if row["status"] == "unsupported":
                break
        del model
        gc.collect()
        torch.cuda.empty_cache()
    f.close()


if __name__ == "__main__":
    main()
