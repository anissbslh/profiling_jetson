"""Parse Nsight Systems SQLite exports of `bench.py --trace` runs.

For every measured call (NVTX range 'pt|op|attn|phase|ctx|batch|mode|i'):
  wall_us      duration of the call range on the CPU thread (launch to synchronize)
  busy_us      union of GPU activity (kernels + memcpy + memset) inside the call window
  gap_us       wall - busy: launch gaps, CPU work, synchronization
  kernel_us / memcpy_us / memset_us   summed durations; n_kernel, n_memop
and, for eager calls, GPU time per sub-operation: each kernel/memory op is attributed to the innermost NVTX range
open on the launching thread when its runtime API call was made (correlationId), e.g. qkv_proj, attn_core,
q_conv1d, o_proj, mlp; time under 'mixer' outside any child range = recurrence core + glue kernels ('core').
Only ranges in the domain of the 'pt|' ranges count (cuBLAS tracing adds its own domain).

  python nsys_parse.py results/h100_nsys/*.sqlite --out results/h100_nsys/
"""
import argparse
import bisect
import os
import sqlite3

import pandas as pd

PUSHPOP = 59  # NVTX_EVENTS.eventType for push/pop ranges


def _q(con, sql):
    try:
        return pd.read_sql(sql, con)
    except Exception:
        return pd.DataFrame()


def load(db):
    con = sqlite3.connect(db)
    S = dict(con.execute("select id, value from StringIds").fetchall())
    k = _q(con, "select start, end, correlationId, shortName, demangledName from CUPTI_ACTIVITY_KIND_KERNEL")
    if len(k):
        k["name"] = k.shortName.map(S)
        k["kind"] = "kernel"
    mc = _q(con, "select start, end, correlationId, copyKind, bytes from CUPTI_ACTIVITY_KIND_MEMCPY")
    if len(mc):
        mc["name"] = "memcpy_kind" + mc.copyKind.astype(str)
        mc["kind"] = "memcpy"
    ms = _q(con, "select start, end, correlationId, bytes from CUPTI_ACTIVITY_KIND_MEMSET")
    if len(ms):
        ms["name"] = "memset"
        ms["kind"] = "memset"
    gpu = pd.concat([d for d in (k, mc, ms) if len(d)], ignore_index=True)[
        ["start", "end", "correlationId", "name", "kind"] + (["bytes"] if "bytes" in mc or "bytes" in ms else [])]
    rt = _q(con, "select start, end, correlationId, globalTid from CUPTI_ACTIVITY_KIND_RUNTIME")
    nv = _q(con, f"select start, end, text, textId, globalTid, domainId from NVTX_EVENTS where eventType = {PUSHPOP}")
    if not len(nv):  # older exports without domainId
        nv = _q(con, f"select start, end, text, textId, globalTid from NVTX_EVENTS where eventType = {PUSHPOP}")
    if len(nv):
        nv["text"] = nv.text.fillna(nv.textId.map(S))
        if "domainId" not in nv:
            nv["domainId"] = 0
    con.close()
    gpu = gpu.merge(rt.rename(columns={"start": "launch", "end": "launch_end"}), on="correlationId", how="left")
    return gpu, nv


def union_us(iv):
    """Total length (us) of the union of [start, end) intervals in ns."""
    tot, cur_s, cur_e = 0, None, None
    for s, e in sorted(iv):
        if cur_e is None or s > cur_e:
            if cur_e is not None:
                tot += cur_e - cur_s
            cur_s, cur_e = s, e
        else:
            cur_e = max(cur_e, e)
    if cur_e is not None:
        tot += cur_e - cur_s
    return tot / 1e3


def innermost(ranges, t):
    """ranges: list of (start, end, text) sorted by start; innermost range containing t (or None)."""
    best = None
    i = bisect.bisect_right([r[0] for r in ranges], t)
    for s, e, txt in ranges[:i]:
        if s <= t <= e and (best is None or (e - s) < (best[1] - best[0])):
            best = (s, e, txt)
    return best[2] if best else None


def parse(db):
    gpu, nv = load(db)
    calls, subops = [], []
    pts = nv[nv.text.str.startswith("pt|", na=False)]
    for _, p in pts.iterrows():
        _, op, attn, phase, ctx, batch, mode, i = p.text.split("|")
        meta = dict(op=op, attn=attn, phase=phase, ctx=int(ctx), batch=int(batch), mode=mode, rep=int(i),
                    file=os.path.basename(db))
        # GPU work launched by this thread inside the call range
        g = gpu[(gpu.globalTid == p.globalTid) & (gpu.launch >= p.start) & (gpu.launch <= p.end)]
        if mode == "graph" and len(g):  # graph kernels share the cudaGraphLaunch correlation id
            pass
        busy = union_us(list(zip(g.start, g.end)))
        row = dict(meta, wall_us=(p.end - p.start) / 1e3, busy_us=busy, gap_us=(p.end - p.start) / 1e3 - busy,
                   kernel_us=(g[g.kind == "kernel"].end - g[g.kind == "kernel"].start).sum() / 1e3,
                   memcpy_us=(g[g.kind == "memcpy"].end - g[g.kind == "memcpy"].start).sum() / 1e3,
                   memset_us=(g[g.kind == "memset"].end - g[g.kind == "memset"].start).sum() / 1e3,
                   n_kernel=int((g.kind == "kernel").sum()), n_memop=int((g.kind != "kernel").sum()),
                   gpu_span_us=(g.end.max() - g.start.min()) / 1e3 if len(g) else 0.0)
        calls.append(row)
        if mode != "eager" or not len(g):
            continue
        # only our own ranges (the domain of the 'pt|' ranges): `-t cublas` adds cuBLAS-domain ranges around every
        # GEMM, which would otherwise be the innermost range of each projection kernel
        inner = nv[(nv.globalTid == p.globalTid) & (nv.start >= p.start) & (nv.end <= p.end) & (nv.text != p.text)
                   & (nv.domainId == p.domainId)]
        ranges = sorted(zip(inner.start, inner.end, inner.text))
        for _, kr in g.iterrows():
            sub = innermost(ranges, kr.launch) or "(none)"
            subops.append(dict(meta, subop=sub, kind=kr.kind, name=kr["name"], us=(kr.end - kr.start) / 1e3))
    return pd.DataFrame(calls), pd.DataFrame(subops)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dbs", nargs="+")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    C, K = [], []
    for db in a.dbs:
        c, k = parse(db)
        C.append(c)
        K.append(k)
        print(f"{db}: {len(c)} calls, {len(k)} attributed GPU ops", flush=True)
    os.makedirs(a.out, exist_ok=True)
    calls = pd.concat(C, ignore_index=True)
    sub = pd.concat(K, ignore_index=True)
    calls.to_csv(os.path.join(a.out, "nsys_calls.csv"), index=False)
    sub.to_csv(os.path.join(a.out, "nsys_kernels_by_subop.csv"), index=False)
    if len(sub):
        g = sub.groupby(["op", "attn", "phase", "ctx", "batch", "subop", "kind"], as_index=False).us.sum()
        n = sub.groupby(["op", "attn", "phase", "ctx", "batch"]).rep.nunique().rename("reps").reset_index()
        g = g.merge(n, on=["op", "attn", "phase", "ctx", "batch"])
        g["us_per_call"] = g.us / g.reps
        g.to_csv(os.path.join(a.out, "nsys_subop_summary.csv"), index=False)


if __name__ == "__main__":
    main()
