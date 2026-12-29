"""Where the time of one block goes: weights, activations, KV cache, recurrent state, and time not explained by data
movement -- per kernel and per step. Same method as TIME_BREAKDOWN.md (H100 / A100), for any device.

  python analysis/time_breakdown.py --main results/jetson_main --ncu results/jetson_ncu --bw-gbs 102.4 \
      --label "Orin Nano Super" --out results/jetson_breakdown

Inputs (all from the v2 harness at block level):
  --main  block_<op>.csv (step times, sizes) and kernels_block_<op>.csv (PyTorch-profiler kernel table, normal clock)
  --ncu   ncu_<op>_<attn>_<phase>_<ctx>_<batch>.csv (Nsight Compute raw page, empty L2 before each kernel)
Method
  bytes   reads  R = dram__bytes_read.sum; where the device has no DRAM counter (Jetson), the bytes that missed L2:
                 32 x lts__t_sectors_srcunit_tex_op_read_lookup_miss.sum
          writes W = 32 x (lts__t_sectors_srcunit_tex_op_{write,red,atom}.sum)   (DRAM writes are undercounted:
                 dirty lines can stay in L2 after a kernel)
  weights batch-independent bytes of each (NVTX range, kernel role): (8 R(batch 1) - R(batch 8)) / 7, median over
          contexts, split over that unit's kernels by their share of R
  decode  KV read  = attention kernel reads up to B * L_eff * 4096 B per layer (SWA: L_eff = min(L, 2048));
          KV write = attention kernel writes up to B * 4096 B, or the writes of kernels in NVTX range 'kv_write'
          state    = recurrence kernels read and write up to B * (state per sequence - conv state); conv kernels
                     read and write up to their share of B * conv state
  prefill KV write = writes of 'kv_write' kernels; state = all bytes of recurrence kernels except weights
  activations = what is left (clipped at 0)
  time    each kernel's time at normal clock = profiler time of its kernel name x (its ncu duration share among the
          kernels of that name); category time = bytes / peak bandwidth; if a kernel's ideal time exceeds its measured
          time, its categories are scaled down to its measured time ("clipped")
  step    CUDA-graph step time; 'not explained' = step - all ideal data-movement time
Outputs: time_breakdown_kernels.csv, time_breakdown_steps.csv, td_decode.png, td_prefill.png, td_kernels.png, and the
checks printed (weights found / parameter bytes, KV and state found / exact sizes, sum of kernel times / step time).
"""
import argparse
import glob
import os
import re
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
for p in (HERE, os.path.join(os.path.dirname(HERE), "harness", "analysis")):
    if p not in sys.path:
        sys.path.insert(0, p)
from ncu_parse import parse, read_raw  # noqa: E402  (harness/analysis/ncu_parse.py)

KVTOK = 2 * 8 * 128 * 2                    # bytes per token per layer: K and V, 8 KV heads x 128, bf16
CONV = {"gdn": 3 * 2048 * 4 * 2, "kda": 3 * 2048 * 4 * 2, "gdn2": 3 * 2048 * 4 * 2, "mamba2": 4352 * 4 * 2}
NCONV = {"gdn": 3, "kda": 3, "gdn2": 3, "mamba2": 1}
EXTRA = {"l2w_sec": "lts__t_sectors_srcunit_tex_op_write.sum", "l2red_sec": "lts__t_sectors_srcunit_tex_op_red.sum",
         "l2atom_sec": "lts__t_sectors_srcunit_tex_op_atom.sum", "l2r_sec": "lts__t_sectors_srcunit_tex_op_read.sum",
         "l2rmiss_sec": "lts__t_sectors_srcunit_tex_op_read_lookup_miss.sum"}
CATS = ["wt_r", "act_r", "act_w", "kv_r", "kv_w", "st_r", "st_w"]
KEY = ["op", "attn", "phase", "ctx", "batch"]
ALL = ["gqa", "swa", "mamba2", "mamba3", "mamba3_mimo", "gdn", "kda", "gdn2"]
NAME = dict(gqa="GQA", swa="SWA-2K", mamba2="Mamba-2", mamba3="Mamba-3", mamba3_mimo="Mamba-3 MIMO", gdn="GDN",
            kda="KDA", gdn2="GDN-2")


def role(n, path):
    s = n.lower()
    if "attn_core" in path:
        return "attention"
    if "conv1d" in s:
        return "conv"
    if "splitkreduce" in s:
        return "matmul_reduce"
    if "nvjet" in s or "gemm" in s or "gemv" in s:
        return "matmul"
    if any(k in s for k in ("fused_recurrent", "selective_scan_update", "mamba3", "chunk", "_bmm_", "state_passing",
                            "kda_", "gdn", "delta", "wy_", "solve_tril", "segsum", "angle_dt", "mimo")):
        return "recurrence"
    if "norm" in s:
        return "norm"
    if "copy" in s or "memcpy" in s:
        return "copy"
    return "elementwise"


def base_name(n):
    return re.sub(r"^void\s+", "", str(n)).split("<")[0].split("(")[0].split("::")[-1].strip()


def load_ncu(d):
    fr = []
    for p in sorted(glob.glob(os.path.join(d, "ncu_*.csv"))):
        if os.path.getsize(p) <= 5:
            continue
        try:
            body, _ = read_raw(p)
            out = parse(p)
        except Exception as e:
            print("skip", os.path.basename(p), type(e).__name__, str(e)[:80])
            continue
        col = next((c for c in body.columns if isinstance(c, str) and c.startswith("thread Domain:Push/Pop_Range")), None)
        paths = [re.findall(r"<default domain>:([^:]+):", str(v)) for v in body[col]] if col else [[]] * len(body)
        out["nvtx"] = ["/".join(q[1:]) if q and q[0] == "measure" else "/".join(q) for q in paths]
        for k, c in EXTRA.items():
            out[k] = (pd.to_numeric(body[c].astype(str).str.replace(",", ""), errors="coerce").values
                      if c in body.columns else np.nan)
        fr.append(out)
    if not fr:
        raise SystemExit(f"no ncu_*.csv in {d}")
    K = pd.concat(fr, ignore_index=True)
    K["attn"] = K.attn.replace({"na": "-"})
    for c in ("batch", "ctx", "id"):
        K[c] = K[c].astype(int)
    dram = K.dram_read_b
    K["R_source"] = np.where(dram.notna(), "dram__bytes_read", "L2 read misses x 32")
    K["R"] = dram.fillna(32 * K.l2rmiss_sec)
    K["W"] = 32 * (K.l2w_sec.fillna(0) + K.l2red_sec.fillna(0) + K.l2atom_sec.fillna(0))
    K["role"] = [role(n, p) for n, p in zip(K.kernel, K.nvtx)]
    K["base"] = [base_name(n) for n in K.kernel]
    return K


def load_main(d):
    BL, PT = [], []
    for p in glob.glob(os.path.join(d, "block_*.csv")):
        if os.path.getsize(p) > 5:
            BL.append(pd.read_csv(p))
    for p in glob.glob(os.path.join(d, "kernels_block_*.csv")):
        if os.path.getsize(p) > 5:
            PT.append(pd.read_csv(p))
    BL = pd.concat(BL, ignore_index=True)
    BL = BL[BL.status == "ok"].copy()
    BL["attn"] = BL.attn.fillna("-")
    if "tag" in BL:
        BL = BL[BL.tag.isna() | BL.tag.astype(str).isin(["", "nan", "None", "<NA>"])]
    PT = pd.concat(PT, ignore_index=True)
    PT["attn"] = PT.attn.fillna("-")
    if "tag" in PT:
        PT = PT[PT.tag.isna() | PT.tag.astype(str).isin(["", "nan", "None", "<NA>"])]
    PT["base"] = [base_name(n) for n in PT.kernel]
    return BL, PT


def attribute(K, BL):
    # weights: batch-independent bytes per (nvtx range, role)
    K["unit"] = K.nvtx + "|" + K.role
    U = K.groupby(KEY + ["unit"], as_index=False).R.sum()
    Uw = U.pivot_table(index=["op", "attn", "phase", "ctx", "unit"], columns="batch", values="R").reset_index()
    if 1 not in Uw or 8 not in Uw:
        raise SystemExit("weights need ncu points at batch 1 and batch 8 for the same contexts")
    Uw["w"] = ((8 * Uw[1] - Uw[8]) / 7).clip(lower=0)
    Uw["w"] = np.minimum(Uw.w, Uw[1].fillna(np.inf))
    W8 = Uw.groupby(["op", "attn", "phase", "unit"]).w.median().rename("w_unit").reset_index()
    K = K.merge(W8, on=["op", "attn", "phase", "unit"], how="left")
    K["w_unit"] = K.w_unit.fillna(0)
    K["R_unit"] = K.groupby(KEY + ["unit"]).R.transform("sum")
    K["wt_r"] = np.minimum(np.where(K.R_unit > 0, K.w_unit * K.R / K.R_unit, 0), K.R)
    rec_seq = BL[BL.phase == "decode"].assign(s=lambda d: d.rec_mb * 2 ** 20 / d.batch).groupby("op").s.median()

    def dec(r):
        B, L, op = r.batch, r.ctx, r.op
        leff = min(L, 2048) if op == "swa" else L
        rest_r, rest_w = max(r.R - r.wt_r, 0), r.W
        kv_r = kv_w = st_r = st_w = 0.0
        decode = r.phase == "decode"
        if r.role == "attention" and decode:
            kv_r, kv_w = min(rest_r, B * leff * KVTOK), min(rest_w, B * KVTOK)
        elif "kv_write" in r.nvtx and decode:      # unfused decode path (sdpa / fa4): separate cache-write kernel
            kv_w = rest_w
        if op in CONV and r.role == "conv":        # both phases: the conv kernel reads / writes its conv state
            cs = B * CONV[op] / NCONV[op]
            st_r, st_w = min(rest_r, cs), min(rest_w, cs)
        if r.role == "recurrence" and op not in ("gqa", "swa") and decode:
            srec = rec_seq.get(op, np.nan) - CONV.get(op, 0)
            st_r, st_w = min(rest_r, B * srec), min(rest_w, B * srec)
        return pd.Series(dict(kv_r=kv_r, kv_w=kv_w, st_r=st_r, st_w=st_w))

    K = pd.concat([K, K.apply(dec, axis=1)], axis=1)
    pre = K.phase == "prefill"
    m = pre & K.nvtx.str.contains("kv_write")
    K.loc[m, "kv_w"] = K.loc[m, "W"]
    m = pre & (K.role == "recurrence")
    K.loc[m, "st_r"] = (K.loc[m, "R"] - K.loc[m, "wt_r"]).clip(lower=0)
    K.loc[m, "st_w"] = K.loc[m, "W"]
    K["act_r"] = (K.R - K.wt_r - K.kv_r - K.st_r).clip(lower=0)
    K["act_w"] = (K.W - K.kv_w - K.st_w).clip(lower=0)
    return K


def timing(K, PT, BL, bw):
    PTp = PT[PT.phase.isin(["decode", "prefill"])].groupby(KEY + ["base"], as_index=False).us.sum()
    K["dsum"] = K.groupby(KEY + ["base"]).dur_us.transform("sum")
    K = K.merge(PTp.rename(columns={"us": "us_name"}), on=KEY + ["base"], how="left")
    K["t_us"] = K.us_name * K.dur_us / K.dsum
    ok = K.dropna(subset=["t_us"])
    clk = (ok.groupby(KEY).t_us.sum() / ok.groupby(KEY).dur_us.sum()).rename("clk").reset_index()
    K = K.merge(clk, on=KEY, how="left")
    K["matched"] = K.t_us.notna()
    K["t_us"] = K.t_us.fillna(K.dur_us * K.clk)
    print(f"kernels matched to the profiler by name: {100 * K.matched.mean():.1f} %")
    K["tau"] = (K.R + K.W) / bw * 1e6
    K["clipped"] = K.tau > K.t_us
    sc = np.where(K.clipped, K.t_us / K.tau, 1.0)
    for c in CATS:
        K["t_" + c] = K[c] / bw * 1e6 * sc
    K["nonmem"] = (K.t_us - K[["t_" + c for c in CATS]].sum(axis=1)).clip(lower=0)
    print(f"kernels whose ideal memory time exceeds their measured time: {int(K.clipped.sum())} of {len(K)} "
          f"({100 * K[K.clipped].t_us.sum() / K.t_us.sum():.2f} % of kernel time)")

    MO = PT[PT.kernel.str.contains("Memcpy|Memset", na=False)].groupby(KEY).us.sum().rename("memops_us")
    agg = {"kern_us": ("t_us", "sum"), "nonmem": ("nonmem", "sum"), "n_kern": ("id", "size"), "R": ("R", "sum"),
           "W": ("W", "sum"), "wt": ("wt_r", "sum"), "kv_r": ("kv_r", "sum"), "st_r": ("st_r", "sum"), "st_w": ("st_w", "sum")}
    agg.update({"t_" + c: ("t_" + c, "sum") for c in CATS})
    S = K.groupby(KEY).agg(**agg).join(MO).reset_index()
    S["memops_us"] = S.memops_us.fillna(0)
    S = S.merge(BL[KEY + ["ms", "ms_graph", "param_mb", "rec_mb"]].drop_duplicates(KEY, keep="last"), on=KEY, how="left")
    S["step_us"] = 1000 * S.ms_graph.fillna(S.ms)
    S["gap_us"] = S.step_us - S.kern_us - S.memops_us
    S["mem_us"] = S[["t_" + c for c in CATS]].sum(axis=1)
    S["mem_share"] = S.mem_us / S.step_us
    S["other_us"] = (S.step_us - S.mem_us).clip(lower=0)
    S["act"], S["kv"], S["st"] = S.t_act_r + S.t_act_w, S.t_kv_r + S.t_kv_w, S.t_st_r + S.t_st_w
    return K, S


def checks(S):
    q = lambda s: s.describe()[["min", "50%", "max"]].round(3).to_dict() if len(s.dropna()) else "no points"
    d = S[S.phase == "decode"]
    print("weights found / block parameter bytes (decode):", q(d.wt / (d.param_mb * 2 ** 20)))
    a = d[d.op.isin(["gqa", "swa"])]
    leff = np.where(a.op == "swa", np.minimum(a.ctx, 2048), a.ctx)
    print("KV read found / exact KV size (decode):", q(a.kv_r / (a.batch * leff * KVTOK)))
    lin = d[~d.op.isin(["gqa", "swa"])]
    print("state read / exact state size (decode):", q(lin.st_r / (lin.rec_mb * 2 ** 20)),
          "| write:", q(lin.st_w / (lin.rec_mb * 2 ** 20)))
    print("sum of kernel times / CUDA-graph step time:")
    print((S.kern_us / S.step_us).groupby(S.phase).describe()[["min", "50%", "max"]].round(3).to_string())

def figures(K, S, attn, label, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcdefaults()
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 12, "axes.titlesize": 13, "legend.fontsize": 10.5,
                         "savefig.dpi": 170, "axes.axisbelow": True})
    pick = lambda d: d[d.attn.isin(["-", attn])]
    SEG = [("t_wt_r", "Weights (read)", "dimgray", None), ("act", "Activations (read + write)", "tab:cyan", None),
           ("kv", "KV cache (read + write)", "tab:red", None), ("st", "State (read + write)", "tab:orange", None),
           ("other_us", "Time not explained by data movement", "white", "///")]
    SEGP = [SEG[0], SEG[1], ("kv", "KV cache (write)", "tab:red", None),
            ("st", "Recurrence state and chunk intermediates", "tab:orange", None), SEG[4]]

    def stack(ax, d, unit=1.0, names=True, segs=SEG):
        ops = [o for o in ALL if o in set(d.op)]
        if not ops:
            ax.set_axis_off()
            return
        d = d.drop_duplicates("op").set_index("op").loc[ops]
        y, left = np.arange(len(ops)), np.zeros(len(ops))
        for c, la, col, h in segs:
            v = d[c].to_numpy() / unit
            ax.barh(y, v, left=left, color=col, edgecolor="black" if h else "white", lw=.6 if h else .4, hatch=h, label=la)
            left += v
        tot = d.step_us.to_numpy() / unit
        for i in range(len(ops)):
            ax.text(tot[i] + .015 * tot.max(), i, f"{tot[i]:,.0f}" if tot[i] >= 100 else f"{tot[i]:.1f}", va="center", fontsize=10.5)
        ax.set_yticks(y)
        if names:      # shared y axis: label and invert it once, on the first panel only
            ax.set_yticklabels([NAME[o] for o in ops])
            ax.invert_yaxis()
        else:
            ax.tick_params(labelleft=False)
        ax.set_xlim(0, 1.18 * tot.max())

    fig, ax = plt.subplots(1, 3, figsize=(12.1, 4.8), sharey=True)
    for k, (a, (L, b)) in enumerate(zip(ax, ((8192, 1), (8192, 8), (32768, 8)))):
        stack(a, pick(S[(S.phase == "decode") & (S.ctx == L) & (S.batch == b)]), names=k == 0)
        a.set_title(f"{L // 1024}K tokens, batch {b}")
        a.set_xlabel("Time per block (µs)")
    h, l = ax[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=3)
    fig.suptitle(f"Decode, one block, {label}", x=0.01, ha="left")
    fig.tight_layout(rect=(0, .12, 1, 1), w_pad=1.0)
    fig.savefig(os.path.join(out, "td_decode.png"))
    plt.close(fig)

    fig, ax = plt.subplots(1, 2, figsize=(12.1, 4.8), sharey=True)
    for k, (a, L) in enumerate(zip(ax, (8192, 32768))):
        stack(a, pick(S[(S.phase == "prefill") & (S.ctx == L) & (S.batch == 1)]), unit=1000, names=k == 0, segs=SEGP)
        a.set_title(f"Prefill, {L // 1024}K tokens, batch 1")
        a.set_xlabel("Time per block (ms)")
    h, l = ax[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=3)
    fig.suptitle(f"Prefill, one block, {label}", x=0.01, ha="left")
    fig.tight_layout(rect=(0, .12, 1, 1), w_pad=1.0)
    fig.savefig(os.path.join(out, "td_prefill.png"))
    plt.close(fig)

    fig, ax = plt.subplots(1, 2, figsize=(12.1, 7.2))
    for a, (op, at) in zip(ax, (("gqa", attn), ("gdn", "-"))):
        d = K[(K.op == op) & (K.attn == at) & (K.phase == "decode") & (K.ctx == 8192) & (K.batch == 8)].sort_values("id")
        if d.empty:
            a.set_axis_off()
            continue
        y, left = np.arange(len(d)), np.zeros(len(d))
        for c, la, col, h in [("t_wt_r", "Weights (read)", "dimgray", None), ("act", "Activations", "tab:cyan", None),
                              ("kv", "KV cache", "tab:red", None), ("st", "State", "tab:orange", None),
                              ("nonmem", "Rest of kernel time", "white", "///")]:
            v = (d.t_act_r + d.t_act_w if c == "act" else d.t_kv_r + d.t_kv_w if c == "kv" else
                 d.t_st_r + d.t_st_w if c == "st" else d[c]).to_numpy()
            a.barh(y, v, left=left, color=col, edgecolor="black" if h else "white", lw=.5 if h else .3, hatch=h, label=la)
            left += v
        lab = [f"{(p.split('/')[-1] or 'block')}: {'GEMM' if r == 'matmul' else b[:22]}" for p, b, r in zip(d.nvtx, d.base, d.role)]
        a.set_yticks(y)
        a.set_yticklabels(lab, fontsize=9.5)
        a.invert_yaxis()
        a.set_xlabel("Kernel time (µs)")
        a.set_title(f"{NAME[op]}: {len(d)} kernels, {d.t_us.sum():.0f} µs")
    ax[1].legend(loc="lower right")
    fig.suptitle(f"Every kernel of one decode step, 8K tokens, batch 8, {label}", x=0.01, ha="left")
    fig.tight_layout(w_pad=1.5)
    fig.savefig(os.path.join(out, "td_kernels.png"))
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--main", required=True, help="folder with block_*.csv and kernels_block_*.csv")
    ap.add_argument("--ncu", required=True, help="folder with ncu_*.csv raw-page exports")
    ap.add_argument("--bw-gbs", type=float, required=True, help="peak memory bandwidth, GB/s (datasheet)")
    ap.add_argument("--label", default="")
    ap.add_argument("--attn", default=None, help="attention backend to show (default: fa2, else sdpa, else first)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    bw = a.bw_gbs * 1e9
    K = load_ncu(a.ncu)
    BL, PT = load_main(a.main)
    print("read bytes from:", K.R_source.value_counts().to_dict())
    K = attribute(K, BL)
    K, S = timing(K, PT, BL, bw)
    checks(S)
    backs = [x for x in K.attn.unique() if x != "-"]
    attn = a.attn or next((x for x in ("fa2", "sdpa") if x in backs), backs[0] if backs else "-")
    figures(K, S, attn, a.label or "this device", a.out)
    keepk = KEY + ["id", "nvtx", "base", "kernel", "role", "t_us", "dur_us", "R", "R_source", "W", "wt_r", "act_r", "act_w",
                   "kv_r", "kv_w", "st_r", "st_w", "tau", "nonmem", "clipped"]
    K[keepk].rename(columns={"dur_us": "t_ncu_us", "tau": "ideal_mem_us", "nonmem": "rest_us"}).to_csv(
        os.path.join(a.out, "time_breakdown_kernels.csv"), index=False)
    S[KEY + ["step_us", "kern_us", "memops_us", "gap_us", "mem_us", "mem_share", "t_wt_r", "t_act_r", "t_act_w", "t_kv_r",
             "t_kv_w", "t_st_r", "t_st_w", "other_us", "n_kern", "R", "W"]].to_csv(
        os.path.join(a.out, "time_breakdown_steps.csv"), index=False)
    d = S[(S.phase == "decode") & S.attn.isin(["-", attn])]
    print("\nideal data-movement share of the decode step, per mixer (min-max over points):")
    print(d.groupby("op").mem_share.agg(["min", "max"]).mul(100).round(0).to_string())
    cols = ["op", "batch", "step_us", "t_wt_r", "act", "kv", "st", "other_us", "n_kern"]
    for L, b in ((8192, 1), (8192, 8), (32768, 8)):
        x = d[(d.ctx == L) & (d.batch == b)]
        if len(x):
            print(f"\ndecode {L // 1024}K batch {b} (µs):")
            print(x[cols].round(1).to_string(index=False))
    print(f"\n{len(K)} kernels, {len(S)} steps -> {a.out}")


if __name__ == "__main__":
    main()
