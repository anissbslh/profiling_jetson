"""All MixScope figures for one device, straight from the raw result folders (the v3 figure set, generalised).

  python analysis/figures.py --results results --prefix jetson --label "Orin Nano Super" --mem-gb 7.4 \
         --peak-bw 102.4 --out results/figures [--compare H100=path/to/h100_main2 --compare A100=...]

Folders read (missing ones only skip their figures):
  <prefix>_main  (or _main2)  op / block / model CSVs + kernels_block_*.csv     run/11_main.sh
  <prefix>_iso   (or _iso2)   same-parameter control                            run/12_iso.sh
  <prefix>_dse   (or _dse2)   design-space sweep                                run/13_dse.sh
  <prefix>_val   (or _val5)   released models (validate.csv per model)          run/16_validate.sh
  <prefix>_breakdown          time_breakdown_{kernels,steps}.csv                run/17_breakdown.sh
Times are medians, CUDA graph where it captured, eager otherwise. Energy includes idle power (idle is in the CSVs).
Each figure is drawn independently: a figure whose data is missing is skipped with a message.
"""
import argparse
import glob
import os
import re
import traceback

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator  # noqa: E402

plt.rcdefaults()
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 12, "axes.titlesize": 13, "legend.fontsize": 10.5,
                     "savefig.dpi": 170, "axes.axisbelow": True, "figure.figsize": (12.1, 4.8)})
LIN = ["mamba2", "mamba3", "mamba3_mimo", "gdn", "kda", "gdn2"]
ALL = ["gqa", "swa"] + LIN
N = dict(gqa="GQA", swa="SWA-2K", mamba2="Mamba-2", mamba3="Mamba-3", mamba3_mimo="Mamba-3 MIMO", gdn="GDN", kda="KDA",
         gdn2="GDN-2")
C = dict(gqa="black", swa="gray", mamba2="tab:orange", mamba3="tab:red", mamba3_mimo="tab:pink", gdn="tab:blue",
         kda="tab:green", gdn2="tab:purple")
ATTN_PREF = ["fa2", "sdpa", "fa3", "fa4"]
KEYS = ["level", "layout", "attn", "phase", "ctx", "batch"]
K = lambda v: f"{int(v) // 1024}K" if v >= 1024 else str(int(v))
f3 = lambda v: "" if v != v else (f"{v:,.0f}" if v >= 100 else f"{v:.1f}" if v >= 10 else f"{v:.2f}")


# ------------------------------------------------------------------------------------------------------------ data
def find(results, prefix, *suffixes):
    for s in suffixes:
        p = os.path.join(results, f"{prefix}_{s}")
        if os.path.isdir(p):
            return p
    return None


def read_runs(d):
    fr = []
    for p in sorted(glob.glob(os.path.join(d, "*.csv"))):
        if re.match(r"(op|block|model)_", os.path.basename(p)) and os.path.getsize(p) > 5:
            fr.append(pd.read_csv(p, low_memory=False))
    if not fr:
        return None
    M = pd.concat(fr, ignore_index=True)
    for c in ("attn", "tag", "status", "layout", "op", "level", "phase"):
        M[c] = M[c].astype(object).where(M[c].notna(), "").astype(str).replace({"nan": ""})
    M["attn"] = M.attn.replace({"": "-"})
    return M


class Runs:
    """One device's op / block / model rows; v() looks a value up, t() a time (CUDA graph, else eager)."""

    def __init__(self, M, tag=""):
        self.M = M
        ok = M[(M.status == "ok") & (M.tag == tag)]
        self.ok = ok
        self.I = ok.drop_duplicates(KEYS, keep="last").set_index(KEYS).sort_index()
        backs = [a for a in M[M.op == "gqa"].attn.unique() if a != "-"]
        self.backs = [a for a in ATTN_PREF if a in backs] + [a for a in backs if a not in ATTN_PREF]
        self.attn = self.backs[0] if self.backs else "-"
        self.ops = [o for o in ALL if o in set(M.op)]
        self.lin = [o for o in LIN if o in self.ops]

    def v(self, lev, lay, ph, L, b, y="ms", attn=None):
        a = attn or (self.attn if (lay in ("gqa", "swa") or ":" in lay) else "-")
        try:
            return float(self.I.at[(lev, lay, a, ph, int(L), int(b)), y])
        except (KeyError, TypeError, ValueError):
            return np.nan

    def t(self, lev, lay, ph, L, b, attn=None):
        x = self.v(lev, lay, ph, L, b, "ms_graph", attn)
        return x if x == x else self.v(lev, lay, ph, L, b, "ms", attn)

    def ctx(self, lev, ph, b=None):
        d = self.ok[(self.ok.level == lev) & (self.ok.phase == ph)]
        if b is not None:
            d = d[d.batch == b]
        return sorted(int(x) for x in d.ctx.unique())

    def pick(self, targets, lev, ph, b, need=("gqa",)):
        """targets that exist (for the 'need' layouts), else the largest available context below each target."""
        have = [L for L in self.ctx(lev, ph, b) if all(self.t(lev, o, ph, L, b) == self.t(lev, o, ph, L, b) for o in need)]
        out = []
        for T in targets:
            c = [L for L in have if L <= T]
            if c and c[-1] not in out:
                out.append(c[-1])
        return out


def logx(ax, ticks):
    ax.set_xscale("log", base=2)
    ax.xaxis.set_major_locator(FixedLocator(ticks))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: K(v)))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.set_xlabel("Context length (tokens)")


def vbars(ax, names, vals, cols, fmt=f3, fs=10, top=1.14):
    vals = np.array(vals, dtype=float)
    ax.bar(range(len(vals)), np.nan_to_num(vals), color=cols)
    m = np.nanmax(vals) if np.isfinite(vals).any() else 1
    for i, v in enumerate(vals):
        ax.text(i, (v if v == v else 0) + .012 * m, fmt(v) if v == v else "n/a", ha="center", va="bottom", fontsize=fs)
    ax.set_xticks(range(len(vals)))
    ax.set_xticklabels(names, rotation=55, ha="right", rotation_mode="anchor", fontsize=10.5)
    ax.set_ylim(0, top * m)


def groups(ax, xs, series, fmt=f3, fs=9, rot=90, w=.84, top=1.22, lab=True, log=False):
    n = len(series)
    allv = np.array([v for _, vs, _ in series for v in vs], dtype=float)
    m = np.nanmax(allv) if np.isfinite(allv).any() else 1
    for i, (la, vs, c) in enumerate(series):
        x = np.arange(len(xs)) + (i - (n - 1) / 2) * w / n
        ax.bar(x, np.nan_to_num(np.array(vs, dtype=float)), w / n, label=la, color=c, edgecolor="white", lw=.4)
        if lab:
            for xx, v in zip(x, vs):
                if v == v:
                    ax.text(xx, v * (1.06 if log else 1) + (0 if log else .012 * m), fmt(v), ha="center", va="bottom",
                            fontsize=fs, rotation=rot)
    ax.set_xticks(range(len(xs)))
    ax.set_xticklabels(xs)
    if log:
        ax.set_yscale("log")
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
        ax.yaxis.set_minor_formatter(FuncFormatter(lambda v, _: ""))
        ax.set_ylim(np.nanmin(allv[allv > 0]) * .5 if (allv > 0).any() else 1e-3, m * 8)
    else:
        ax.set_ylim(0, top * m)


def curves(ax, R, f, ctxs, ops, lw=1.8):
    for o in ops:
        y = [f(o, L) for L in ctxs]
        if not np.isfinite(np.array(y, dtype=float)).any():
            continue
        ax.plot(ctxs, y, marker="o", ms=4.5, lw=2.6 if o == "gqa" else lw, color=C[o], ls="--" if o == "swa" else "-",
                label=N[o], zorder=3 if o == "gqa" else 2)
    logx(ax, [L for L in (128, 1024, 8192, 65536) if ctxs and ctxs[0] <= L <= ctxs[-1]] or ctxs[:1])
    ax.set_ylim(0)


def done(fig, out, name, title, rect=(0, 0, 1, 1), w=1.2):
    fig.suptitle(title, x=0.01, ha="left", fontsize=13)
    fig.tight_layout(rect=(rect[0], rect[1], rect[2], min(rect[3], .95)), w_pad=w)
    fig.savefig(os.path.join(out, name + ".png"))
    plt.close(fig)
    print("  wrote", name + ".png")


# ------------------------------------------------------------------------------------------------------------ figures
def f01_prefill(A):
    R = A.R
    Ls = R.pick([1024, 8192, 32768], "block", "prefill", 1)
    if not Ls:
        raise ValueError("no block prefill at batch 1")
    fig, ax = plt.subplots(1, len(Ls), squeeze=False)
    for a, L in zip(ax[0], Ls):
        nm, v, cl = [], [], []
        for k, at in enumerate(R.backs):
            nm.append(f"GQA ({at.upper()})"); v.append(R.t("block", "gqa", "prefill", L, 1, attn=at)); cl.append(["black", "dimgray", "darkgray"][min(k, 2)])
        if "swa" in R.ops:
            nm.append(f"SWA-2K ({R.attn.upper()})"); v.append(R.t("block", "swa", "prefill", L, 1)); cl.append("darkgray")
        for o in R.lin:
            nm.append(N[o]); v.append(R.t("block", o, "prefill", L, 1)); cl.append(C[o])
        vbars(a, nm, v, cl)
        a.set_title(f"Prefill, {K(L)} tokens, batch 1")
        a.set_ylabel("Time per block (ms)")
    done(fig, A.out, "f01_prefill", f"One block, prefill, {A.label}")


def f02_decode(A):
    R = A.R
    fig, ax = plt.subplots(1, 2)
    for a, b in zip(ax, (1, 8)):
        cs = R.ctx("block", "decode", b)
        curves(a, R, lambda o, L: 1000 * R.t("block", o, "decode", L, b), cs, R.ops)
        a.set_title(f"Batch {b}")
        a.set_ylabel("Time per block (µs)")
    ax[0].legend(ncol=2, loc="lower right")
    done(fig, A.out, "f02_decode", f"One block, one decode step, {A.label}")


def f03_attention_vs_linear(A):
    R = A.R
    att = lambda ph, L, b: np.nanmin([R.t("block", "gqa", ph, L, b, attn=a) for a in R.backs] or [np.nan])
    best = lambda ph, L, b: np.nanmin([R.t("block", o, ph, L, b) for o in R.lin] or [np.nan])
    bd = 16 if R.ctx("block", "decode", 16) else 8
    fig, ax = plt.subplots(1, 3)
    for a, (ph, b, s, u) in zip(ax, (("prefill", 1, 1, "ms"), ("decode", 1, 1000, "µs"), ("decode", bd, 1000, "µs"))):
        X = [L for L in R.ctx("block", ph, b) if L >= 1024]
        with np.errstate(all="ignore"):
            groups(a, [K(L) for L in X], [("Attention (GQA)", [s * att(ph, L, b) for L in X], "black"),
                                          ("Best linear mixer", [s * best(ph, L, b) for L in X], "tab:blue")], fs=8.5)
        a.set_title(f"{ph.capitalize()}, batch {b}")
        a.set_ylabel(f"Time per block ({u})")
        a.set_xlabel("Context length (tokens)")
    ax[0].legend(loc="upper left")
    done(fig, A.out, "f03_attention_vs_linear", f"Attention against the fastest linear mixer, one block, {A.label}")


def f04_full_model(A):
    R = A.R
    pure = [o for o in R.ops]
    have = [L for L in R.ctx("model", "prefill", 1) if sum(R.t("model", o, "prefill", L, 1) == R.t("model", o, "prefill", L, 1) for o in pure) >= max(2, len(pure) // 2)]
    if not have:
        raise ValueError("no model-level prefill")
    L = have[-1]
    bd = max([b for b in (1, 2, 4, 8, 16) if R.ctx("model", "decode", b)] or [1])
    fig, ax = plt.subplots(1, 3)
    nm = [f"GQA ({a.upper()})" for a in R.backs] + [N[o] for o in pure if o != "gqa"]
    v = [R.t("model", "gqa", "prefill", L, 1, attn=a) for a in R.backs] + [R.t("model", o, "prefill", L, 1) for o in pure if o != "gqa"]
    cl = ["black", "dimgray", "darkgray"][:len(R.backs)] + [C[o] for o in pure if o != "gqa"]
    vbars(ax[0], nm, v, cl)
    ax[0].set_title(f"First token, {K(L)} tokens, batch 1")
    ax[0].set_ylabel("Time (ms)")
    for a, b in zip(ax[1:], (1, bd)):
        curves(a, R, lambda o, L_: R.t("model", o, "decode", L_, b), R.ctx("model", "decode", b), pure)
        a.set_title(f"One decode step, batch {b}")
        a.set_ylabel("Time (ms)")
    ax[2].legend(loc="upper left", fontsize=9.5)
    done(fig, A.out, "f04_full_model", f"28-block model, {A.label}")


def f05_hybrids(A):
    R = A.R
    op = "gdn" if "gdn" in R.lin else (R.lin[0] if R.lin else None)
    if op is None:
        raise ValueError("no linear mixer")
    XL, SF = [0, 3, 7, 14, 28], {0: "", 3: ":7", 7: ":3", 14: ":1"}
    lay = lambda x: "gqa" if x == 28 else op + SF[x]
    tk = ["0", "3\n(7:1)", "7\n(3:1)", "14\n(1:1)", "28"]
    full = lambda L, b: all(R.t("model", lay(x), "decode", L, b) == R.t("model", lay(x), "decode", L, b) for x in XL)
    cand = [(L, b) for b in (8, 1) for L in sorted(R.ctx("model", "decode", b), reverse=True) if full(L, b)]
    if not cand:
        raise ValueError("no context where every hybrid ran")
    L, b = (32768, 8) if (32768, 8) in cand else cand[0]
    gb, ab = R.t("block", op, "decode", L, b), R.t("block", "gqa", "decode", L, b)
    lp, ap = np.array([(28 - x) * gb for x in XL]), np.array([x * ab for x in XL])
    mm = np.array([R.t("model", lay(x), "decode", L, b) for x in XL])
    fig, ax = plt.subplots(1, 2)
    a = ax[0]
    a.bar(range(5), lp, color=C[op], label=f"{N[op]} layers (block time × count)")
    a.bar(range(5), ap, bottom=lp, color="black", label="Attention layers (block time × count)")
    a.plot(range(5), mm, "x", color="red", ms=10, mew=2.4, label="Measured model")
    for i in range(5):
        a.text(i, np.nanmax([lp[i] + ap[i], mm[i]]) + .045 * np.nanmax(mm), f"{mm[i]:.2f}", ha="center")
    a.set_ylim(0, 1.35 * np.nanmax(mm)); a.set_xticks(range(5)); a.set_xticklabels(tk)
    a.set_xlabel("Attention layers (of 28)"); a.set_ylabel("Decode step (ms)"); a.set_title(f"{K(L)} tokens, batch {b}")
    a.legend(loc="upper left", fontsize=9.5)
    st = [R.v("model", lay(x), "decode", L, 1, "state_mb") / 1024 for x in XL]
    vbars(ax[1], tk, st, "tab:red", fmt=lambda v: f"{v:.2f}", fs=12)
    ax[1].set_xticklabels(tk, rotation=0, ha="center")
    ax[1].set_xlabel("Attention layers (of 28)"); ax[1].set_ylabel("GiB per sequence")
    ax[1].set_title(f"KV cache + state of one {K(L)}-token sequence")
    done(fig, A.out, "f05_hybrids", f"{N[op]} / GQA hybrids, 28-block model, {A.label}")


def f06_launches(A):
    R = A.R
    L = 4096 if 4096 in R.ctx("model", "decode", 1) else R.ctx("model", "decode", 1)[len(R.ctx("model", "decode", 1)) // 2]
    ops = [o for o in R.ops if R.v("model", o, "decode", L, 1, "ms_eager") == R.v("model", o, "decode", L, 1, "ms_eager")]
    e = [R.v("model", o, "decode", L, 1, "ms_eager") for o in ops]
    q = [R.v("model", o, "decode", L, 1, "ms_graph") for o in ops]
    n = [R.v("model", o, "decode", L, 1, "n_launch") for o in ops]
    fig, ax = plt.subplots(1, 2, gridspec_kw=dict(width_ratios=[1.35, 1]))
    groups(ax[0], [N[o].replace(" ", "\n") for o in ops], [("Eager", e, "tab:orange"), ("CUDA graph", q, "tab:blue")], rot=0,
           fs=9.5, fmt=lambda v: f"{v:.1f}")
    ax[0].set_xticklabels([N[o] for o in ops], rotation=55, ha="right", rotation_mode="anchor", fontsize=10)
    ax[0].set_ylabel("Decode step (ms)"); ax[0].legend(loc="upper left"); ax[0].set_title(f"{K(L)} tokens, batch 1")
    for o, x, y in zip(ops, n, e):
        ax[1].plot(x, y, "o", ms=11, color=C[o], label=N[o])
    ok = np.isfinite(n) & np.isfinite(e)
    if ok.sum() >= 2:
        s_, i_ = np.polyfit(np.array(n)[ok], np.array(e)[ok], 1)
        xx = np.array([np.nanmin(n) * .95, np.nanmax(n) * 1.03])
        ax[1].plot(xx, s_ * xx + i_, "k--", lw=1)
        ax[1].text(.03, .95, f"{1000 * s_:.1f} µs per launched kernel", transform=ax[1].transAxes, va="top")
    ax[1].set_xlabel("Kernels launched per decode step"); ax[1].set_ylabel("Eager decode step (ms)")
    ax[1].set_title("Eager time against kernel count"); ax[1].legend(fontsize=9, loc="lower right")
    done(fig, A.out, "f06_launches", f"Launch overhead, 28-block model, {A.label}")


PARTS = [("mlp", "MLP", "silver"), ("proj", "Mixer projections", "tab:blue"), ("conv", "Short convolution", "tab:green"),
         ("core", "Mixer core", "tab:red"), ("norms", "Norms", "tab:olive"), ("other", "Other", "black")]


def subop(nvtx, role):
    p = str(nvtx)
    if role == "norm":
        return "norms"
    if p.startswith("mlp"):
        return "mlp"
    if p.startswith("mixer"):
        if role in ("matmul", "matmul_reduce"):
            return "proj"
        if role == "conv":
            return "conv"
        return "core"
    return "other"


def f07_f08_subops(A):
    if A.KB is None:
        raise ValueError("no time_breakdown_kernels.csv (run run/17_breakdown.sh)")
    KB = A.KB.copy()
    KB["part"] = [subop(n, r) for n, r in zip(KB.nvtx, KB.role)]
    KB["attn"] = KB.attn.astype(str)
    at = A.R.attn
    T = KB[KB.attn.isin(["-", at])].groupby(["op", "phase", "ctx", "batch", "part"]).t_us.sum().unstack("part").fillna(0)
    for name, spec, title in (("f07_breakdown_decode", (("decode", 8192, 1, "µs"), ("decode", 8192, 8, "µs")), "decode"),
                              ("f08_breakdown_prefill", (("prefill", 1024, 1, "ms"), ("prefill", 32768, 1, "ms")), "prefill")):
        fig, ax = plt.subplots(1, 2)
        for k, (a, (ph, L, b, u)) in enumerate(zip(ax, spec)):
            ops = [o for o in ALL if (o, ph, L, b) in T.index]
            s = 1 if u == "µs" else 1000
            y, left = np.arange(len(ops)), np.zeros(len(ops))
            for col, la, c in PARTS:
                v = np.array([T.loc[(o, ph, L, b)].get(col, 0) for o in ops]) / s
                a.barh(y, v, left=left, color=c, label=la, edgecolor="white", lw=.5)
                left += v
            for i, o in enumerate(ops):
                a.text(left[i] + .015 * left.max(), i, f3(left[i]), va="center", fontsize=10.5)
            a.set_yticks(y)
            a.set_yticklabels([N[o] for o in ops])
            a.invert_yaxis(); a.set_xlim(0, 1.2 * max(left.max(), 1e-9))
            a.set_xlabel(f"Kernel time per block ({u})"); a.set_title(f"{ph.capitalize()}, {K(L)} tokens, batch {b}")
        h, l = ax[0].get_legend_handles_labels()
        fig.legend(h, l, loc="lower center", ncol=6, fontsize=10)
        done(fig, A.out, name, f"Kernel time by part of the block, {title}, {A.label}", rect=(0, .1, 1, 1))


def f09_traffic(A):
    if A.SB is None:
        raise ValueError("no time_breakdown_steps.csv (run run/17_breakdown.sh)")
    S = A.SB.copy()
    S["attn"] = S.attn.astype(str)
    S = S[S.attn.isin(["-", A.R.attn])]
    fig, ax = plt.subplots(1, 3, gridspec_kw=dict(width_ratios=[1, 1.1, 1.1]))
    q = S[S.phase == "decode"]
    for o in [o for o in ALL if o in set(q.op)]:
        r = q[q.op == o]
        ax[0].plot((r.R + r.W) / 1e6, (r.R + r.W) / (r.step_us * 1e3), "o", ms=8, color=C[o], label=N[o], mec="white", mew=.5)
    if A.peak:
        ax[0].axhline(A.peak, color="red", ls="--")
        ax[0].text(.97, A.peak * .96, f"peak {A.peak:g} GB/s", color="red", ha="right", va="top", transform=ax[0].get_yaxis_transform())
        ax[0].set_ylim(0, 1.1 * A.peak)
    ax[0].set_xscale("log"); ax[0].set_xlabel("Bytes moved per step (MB)"); ax[0].set_ylabel("Achieved (GB/s)")
    ax[0].set_title("Decode: data moved per step"); ax[0].legend(fontsize=8.5, ncol=2, loc="lower right")
    for a, (L, b) in zip(ax[1:], ((8192, 8), (32768, 1))):
        r = S[(S.phase == "prefill") & (S.ctx == L) & (S.batch == b)].set_index("op")
        ops = [o for o in ALL if o in r.index]
        mn = [(A.R.v("block", o, "prefill", L, b, "param_mb") * 2 ** 20 + b * L * 2048 * 2) / 2 ** 30 for o in ops]
        rd = [r.R.get(o, np.nan) / 2 ** 30 for o in ops]
        groups(a, [N[o] for o in ops], [("Minimum (weights + input once)", mn, "silver"), ("Measured reads", rd, "tab:red")],
               fs=8, fmt=lambda v: f"{v:.2f}")
        a.set_xticklabels([N[o] for o in ops], rotation=55, ha="right", rotation_mode="anchor", fontsize=10)
        a.set_ylabel("GiB read per block"); a.set_title(f"Prefill, {K(L)} tokens, batch {b}")
    ax[1].legend(loc="upper left", fontsize=9)
    done(fig, A.out, "f09_traffic", f"Memory traffic of one block (Nsight Compute), {A.label}")


def _chosen(R, ph, pref_b, pref_L=32768):
    for b in pref_b:
        Ls = [L for L in R.ctx("model", ph, b) if all(R.v("model", o, ph, L, b, "peak_mb") == R.v("model", o, ph, L, b, "peak_mb") for o in R.ops)]
        if Ls:
            return (pref_L if pref_L in Ls else Ls[-1]), b
    return None, None


def f10_memory(A):
    R = A.R
    parts = [("param_mb", "Weights", "silver"), ("state_mb", "KV cache or state", "tab:red"), ("act_mb", "Activations", "tab:cyan")]
    fig, ax = plt.subplots(1, 3)
    for a, (ph, pref) in zip(ax, (("decode", (8, 4, 2, 1)), ("prefill", (4, 2, 1)))):
        L, b = _chosen(R, ph, pref)
        if L is None:
            a.set_axis_off(); continue
        ops = R.ops
        pk = np.array([R.v("model", o, ph, L, b, "peak_mb") for o in ops]) / 1024
        bt = np.zeros(len(ops))
        for k, la, c in parts:
            v = np.nan_to_num(np.array([R.v("model", o, ph, L, b, k) for o in ops]) / 1024)
            a.bar(range(len(ops)), v, bottom=bt, color=c, label=la); bt += v
        a.bar(range(len(ops)), np.clip(pk - bt, 0, None), bottom=bt, color="black", label="Other")
        for i, u in enumerate(pk):
            a.text(i, u + .012 * np.nanmax(pk), f"{u:.1f}", ha="center")
        a.set_xticks(range(len(ops))); a.set_xticklabels([N[o] for o in ops], rotation=55, ha="right", rotation_mode="anchor")
        a.set_ylabel("Peak memory (GiB)"); a.set_title(f"{ph.capitalize()}, {K(L)} tokens, batch {b}")
    ax[0].legend(loc="upper right", fontsize=9.5)
    L, _ = _chosen(R, "decode", (1,))
    BB = [1, 2, 4, 8, 16, 32, 64]
    for o in R.ops:
        y = [R.v("model", o, "decode", L, b, "peak_mb") / 1024 for b in BB]
        ax[2].plot(BB, y, marker="o", ms=4.5, color=C[o], ls="--" if o == "swa" else "-", lw=2.6 if o == "gqa" else 1.8, label=N[o])
    if A.mem:
        ax[2].axhline(A.mem, color="red", ls="--"); ax[2].text(1, A.mem * .97, f"memory: {A.mem:g} GiB", color="red", va="top")
    ax[2].set_xscale("log", base=2); ax[2].xaxis.set_major_locator(FixedLocator(BB))
    ax[2].xaxis.set_major_formatter(FuncFormatter(lambda v, _: str(int(v)))); ax[2].xaxis.set_minor_locator(NullLocator())
    ax[2].set_xlabel("Decode batch"); ax[2].set_ylabel("Peak memory (GiB)"); ax[2].set_title(f"Decode, {K(L)} tokens")
    ax[2].set_ylim(0); ax[2].legend(fontsize=8.5, ncol=2, loc="upper left")
    done(fig, A.out, "f10_memory", f"Memory of the 28-block model, {A.label}")


def f11_what_fits(A):
    R = A.R
    if not A.mem:
        raise ValueError("--mem-gb not given")
    G = A.mem * 1024
    ok = R.ok[(R.ok.level == "model") & R.ok.layout.isin(R.ops)]
    res = {}
    for o in R.ops:
        d, p = ok[(ok.layout == o) & (ok.phase == "decode")], ok[(ok.layout == o) & (ok.phase == "prefill")]
        if d.empty or p.empty:
            continue
        W = float(d.param_mb.median())
        if o in ("gqa", "swa"):
            win = lambda L: min(L, 2048) if o == "swa" else L
            kv_tok = float((d.kv_mb / (d.batch * d.ctx.map(win))).median())
            st = lambda L, kv_tok=kv_tok, win=win: kv_tok * win(L)
        else:
            r_seq = float((d.state_mb / d.batch).median())
            st = lambda L, r_seq=r_seq: r_seq
        pa = p[p.ctx >= 1024]
        a_tok = float((pa.act_mb / (pa.batch * pa.ctx)).median()) if len(pa) else 0.0
        lo, hi = 0, 2 ** 26
        while hi - lo > 1:
            m = (lo + hi) // 2
            lo, hi = (m, hi) if W + st(m) + a_tok * m <= G else (lo, m)
        Lc = A.fit_ctx
        bmax = int(max(0, (G - W) // max(st(Lc), 1e-9)))
        res[o] = (lo, bmax)
    ops = list(res)
    fig, ax = plt.subplots(1, 2)
    vbars(ax[0], [N[o] for o in ops], [res[o][0] / 1024 for o in ops], [C[o] for o in ops], fmt=lambda v: f"{v:,.0f}K" if v < 1e5 else ">100M")
    ax[0].set_yscale("log"); ax[0].set_ylim(1, 20 * max(res[o][0] / 1024 for o in ops)); ax[0].set_ylabel("Thousands of tokens")
    ax[0].set_title(f"Longest prompt in one pass, {A.mem:g} GiB")
    vbars(ax[1], [N[o] for o in ops], [res[o][1] for o in ops], [C[o] for o in ops], fmt=lambda v: f"{v:,.0f}")
    ax[1].set_yscale("log"); ax[1].set_ylim(.5, 20 * max(max(res[o][1] for o in ops), 1)); ax[1].set_ylabel("Sequences")
    ax[1].set_title(f"{K(A.fit_ctx)}-token sequences decoded together")
    done(fig, A.out, "f11_what_fits", f"What fits in {A.mem:g} GiB (weights + cache/state + activations, measured), {A.label}")


def f12_energy(A):
    R = A.R
    if "mj_tok" not in R.ok or not R.ok.mj_tok.notna().any():
        raise ValueError("no energy columns (run with --energy)")
    lev = "model" if R.ok[(R.ok.level == "model")].mj_tok.notna().any() else "block"
    fig, ax = plt.subplots(1, 3)
    for a, (ph, b) in zip(ax, (("decode", 1), ("decode", 8), ("prefill", 1))):
        curves(a, R, lambda o, L: R.v(lev, o, ph, L, b, "mj_tok"), R.ctx(lev, ph, b), R.ops)
        a.set_ylabel("Energy per token (mJ)"); a.set_title(f"{ph.capitalize()}, batch {b}")
    ax[0].legend(fontsize=9, ncol=2, loc="upper left")
    idle = R.ok.idle_w.dropna()
    note = f" (idle {idle.median():.1f} W included)" if len(idle) else ""
    done(fig, A.out, "f12_energy", f"Energy per token, {'28-block model' if lev == 'model' else 'one block'}, {A.label}{note}")


def f13_devices(A):
    if not A.compare:
        raise ValueError("no --compare devices")
    devs = [(A.label, A.R)] + A.compare
    cols = ["tab:red", "black", "tab:blue", "tab:green", "tab:orange"]
    fig, ax = plt.subplots(1, 2)
    for a, (ph, b, s, u) in zip(ax, (("decode", 1, 1000, "µs"), ("prefill", 1, 1, "ms"))):
        L = 8192
        ops = [o for o in ALL if any(o in R.ops for _, R in devs)]
        series = [(lab, [s * R.t("block", o, ph, L, b) for o in ops], cols[i % len(cols)]) for i, (lab, R) in enumerate(devs)]
        groups(a, [N[o] for o in ops], series, log=True, fs=7.5)
        a.set_xticklabels([N[o] for o in ops], rotation=55, ha="right", rotation_mode="anchor", fontsize=10)
        a.set_ylabel(f"Time per block ({u}, log scale)"); a.set_title(f"{ph.capitalize()}, {K(L)} tokens, batch {b}")
    ax[0].legend(loc="upper left", fontsize=9)
    done(fig, A.out, "f13_devices", "Same block on each device")


def f14_fastest(A):
    R = A.R
    fig, ax = plt.subplots(1, 2)
    for a, (ph, BB) in zip(ax, (("decode", [1, 2, 4, 8, 16, 32, 64]), ("prefill", [1, 2, 4, 8]))):
        CT = sorted({L for b in BB for L in R.ctx("block", ph, b)})
        BB = [b for b in BB if R.ctx("block", ph, b)]
        for i, b in enumerate(BB):
            for j, L in enumerate(CT):
                t = {o: R.t("block", o, ph, L, b) for o in R.ops}
                t = {o: x for o, x in t.items() if x == x}
                if not t:
                    continue
                o = min(t, key=t.get)
                a.add_patch(plt.Rectangle((j - .5, i - .5), 1, 1, color=C[o], alpha=.85 if o not in ("gqa", "swa") else .6))
                a.text(j, i, N[o].replace("Mamba-", "M").replace(" MIMO", "m"), ha="center", va="center", fontsize=7.5,
                       color="white" if o in ("gqa", "mamba3", "gdn2") else "black")
        a.set_xlim(-.5, len(CT) - .5); a.set_ylim(-.5, len(BB) - .5)
        a.set_xticks(range(len(CT))); a.set_xticklabels([K(L) for L in CT], rotation=55)
        a.set_yticks(range(len(BB))); a.set_yticklabels(BB)
        a.set_xlabel("Context length (tokens)"); a.set_ylabel("Batch"); a.set_title(f"{ph.capitalize()}: fastest block")
    done(fig, A.out, "f14_fastest", f"Fastest mixer at each point, one block, {A.label}")


def f15_released(A):
    if A.V is None:
        raise ValueError("no validation results")
    V = A.V[A.V.status.astype(str) == "ok"]
    cover = V[V.batch == 1].groupby("mode").model.nunique()
    mode = max(("static_graph", "gpu_busy", "eager"), key=lambda m: (cover.get(m, 0), m == "static_graph"))
    V = V[(V["mode"] == mode) & (V.batch == 1)]
    fig, ax = plt.subplots(1, 2)
    cm = plt.get_cmap("tab10")
    for i, (m, d) in enumerate(sorted(V.groupby("model"))):
        d = d.sort_values("ctx")
        st = dict(marker="osD^v"[i // 10 % 5], ms=4, color=cm(i % 10), ls="-" if i < 10 else "--", label=m.split("/")[-1])
        ax[0].plot(d.ctx, d.ttft_ms, **st)
        ax[1].plot(d.ctx, d.tpot_ms, **st)
    for a, t, y in ((ax[0], "Time to first token", "ms"), (ax[1], "Time per output token", "ms")):
        cs = sorted(V.ctx.unique())
        p2 = [int(c) for c in cs if int(c) & (int(c) - 1) == 0] or [int(c) for c in cs]
        logx(a, p2[::-1][::-(-len(p2) // 6)][::-1])
        a.set_ylim(0); a.set_ylabel(f"{t} ({y})"); a.set_title(f"{t}, batch 1")
    ax[1].legend(fontsize=8, loc="upper left", bbox_to_anchor=(1.01, 1), borderaxespad=0)
    done(fig, A.out, "f15_released", f"Released checkpoints (Hugging Face, {mode}), {A.label}")


def f16_cost_model(A):
    if A.D is None:
        raise ValueError("no design-space results")
    D = A.D[(A.D.status == "ok") & (A.D.level == "block") & (A.D.phase == "decode")].copy()
    D["t"] = 1000 * D.ms_graph.fillna(D.ms)
    D["sb"] = D.rec_mb * 2 ** 20
    n_cfg = D[D.batch == 1].groupby(["op", "tag"]).ngroups
    fig, ax = plt.subplots(1, 2, figsize=(12.1, max(4.8, .2 * n_cfg + 1.5)), gridspec_kw=dict(width_ratios=[1, 1.15]))
    errs = {}
    for o in [o for o in LIN if o in set(D.op)]:
        d = D[D.op == o]
        X = np.c_[np.ones(len(d)), d.param_mb * 2 ** 20, d.sb]
        coef, *_ = np.linalg.lstsq(X, d.t, rcond=None)
        p = X @ coef
        errs[o] = 100 * np.median(np.abs(p / d.t - 1))
        ax[0].plot(d.t, p, "o", ms=6, color=C[o], label=f"{N[o]} (median error {errs[o]:.1f}%)", mec="white", mew=.4)
    lim = [D.t.min() * .8, D.t.max() * 1.2]
    ax[0].plot(lim, lim, "k--", lw=1); ax[0].set_xscale("log"); ax[0].set_yscale("log")
    ax[0].set_xlabel("Measured decode step (µs)"); ax[0].set_ylabel("Predicted (µs)")
    ax[0].set_title("time = a + b·weight bytes + c·state bytes"); ax[0].legend(fontsize=8.5, loc="upper left")
    cfg = D[(D.batch == 1)].groupby(["op", "tag"]).t.median().reset_index()
    cfg = cfg[cfg.op.isin(LIN)].sort_values(["op", "t"])
    ax[1].barh(range(len(cfg)), cfg.t, color=[C[o] for o in cfg.op])
    ax[1].set_yticks(range(len(cfg))); ax[1].set_yticklabels([f"{N[o]} {t.strip('_')}" for o, t in zip(cfg.op, cfg.tag)], fontsize=9)
    ax[1].invert_yaxis(); ax[1].set_xlabel("Decode step, batch 1, median over contexts (µs)"); ax[1].set_title("Every configuration")
    done(fig, A.out, "f16_cost_model", f"Design space of the linear mixers, one block, {A.label}")


def f17_libraries(A):
    R = A.R
    if len(R.backs) < 2:
        raise ValueError(f"only one attention backend ({R.backs})")
    cols = ["black", "tab:orange", "tab:blue", "tab:green"]
    fig, ax = plt.subplots(1, 3)
    for a, (ph, b, s, u) in zip(ax, (("prefill", 1, 1, "ms"), ("decode", 1, 1000, "µs"), ("decode", 8, 1000, "µs"))):
        X = [L for L in R.ctx("block", ph, b) if L >= 1024]
        groups(a, [K(L) for L in X], [(f"GQA {at.upper()}", [s * R.t("block", "gqa", ph, L, b, attn=at) for L in X], cols[i % 4])
                                      for i, at in enumerate(R.backs)], fs=8)
        a.set_title(f"{ph.capitalize()}, batch {b}"); a.set_ylabel(f"Time per block ({u})"); a.set_xlabel("Context length (tokens)")
    ax[0].legend(loc="upper left")
    done(fig, A.out, "f17_libraries", f"Attention libraries, one GQA block, {A.label}")


def f18_same_size(A):
    if A.ISO is None:
        raise ValueError("no same-parameter results")
    R, I = A.R, A.ISO
    fig, ax = plt.subplots(1, 3)
    for a, (ph, L, b, s, u) in zip(ax, (("decode", 8192, 1, 1000, "µs"), ("decode", 8192, 8, 1000, "µs"), ("prefill", 8192, 1, 1, "ms"))):
        ops = [o for o in R.lin if I.t("block", o, ph, L, b) == I.t("block", o, ph, L, b)]
        groups(a, [N[o] for o in ops], [("Own size", [s * R.t("block", o, ph, L, b) for o in ops], "silver"),
                                        ("Same parameters as GQA", [s * I.t("block", o, ph, L, b) for o in ops], "tab:blue")], fs=8)
        g = s * R.t("block", "gqa", ph, L, b)
        if g == g:
            a.axhline(g, color="black", ls="--", lw=1.2, label="GQA block")
        a.set_xticklabels([N[o] for o in ops], rotation=55, ha="right", rotation_mode="anchor", fontsize=10)
        a.set_ylabel(f"Time per block ({u})"); a.set_title(f"{ph.capitalize()}, {K(L)} tokens, batch {b}")
    ax[0].legend(loc="upper left", fontsize=9)
    done(fig, A.out, "f18_same_size", f"Same parameter count as a GQA block, {A.label}")


FIGS = [f01_prefill, f02_decode, f03_attention_vs_linear, f04_full_model, f05_hybrids, f06_launches, f07_f08_subops,
        f09_traffic, f10_memory, f11_what_fits, f12_energy, f13_devices, f14_fastest, f15_released, f16_cost_model,
        f17_libraries, f18_same_size]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    ap.add_argument("--prefix", default="jetson", help="folders <prefix>_main, _iso, _dse, _val, _breakdown")
    ap.add_argument("--main", default=None); ap.add_argument("--iso", default=None); ap.add_argument("--dse", default=None)
    ap.add_argument("--val", default=None); ap.add_argument("--breakdown", default=None)
    ap.add_argument("--label", default="this device")
    ap.add_argument("--mem-gb", type=float, default=None, help="device memory for the memory figures (GiB)")
    ap.add_argument("--peak-bw", type=float, default=None, help="peak memory bandwidth (GB/s)")
    ap.add_argument("--fit-ctx", type=int, default=32768, help="context of the 'sequences decoded together' panel")
    ap.add_argument("--compare", action="append", default=[], help="LABEL=main_folder of another device (repeatable)")
    ap.add_argument("--only", default=None, help="comma-separated figure numbers, e.g. 01,02,13")
    ap.add_argument("--out", default="results/figures")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    main_d = a.main or find(a.results, a.prefix, "main", "main2")
    if not main_d:
        raise SystemExit(f"no {a.prefix}_main folder in {a.results}")
    A = argparse.Namespace(out=a.out, label=a.label, mem=a.mem_gb, peak=a.peak_bw, fit_ctx=a.fit_ctx)
    A.R = Runs(read_runs(main_d))
    iso_d, dse_d = a.iso or find(a.results, a.prefix, "iso", "iso2"), a.dse or find(a.results, a.prefix, "dse", "dse2")
    A.ISO = Runs(read_runs(iso_d)) if iso_d and read_runs(iso_d) is not None else None
    A.D = read_runs(dse_d) if dse_d else None
    val_d = a.val or find(a.results, a.prefix, "val", "val5")
    vs = glob.glob(os.path.join(val_d, "**", "validate.csv"), recursive=True) if val_d else []
    A.V = pd.concat([pd.read_csv(p) for p in vs if os.path.getsize(p) > 5], ignore_index=True) if vs else None
    bd = a.breakdown or find(a.results, a.prefix, "breakdown")
    A.KB = pd.read_csv(os.path.join(bd, "time_breakdown_kernels.csv")) if bd and os.path.exists(os.path.join(bd, "time_breakdown_kernels.csv")) else None
    A.SB = pd.read_csv(os.path.join(bd, "time_breakdown_steps.csv")) if bd and os.path.exists(os.path.join(bd, "time_breakdown_steps.csv")) else None
    A.compare = []
    for c in a.compare:
        lab, d = c.split("=", 1)
        A.compare.append((lab, Runs(read_runs(d))))
    if A.mem is None:
        pk = A.R.ok.peak_mb.max() / 1024 if "peak_mb" in A.R.ok else None
        print(f"--mem-gb not given: memory panels without a limit line (largest peak seen {pk:.1f} GiB)" if pk else "")
    print(f"main: {main_d} | attention backends: {A.R.backs} | mixers: {A.R.ops}")
    only = set(a.only.split(",")) if a.only else None
    for f in FIGS:
        num = re.findall(r"f(\d\d)", f.__name__)
        if only and not (set(num) & only):
            continue
        try:
            with np.errstate(all="ignore"):
                f(A)
        except Exception as e:
            plt.close("all")
            print(f"  skip {f.__name__}: {type(e).__name__}: {str(e)[:160]}")
            if os.environ.get("MIXSCOPE_DEBUG"):
                traceback.print_exc()
    print("figures ->", a.out)


if __name__ == "__main__":
    main()
