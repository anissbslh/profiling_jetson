"""Parse Nsight Compute raw-page CSV exports (ncu --import X.ncu-rep --csv --page raw) into one tidy table.

Unit-safe: the second CSV row holds each column's unit, which varies between files (us vs ms, byte vs Kbyte ...);
every time is converted to microseconds and every byte count to bytes (the v1 bug fixed on 20 Dec).

Per kernel it keeps duration, DRAM / L2 / L1 bytes and throughputs, hit rates, sectors per request, tensor-pipe and
SM throughput, achieved occupancy, waves, warp-stall breakdown, and derives:
  ai_dram     FLOP-free proxy: bytes per us (bandwidth) and arithmetic intensity where FLOPs are recorded
  bound       compute | bandwidth | latency  (speed-of-light rule: max(SM%, mem%) >= 60 -> the larger one, else latency)

  python ncu_parse.py results/h100_ncu/*.csv --out results/h100_ncu/ncu_kernels.csv
File names follow bench.py ncu runs: ncu_<op>_<attn>_<phase>_<ctx>_<batch>.csv
"""
import argparse
import os
import re

import numpy as np
import pandas as pd

TU = {"ns": 1e-3, "nsecond": 1e-3, "us": 1.0, "usecond": 1.0, "ms": 1e3, "msecond": 1e3, "s": 1e6, "second": 1e6}
BU = {"byte": 1.0, "Kbyte": 1e3, "Mbyte": 1e6, "Gbyte": 1e9, "Tbyte": 1e12,
      "KB": 1e3, "MB": 1e6, "GB": 1e9}
RU = {"byte/second": 1e-9, "Kbyte/second": 1e-6, "Mbyte/second": 1e-3, "Gbyte/second": 1.0, "Tbyte/second": 1e3}

WANT = {  # output column -> candidate ncu metric names (first found wins)
    "dur_us": ["gpu__time_duration.sum"],
    "dram_read_b": ["dram__bytes_read.sum"],
    "dram_write_b": ["dram__bytes_write.sum"],
    "l2_b": ["lts__t_bytes.sum"],
    "l1_b": ["l1tex__t_bytes.sum"],
    "dram_pct": ["gpu__dram_throughput.avg.pct_of_peak_sustained_elapsed",
                 "dram__throughput.avg.pct_of_peak_sustained_elapsed"],
    "mem_pct": ["gpu__compute_memory_throughput.avg.pct_of_peak_sustained_elapsed"],
    "sm_pct": ["sm__throughput.avg.pct_of_peak_sustained_elapsed"],
    "l2_pct": ["lts__throughput.avg.pct_of_peak_sustained_elapsed"],
    "l1_pct": ["l1tex__throughput.avg.pct_of_peak_sustained_active"],
    "tensor_pct": ["sm__pipe_tensor_op_hmma_cycles_active.avg.pct_of_peak_sustained_active",
                   "sm__inst_executed_pipe_tensor_op_hmma.avg.pct_of_peak_sustained_active",
                   "sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_active"],
    "l2_hit_pct": ["lts__t_sector_hit_rate.pct"],
    "l1_hit_pct": ["l1tex__t_sector_hit_rate.pct"],
    "ld_sec_per_req": ["l1tex__average_t_sectors_per_request_pipe_lsu_mem_global_op_ld.ratio"],
    "occ_pct": ["sm__warps_active.avg.pct_of_peak_sustained_active"],
    "occ_theory_pct": ["sm__maximum_warps_per_active_cycle_pct"],
    "waves": ["launch__waves_per_multiprocessor"],
    "grid": ["launch__grid_size"],
    "block": ["launch__block_size"],
    "regs": ["launch__registers_per_thread"],
    "smem_b": ["launch__shared_mem_per_block_static", "launch__shared_mem_per_block_dynamic"],
    "flop_hmma": ["sm__ops_path_tensor_src_bf16_dst_fp32.sum", "sm__inst_executed_pipe_tensor_op_hmma.sum"],
    "fadd": ["smsp__sass_thread_inst_executed_op_fadd_pred_on.sum"],
    "fmul": ["smsp__sass_thread_inst_executed_op_fmul_pred_on.sum"],
    "ffma": ["smsp__sass_thread_inst_executed_op_ffma_pred_on.sum"],
}
STALL = re.compile(r"smsp__average_warps_issue_stalled_(\w+)_per_issue_active\.ratio$")


def read_raw(path):
    raw = pd.read_csv(path, low_memory=False, header=None)
    # files start with ==PROF== lines on some versions: find the header row
    first = raw.index[raw.iloc[:, 0].astype(str).str.contains("ID", na=False)]
    start = int(first[0]) if len(first) else 0
    hdr, unit = list(raw.iloc[start]), list(raw.iloc[start + 1])
    body = raw.iloc[start + 2:].reset_index(drop=True)
    body.columns = hdr
    return body, dict(zip(hdr, unit))


def num(col, u):
    v = pd.to_numeric(col.astype(str).str.replace(",", ""), errors="coerce")
    u = str(u) if u == u else ""
    if u in TU:
        return v * TU[u]
    if u in BU:
        return v * BU[u]
    if u in RU:
        return v * RU[u]
    return v


def parse(path):
    body, unit = read_raw(path)
    m = re.match(r"ncu_(?P<op>[^_]+(?:_mimo)?)_(?P<attn>[^_]+)_(?P<phase>prefill|decode)_(?P<ctx>\d+)_(?P<batch>\d+)",
                 os.path.basename(path))
    meta = m.groupdict() if m else {}
    out = pd.DataFrame({"kernel": body.get("Kernel Name"), "id": body.get("ID")})
    for k, v in meta.items():
        out[k] = int(v) if k in ("ctx", "batch") else v
    out["file"] = os.path.basename(path)
    for col, cands in WANT.items():
        for c in cands:
            if c in body.columns:
                out[col] = num(body[c], unit.get(c)).values
                break
        else:
            out[col] = np.nan
    stalls = {STALL.match(c).group(1): c for c in body.columns if STALL.match(c)}
    for name, c in stalls.items():
        out[f"stall_{name}"] = num(body[c], unit.get(c)).values
    out["dram_b"] = out.dram_read_b.fillna(0) + out.dram_write_b.fillna(0)
    out["dram_gbs"] = out.dram_b / (out.dur_us * 1e3)          # bytes / ns = GB/s
    flops = 2 * out.ffma.fillna(0) + out.fadd.fillna(0) + out.fmul.fillna(0)
    out["fp32_flop"] = flops
    mem = out[["dram_pct", "mem_pct", "l2_pct"]].max(axis=1)
    out["mem_sol_pct"] = mem
    out["bound"] = np.where(np.maximum(out.sm_pct, mem) >= 60,
                            np.where(out.sm_pct >= mem, "compute", "bandwidth"), "latency")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("csvs", nargs="+")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    frames = []
    for p in a.csvs:
        try:
            frames.append(parse(p))
        except Exception as e:
            print(f"skip {p}: {type(e).__name__}: {e}")
    df = pd.concat(frames, ignore_index=True)
    df.to_csv(a.out, index=False)
    print(f"{len(df)} kernels from {len(frames)} files -> {a.out}")


if __name__ == "__main__":
    main()
