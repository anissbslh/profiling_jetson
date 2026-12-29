"""bench.py on a Jetson Orin: same arguments as harness/bench.py, with the patches of jetson_patch.py.

  python jetson/jetson_bench.py --level block --ops gdn --out results/jetson_main --energy 3
--attn defaults to MIXSCOPE_ATTN (default 'sdpa'); pass --attn fa2 if FlashAttention-2 was built (setup/02b).
Not with --ncu / --trace: the memory cap and journal stay on, the energy sampler is not started.
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

if __name__ == "__main__":
    import jetson_patch as JP
    bench = JP.apply()
    argv = sys.argv[1:]
    if "--attn" not in argv:
        argv += ["--attn", os.environ.get("MIXSCOPE_ATTN", "sdpa")]
    JP.cap_memory()
    if not any(a in argv for a in ("--ncu", "--trace")):
        out = argv[argv.index("--out") + 1] if "--out" in argv else "results/a100_main"
        os.makedirs(out, exist_ok=True)
        JP.recover_journal(bench)
    sys.argv = [os.path.join(JP.HARNESS, "bench.py")] + argv
    bench.main()
