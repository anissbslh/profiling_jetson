"""validate.py (released checkpoints: TTFT, TPOT, peak memory) on a Jetson Orin.

  python jetson/jetson_validate.py --models Qwen/Qwen3-0.6B --impl sdpa --batch 1,2,4 --ctx 128,...,16384 --out ...
Same script as on the A100 / H100 (harness/validate.py); here the allocator is capped below free memory first, so a
too-large point fails with a CUDA out-of-memory error instead of the Linux OOM killer. --impl defaults to sdpa.
"""
import os
import runpy
import sys
import warnings

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
warnings.filterwarnings("ignore", message=r".*Found GPU.*compute capability.*")

if __name__ == "__main__":
    import jetson_patch as JP
    JP.cap_memory()
    argv = sys.argv[1:]
    if "--impl" not in argv:
        argv += ["--impl", "sdpa"]
    path = os.path.join(JP.HARNESS, "validate.py")
    sys.path.insert(0, JP.HARNESS)
    sys.argv = [path] + argv
    runpy.run_path(path, run_name="__main__")
