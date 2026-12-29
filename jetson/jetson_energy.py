"""Jetson Orin power rails -> cumulative energy per rail (replaces NVML's board-energy counter, which Jetson lacks).

The Orin Nano / Orin NX module has a 3-channel INA3221 power monitor (I2C 0x40) exposed through Linux hwmon:
  inN_label   rail name (Orin Nano: VDD_IN = whole module input, VDD_CPU_GPU_CV = CPU + GPU + CV, VDD_SOC)
  inN_input   bus voltage (mV)          currN_input   current (mA)          power = mV * mA / 1000 (mW)
There is no GPU-only rail on the Orin Nano: the GPU shares VDD_CPU_GPU_CV with the CPU cores.

A separate sampler process (no torch, niced, pinned to the last CPU core) reads every rail every `period` seconds,
integrates power over time (trapezoid) and publishes cumulative mJ per rail in a small shared file (seqlock), so
the benchmark process pays no GIL or CPU cost while it times kernels.

  python jetson_energy.py --list            # rails found and their power now
"""
import glob
import json
import mmap
import os
import struct
import subprocess
import sys
import tempfile
import time


def find_rails():
    """{rail label: (voltage file, current file)} for every labelled INA3221 channel (the 'sum of shunt
    voltages' channel is skipped)."""
    bases = set()
    for b in glob.glob("/sys/bus/i2c/drivers/ina3221/*/hwmon/hwmon*"):
        bases.add(os.path.realpath(b))
    for n in glob.glob("/sys/class/hwmon/hwmon*/name"):
        try:
            if open(n).read().strip().startswith("ina3221"):
                bases.add(os.path.realpath(os.path.dirname(n)))
        except OSError:
            pass
    rails = {}
    for b in sorted(bases):
        for lab in sorted(glob.glob(os.path.join(b, "in*_label"))):
            ch = os.path.basename(lab)[2:-len("_label")]
            try:
                name = open(lab).read().strip()
            except OSError:
                continue
            v, i = os.path.join(b, f"in{ch}_input"), os.path.join(b, f"curr{ch}_input")
            if not name or name.lower().startswith("sum") or not (os.path.exists(v) and os.path.exists(i)):
                continue
            rails.setdefault(name, (v, i))
    return rails


def update_interval_ms():
    for b in glob.glob("/sys/bus/i2c/drivers/ina3221/*/hwmon/hwmon*/update_interval"):
        try:
            return int(open(b).read().strip())
        except (OSError, ValueError):
            pass
    return None


def _sampler(path, period, parent, paths):
    """Child process: integrate mW over time into cumulative mJ per rail, publish with a seqlock."""
    try:
        os.nice(10)
    except OSError:
        pass
    try:
        os.sched_setaffinity(0, {max(os.sched_getaffinity(0))})
    except (AttributeError, OSError):
        pass
    n = len(paths)
    fd = os.open(path, os.O_RDWR)
    mm = mmap.mmap(fd, 8 + 8 * (2 * n + 1))
    files = [(open(v, "rb", buffering=0), open(i, "rb", buffering=0)) for v, i in paths]

    def read():
        out = []
        for fv, fi in files:
            fv.seek(0)
            fi.seek(0)
            out.append(int(fv.read()) * int(fi.read()) / 1000.0)  # mV * mA / 1000 = mW
        return out

    acc, k, seq = [0.0] * n, 0, 0
    p0, t0 = read(), time.monotonic()
    fmt = f"<{2 * n + 1}d"
    while True:
        time.sleep(period)
        p1, t1 = read(), time.monotonic()
        dt = t1 - t0
        for j in range(n):
            acc[j] += 0.5 * (p0[j] + p1[j]) * dt  # mW * s = mJ
        k += 1
        seq += 1
        struct.pack_into("<Q", mm, 0, seq)        # odd: being written
        struct.pack_into(fmt, mm, 8, *acc, *p1, float(k))
        seq += 1
        struct.pack_into("<Q", mm, 0, seq)        # even: consistent
        p0, t0 = p1, t1
        if os.getppid() != parent:                # parent gone
            break


class PowerRails:
    """Starts the sampler; mj() -> cumulative mJ per rail (list, same order as .names); mw() -> last mW per rail."""

    def __init__(self, period=0.005, rails=None):
        rails = rails or find_rails()
        if not rails:
            raise RuntimeError("no INA3221 power rails found under /sys/bus/i2c/drivers/ina3221 or /sys/class/hwmon")
        self.names = list(rails)
        self.paths = [rails[k] for k in self.names]
        self.n = len(self.names)
        self.size = 8 + 8 * (2 * self.n + 1)
        fd, self.path = tempfile.mkstemp(prefix="mixscope_power_", suffix=".bin")
        os.write(fd, b"\0" * self.size)
        os.close(fd)
        self.fd = os.open(self.path, os.O_RDONLY)
        self.mm = mmap.mmap(self.fd, self.size, prot=mmap.PROT_READ)
        self.fmt = f"<{2 * self.n + 1}d"
        self.proc = subprocess.Popen([sys.executable, os.path.abspath(__file__), "--sampler", self.path, str(period),
                                      str(os.getpid()), json.dumps(self.paths)], stdin=subprocess.DEVNULL)
        t0 = time.time()
        while self._read()[-1] < 3:
            if self.proc.poll() is not None or time.time() - t0 > 10:
                self.close()
                raise RuntimeError("power sampler produced no samples (permissions on the hwmon files?)")
            time.sleep(0.02)
        import atexit
        atexit.register(self.close)

    def _read(self):
        while True:
            s0 = struct.unpack_from("<Q", self.mm, 0)[0]
            if s0 & 1:
                continue
            vals = struct.unpack_from(self.fmt, self.mm, 8)
            if struct.unpack_from("<Q", self.mm, 0)[0] == s0:
                return vals

    def mj(self):
        return list(self._read()[: self.n])

    def mw(self):
        return list(self._read()[self.n: 2 * self.n])

    def samples(self):
        return int(self._read()[-1])

    def close(self):
        p = getattr(self, "proc", None)
        if p is not None and p.poll() is None:
            p.terminate()
            try:
                p.wait(2)
            except subprocess.TimeoutExpired:
                p.kill()
        try:
            os.remove(self.path)
        except OSError:
            pass


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--sampler":
        _sampler(sys.argv[2], float(sys.argv[3]), int(sys.argv[4]), [tuple(x) for x in json.loads(sys.argv[5])])
    else:
        r = find_rails()
        print("INA3221 update_interval (ms):", update_interval_ms())
        if not r:
            print("no rails found")
            sys.exit(1)
        pr = PowerRails(rails=r)
        a, t0 = pr.mj(), time.time()
        time.sleep(1.0)
        b, dt = pr.mj(), time.time() - t0
        for name, x, y, w in zip(pr.names, a, b, pr.mw()):
            print(f"{name:18s} now {w / 1e3:6.2f} W   mean over 1 s {(y - x) / 1e3 / dt:6.2f} W   ({r[name][0]})")
        print("samples in 1 s:", pr.samples())
        pr.close()
