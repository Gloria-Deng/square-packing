"""sq_struct_lib.py — shared plumbing for the 1119 structure-reorg driver.

Contains only fixed-root file plumbing, local packer binary cfg I/O and small geometry
helpers; the experiment phases live in sq_struct_workers.py, the driver in
sq_struct_1119.py.
"""
import math
import os
import re
import subprocess
import sys

import numpy as np

R = os.environ.get("SQ_ROOT", ".")
_R = os.path.realpath(R)

_p = os.path.realpath(os.path.join(_R, "search"))
if _p == _R or _p.startswith(_R + os.sep):
    if _p not in sys.path:
        sys.path.insert(0, _p)


def safe_path(*parts):
    p = os.path.realpath(os.path.join(_R, *parts))
    if p != _R and not p.startswith(_R + os.sep):
        raise ValueError("path escapes project root: %s" % p)
    return p


def guarded_open(path, mode="r", **kw):
    rp = os.path.realpath(path)
    if rp != _R and not rp.startswith(_R + os.sep):
        raise ValueError("path escapes project root: %s" % path)
    return open(rp, mode, **kw)


def guarded_replace(src, dst):
    for p in (src, dst):
        rp = os.path.realpath(p)
        if rp != _R and not rp.startswith(_R + os.sep):
            raise ValueError("path escapes project root: %s" % p)
    os.replace(os.path.realpath(src), os.path.realpath(dst))


PACKER = safe_path("bin/packer")
BASE = safe_path("out/sq_v47.csv")
OUT_JSON = safe_path("out/struct_1119.json")
WORKDIR = safe_path("struct_1119")
NS_MAX = 1000
EPS_ADOPT = 1e-9


def write_cfg(path, s, arr, frozen=None):
    """local packer binary cfg: head 'n s', rows 'x y theta_degrees[ F]' (F = frozen)."""
    n = len(arr)
    out = ["%d %.17g" % (n, s)]
    for i in range(n):
        x, y, a = float(arr[i, 0]), float(arr[i, 1]), float(arr[i, 2])
        deg = math.degrees(a) % 90.0
        line = "%.17g %.17g %.15g" % (x, y, deg)
        if frozen is not None and frozen[i]:
            line += " F"
        out.append(line)
    tmp = path + ".tmp"
    with guarded_open(tmp, "w") as f:
        f.write("\n".join(out) + "\n")
    guarded_replace(tmp, path)


def read_cfg(path):
    f = guarded_open(path)
    lines = [l.strip() for l in f if l.strip() and not l.strip().startswith("#")]
    f.close()
    head = lines[0].split()
    n, s = int(float(head[0])), float(head[1])
    arr = np.zeros((n, 3))
    k = 0
    for ln in lines[1:]:
        t = ln.split()
        if k >= n:
            break
        arr[k, 0] = float(t[0])
        arr[k, 1] = float(t[1])
        arr[k, 2] = math.radians(float(t[2]) % 90.0)
        k += 1
    if k != n:
        raise ValueError("cfg %s: %d of %d rows" % (path, k, n))
    return arr, s


def run_packer(args, timeout):
    exe = os.path.realpath(PACKER)
    ok_root = exe.startswith(_R + os.sep)
    ok_exe = os.path.exists(exe) and os.access(exe, os.X_OK)
    if not (ok_root and ok_exe):
        raise ValueError("packer binary missing or outside project root")
    try:
        p = subprocess.run([exe] + [str(a) for a in args], shell=False,
                           capture_output=True, text=True, timeout=timeout)
        return (p.stdout or "") + (p.stderr or "")
    except subprocess.TimeoutExpired as e:
        return "TIMEOUT " + str(e.stdout or "")
    except Exception as e:
        return "ERR %r" % (e,)


def parse_E(txt):
    m = re.search(r"E=([-0-9eE+.]+)", txt)
    return float(m.group(1)) if m else None


def packer_present():
    exe = os.path.realpath(PACKER)
    return os.path.exists(exe) and os.access(exe, os.X_OK) and exe.startswith(_R + os.sep)
