"""usage: gpu_bench_prep.py JOB_DIR OUT_DIR
orca.wfx of a raw job folder for scripts/perf/gpu_kernel_bench.py, written to OUT_DIR/<job name>/:
.gbw.zstd0 / orca.tar.zst unpacked, orca_2mkl ($ORCA_2MKL) when the folder has no molden, native
convert (mode fixed)."""
import glob
import logging
import os
import shutil
import subprocess
import sys
import tempfile

from qtaim_gen.source.core.omol import _native_convert

job, out = os.path.abspath(sys.argv[1]), os.path.join(sys.argv[2], os.path.basename(os.path.abspath(sys.argv[1])))
with tempfile.TemporaryDirectory(dir=os.environ.get("TMPDIR")) as td:
    for f in os.listdir(job):
        p = os.path.join(job, f)
        if not os.path.isfile(p):
            continue
        if f.endswith(".gbw.zstd0"):
            subprocess.run(["unzstd", "-q", "-f", "-o", os.path.join(td, f[: -len(".zstd0")]), p], check=True)
        elif f.endswith(".tar.zst"):
            tar = os.path.join(td, f[: -len(".zst")])
            subprocess.run(["unzstd", "-q", "-f", "-o", tar, p], check=True)
            subprocess.run(["tar", "-xf", tar, "-C", td], check=True)
        elif f.endswith((".molden.input", ".out", ".inp", ".gbw", ".xyz")) and not os.path.exists(os.path.join(td, f)):
            shutil.copy(p, td)
    if not glob.glob(os.path.join(td, "*.molden.input")):
        gbw = [g for g in glob.glob(os.path.join(td, "*.gbw")) if "_atom" not in os.path.basename(g)][0]
        subprocess.run([os.environ["ORCA_2MKL"], os.path.basename(gbw)[:-4], "-molden"], cwd=td, check=True,
                       stdout=subprocess.DEVNULL)
    err = _native_convert(td, "fixed", logging.getLogger("gpu_bench_prep"))
    if err:
        sys.exit(f"{job}: {err}")
    os.makedirs(out, exist_ok=True)
    shutil.copy(os.path.join(td, "orca.wfx"), out)
print(os.path.join(out, "orca.wfx"))
