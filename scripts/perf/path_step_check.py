"""Bond-path end atoms under several engine path step settings, for a few jobs.

Rebuilds each job's wavefunction like scripts/qtaim_verify_stored.py, runs
cp_search.analyze once per setting and prints, for every BCP whose atom pair
differs between settings, the pair each setting gives. "ref" steps 0.01 Bohr.

usage: path_step_check.py --job_file F --root_omol_inputs DIR --orca_2mkl_cmd X --multiwfn_cmd Y [--out F.json]
"""
import argparse
import json
import os
import shutil
import sys
import tempfile
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from qtaim_verify_stored import regenerate_wfx  # noqa: E402

from qtaim_gen.source.core import cp_search  # noqa: E402
from qtaim_gen.source.core.charge_engine import prepare_basis, read_wfx  # noqa: E402

# name: (ENGINE_PATH_NEAR, ENGINE_PATH_STEP, ENGINE_PATH_MAXPT)
SETTINGS = {
    "3a": (np.inf, 0.10, 2000),
    "3b": (0.0, 0.10, 600),
    "near0.3": (0.3, 0.10, 600),
    "near0.5": (0.5, 0.10, 600),
    "near1.0": (1.0, 0.10, 600),
    "ref": (0.0, 0.01, 6000),
}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--job_file", required=True)
    p.add_argument("--root_omol_inputs", required=True)
    p.add_argument("--orca_2mkl_cmd", required=True)
    p.add_argument("--multiwfn_cmd", required=True)
    p.add_argument("--n_threads", type=int, default=4)
    p.add_argument("--timeout", type=float, default=3600)
    p.add_argument("--tmp_dir", default=None)
    p.add_argument("--out", default="path_step_check.json")
    args = p.parse_args()
    jobs = [ln.strip() for ln in open(args.job_file) if ln.strip() and not ln.startswith("#")]
    report = {}
    for job in jobs:
        rel = os.path.relpath(job, args.root_omol_inputs)
        workdir = tempfile.mkdtemp(prefix="path_check_", dir=args.tmp_dir)
        try:
            wfx = read_wfx(regenerate_wfx(job, workdir, args))
            basis = prepare_basis(wfx)
            runs = {}
            for name, (near, step, maxpt) in SETTINGS.items():
                cp_search.ENGINE_PATH_NEAR, cp_search.ENGINE_PATH_STEP, cp_search.ENGINE_PATH_MAXPT = near, step, maxpt
                t0 = time.perf_counter()
                res = cp_search.analyze(wfx, basis)
                b = np.flatnonzero(res["type"] == 1)
                runs[name] = {"pos": res["pos"][b], "atoms": res["bcp_atoms"][b], "rho": res["props"]["rho"][b],
                              "evals": res["path_evaluations"], "s": time.perf_counter() - t0}
            base = runs["ref"]
            rows = []
            for i, x in enumerate(base["pos"]):
                pairs = {}
                for name, r in runs.items():
                    k = int(np.argmin(np.linalg.norm(r["pos"] - x, axis=1)))
                    same = np.linalg.norm(r["pos"][k] - x) < 1e-6
                    pairs[name] = sorted(int(a) for a in r["atoms"][k]) if same else None
                if len({json.dumps(v) for v in pairs.values()}) > 1:
                    rows.append({"bcp_pos_bohr": x.round(6).tolist(), "rho": float(base["rho"][i]), "pairs": pairs})
            report[rel] = {"n_bcp": {n: len(r["pos"]) for n, r in runs.items()},
                           "path_evaluations": {n: r["evals"] for n, r in runs.items()},
                           "s": {n: round(r["s"], 1) for n, r in runs.items()}, "differing_bcps": rows}
            print(json.dumps({rel: report[rel]}), flush=True)
        except Exception as e:
            report[rel] = {"error": f"{type(e).__name__}: {e}"}
            print(json.dumps({rel: report[rel]}), flush=True)
        finally:
            shutil.rmtree(workdir, ignore_errors=True)
    json.dump(report, open(args.out, "w"), indent=1)


if __name__ == "__main__":
    main()
