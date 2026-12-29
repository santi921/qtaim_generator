"""Kernel benchmark of the GPU route (docs/engine_roadmap/gpu_plan.md, steps G2 and G3).

Per wavefunction, the charge engine's grid passes on a few 75 x 434 atom grids and the MBIS map
on the MBIS charge grid, by the numba route (on the threads numba has; 1 for a core-equivalent
figure) and through the QTAIM_GEN_DEVICE switch: agreement, seconds, the device route's split
and its peak device memory.

    NUMBA_NUM_THREADS=1 python scripts/perf/gpu_kernel_bench.py --device cuda --list wfx.txt --out bench.jsonl

Passes, as the charge engine calls them: density = density_pass with 4 Fukui columns (full_set 0);
elf = density_derivatives(elf_only, 4 phi2 columns) (full_set 1); hessian = density_derivatives()
(CP properties, full_set 2); mbis_map = one evaluation of the MBIS map (_mbis_cycle);
mbis_objective and mbis_jacobian = one call of mbis_objective and of _mbis_jacobian_matrix.
"""

import argparse
import json
import os
import time

import numpy as np
import torch

from qtaim_gen.source.core import charge_engine as ce
from qtaim_gen.source.core import gpu_kernels as gk
from qtaim_gen.source.core import qtaim_engine as qe


def _sync(device):
    if torch.device(device).type == "cuda":
        torch.cuda.synchronize(device)


def _timed(fn, name, device, split):
    """fn with its synchronized device time added to split[name]."""
    def wrapper(*args, **kwargs):
        _sync(device)
        t0 = time.perf_counter()
        out = fn(*args, **kwargs)
        _sync(device)
        split[name] += time.perf_counter() - t0
        return out
    return wrapper


def _on(device, fn, *args):
    """fn(*args) through the switch: on the device, or on the numba route (device None)."""
    if device:
        os.environ["QTAIM_GEN_DEVICE"] = device
    else:
        os.environ.pop("QTAIM_GEN_DEVICE", None)
    try:
        return fn(*args)
    finally:
        os.environ.pop("QTAIM_GEN_DEVICE", None)


def _worst(new, ref):
    """Largest difference over the largest reference value, over the arrays of a pass."""
    if isinstance(ref, tuple):
        new, ref = ({"rho": x[0], "spin": x[1], "phi2": x[2]} for x in (new, ref))
    rho = np.abs(ref.get("rho_mo", ref["rho"])).max()
    worst = 0.0
    for key, r in ref.items():
        # the spin density is a difference of terms as large as the density
        scale = rho if key == "spin" else np.abs(r).max()
        if scale > 0:
            worst = max(worst, float(np.abs(new[key] - r).max() / scale))
    return worst


def _mbis_problem(wfx, basis, device):
    """The MBIS charge-grid fit: Becke-weighted density (built on the device), pair list, guess."""
    atnums, coords = wfx["atnums"], wfx["coords"]
    rinv, aij = ce.becke_pair_tables(atnums, coords)
    grid, wts = ce.multiwfn_atom_grid(*ce.mbis_grid_size(atnums), 10.0)
    td = np.zeros((len(atnums), len(wts)))
    for b in range(len(atnums)):
        pts = grid + coords[b]
        rho = _on(device, ce.density, pts, coords, basis, wfx)[0]
        td[b] = ce._becke(pts, coords, rinv, aij, ce.BECKE_TOL)[:, b] * wts * rho
    return td, ce.mbis_pairs(grid, coords, td, atnums), ce.mbis_guesses(atnums)[0][1]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--device", default="cuda")
    p.add_argument("--list", required=True, help="one orca.wfx path per line")
    p.add_argument("--atoms", type=int, default=3, help="atom grids per wavefunction, evenly spaced")
    p.add_argument("--mbis", type=int, default=5, help="timed MBIS map evaluations per wavefunction (0: skip)")
    p.add_argument("--passes", default="density,elf,hessian", help="grid passes to run, comma separated (may be empty)")
    p.add_argument("--block_elements", type=int, default=None, help="gpu_kernels.BLOCK_ELEMENTS")
    p.add_argument("--block_max", type=int, default=None, help="gpu_kernels.BLOCK_MAX")
    p.add_argument("--out", default=None, help="jsonl, one record per wavefunction and pass")
    args = p.parse_args()
    if args.block_elements:
        gk.BLOCK_ELEMENTS = args.block_elements
    if args.block_max:
        gk.BLOCK_MAX = args.block_max
    device = args.device
    cuda = torch.device(device).type == "cuda"
    import numba

    print(f"device {gk.device_info(device)}; numba {numba.__version__}, {numba.get_num_threads()} threads; "
          f"block elements {gk.BLOCK_ELEMENTS}, block max {gk.BLOCK_MAX}")
    split = {"primitives": 0.0, "to_host": 0.0}
    gk._primitives = _timed(gk._primitives, "primitives", device, split)
    gk._host = _timed(gk._host, "to_host", device, split)
    passes = {
        "density": lambda pts, wfx, basis, cols: ce.density_pass(pts, wfx["coords"], basis, wfx, cols)[:3],
        "elf": lambda pts, wfx, basis, cols: qe.density_derivatives(pts, wfx, basis, elf_only=True, phi2=cols),
        "hessian": lambda pts, wfx, basis, cols: qe.density_derivatives(pts, wfx, basis),
    }
    passes = {k: v for k, v in passes.items() if k in args.passes.split(",")}
    grid, _ = ce.multiwfn_atom_grid(75, 434, 10.0)
    print("job | atoms | primitives | occupied MOs | pass | numba s | device s | ratio | primitives % | "
          "to host % | peak device GB | largest relative difference | note")
    out = open(args.out, "a") if args.out else None

    def report(rec, note=""):
        peak = "-" if rec["peak_gb"] is None else f"{rec['peak_gb']:.2f}"
        print(f"{rec['job']} | {rec['atoms']} | {rec['primitives']} | {rec['mos']} | {rec['pass']} | "
              f"{rec['numba_s']:.4f} | {rec['device_s']:.4f} | {rec['numba_s'] / rec['device_s']:.1f} | "
              f"{100 * rec['primitives_share']:.0f} | {100 * rec['to_host_share']:.0f} | {peak} | "
              f"{rec['worst_rel']:.1e} | {note}", flush=True)
        if out:
            out.write(json.dumps(rec) + "\n")
            out.flush()

    with open(args.list) as f:
        paths = [line.strip() for line in f if line.strip() and not line.startswith("#")]
    for path in paths:
        wfx = ce.read_wfx(path)
        basis = ce.prepare_basis(wfx)
        nat = len(wfx["atnums"])
        centres = np.unique(np.linspace(0, nat - 1, min(args.atoms, nat)).astype(int))
        cols = np.arange(min(4, basis["ct"].shape[1]))
        base = {
            "job": os.path.basename(os.path.dirname(os.path.abspath(path))), "atoms": nat,
            "primitives": int(basis["ct"].shape[0]), "mos": int(basis["ct"].shape[1]),
            "numba_threads": numba.get_num_threads(), "block_elements": gk.BLOCK_ELEMENTS, "block_max": gk.BLOCK_MAX,
            **gk.device_info(device),
        }
        for label, fn in passes.items():
            # compile, load the device copies, start the device
            _on(None, fn, grid[:64] + wfx["coords"][0], wfx, basis, cols)
            _on(device, fn, grid[:4096] + wfx["coords"][0], wfx, basis, cols)
            if cuda:
                torch.cuda.reset_peak_memory_stats(device)
            split.update(primitives=0.0, to_host=0.0)
            t_ref = t_dev = worst = 0.0
            for b in centres:
                pts = grid + wfx["coords"][b]
                t0 = time.perf_counter()
                ref = _on(None, fn, pts, wfx, basis, cols)
                t_ref += time.perf_counter() - t0
                _sync(device)
                t0 = time.perf_counter()
                new = _on(device, fn, pts, wfx, basis, cols)
                _sync(device)
                t_dev += time.perf_counter() - t0
                worst = max(worst, _worst(new, ref))
                del ref, new
            report({**base, "pass": label, "grids": len(centres), "numba_s": t_ref / len(centres),
                    "device_s": t_dev / len(centres), "primitives_share": split["primitives"] / t_dev,
                    "to_host_share": split["to_host"] / t_dev,
                    "peak_gb": torch.cuda.max_memory_allocated(device) / 2**30 if cuda else None, "worst_rel": worst},
                   "per atom grid")

        if not args.mbis or ce.ecp_atoms_without_edf(wfx) or int(wfx["atnums"].max()) > ce.MBIS_MAX_Z:
            continue
        t0 = time.perf_counter()
        td, pairs, (mshell, pop, sig) = _mbis_problem(wfx, basis, device)
        t_grid = time.perf_counter() - t0
        if cuda:
            torch.cuda.reset_peak_memory_stats(device)
        t0 = time.perf_counter()
        _on(device, ce._mbis_cycle, td, pairs, mshell, pop, sig)
        _sync(device)
        t_setup = time.perf_counter() - t0
        t_ref = t_dev = worst = 0.0
        repeats = True
        for _ in range(args.mbis):
            t0 = time.perf_counter()
            ref = _on(None, ce._mbis_cycle, td, pairs, mshell, pop, sig)
            t_ref += time.perf_counter() - t0
            _sync(device)
            t0 = time.perf_counter()
            new = _on(device, ce._mbis_cycle, td, pairs, mshell, pop, sig)
            _sync(device)
            t_dev += time.perf_counter() - t0
            again = _on(device, ce._mbis_cycle, td, pairs, mshell, pop, sig)
            repeats = repeats and all(np.array_equal(a, b) for a, b in zip(again, new))
            worst = max(worst, *(float(np.abs(a - b).max() / np.abs(b).max()) for a, b in zip(new, ref)))
            pop, sig = _on(None, ce._mbis_step, td, pairs, mshell, pop, sig)
        report({**base, "pass": "mbis_map", "evaluations": args.mbis, "pairs": int(len(pairs[1])),
                "grid_points": int(td.size), "numba_s": t_ref / args.mbis, "device_s": t_dev / args.mbis,
                "primitives_share": 0.0, "to_host_share": 0.0, "setup_s": t_setup, "grid_s": t_grid,
                "repeats_bitwise": bool(repeats),
                "peak_gb": torch.cuda.max_memory_allocated(device) / 2**30 if cuda else None, "worst_rel": worst},
               f"per evaluation; {len(pairs[1])} pairs; first device call {t_setup:.2f} s; "
               f"repeats bit for bit: {repeats}")

        # the objective and the Jacobian at the parameters the iteration reached; second calls
        mgrid = ce.multiwfn_atom_grid(*ce.mbis_grid_size(wfx["atnums"]), 10.0)[0]
        calls = {"mbis_objective": (ce.mbis_objective, (mgrid, wfx["coords"], td, wfx["atnums"], mshell, pop, sig),
                                    lambda x: np.array([x])),
                 "mbis_jacobian": (ce._mbis_jacobian_matrix, (td, pairs, wfx["coords"], mshell, pop, sig),
                                   lambda x: x[1].toarray())}
        ref = new = None
        for name, (fn, fargs, values) in calls.items():
            if _on(None, fn, *fargs) is None:
                continue
            t0 = time.perf_counter()
            ref = values(_on(None, fn, *fargs))
            t_ref = time.perf_counter() - t0
            _on(device, fn, *fargs)
            _sync(device)
            if cuda:
                torch.cuda.reset_peak_memory_stats(device)
            t0 = time.perf_counter()
            new = values(_on(device, fn, *fargs))
            _sync(device)
            t_dev = time.perf_counter() - t0
            repeats = bool(np.array_equal(values(_on(device, fn, *fargs)), new))
            report({**base, "pass": name, "numba_s": t_ref, "device_s": t_dev, "primitives_share": 0.0,
                    "to_host_share": 0.0, "repeats_bitwise": repeats,
                    "peak_gb": torch.cuda.max_memory_allocated(device) / 2**30 if cuda else None,
                    "worst_rel": float(np.abs(new - ref).max() / np.abs(ref).max())},
                   f"per call; repeats bit for bit: {repeats}")
        # the next job's peak memory must not include this job's pair list on the device
        del calls, fn, fargs, values, ref, new, td, pairs


if __name__ == "__main__":
    main()
