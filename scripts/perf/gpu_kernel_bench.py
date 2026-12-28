"""Kernel benchmark of the GPU route (docs/engine_roadmap/gpu_plan.md, step G2).

Per wavefunction, the charge engine's main-grid passes on a few 75 x 434 atom grids by the
numba route (on the threads numba has; 1 for a core-equivalent figure) and by a torch device:
agreement, seconds per atom grid, the device route's split and its peak device memory.

    NUMBA_NUM_THREADS=1 python scripts/perf/gpu_kernel_bench.py --device cuda --list wfx.txt --out bench.jsonl

Passes: values = orbital_values (the full_set 0 density pass); elf = density_derivatives(
elf_only, phi2) (the full_set 1 pass); hessian = density_derivatives() (CP properties, full_set 2).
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


def _worst(new, ref):
    """Largest difference over the largest reference value, over the keys of a pass."""
    if not isinstance(ref, dict):
        new, ref = {"phi": new}, {"phi": ref}
    worst = 0.0
    for key, r in ref.items():
        scale = np.abs(ref["rho_mo"] if key == "spin" else r).max()
        if scale > 0:
            worst = max(worst, float(np.abs(new[key] - r).max() / scale))
    return worst


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--device", default="cuda")
    p.add_argument("--list", required=True, help="one orca.wfx path per line")
    p.add_argument("--atoms", type=int, default=3, help="atom grids per wavefunction, evenly spaced")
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
        "values": (lambda pts, wfx, basis: ce.orbital_values(pts, wfx["coords"], basis),
                   lambda pts, wfx, basis: gk.orbital_values(pts, wfx["coords"], basis, device=device)),
        "elf": (lambda pts, wfx, basis: qe.density_derivatives(pts, wfx, basis, elf_only=True, phi2=True),
                lambda pts, wfx, basis: gk.density_derivatives(pts, wfx, basis, elf_only=True, phi2=True,
                                                               device=device)),
        "hessian": (lambda pts, wfx, basis: qe.density_derivatives(pts, wfx, basis),
                    lambda pts, wfx, basis: gk.density_derivatives(pts, wfx, basis, device=device)),
    }
    grid, _ = ce.multiwfn_atom_grid(75, 434, 10.0)
    print("job | atoms | primitives | occupied MOs | pass | numba s/grid | device s/grid | ratio | "
          "primitives % | to host % | peak device GB | largest relative difference")
    out = open(args.out, "a") if args.out else None
    with open(args.list) as f:
        paths = [line.strip() for line in f if line.strip() and not line.startswith("#")]
    for path in paths:
        wfx = ce.read_wfx(path)
        basis = ce.prepare_basis(wfx)
        nat = len(wfx["atnums"])
        centres = np.unique(np.linspace(0, nat - 1, min(args.atoms, nat)).astype(int))
        name = os.path.basename(os.path.dirname(os.path.abspath(path)))
        for label, (ref_fn, dev_fn) in passes.items():
            # compile, load the device copies, start the device
            ref_fn(grid[:64] + wfx["coords"][0], wfx, basis)
            dev_fn(grid[:4096] + wfx["coords"][0], wfx, basis)
            if cuda:
                torch.cuda.reset_peak_memory_stats(device)
            split.update(primitives=0.0, to_host=0.0)
            t_ref = t_dev = worst = 0.0
            for b in centres:
                pts = grid + wfx["coords"][b]
                t0 = time.perf_counter()
                ref = ref_fn(pts, wfx, basis)
                t_ref += time.perf_counter() - t0
                _sync(device)
                t0 = time.perf_counter()
                new = dev_fn(pts, wfx, basis)
                _sync(device)
                t_dev += time.perf_counter() - t0
                worst = max(worst, _worst(new, ref))
                del ref, new
            rec = {
                "job": name, "atoms": nat, "primitives": int(basis["ct"].shape[0]), "mos": int(basis["ct"].shape[1]),
                "pass": label, "grids": len(centres), "numba_s": t_ref / len(centres), "device_s": t_dev / len(centres),
                "primitives_share": split["primitives"] / t_dev, "to_host_share": split["to_host"] / t_dev,
                "peak_gb": torch.cuda.max_memory_allocated(device) / 2**30 if cuda else None, "worst_rel": worst,
                "numba_threads": numba.get_num_threads(), "block_elements": gk.BLOCK_ELEMENTS, "block_max": gk.BLOCK_MAX,
                **gk.device_info(device),
            }
            peak = "-" if rec["peak_gb"] is None else f"{rec['peak_gb']:.2f}"
            print(f"{name} | {nat} | {rec['primitives']} | {rec['mos']} | {label} | {rec['numba_s']:.3f} | "
                  f"{rec['device_s']:.3f} | {rec['numba_s'] / rec['device_s']:.1f} | "
                  f"{100 * rec['primitives_share']:.0f} | {100 * rec['to_host_share']:.0f} | {peak} | {worst:.1e}",
                  flush=True)
            if out:
                out.write(json.dumps(rec) + "\n")
                out.flush()


if __name__ == "__main__":
    main()
