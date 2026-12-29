"""charge_engine.run on the numba route and on the QTAIM_GEN_DEVICE route, per wavefunction
(GPU plan, the G3 gate): the MBIS selection on both, the largest difference of every stored
number by key, the run's timings on both routes, and where the MBIS time goes on each (map
evaluations, Jacobian, objective, pair list, device layout, and inside the MBIS step the grid
density, the Becke weights and the fuzzy integration's weights).

    python scripts/perf/gpu_e2e_check.py --device cuda --list wfx.txt --full_set 1 --out e2e.jsonl

The numba route runs at --ref_threads threads (its values do not depend on the thread count),
the device route at 1, as an engine worker does.
"""

import argparse
import json
import os
import time

import numba
import numpy as np

from qtaim_gen.source.core import charge_engine as ce

MBIS_PARTS = {"map": "_mbis_cycle", "jacobian": "_mbis_jacobian", "objective": "mbis_objective", "pairs": "mbis_pairs"}
# counted only inside the MBIS step: run() calls these for other steps too
MBIS_STEP_PARTS = {"density": "density", "becke": "becke_column", "weights": "_hirshfeld_mwfn"}


def _numbers(obj, path=()):
    if isinstance(obj, dict):
        for k, v in obj.items():
            yield from _numbers(v, path + (str(k),))
    elif isinstance(obj, (list, tuple)):
        for i, v in enumerate(obj):
            yield from _numbers(v, path + (str(i),))
    else:
        yield path, obj


def _counted(fn, rec):
    def wrapper(*args, **kwargs):
        t0 = time.perf_counter()
        try:
            return fn(*args, **kwargs)
        finally:
            rec[0] += 1
            rec[1] += time.perf_counter() - t0
    return wrapper


def _in_step(fn, rec, left):
    """_counted while left[0] is not 0: -1 from the MBIS grid to the fit's radial tables, then
    the number of weight evaluations (one per atom) the fuzzy integration still makes. A call
    the function makes to itself is part of the outer one."""
    busy = [False]

    def wrapper(*args, **kwargs):
        if busy[0] or not left[0]:
            return fn(*args, **kwargs)
        busy[0] = True
        t0 = time.perf_counter()
        try:
            return fn(*args, **kwargs)
        finally:
            busy[0] = False
            rec[0] += 1
            rec[1] += time.perf_counter() - t0
            if left[0] > 0:
                left[0] -= 1
    return wrapper


def _marker(fn, left, value):
    def wrapper(*args, **kwargs):
        left[0] = value(*args)
        return fn(*args, **kwargs)
    return wrapper


def _run(path, full_set, device, threads):
    """ce.run on one route: (result, seconds, {part: [calls, seconds]} of the MBIS functions)."""
    split = {name: [0, 0.0] for name in (*MBIS_PARTS, *MBIS_STEP_PARTS)}
    saved = {attr: getattr(ce, attr) for attr in (*MBIS_PARTS.values(), *MBIS_STEP_PARTS.values(),
                                                  "mbis_grid_size", "mbis_radial_tables")}
    for name, attr in MBIS_PARTS.items():
        setattr(ce, attr, _counted(saved[attr], split[name]))
    left = [0]
    for name, attr in MBIS_STEP_PARTS.items():
        setattr(ce, attr, _in_step(saved[attr], split[name], left))
    ce.mbis_grid_size = _marker(saved["mbis_grid_size"], left, lambda atnums: -1)
    ce.mbis_radial_tables = _marker(saved["mbis_radial_tables"], left, lambda mshell, pop, sig: len(mshell))
    layout = None
    if device and device.startswith("cuda"):
        from qtaim_gen.source.core import gpu_mbis

        split["layout"] = [0, 0.0]
        layout = gpu_mbis._MbisLayout.__init__
        gpu_mbis._MbisLayout.__init__ = _counted(layout, split["layout"])
    numba.set_num_threads(threads)
    if device:
        os.environ["QTAIM_GEN_DEVICE"] = device
    try:
        t0 = time.perf_counter()
        out = ce.run(path, full_set=full_set)
        return out, time.perf_counter() - t0, split
    finally:
        os.environ.pop("QTAIM_GEN_DEVICE", None)
        for attr, fn in saved.items():
            setattr(ce, attr, fn)
        if layout:
            gpu_mbis._MbisLayout.__init__ = layout


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--device", default="cuda")
    p.add_argument("--list", required=True, help="one orca.wfx path per line")
    p.add_argument("--full_set", type=int, default=1)
    p.add_argument("--ref_threads", type=int, default=numba.get_num_threads())
    p.add_argument("--out", default=None, help="jsonl, one record per wavefunction")
    args = p.parse_args()
    out = open(args.out, "a") if args.out else None
    print("job | atoms | selection numba / device | flip | mbis charge, largest difference e | "
          "largest other difference (key) | numba s (threads) | device route s (1 thread) | "
          "device route MBIS: map calls / map s / jacobian s / objective s / pairs s / layout s / "
          "grid density s / becke s / fuzzy weights s")
    with open(args.list) as f:
        paths = [line.strip() for line in f if line.strip() and not line.startswith("#")]
    for path in paths:
        job = os.path.basename(os.path.dirname(os.path.abspath(path)))
        ref, t_ref, split_ref = _run(path, args.full_set, None, args.ref_threads)
        new, t_new, split_new = _run(path, args.full_set, args.device, 1)
        sel = [(r["_meta"]["mbis_selection"] or {}).get("selected") for r in (ref, new)]
        a, b = dict(_numbers({k: v for k, v in ref.items() if k != "_meta"})), \
            dict(_numbers({k: v for k, v in new.items() if k != "_meta"}))
        worst, mismatch = {}, list(a) != list(b)
        for key, r in a.items():
            v = b.get(key)
            if isinstance(r, float) and isinstance(v, float):
                if not (np.isnan(r) and np.isnan(v)):
                    worst[key[0]] = max(worst.get(key[0], 0.0), abs(r - v))
            elif r != v:
                mismatch = True
        other = max(((v, k) for k, v in worst.items() if not k.startswith("mbis")), default=(0.0, "-"))
        rec = {"job": job, "atoms": len(ref["hirshfeld"]["charge"]),
               "full_set": args.full_set, "device": new["_meta"].get("device"), "selection": sel,
               "flip": sel[0] != sel[1], "mismatch": mismatch, "worst": worst,
               "numba_s": t_ref, "ref_threads": args.ref_threads, "device_s": t_new,
               "timings_numba": ref["_meta"]["timings_s"], "timings_device": new["_meta"]["timings_s"],
               "mbis_cycles": [r["_meta"]["mbis_cycles"] for r in (ref, new)],
               "split_numba": split_ref, "split_device": split_new}
        s = split_new
        print(f"{job} | {rec['atoms']} | {sel[0]} / {sel[1]} | {rec['flip']} | {worst.get('mbis', float('nan')):.1e} | "
              f"{other[0]:.1e} ({other[1]}) | {t_ref:.1f} ({args.ref_threads}) | {t_new:.1f} | "
              f"{s['map'][0]} / {s['map'][1]:.1f} / {s['jacobian'][1]:.1f} / {s['objective'][1]:.1f} / "
              f"{s['pairs'][1]:.1f} / {s.get('layout', [0, 0.0])[1]:.1f} / {s['density'][1]:.1f} / "
              f"{s['becke'][1]:.1f} / {s['weights'][1]:.1f}" + (" | KEYS OR NON-FLOATS DIFFER" if mismatch else ""),
              flush=True)
        if out:
            out.write(json.dumps(rec) + "\n")
            out.flush()


if __name__ == "__main__":
    main()
