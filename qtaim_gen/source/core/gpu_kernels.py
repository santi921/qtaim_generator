"""GPU route of the orbital-value and density-derivative kernels
(docs/engine_roadmap/gpu_plan.md).

torch FP64 versions of charge_engine.orbital_values and qtaim_engine.density_derivatives:
the same Morton-sorted blocks, bounding-box screening, exp cutoff and reductions, with the
primitive values, the matrix products and the per-point reductions on a torch device. The
values agree with the numba route at roundoff level (perf plan decision P1), not bitwise:
exp, the product order inside a primitive, the matrix products and the block size differ in
the last digits. On one device and torch build the output is reproducible (the CPU device
runs on one torch thread for that).

The numba route is the default. The environment variable QTAIM_GEN_DEVICE (a torch device,
e.g. cuda) sends calls of at least charge_engine.GPU_MIN_POINTS points here
(charge_engine.gpu_device). Both functions take any torch device; the tests use "cpu".
"""

import importlib.metadata
import sys
import threading
import weakref

import numpy as np
import torch

from qtaim_gen.source.core.charge_engine import EXP_CUTOFF, _morton_order
from qtaim_gen.source.core.qtaim_engine import _HESS_PAIRS, _edf_kernel, _hess_from6, wavefunction_type

BLOCK_ELEMENTS = 1 << 22  # points x primitives of one block: 32 MB per primitive array on the device
BLOCK_MIN = 256  # points per block, whatever the primitive count
BLOCK_MAX = 8192

_DEVICE_COPIES = {}  # (id(array), device) -> tensor, dropped when the array is collected
_DEVICE_LOCK = threading.RLock()  # reentrant: a collection inside the lock may run a finalizer


def _on_device(array, device):
    """The device copy of a large host array (MO coefficients), made once per array: every
    atom grid of a job reuses it, and it is freed with the host array."""
    key = (id(array), str(device))
    with _DEVICE_LOCK:
        t = _DEVICE_COPIES.get(key)
        if t is None:
            t = _DEVICE_COPIES[key] = torch.tensor(array, device=device)
            weakref.finalize(array, _DEVICE_COPIES.pop, key, None)
    return t


FALLBACKS = {}  # device function name -> calls that ran out of device memory since release()
# called thousands of times per MBIS fit: after an out-of-memory they stay on the numba route
# until the step ends, instead of failing on the device again at every call
FIT_FUNCTIONS = {"mbis_map", "mbis_jac_blocks", "mbis_objective"}
_off = set()  # the FIT_FUNCTIONS on the numba route until end_step()


def _out_of_memory(e):
    """torch.OutOfMemoryError, or a CUDA error that names it."""
    return isinstance(e, torch.OutOfMemoryError) or "out of memory" in str(e).lower()


def on_device(fn, *args):
    """fn(*args), a device function, or None when the device is out of memory: this worker's
    cached device memory is released and the call tried once more; if that fails too the call
    is counted and the caller takes the numba route (the same values within the accepted
    classes). The next call of the function goes to the device again, except for the MBIS
    fit's functions, which stay on the numba route until end_step()."""
    name = fn.__name__
    if name in _off:
        return None
    for _ in range(2):
        try:
            return fn(*args)
        except RuntimeError as e:
            if not _out_of_memory(e):
                raise
        # outside the except block, where the failed call's tensors are no longer referenced
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    FALLBACKS[name] = FALLBACKS.get(name, 0) + 1
    if name in FIT_FUNCTIONS:
        _off.add(name)
    return None


def end_step():
    """At the end of a device step of an engine (the atom-grid passes, an MBIS fit): drop the
    MBIS layouts and give torch's cached device memory back, so a worker holds its pool only
    while it uses the device and not through the host steps that follow; the MBIS fit's
    functions go to the device again."""
    _off.clear()
    mbis = sys.modules.get(__package__ + ".gpu_mbis")  # loaded only for a CUDA device
    if mbis is not None:
        mbis.drop_layouts()
    if torch.cuda.is_available() and torch.cuda.is_initialized():
        torch.cuda.empty_cache()


def release():
    """After an engine's run of a job folder: end_step(), and forget the out-of-memory count,
    which belongs to that run's metadata."""
    end_step()
    FALLBACKS.clear()


def device_info(device):
    """What an engine records in its _meta when it ran with this device; "out_of_memory":
    the device functions with a call that fell back to the numba route in this engine run."""
    dev = torch.device(device)
    info = {"device": str(dev), "torch": torch.__version__}
    if dev.type == "cuda":
        info["name"] = torch.cuda.get_device_name(dev)
        info["numba_cuda"] = importlib.metadata.version("numba-cuda")  # the MBIS map (core/gpu_mbis.py)
    if FALLBACKS:
        info["out_of_memory"] = sorted(FALLBACKS)
    return info


def _primitives(pts, coords, alpha_g, ginv, colg, alpha, base, lmn, npow, nderiv):
    """charge_engine._primitive_block_derivs for one block, as a list of (points, columns)
    tensors: the value; with nderiv >= 1 d/dx, d/dy, d/dz; with nderiv 2 also d2/dx2, d2/dy2,
    d2/dz2, d2/dxdy, d2/dxdz, d2/dydz. coords: the block's centres; alpha_g, ginv: exponent and
    centre of each group; colg, alpha, lmn: group, exponent and powers of each column; base:
    each column's offset into the power table, per axis."""
    d = pts[:, None, :] - coords[None]
    ar2 = (d * d).sum(dim=2)[:, ginv] * alpha_g
    e = torch.where(ar2 > EXP_CUTOFF, 0.0, torch.exp(-ar2))[:, colg]
    # u^0 .. u^(npow - 1) per centre and axis, by repeated multiplication as the numba kernel
    pw = torch.ones(d.shape + (npow,), dtype=d.dtype, device=d.device)
    for p in range(1, npow):
        pw[..., p] = pw[..., p - 1] * d
    pw = pw.reshape(len(pts), d.shape[1] * 3 * npow)

    def power(k, shift):
        # a power below 0 only ever meets a zero factor (l or l (l - 1))
        return pw[:, base[:, k] + (lmn[:, k] + shift).clamp(min=0)]

    f = []
    for k in range(3):
        fl = lmn[:, k].to(d.dtype)
        f0 = power(k, 0)
        fk = [f0]
        if nderiv >= 1:
            fk.append(fl * power(k, -1) - 2.0 * alpha * power(k, 1))
        if nderiv == 2:
            fk.append(fl * (fl - 1.0) * power(k, -2) - 2.0 * alpha * (2.0 * fl + 1.0) * f0
                      + 4.0 * alpha * alpha * power(k, 2))
        f.append(fk)
    x, y, z = f
    xe, ye, ze = x[0] * e, y[0] * e, z[0] * e
    yz, xz, xy = y[0] * ze, x[0] * ze, x[0] * ye
    rows = [x[0] * yz]
    if nderiv >= 1:
        rows += [x[1] * yz, y[1] * xz, z[1] * xy]
    if nderiv == 2:
        rows += [x[2] * yz, y[2] * xz, z[2] * xy, x[1] * y[1] * ze, x[1] * z[1] * ye, y[1] * z[1] * xe]
    return rows


def _primitive_blocks(sorted_pts, coords, basis, nderiv, device):
    """Per block of the sorted points: its slice, the primitive columns whose exp-cutoff
    sphere reaches the block's bounding box (the numba route's screening; a device index
    tensor) and their _primitives rows."""
    if torch.device(device).type == "cpu" and torch.get_num_threads() != 1:
        # the CPU device's last digits depend on torch's thread count
        torch.set_num_threads(1)
    gs, ge, ga, gc = basis["g_start"], basis["g_end"], basis["g_alpha"], basis["g_center"]
    glen = ge - gs
    nprim = len(basis["lmn"])
    block = int(min(BLOCK_MAX, max(BLOCK_MIN, BLOCK_ELEMENTS // max(nprim, 1))))
    npow = int(basis["lmn"].max()) + 1 + nderiv
    pts_d = torch.as_tensor(sorted_pts, device=device)
    coords_d = torch.as_tensor(np.ascontiguousarray(coords, dtype=float), device=device)
    ga_d = torch.as_tensor(np.ascontiguousarray(ga, dtype=float), device=device)
    lmn_d = _on_device(basis["lmn"], device)
    axes = torch.arange(3, device=device)
    for s0 in range(0, len(sorted_pts), block):
        blk = sorted_pts[s0 : s0 + block]
        lo, hi = blk.min(axis=0), blk.max(axis=0)
        d2 = (np.maximum(0.0, np.maximum(lo - coords, coords - hi)) ** 2).sum(axis=1)
        groups = np.flatnonzero(ga * d2[gc] <= EXP_CUTOFF)
        nc = glen[groups]
        cols = np.arange(nc.sum()) + np.repeat(gs[groups] - (np.cumsum(nc) - nc), nc)
        centres, ginv = np.unique(gc[groups], return_inverse=True)
        colg = np.repeat(np.arange(len(groups)), nc)
        # one transfer for the block's index arrays
        sizes = (len(groups), len(centres), len(groups), len(cols), len(cols))
        packed = np.concatenate([groups, centres, ginv, colg, cols]).astype(np.int64)
        groups_d, centres_d, ginv_d, colg_d, cols_d = torch.as_tensor(packed, device=device).split(sizes)
        alpha_g = ga_d[groups_d]
        base = ((ginv_d[colg_d] * 3)[:, None] + axes) * npow
        rows = _primitives(pts_d[s0 : s0 + block], coords_d[centres_d], alpha_g, ginv_d, colg_d,
                           alpha_g[colg_d], base, lmn_d[cols_d], npow, nderiv)
        yield slice(s0, s0 + len(blk)), cols_d, rows


def _host(t, order):
    """A device tensor over the sorted points, as a host array in the caller's point order."""
    a = np.empty(tuple(t.shape))
    a[order] = t.cpu().numpy()
    return a


def orbital_values(pts, coords, basis, cts=(), device="cuda"):
    """charge_engine.orbital_values on a torch device."""
    pts = np.asarray(pts, dtype=float)
    n = len(pts)
    ct = _on_device(basis["ct"], device)
    cts_d = [_on_device(c, device) for c in cts]
    order = _morton_order(pts)
    out = [torch.empty((n, c.shape[1]), dtype=torch.float64, device=device) for c in [ct] + cts_d]
    for sl, cols, rows in _primitive_blocks(np.ascontiguousarray(pts[order]), coords, basis, 0, device):
        for c, o in zip([ct] + cts_d, out):
            o[sl] = rows[0] @ c[cols]
    out = [_host(o, order) for o in out]
    return out if cts else out[0]


def orbital_products(pts, coords, basis, weights, cols=None, cts=(), device="cuda"):
    """Per point, the squared occupied-MO values times each vector of weights (phi^2 @ w, e.g.
    the alpha and beta occupations), taken on the device so that the points x MOs values stay
    there. Also the squared values of the MOs in cols (None: none) and the values of the cts
    orbitals (as orbital_values). Returns (the products, one array per weight vector; the
    squared values or None; the cts values, a list)."""
    pts = np.asarray(pts, dtype=float)
    n = len(pts)
    ct = _on_device(basis["ct"], device)
    cts_d = [_on_device(c, device) for c in cts]
    w = torch.as_tensor(np.stack(weights, axis=1), device=device)
    cols_d = None if cols is None else torch.as_tensor(np.asarray(cols, dtype=np.int64), device=device)
    order = _morton_order(pts)
    prod = torch.empty((n, w.shape[1]), dtype=torch.float64, device=device)
    sel = None if cols is None else torch.empty((n, len(cols_d)), dtype=torch.float64, device=device)
    extra = [torch.empty((n, c.shape[1]), dtype=torch.float64, device=device) for c in cts_d]
    for sl, pcols, rows in _primitive_blocks(np.ascontiguousarray(pts[order]), coords, basis, 0, device):
        phi = rows[0] @ ct[pcols]
        p2 = phi * phi
        prod[sl] = p2 @ w
        if sel is not None:
            sel[sl] = p2[:, cols_d]
        for c, o in zip(cts_d, extra):
            o[sl] = rows[0] @ c[pcols]
    prod = _host(prod, order)
    return ([np.ascontiguousarray(prod[:, i]) for i in range(prod.shape[1])],
            None if sel is None else _host(sel, order), [_host(o, order) for o in extra])


def density_derivatives(pts, wfx, basis, hessian=True, elf_only=False, phi2=False, cts=(), extras=True,
                        device="cuda"):
    """qtaim_engine.density_derivatives on a torch device: the same options, keys and shapes.
    The EDF core density is added on the host by the numba route's kernel."""
    phi2_cols = None if isinstance(phi2, bool) else torch.as_tensor(np.asarray(phi2, dtype=np.int64), device=device)
    phi2 = phi2_cols is not None or phi2
    pts = np.ascontiguousarray(pts, dtype=float)
    n = len(pts)
    coords = wfx["coords"]
    second = hessian and not elf_only
    full = hessian or elf_only
    if (phi2 or cts) and not (full and extras):
        raise ValueError("phi2 and cts need hessian or elf_only, with extras")

    def f64(a):
        return torch.as_tensor(np.ascontiguousarray(a, dtype=float), device=device)

    def new(*shape):
        return torch.zeros((n,) + shape, dtype=torch.float64, device=device)

    occ, occ_a, occ_b = f64(basis["occ"]), f64(basis["occ_a"]), f64(basis["occ_b"])
    dspin = occ_a - occ_b
    open_shell = wavefunction_type(wfx) not in (0, 3)
    alie_w = None if basis["abs_energy"] is None else f64(basis["abs_energy"] * basis["occ"])
    ct = _on_device(basis["ct"], device)
    cts_d = [_on_device(c, device) for c in cts]

    res = {"rho": new(), "gradient": new(3)}
    if second:
        res["h6"] = new(6)
    if full and extras:
        res.update({"rho_mo": new(), "spin": new(), "grad_mo": new(3), "G_xyz": new(3),
                    "rho_a": new(), "rho_b": new(), "grad_a": new(3), "grad_b": new(3)})
        if second:
            res.update({"K": new(), "alie_num": new()})
    if phi2:
        res["phi2"] = new(ct.shape[1] if phi2_cols is None else len(phi2_cols))
    cts_out = [new(c.shape[1]) for c in cts_d]

    order = _morton_order(pts)
    for sl, cols, rows in _primitive_blocks(np.ascontiguousarray(pts[order]), coords, basis,
                                            2 if second else 1, device):
        C = ct[cols]
        phi = rows[0] @ C
        nphi = phi * occ
        if not full:
            # grad rho = 2 w . grad chi with w = (n phi) C^T: no MO gradients
            w = nphi @ C.T
            res["rho"][sl] = (phi * phi) @ occ
            for k in range(3):
                res["gradient"][sl, k] = 2.0 * (w * rows[1 + k]).sum(dim=1)
            continue
        dphi = [rows[1 + k] @ C for k in range(3)]
        rho_mo = (phi * nphi).sum(dim=1)
        grad_mo = torch.stack([2.0 * (dphi[k] * nphi).sum(dim=1) for k in range(3)], dim=1)
        res["rho"][sl] = rho_mo
        res["gradient"][sl] = grad_mo
        if second:
            w = nphi @ C.T
            for q, (i, j) in enumerate(_HESS_PAIRS.tolist()):
                res["h6"][sl, q] = 2.0 * ((dphi[i] * dphi[j]) @ occ + (w * rows[4 + q]).sum(dim=1))
        if not extras:
            continue
        p2 = phi * phi
        if phi2:
            res["phi2"][sl] = p2 if phi2_cols is None else p2[:, phi2_cols]
        for c, o in zip(cts_d, cts_out):
            o[sl] = rows[0] @ c[cols]
        res["rho_mo"][sl] = rho_mo
        res["grad_mo"][sl] = grad_mo
        res["spin"][sl] = p2 @ dspin
        for k in range(3):
            res["G_xyz"][sl, k] = 0.5 * ((dphi[k] * dphi[k]) @ occ)
        if second:
            res["K"][sl] = -0.5 * (w * (rows[4] + rows[5] + rows[6])).sum(dim=1)
            if alie_w is not None:
                res["alie_num"][sl] = p2 @ alie_w
        if open_shell:
            res["rho_a"][sl] = p2 @ occ_a
            res["rho_b"][sl] = p2 @ occ_b
            for k in range(3):
                dp = dphi[k] * phi
                res["grad_a"][sl, k] = 2.0 * (dp @ occ_a)
                res["grad_b"][sl, k] = 2.0 * (dp @ occ_b)

    # the numba route's keys, in its order
    h6 = _host(res.pop("h6"), order) if second else np.zeros((n, 6))
    out = {"rho": _host(res.pop("rho"), order), "gradient": _host(res.pop("gradient"), order)}
    out.update({key: _host(val, order) for key, val in res.items()})
    if cts:
        out["cts"] = [_host(o, order) for o in cts_out]
    if len(wfx["edf_center"]):
        _edf_kernel(pts, coords, wfx["edf_center"], wfx["edf_exp"], wfx["edf_coef"], out["rho"], out["gradient"], h6)
    if second:
        out["hessian"] = _hess_from6(h6)
    return out
