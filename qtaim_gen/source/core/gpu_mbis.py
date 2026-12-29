"""The MBIS map and objective on a CUDA device (docs/engine_roadmap/gpu_plan.md, G3b, G3c).

charge_engine._mbis_map_blocks summed over its blocks, as single-pass numba-cuda kernels with
no large temporaries and no scatter-add:

  _share   one thread per grid point: rho0, the sum of the point's shell terms (pairs in list
           order, shells in order, the numba route's cutoffs), then share = w / rho0
  _pieces  the pairs sorted by atom (by point within an atom) and cut into pieces of
           MBIS_PIECE pairs; one thread per piece sums term * share and term * share * d per
           shell
  _sums    one thread per (group of MBIS_GROUP pieces, column), then per (atom, column): an
           atom's pieces in order

  _logterm the objective (charge_engine.mbis_objective): one thread per grid point, w ln(rho0)
           over every atom; _sums then adds each block of points in order

Every sum has a fixed order that depends only on the pair list, so an evaluation repeats bit
for bit on one device. The order differs from the numba route's (per block of points), so the
two agree at roundoff level (perf plan decision P1b).

Imported only for a CUDA device (charge_engine._mbis_cycle): it loads numba.cuda. The arrays
are torch tensors, the kernels run on views of them (CUDA array interface), so a worker has
one device memory pool. With NUMBA_ENABLE_CUDASIM=1 the kernels run on host arrays
(tests/test_gpu_mbis.py).
"""

import math
import threading
import weakref

import numpy as np
import torch
from numba import cuda, float64, njit
from numba.cuda.core import config as cuda_config

from qtaim_gen.source.core.charge_engine import MBIS_DENCUT, MBIS_MAXSHELL

# pairs per piece of an atom's pairs and pieces per group (one device thread sums a piece or a
# group, so both stay short); 64 / 64 was the fastest of 64-512 on an A100 for 10-211 atoms
MBIS_PIECE = 64
MBIS_GROUP = 64

NS = MBIS_MAXSHELL
DENCUT = MBIS_DENCUT

# small grids are meant here: the last sum has one thread per (atom, column)
cuda_config.CUDA_LOW_OCCUPANCY_WARNINGS = 0


@cuda.jit
def _share(pptr, pj, pd, w, amp, sig, dmax, dmax_atom, share):
    ip = cuda.grid(1)
    if ip >= share.shape[0]:
        return
    rho0 = 0.0
    for s in range(pptr[ip], pptr[ip + 1]):
        j = pj[s]
        d = pd[s]
        if d > dmax_atom[j]:
            continue
        for k in range(NS):
            if d > dmax[j, k]:
                continue
            t = amp[j, k] * math.exp(-d / sig[j, k])
            if t < DENCUT:
                continue
            rho0 += t
    share[ip] = w[ip] / rho0 if rho0 > 0.0 else 0.0


@cuda.jit
def _pieces(piece_atom, piece_start, piece_end, sd, sp, share, amp, sig, dmax, dmax_atom, partial):
    g = cuda.grid(1)
    if g >= piece_atom.shape[0]:
        return
    j = piece_atom[g]
    ap = cuda.local.array(NS, float64)
    asg = cuda.local.array(NS, float64)
    for k in range(NS):
        ap[k] = 0.0
        asg[k] = 0.0
    da = dmax_atom[j]
    for s in range(piece_start[g], piece_end[g]):
        d = sd[s]
        if d > da:
            continue
        sh = share[sp[s]]
        for k in range(NS):
            if d > dmax[j, k]:
                continue
            t = amp[j, k] * math.exp(-d / sig[j, k])
            if t < DENCUT:
                continue
            f = t * sh
            ap[k] += f
            asg[k] += f * d
    for k in range(NS):
        partial[g, k] = ap[k]
        partial[g, NS + k] = asg[k]


@cuda.jit
def _sums(start, end, src, dst):
    """dst[q, c] = the sum of src[start[q]:end[q], c], in order."""
    i = cuda.grid(1)
    ncol = dst.shape[1]
    if i >= dst.shape[0] * ncol:
        return
    q = i // ncol
    c = i - q * ncol
    acc = 0.0
    for g in range(start[q], end[q]):
        acc += src[g, c]
    dst[q, c] = acc


@cuda.jit
def _logterm(grel, atcoords, w, amp, sig, dmax, dmax_atom2, term):
    """term[ip, 0] = w ln(rho0) at flat point ip (centre * len(grel) + point), rho0 over every
    atom's shells with charge_engine._mbis_logsum_all's cutoffs; 0 where w is not above 1e-14."""
    ip = cuda.grid(1)
    if ip >= term.shape[0]:
        return
    wv = w[ip]
    if not wv > 1e-14:
        term[ip, 0] = 0.0
        return
    m = grel.shape[0]
    c = ip // m
    i = ip - c * m
    x = grel[i, 0] + atcoords[c, 0]
    y = grel[i, 1] + atcoords[c, 1]
    z = grel[i, 2] + atcoords[c, 2]
    rho0 = 0.0
    for j in range(atcoords.shape[0]):
        dx = x - atcoords[j, 0]
        dy = y - atcoords[j, 1]
        dz = z - atcoords[j, 2]
        d2 = dx * dx + dy * dy + dz * dz
        if d2 > dmax_atom2[j]:
            continue
        d = math.sqrt(d2)
        for k in range(NS):
            if d > dmax[j, k]:
                continue
            t = amp[j, k] * math.exp(-d / sig[j, k])
            if t >= DENCUT:
                rho0 += t
    term[ip, 0] = wv * math.log(max(rho0, 1e-300))


def _cut(ptr, size):
    """Each range ptr[i]:ptr[i + 1] cut into runs of `size` (the last one shorter): the range
    of every run, its start and end, and the runs of each range as a pointer array."""
    n = -(-np.diff(ptr) // size)
    run_ptr = np.concatenate([[0], np.cumsum(n)])
    owner = np.repeat(np.arange(len(n)), n)
    start = ptr[owner] + (np.arange(run_ptr[-1]) - run_ptr[owner]) * size
    return owner, start, np.minimum(start + size, ptr[owner + 1]), run_ptr


@njit(cache=True)
def _by_atom(pptr, pj, pd, nat):
    """The pairs sorted by atom, in point order within an atom (a counting sort; 10 times
    faster than a stable argsort and its gathers): each atom's range, the distances, the
    points."""
    atom_ptr = np.zeros(nat + 1, dtype=np.int64)
    for s in range(len(pj)):
        atom_ptr[pj[s] + 1] += 1
    for a in range(nat):
        atom_ptr[a + 1] += atom_ptr[a]
    cur = atom_ptr[:nat].copy()
    sd = np.empty(len(pj))
    sp = np.empty(len(pj), dtype=np.int32)
    for ip in range(len(pptr) - 1):
        for s in range(pptr[ip], pptr[ip + 1]):
            q = cur[pj[s]]
            sd[q] = pd[s]
            sp[q] = ip
            cur[pj[s]] = q + 1
    return atom_ptr, sd, sp


def _layout(pairs, nat, piece=None, group=None):
    """Host arrays of the fused map for a pair list (charge_engine.mbis_pairs): the pairs by
    point (pptr, pj, pd) and by atom (sd: distance, sp: point), the pieces, the groups of
    pieces and each atom's groups. 24 bytes per pair."""
    pptr, pj, pd, _ = pairs
    atom_ptr, sd, sp = _by_atom(pptr, pj, pd, nat)
    piece_atom, piece_start, piece_end, piece_ptr = _cut(atom_ptr, piece or MBIS_PIECE)
    _, group_start, group_end, group_ptr = _cut(piece_ptr, group or MBIS_GROUP)
    return {
        "pptr": pptr, "pj": pj, "pd": pd,
        "sd": sd, "sp": sp,
        "piece_atom": piece_atom.astype(np.int32), "piece_start": piece_start, "piece_end": piece_end,
        "group_start": group_start, "group_end": group_end,
        "atom_start": group_ptr[:-1].copy(), "atom_end": group_ptr[1:].copy(),
    }


def _launch(kernel, n, threads, *args):
    kernel[(n + threads - 1) // threads, threads](*args)


def _evaluate(a, w, amp, sig, dmax, dmax_atom, share, partial, grouped, total):
    """One map evaluation into total (atoms, 2 * MBIS_MAXSHELL): the new shell populations,
    then the integral part of the new widths. a: the _layout arrays; share, partial, grouped:
    work arrays (points; pieces and groups x 2 * MBIS_MAXSHELL)."""
    _launch(_share, share.shape[0], 256, a["pptr"], a["pj"], a["pd"], w, amp, sig, dmax, dmax_atom, share)
    _launch(_pieces, partial.shape[0], 128, a["piece_atom"], a["piece_start"], a["piece_end"], a["sd"], a["sp"],
            share, amp, sig, dmax, dmax_atom, partial)
    _launch(_sums, grouped.shape[0] * grouped.shape[1], 128, a["group_start"], a["group_end"], partial, grouped)
    _launch(_sums, total.shape[0] * total.shape[1], 64, a["atom_start"], a["atom_end"], grouped, total)


def _objective(grel, coords, w, amp, sig, dmax, dmax_atom2, start, end, term, part):
    """part[b, 0] = the sum of w ln(rho0) over the points start[b]:end[b], in point order."""
    _launch(_logterm, term.shape[0], 256, grel, coords, w, amp, sig, dmax, dmax_atom2, term)
    _launch(_sums, part.shape[0], 128, start, end, term, part)


def _check_device(device):
    index = torch.device(device).index
    if (torch.cuda.current_device() if index is None else index) != cuda.get_current_device().id:
        raise ValueError(f"QTAIM_GEN_DEVICE={device}: the MBIS kernels run on CUDA device "
                         f"{cuda.get_current_device().id}; choose the GPU with CUDA_VISIBLE_DEVICES")


class _MbisLayout:
    """Device copy of a pair list's _layout arrays, the weights and the work arrays, with the
    views the kernels run on."""

    def __init__(self, tmpden, pairs, device):
        _check_device(device)
        nat, npts = tmpden.shape[0], len(pairs[0]) - 1
        self.device = device
        self.tensors = {k: torch.tensor(v, device=device) for k, v in _layout(pairs, nat).items()}
        for name, shape in (("share", npts), ("partial", (len(self.tensors["piece_atom"]), 2 * NS)),
                            ("grouped", (len(self.tensors["group_start"]), 2 * NS)), ("total", (nat, 2 * NS))):
            self.tensors[name] = torch.zeros(shape, dtype=torch.float64, device=device)
        self.views = {k: cuda.as_cuda_array(t, sync=False) for k, t in self.tensors.items()}
        self.weights(tmpden)

    def weights(self, tmpden):
        self.tmpden = weakref.ref(tmpden)
        self.w = torch.tensor(tmpden.reshape(-1), device=self.device)
        self.w_view = cuda.as_cuda_array(self.w, sync=False)


_LAYOUTS = {}  # (id(pair atoms), device) -> _MbisLayout, dropped when the pair list is collected
_LOCK = threading.RLock()  # reentrant: a collection inside the lock may run a finalizer


def mbis_map(tmpden, pairs, amp, sig, dmax, device="cuda"):
    """charge_engine._mbis_map_blocks summed over its blocks, on a CUDA device: the new shell
    populations and the integral part of the new widths. amp, dmax: charge_engine._mbis_amp_dmax
    (dmax -1 for the shells an atom does not have)."""
    key = (id(pairs[1]), str(device))
    with _LOCK:
        lay = _LAYOUTS.get(key)
        if lay is None:
            lay = _LAYOUTS[key] = _MbisLayout(tmpden, pairs, device)
            weakref.finalize(pairs[1], _LAYOUTS.pop, key, None)
        elif lay.tmpden() is not tmpden:
            lay.weights(tmpden)
    table = [torch.tensor(a, device=device) for a in (amp, sig, dmax, dmax.max(axis=1))]
    v = lay.views
    _evaluate(v, lay.w_view, *(cuda.as_cuda_array(t, sync=False) for t in table), v["share"], v["partial"],
              v["grouped"], v["total"])
    total = lay.tensors["total"].cpu().numpy()
    return np.ascontiguousarray(total[:, :NS]), np.ascontiguousarray(total[:, NS:])


def mbis_objective(grel, coords, tmpden, amp, sig, dmax, dmax_atom2, block, device="cuda"):
    """charge_engine.mbis_objective's sum on a CUDA device: w ln(rho0) per point, added per
    block of `block` points in point order on the device and over the blocks on the host,
    the numba route's order."""
    w = None
    with _LOCK:
        for lay in _LAYOUTS.values():
            if lay.tmpden() is tmpden and str(lay.device) == str(device):
                w = lay.w
    if w is None:
        _check_device(device)
        w = torch.tensor(tmpden.reshape(-1), device=device)
    npts = tmpden.size
    start = torch.arange(0, npts, block, device=device)
    end = torch.clamp(start + block, max=npts)
    term = torch.empty((npts, 1), dtype=torch.float64, device=device)
    part = torch.empty((len(start), 1), dtype=torch.float64, device=device)
    table = [torch.tensor(np.ascontiguousarray(a, dtype=np.float64), device=device)
             for a in (grel, coords, amp, sig, dmax, dmax_atom2)]
    grel_v, coords_v, *rest = (cuda.as_cuda_array(t, sync=False) for t in table)
    _objective(grel_v, coords_v, cuda.as_cuda_array(w, sync=False), *rest,
               *(cuda.as_cuda_array(t, sync=False) for t in (start, end, term, part)))
    return float(part.cpu().numpy()[:, 0].sum())

