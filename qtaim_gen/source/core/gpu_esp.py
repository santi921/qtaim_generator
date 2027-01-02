"""The electronic ESP on a CUDA device (docs/engine_roadmap/gpu_plan.md, G5).

esp._esp_e_blocked as one numba-cuda kernel: one thread per point, the pairs in list order
inside the thread, so a point's sum has the numba route's order and an evaluation repeats bit
for bit on one device. The Boys function and the Hermite orders 0-6 are that kernel's
arithmetic (orders 3-6: core/gpu_esp_contract.py, esp_contract.py's statements for one
point). Orders 7-10 use the closed form of the McMurchie-Davidson recursion,

  R^0_tuv = sum_ijk a(t,i) a(u,j) a(v,k) X^(t-2i) Y^(u-2j) Z^(v-2k) G_(t+u+v-i-j-k),
  G_m = (-2p)^m F_m,  a(t,i) = t! / (2^i i! (t-2i)!),

whose per-thread state is three small tables (the recursion keeps 1,001 values at order 10).
The two routes agree at roundoff level (perf plan decision P1).

Imported only for a CUDA device (esp.electrostatic_potential): it loads numba.cuda. With
NUMBA_ENABLE_CUDASIM=1 the kernel runs on host arrays (tests/test_gpu_esp.py).
"""

import math

import numpy as np
import torch
from numba import cuda, float64

from qtaim_gen.source.core.esp import _INV_FACT, _RDEN, BOYS_TABLE_STEP, FAR_T, NEAR_EXP, NEAR_TABLE
from qtaim_gen.source.core.esp_hermite import LMAX_PAIR
from qtaim_gen.source.core.gpu_esp_contract import contract3, contract4, contract5, contract6

ESP_CHUNK = 1 << 16  # points per kernel launch
ESP_THREADS = 128

NL = LMAX_PAIR + 1
NH = LMAX_PAIR // 2 + 1
STEP = float(BOYS_TABLE_STEP)
INV_STEP = 1.0 / STEP
HALF_SQRT_PI = 0.5 * math.sqrt(math.pi)
I2, I3, I4, I5, I6, I7 = (float(_INV_FACT[k]) for k in range(2, 8))


@cuda.jit(device=True, inline="always")
def _axis(x, n, a):
    """a[t, i] = a(t, i) x^(t - 2i) for t <= n, by a(t, i) = a(t-1, i) + (t-1) a(t-2, i-1)."""
    a[0, 0] = 1.0
    if n >= 1:
        a[1, 0] = x
    for t in range(2, n + 1):
        a[t, 0] = x * a[t - 1, 0]
        for i in range(1, t // 2 + 1):
            v = (t - 1) * a[t - 2, i - 1]
            if 2 * i <= t - 1:
                v += x * a[t - 1, i]
            a[t, i] = v


# cached on disk: compiling it takes about 11 s a process. numba keys the cache on this file
# only, so touch it after regenerating gpu_esp_contract.py
@cuda.jit(cache=True)
def _esp_e(pts, p_exp, p_ctr, pref, L, off, D, tabt, etab, rden, far_t, out):
    ip = cuda.grid(1)
    if ip >= out.shape[0]:
        return
    cx = pts[ip, 0]
    cy = pts[ip, 1]
    cz = pts[ip, 2]
    F = cuda.local.array(NL, float64)
    ax = cuda.local.array((NL, NH), float64)
    ay = cuda.local.array((NL, NH), float64)
    az = cuda.local.array((NL, NH), float64)
    total = 0.0
    for k in range(p_exp.shape[0]):
        p = p_exp[k]
        x = p_ctr[k, 0] - cx
        y = p_ctr[k, 1] - cy
        z = p_ctr[k, 2] - cz
        t = p * (x * x + y * y + z * z)
        N = L[k]
        if t >= far_t[N]:
            hh = 1.0 / t
            f = HALF_SQRT_PI * math.sqrt(hh)
            F[0] = f
            h = 0.5 * hh
            for m in range(N):
                f = (2.0 * m + 1.0) * f * h
                F[m + 1] = f
        else:
            j = int(t * INV_STEP + 0.5)
            dx = j * STEP - t
            s = tabt[N + 7, j] * I7
            s = tabt[N + 6, j] * I6 + dx * s
            s = tabt[N + 5, j] * I5 + dx * s
            s = tabt[N + 4, j] * I4 + dx * s
            s = tabt[N + 3, j] * I3 + dx * s
            s = tabt[N + 2, j] * I2 + dx * s
            s = tabt[N + 1, j] + dx * s
            f = tabt[N, j] + dx * s
            F[N] = f
            if N > 0:
                e = I7
                e = I6 + dx * e
                e = I5 + dx * e
                e = I4 + dx * e
                e = I3 + dx * e
                e = I2 + dx * e
                e = 1.0 + dx * e
                e = etab[j] * (1.0 + dx * e)
                t2 = 2.0 * t
                for m in range(N, 0, -1):
                    f = (t2 * f + e) * rden[m]
                    F[m - 1] = f
        base = off[k]
        pk = pref[k]
        if N == 0:
            total += pk * D[base] * F[0]
        elif N == 1:
            a1 = -2.0 * p * pk
            total += pk * D[base] * F[0] + F[1] * (a1 * D[base + 1] * x + a1 * D[base + 2] * y + a1 * D[base + 3] * z)
        elif N == 2:
            a1 = -2.0 * p * pk
            a2 = 4.0 * p * p * pk
            dt = a1 * (D[base + 4] + D[base + 7] + D[base + 9])
            total += (pk * D[base] * F[0]
                      + F[1] * (a1 * D[base + 1] * x + a1 * D[base + 2] * y + a1 * D[base + 3] * z + dt)
                      + F[2] * (x * (a2 * D[base + 4] * x + a2 * D[base + 5] * y + a2 * D[base + 6] * z)
                                + y * (a2 * D[base + 7] * y + a2 * D[base + 8] * z) + a2 * D[base + 9] * z * z))
        elif N == 3:
            total += contract3(x, y, z, F, D, base, pk, p)
        elif N == 4:
            total += contract4(x, y, z, F, D, base, pk, p)
        elif N == 5:
            total += contract5(x, y, z, F, D, base, pk, p)
        elif N == 6:
            total += contract6(x, y, z, F, D, base, pk, p)
        else:
            fac = 1.0
            for m in range(N + 1):
                F[m] = fac * F[m]
                fac *= -2.0 * p
            _axis(x, N, ax)
            _axis(y, N, ay)
            _axis(z, N, az)
            s = 0.0
            q = base
            # the Hermite indices in esp_hermite's order: by total order, t and then u descending
            for so in range(N + 1):
                for tt in range(so, -1, -1):
                    for uu in range(so - tt, -1, -1):
                        vv = so - tt - uu
                        d = D[q]
                        q += 1
                        if d == 0.0:
                            continue
                        r = 0.0
                        for i in range(tt // 2 + 1):
                            a = ax[tt, i]
                            for jj in range(uu // 2 + 1):
                                b = a * ay[uu, jj]
                                for kk in range(vv // 2 + 1):
                                    r += b * az[vv, kk] * F[so - i - jj - kk]
                        s += d * r
            total += pk * s
    out[ip] = -total


def esp_e_points(pts, pairs, device="cuda"):
    """esp._esp_e_blocked's sum at pts for the pairs of esp.esp_pairs, on a CUDA device: the
    electronic ESP, a launch per ESP_CHUNK points."""
    from qtaim_gen.source.core.gpu_mbis import _check_device, _launch

    _check_device(device)
    tables = [torch.tensor(np.ascontiguousarray(a), device=device)
              for a in (*pairs, NEAR_TABLE, NEAR_EXP, _RDEN, FAR_T)]
    views = [cuda.as_cuda_array(t, sync=False) for t in tables]
    pts = np.ascontiguousarray(pts, dtype=np.float64)
    out = np.empty(len(pts))
    for s0 in range(0, len(pts), ESP_CHUNK):
        p = torch.tensor(pts[s0:s0 + ESP_CHUNK], device=device)
        o = torch.empty(len(p), dtype=torch.float64, device=device)
        _launch(_esp_e, len(p), ESP_THREADS, cuda.as_cuda_array(p, sync=False), *views,
                cuda.as_cuda_array(o, sync=False))
        out[s0:s0 + ESP_CHUNK] = o.cpu().numpy()
    return out
