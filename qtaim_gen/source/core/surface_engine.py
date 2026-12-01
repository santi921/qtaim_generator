"""ALIE and ESP molecular-surface analysis following Multiwfn 3.8 surfana, as run by
the production other_alie step ("12\\n2\\n2\\n0\\n-1\\n-1\\nq\\n": main function 12,
mapped function 2 = average local ionization energy) and other_esp step
("12\\n0\\n-1\\n-1\\nq\\n": the default mapped function 1, ESP), both on the default
rho = 0.001 a.u. isosurface.

Reproduces, in Multiwfn's order:
  - grid box: atoms +- 1.7 * vdW radius, 0.2 Bohr spacing (ALIE) or 0.25 Bohr
    (ESP), rho incl. EDF at D20.13-rounded coordinates (savecubmat); by default
    only the points marching tetrahedra reads are evaluated (a narrow band around
    the surface, the rest set to inside/outside), band=False evaluates the whole box
  - marching tetrahedra (marchtetra/genvertex: main-axis decomposition, six
    tetrahedra sharing the 4-3 diagonal), one vertex per cut edge placed by three
    bisections plus linear interpolation (vertexinterpolate), and the enclosed
    volume from the pre-merge vertices
  - vertex elimination: greedy merge within half the spacing, then removal of
    vertices with two and then three live neighbours, all serial in index order
  - ALIE = sum n_i |e_i| phi_i^2 / sum n_i phi_i^2 at the surviving vertices (MOs
    only, no EDF), or the total ESP there (core/esp.py, no EDF term), and the
    area-weighted facet statistics

and returns the values the production parser keeps (other.json ALIE_*, ESP_*).

    surface-engine --wfx orca.wfx --out alie.json [--function esp]
"""

import argparse
import json
import os
import sys
import tempfile
import time

from concurrent.futures import ThreadPoolExecutor

import numba
import numpy as np
from numba import njit
from scipy import ndimage

from qtaim_gen.source.core.charge_engine import (
    B2A, EXP_CUTOFF, _edf, _morton_order, _primitive_block, limit_blas_threads, orbital_values, prepare_basis,
    read_wfx,
)
from qtaim_gen.source.data import multiwfn_tables as T

ISOVALUE = 0.001  # surfisoval
SPACING = 0.2  # grdspc for ALIE
ESP_SPACING = 0.25  # grdspc for ESP (imapfunc 1)
SPCMERGERATIO = 0.5  # critmerge = grdspc * spcmergeratio
VDWMULTI = 1.7
NBISEC = 3
AU2EV = 27.2113838  # Multiwfn's au2eV
AVOGADRO = 6.02214179e23  # Multiwfn's avogacst
AU2KCAL = 627.51  # Multiwfn's au2kcal
POLAR_KCAL = 10.0  # surface with |ESP| above this (kcal/mol) is polar

# getvertind: cube corner 1..8 -> (dx, dy, dz) offset from the cube origin
CORNER_OFFSET = np.array(
    [(0, 1, 0), (1, 1, 0), (0, 0, 0), (1, 1, 1), (1, 0, 0), (1, 0, 1), (0, 0, 1), (0, 1, 1)],
    dtype=np.int64,
)
# marchtetra: the six tetrahedra of the main-axis decomposition (1-based corners)
TETRAHEDRA = np.array(
    [(4, 3, 5, 2), (4, 3, 5, 6), (4, 3, 7, 6), (4, 3, 7, 8), (4, 3, 1, 8), (4, 3, 1, 2)],
    dtype=np.int64,
) - 1


EVAL_CHUNK = 32768  # _evaluate's chunk
ORB_BLOCK = 512  # orbital_values' block
BAND_STRIDE = 4  # narrow band: coarse scan of every 4th grid plane
BAND_EXTREMUM_FACTOR = 10.0  # narrow band: coarse density minima inside below 10 x ISOVALUE (maxima outside above / 10) seed


def _evaluate(pts, coords, basis, wfx, with_alie=False, chunk=EVAL_CHUNK):
    """fdens (MO density + EDF), the MO-only density and, with with_alie, the
    ALIE numerator sum |e_i| n_i phi_i^2 (avglocion), in chunks of points."""
    n = len(pts)
    rho_mo = np.empty(n)
    num = np.empty(n) if with_alie else None
    wene = basis["abs_energy"] * basis["occ"] if with_alie else None
    for s0 in range(0, n, chunk):
        phi2 = orbital_values(pts[s0 : s0 + chunk], coords, basis) ** 2
        rho_mo[s0 : s0 + chunk] = phi2 @ basis["occ"]
        if with_alie:
            num[s0 : s0 + chunk] = phi2 @ wene
    rho = rho_mo
    if len(wfx["edf_center"]):
        rho = rho + _edf(np.ascontiguousarray(pts), coords, wfx["edf_center"], wfx["edf_exp"], wfx["edf_coef"])
    return rho, rho_mo, num


# ---------------------------------------------------------------- polygonization


@njit(cache=True)
def _tetravol(ax, ay, az, bx, by, bz, cx, cy, cz, dx_, dy_, dz_):
    """gettetravol: |(a-d).((b-d)x(c-d))|/6, with vecprod's operation order."""
    v1x = ax - dx_
    v1y = ay - dy_
    v1z = az - dz_
    v2x = bx - dx_
    v2y = by - dy_
    v2z = bz - dz_
    v3x = cx - dx_
    v3y = cy - dy_
    v3z = cz - dz_
    px = v2y * v3z - v2z * v3y
    py = -(v2x * v3z - v2z * v3x)
    pz = v2x * v3y - v2y * v3x
    return abs(v1x * px + v1y * py + v1z * pz) / 6.0


@njit(cache=True)
def _add_conn(conn, cpos, i, j):
    """addvtxconn: append j to i and i to j unless i already lists j. Returns
    False when a connection list is full."""
    for k in range(cpos[i]):
        if conn[i, k] == j:
            return True
    if cpos[i] >= conn.shape[1] or cpos[j] >= conn.shape[1]:
        return False
    conn[i, cpos[i]] = j
    cpos[i] += 1
    conn[j, cpos[j]] = i
    cpos[j] += 1
    return True


@njit(cache=True)
def _march(val, iso, org, d, offset, tetra, pos, width):
    """Marching tetrahedra over the boundary cubes in Multiwfn's loop order.

    Builds the vertex list (each as the ordered corner pair vertexinterpolate
    was first called with), facets and vertex connections. Positions are not
    needed for that topology; when pos holds them (second call), also returns the
    enclosed volume accumulated per tetrahedron type as genvertex does.
    Returns ok = False when a connection list overflows `width`."""
    nx, ny, nz = val.shape
    use_pos = pos.shape[0] > 0
    # boundary cubes and their corners (corpos: inside when >= iso)
    inside = val >= iso
    cid = np.full(nx * ny * nz, -1, dtype=np.int64)
    nint = 0
    ncor = 0
    nbnd = 0
    for ix in range(nx - 1):
        for iy in range(ny - 1):
            for iz in range(nz - 1):
                n_in = 0
                for c in range(8):
                    if inside[ix + offset[c, 0], iy + offset[c, 1], iz + offset[c, 2]]:
                        n_in += 1
                if n_in == 8:
                    nint += 1
                elif n_in > 0:
                    nbnd += 1
                    for c in range(8):
                        lin = ((ix + offset[c, 0]) * ny + iy + offset[c, 1]) * nz + iz + offset[c, 2]
                        if cid[lin] < 0:
                            cid[lin] = ncor
                            ncor += 1
    cache = np.full((ncor, 7), -1, dtype=np.int64)
    cap = 7 * nbnd + 16
    vtx_a = np.empty(cap, dtype=np.int64)
    vtx_b = np.empty(cap, dtype=np.int64)
    tri = np.empty((12 * nbnd + 16, 3), dtype=np.int64)
    conn = np.zeros((cap, width), dtype=np.int64)
    cpos = np.zeros(cap, dtype=np.int64)
    nv = 0
    nt = 0
    vol = np.zeros(4)
    ok = True
    vix = np.empty(4, dtype=np.int64)
    viy = np.empty(4, dtype=np.int64)
    viz = np.empty(4, dtype=np.int64)
    itest = np.empty(4, dtype=np.int64)
    newv = np.empty(4, dtype=np.int64)
    pa = np.empty(4, dtype=np.int64)
    pb = np.empty(4, dtype=np.int64)
    for ix in range(nx - 1):
        for iy in range(ny - 1):
            for iz in range(nz - 1):
                n_in = 0
                for c in range(8):
                    if inside[ix + offset[c, 0], iy + offset[c, 1], iz + offset[c, 2]]:
                        n_in += 1
                if n_in == 0 or n_in == 8:
                    continue
                for t in range(6):
                    tot = 0
                    for k in range(4):
                        c = tetra[t, k]
                        vix[k] = ix + offset[c, 0]
                        viy[k] = iy + offset[c, 1]
                        viz[k] = iz + offset[c, 2]
                        itest[k] = 1 if val[vix[k], viy[k], viz[k]] > iso else 0
                        tot += itest[k]
                    if tot == 0:
                        continue
                    if tot == 4:
                        if use_pos:
                            vol[0] += _tetravol(
                                org[0] + vix[0] * d, org[1] + viy[0] * d, org[2] + viz[0] * d,
                                org[0] + vix[1] * d, org[1] + viy[1] * d, org[2] + viz[1] * d,
                                org[0] + vix[2] * d, org[1] + viy[2] * d, org[2] + viz[2] * d,
                                org[0] + vix[3] * d, org[1] + viy[3] * d, org[2] + viz[3] * d,
                            )
                        continue
                    # cut edges in genvertex's call order; the first corner of each
                    # pair is vertexinterpolate's "a" (inside for 1 and 2 inside
                    # corners, the outside one for 3)
                    nnew = 0
                    ione = 0
                    if tot == 1 or tot == 3:
                        want = 1 if tot == 1 else 0
                        for k in range(4):
                            if itest[k] == want:
                                ione = k
                                break
                        for k in range(4):
                            if k != ione:
                                pa[nnew] = ione
                                pb[nnew] = k
                                nnew += 1
                    else:
                        for k in range(4):
                            if itest[k] == 1:
                                for o in range(4):
                                    if itest[o] == 0:
                                        pa[nnew] = k
                                        pb[nnew] = o
                                        nnew += 1
                    # vertexinterpolate for each cut edge, in call order
                    for m in range(nnew):
                        ka = pa[m]
                        kb = pb[m]
                        la_ = (vix[ka] * ny + viy[ka]) * nz + viz[ka]
                        lb_ = (vix[kb] * ny + viy[kb]) * nz + viz[kb]
                        if la_ < lb_:
                            lo = la_
                            code = (vix[kb] - vix[ka]) * 4 + (viy[kb] - viy[ka]) * 2 + (viz[kb] - viz[ka]) - 1
                        else:
                            lo = lb_
                            code = (vix[ka] - vix[kb]) * 4 + (viy[ka] - viy[kb]) * 2 + (viz[ka] - viz[kb]) - 1
                        slot = cid[lo]
                        if cache[slot, code] >= 0:
                            newv[m] = cache[slot, code]
                        else:
                            if nv >= cap:
                                return vtx_a[:0], vtx_b[:0], tri[:0], conn[:0], cpos[:0], vol, nint, False
                            vtx_a[nv] = la_
                            vtx_b[nv] = lb_
                            cache[slot, code] = nv
                            newv[m] = nv
                            nv += 1
                    if tot == 1 or tot == 3:
                        ok = ok and _add_conn(conn, cpos, newv[0], newv[1])
                        ok = ok and _add_conn(conn, cpos, newv[0], newv[2])
                        ok = ok and _add_conn(conn, cpos, newv[1], newv[2])
                        tri[nt, 0] = newv[0]
                        tri[nt, 1] = newv[1]
                        tri[nt, 2] = newv[2]
                        nt += 1
                        if use_pos:
                            k0 = ione
                            cx_ = org[0] + vix[k0] * d
                            cy_ = org[1] + viy[k0] * d
                            cz_ = org[2] + viz[k0] * d
                            p1 = pos[newv[0]]
                            p2 = pos[newv[1]]
                            p3 = pos[newv[2]]
                            v = _tetravol(cx_, cy_, cz_, p1[0], p1[1], p1[2], p2[0], p2[1], p2[2], p3[0], p3[1], p3[2])
                            if tot == 1:
                                vol[1] += v
                            else:
                                whole = _tetravol(
                                    org[0] + vix[0] * d, org[1] + viy[0] * d, org[2] + viz[0] * d,
                                    org[0] + vix[1] * d, org[1] + viy[1] * d, org[2] + viz[1] * d,
                                    org[0] + vix[2] * d, org[1] + viy[2] * d, org[2] + viz[2] * d,
                                    org[0] + vix[3] * d, org[1] + viy[3] * d, org[2] + viz[3] * d,
                                )
                                vol[2] += whole - v
                    else:
                        ok = ok and _add_conn(conn, cpos, newv[0], newv[1])
                        ok = ok and _add_conn(conn, cpos, newv[0], newv[2])
                        ok = ok and _add_conn(conn, cpos, newv[1], newv[3])
                        ok = ok and _add_conn(conn, cpos, newv[2], newv[3])
                        ok = ok and _add_conn(conn, cpos, newv[0], newv[3])
                        tri[nt, 0] = newv[0]
                        tri[nt, 1] = newv[1]
                        tri[nt, 2] = newv[3]
                        nt += 1
                        tri[nt, 0] = newv[0]
                        tri[nt, 1] = newv[2]
                        tri[nt, 2] = newv[3]
                        nt += 1
                        if use_pos:
                            t1 = pa[0]
                            t2 = pa[2]
                            t1x = org[0] + vix[t1] * d
                            t1y = org[1] + viy[t1] * d
                            t1z = org[2] + viz[t1] * d
                            t2x = org[0] + vix[t2] * d
                            t2y = org[1] + viy[t2] * d
                            t2z = org[2] + viz[t2] * d
                            s1 = pos[newv[0]]
                            s2 = pos[newv[1]]
                            s3 = pos[newv[2]]
                            s4 = pos[newv[3]]
                            vol[3] += _tetravol(t1x, t1y, t1z, s1[0], s1[1], s1[2], s3[0], s3[1], s3[2], s4[0], s4[1], s4[2])
                            vol[3] += _tetravol(t1x, t1y, t1z, t2x, t2y, t2z, s1[0], s1[1], s1[2], s4[0], s4[1], s4[2])
                            vol[3] += _tetravol(t2x, t2y, t2z, s1[0], s1[1], s1[2], s2[0], s2[1], s2[2], s4[0], s4[1], s4[2])
    return vtx_a[:nv], vtx_b[:nv], tri[:nt], conn[:nv], cpos[:nv], vol, nint, ok


@njit(cache=True)
def _eliminate(pos, conn, cpos, tri, crit2):
    """Eliminate redundant vertices exactly as surfana (ifelim=1), serial in
    index order: merge each vertex's neighbours closer than critmerge into it
    (moving it to the midpoint; the neighbour loop's trip count is fixed when
    it starts, as in Fortran), remap facets through the merge chain and drop
    degenerate ones, remove vertices with exactly two live neighbours, then
    those with exactly three (adding the triangle of those neighbours), and drop
    facets touching any removed vertex. pos and conn are modified in place."""
    nv = pos.shape[0]
    width = conn.shape[1]
    elim = np.zeros(nv, dtype=np.int64)
    merge = np.arange(nv)
    ok = True
    for i1 in range(nv):
        if elim[i1] == 1:
            continue
        x1 = pos[i1, 0]
        y1 = pos[i1, 1]
        z1 = pos[i1, 2]
        n1 = cpos[i1]
        for j in range(n1):
            i2 = conn[i1, j]
            if elim[i2] == 1:
                continue
            x2 = pos[i2, 0]
            y2 = pos[i2, 1]
            z2 = pos[i2, 2]
            d2 = (x1 - x2) ** 2 + (y1 - y2) ** 2 + (z1 - z2) ** 2
            if d2 < crit2:
                n2 = cpos[i2]
                for k in range(n2):
                    inei = conn[i2, k]
                    if elim[inei] == 1 or inei == i1:
                        continue
                    has = False
                    for t in range(cpos[inei]):
                        nn = conn[inei, t]
                        if elim[nn] == 1:
                            continue
                        if nn == i1:
                            has = True
                    if not has:
                        if cpos[inei] >= width or cpos[i1] >= width:
                            ok = False
                            continue
                        conn[inei, cpos[inei]] = i1
                        cpos[inei] += 1
                        conn[i1, cpos[i1]] = inei
                        cpos[i1] += 1
                merge[i2] = i1
                elim[i2] = 1
                pos[i1, 0] = (x1 + x2) / 2.0
                pos[i1, 1] = (y1 + y2) / 2.0
                pos[i1, 2] = (z1 + z2) / 2.0
                x1 = pos[i1, 0]
                y1 = pos[i1, 1]
                z1 = pos[i1, 2]

    ntri = tri.shape[0]
    alltri = np.empty((ntri + nv, 3), dtype=np.int64)
    alltri[:ntri] = tri
    elimtri = np.zeros(ntri + nv, dtype=np.int64)
    for it in range(ntri):
        for m in range(3):
            while elim[alltri[it, m]] == 1:
                alltri[it, m] = merge[alltri[it, m]]
        if alltri[it, 0] == alltri[it, 1] or alltri[it, 0] == alltri[it, 2] or alltri[it, 1] == alltri[it, 2]:
            elimtri[it] = 1

    for i1 in range(nv):
        if elim[i1] == 1:
            continue
        nlink = 0
        for j in range(cpos[i1]):
            if elim[conn[i1, j]] == 0:
                nlink += 1
            if nlink > 2:
                break
        if nlink == 2:
            elim[i1] = 1
    nt = ntri
    three = np.empty(3, dtype=np.int64)
    for i1 in range(nv):
        if elim[i1] == 1:
            continue
        nlink = 0
        for j in range(cpos[i1]):
            i2 = conn[i1, j]
            if elim[i2] == 0:
                nlink += 1
                if nlink > 3:
                    break
                three[nlink - 1] = i2
        if nlink == 3:
            elim[i1] = 1
            alltri[nt] = three
            elimtri[nt] = 0
            nt += 1
    for it in range(nt):
        if elimtri[it] == 1:
            continue
        for m in range(3):
            if elim[alltri[it, m]] == 1:
                elimtri[it] = 1
                break
    return elim, alltri[:nt], elimtri[:nt], ok


def _bisect_vertices(vtx_a, vtx_b, val, org, coords, basis, wfx, shape, spacing):
    """vertexinterpolate with nbisec=3: bisect the corner pair (a = first
    argument) three times on fdens, then interpolate linearly on the last
    bracket. Corner positions are org + index * spacing (not the rounded grid
    coordinates the corner values came from), as in Multiwfn."""
    _, ny, nz = shape
    ia = np.stack([vtx_a // (ny * nz), (vtx_a // nz) % ny, vtx_a % nz], axis=1)
    ib = np.stack([vtx_b // (ny * nz), (vtx_b // nz) % ny, vtx_b % nz], axis=1)
    a = org + ia * spacing
    b = org + ib * spacing
    flat = val.ravel()
    va = flat[vtx_a].copy()
    vb = flat[vtx_b].copy()
    for _ in range(NBISEC):
        mid = (a + b) / 2.0
        vm, _, _ = _evaluate(mid, coords, basis, wfx)
        to_b = (vm - ISOVALUE) * (va - ISOVALUE) < 0
        b[to_b] = mid[to_b]
        vb[to_b] = vm[to_b]
        a[~to_b] = mid[~to_b]
        va[~to_b] = vm[~to_b]
    with np.errstate(divide="ignore", invalid="ignore"):
        use_a = (vm - ISOVALUE) * (va - ISOVALUE) < 0
        scl_a = (va - ISOVALUE) / (va - vm)
        scl_b = (vb - ISOVALUE) / (vb - vm)
        # both branches are formed; the one np.where discards can be 0/0
        pa = (1 - scl_a[:, None]) * a + scl_a[:, None] * mid
        pb = (1 - scl_b[:, None]) * b + scl_b[:, None] * mid
    return np.where(use_a[:, None], pa, pb)


def _d20_13(v):
    """savecubmat writes each grid coordinate with D20.13 and reads it back."""
    return float(f"{v:.12E}")


def planarity(coords, atnums):
    """Molecular planarity parameter (MPP) and span of deviation from plane (SDP),
    as the production other_geometry step runs them (main function 26-3, calcMPP;
    Lu, J. Mol. Model. 27, 263 (2021)), for all atoms and for the non-H atoms.
    coords in Bohr, results in Angstrom, keyed as parse_other_doc_geometry keys them.

    The plane passes through the centroid; its normal is the left singular vector
    of the centred coordinates with the smallest singular value (ptsfitplane), with
    0 for the singular values missing below 3 atoms. MPP is the RMS and SDP the span
    max(d, 0) - min(d, 0) of the signed distances d to the plane. When the two
    smallest singular values tie (spherical and symmetric tops) the plane is not
    unique: MPP is the same for every choice, SDP is whatever numpy's SVD returns.
    No heavy atoms gives 0 for both, where Multiwfn prints MPP NaN and SDP 0.
    """
    atnums = np.asarray(atnums)
    out = {}
    for tag, sel in (("full", np.ones(len(atnums), bool)), ("heavy", atnums != 1)):
        mpp = sdp = 0.0
        if sel.any():
            x = coords[sel] - coords[sel].mean(axis=0)
            u, s, _ = np.linalg.svd(x.T)
            s = np.concatenate([s, np.zeros(3 - len(s))])
            d = x @ u[:, np.argmin(s)]
            mpp = float(np.sqrt(np.mean(d**2)) * B2A)
            sdp = float((max(d.max(), 0.0) - min(d.min(), 0.0)) * B2A)
        out[f"mpp_{tag}"] = mpp
        out[f"sdp_{tag}"] = sdp
    return out


def _grid_layout(shape, axes, chunk_points):
    """The order the full grid is evaluated in (slabs of x planes, _evaluate's chunks,
    orbital_values' Morton order and blocks): the flat index of every point in that
    order, each point's rank in it, and every block's [start, end) and bounding box."""
    nx, ny, nz = shape
    slab = max(1, chunk_points // (ny * nz))
    yz = np.stack(np.meshgrid(axes[1], axes[2], indexing="ij"), axis=-1).reshape(-1, 2)
    flat_sorted = np.empty(nx * ny * nz, dtype=np.int64)
    b_start, b_end, b_lo, b_hi = [], [], [], []
    pos = 0
    for i0 in range(0, nx, slab):
        xs = axes[0][i0 : i0 + slab]
        pts = np.empty((len(xs) * len(yz), 3))
        pts[:, 0] = np.repeat(xs, len(yz))
        pts[:, 1:] = np.tile(yz, (len(xs), 1))
        for s0 in range(0, len(pts), EVAL_CHUNK):
            sub = pts[s0 : s0 + EVAL_CHUNK]
            order = _morton_order(sub)
            flat_sorted[pos : pos + len(sub)] = i0 * ny * nz + s0 + order
            sp = sub[order]
            st = np.arange(0, len(sub), ORB_BLOCK)
            b_start.append(pos + st)
            b_end.append(np.minimum(pos + st + ORB_BLOCK, pos + len(sub)))
            b_lo.append(np.stack([np.minimum.reduceat(sp[:, d], st) for d in range(3)], axis=1))
            b_hi.append(np.stack([np.maximum.reduceat(sp[:, d], st) for d in range(3)], axis=1))
            pos += len(sub)
    rank = np.empty_like(flat_sorted)
    rank[flat_sorted] = np.arange(len(flat_sorted))
    return (flat_sorted, rank, np.concatenate(b_start), np.concatenate(b_end), np.concatenate(b_lo),
            np.concatenate(b_hi))


def _band_values(q, val, known, layout, shape, axes, coords, basis, wfx):
    """Density at the grid points q (flat indices), each with the primitive groups of
    the full grid's block it belongs to, so the same columns enter the product; the
    product over fewer rows rounds differently (roundoff: 2.9e-14 relative at most on
    the stored ALIE and ESP values of 99 jobs, same mesh on all). Returns the number of
    points evaluated."""
    flat_sorted, rank, b_start, b_end, b_lo, b_hi = layout
    _, ny, nz = shape
    gs, ge, ga, gc = basis["g_start"], basis["g_end"], basis["g_alpha"], basis["g_center"]
    glen = ge - gs
    ct, occ = basis["ct"], basis["occ"]
    r = np.sort(rank[q])
    bid = np.searchsorted(b_start, r, side="right") - 1
    ub, first = np.unique(bid, return_index=True)
    last = np.append(first[1:], len(r))

    def one(j):
        bi = ub[j]
        idx = flat_sorted[r[first[j] : last[j]]]
        blk = np.empty((len(idx), 3))
        blk[:, 0] = axes[0][idx // (ny * nz)]
        blk[:, 1] = axes[1][(idx // nz) % ny]
        blk[:, 2] = axes[2][idx % nz]
        d2 = (np.maximum(0.0, np.maximum(b_lo[bi] - coords, coords - b_hi[bi])) ** 2).sum(axis=1)
        groups = np.flatnonzero(ga * d2[gc] <= EXP_CUTOFF)
        n = glen[groups]
        cols = np.arange(n.sum()) + np.repeat(gs[groups] - (np.cumsum(n) - n), n)
        prim = _primitive_block(blk, coords, groups, gc, ga, gs, ge, basis["lmn"], len(cols))
        val[idx] = ((prim @ ct[cols]) ** 2) @ occ
        known[idx] = True
        return len(idx)

    nth = numba.get_num_threads()
    if nth == 1 or len(ub) == 1:
        n = sum(one(j) for j in range(len(ub)))
    else:
        with ThreadPoolExecutor(nth) as pool:
            n = sum(pool.map(one, range(len(ub))))
    if len(wfx["edf_center"]):
        # once, outside the worker threads: _edf is a numba parallel kernel
        pts = np.stack([axes[0][q // (ny * nz)], axes[1][(q // nz) % ny], axes[2][q % nz]], axis=1)
        val[q] += _edf(pts, coords, wfx["edf_center"], wfx["edf_exp"], wfx["edf_coef"])
    return n


def _cube_count(mask):
    """Per cube, how many of its 8 corners are set."""
    nx, ny, nz = mask.shape
    out = np.zeros((nx - 1, ny - 1, nz - 1), dtype=np.int8)
    for dx in (0, 1):
        for dy in (0, 1):
            for dz in (0, 1):
                out += mask[dx : nx - 1 + dx, dy : ny - 1 + dy, dz : nz - 1 + dz]
    return out


def _cube_corners(cubes, shape):
    """Grid points that are a corner of a set cube."""
    nx, ny, nz = shape
    need = np.zeros(shape, dtype=bool)
    for dx in (0, 1):
        for dy in (0, 1):
            for dz in (0, 1):
                need[dx : nx - 1 + dx, dy : ny - 1 + dy, dz : nz - 1 + dz] |= cubes
    return need


def _band_grid(wfx, basis, shape, axes, chunk_points):
    """The grid values marching tetrahedra and bisection read, without evaluating the
    whole box: exact density at the corners of every cube the surface cuts, 1.0 inside
    and 0.0 outside elsewhere. Seeds: the cubes of a coarse lattice (every BAND_STRIDE-th
    plane) whose corners straddle ISOVALUE. Tracking: evaluate the corners of every cut
    cube and its 26 neighbours until no new point is needed. Fill: each unevaluated
    6-connected region takes the class of the evaluated points it touches; a region
    touching both classes hides surface and is evaluated. A closed surface piece lying
    entirely inside one coarse cell (a low-density cavity between ligands) is invisible
    to the coarse cubes, so the coarse points that are local density minima over their
    26 coarse neighbours, inside and below BAND_EXTREMUM_FACTOR x ISOVALUE, also seed
    the 8 coarse cells around them (and, for small islands of density, local maxima
    outside above ISOVALUE / BAND_EXTREMUM_FACTOR). A piece whose density extremum does
    not show on the coarse lattice is still not seen."""
    coords = wfx["coords"]
    npts = int(np.prod(shape))
    layout = _grid_layout(shape, axes, chunk_points)
    ci = [np.unique(np.append(np.arange(0, n, BAND_STRIDE), n - 1)) for n in shape]
    cx, cy, cz = np.meshgrid(axes[0][ci[0]], axes[1][ci[1]], axes[2][ci[2]], indexing="ij")
    crho, _, _ = _evaluate(np.stack([cx.ravel(), cy.ravel(), cz.ravel()], axis=1), coords, basis, wfx)
    c3 = crho.reshape(cx.shape)
    cin = c3 >= ISOVALUE
    cc = _cube_count(cin)
    need = np.zeros(shape, dtype=bool)
    for a, b, c in np.argwhere((cc > 0) & (cc < 8)):
        need[ci[0][a] : ci[0][a + 1] + 1, ci[1][b] : ci[1][b + 1] + 1, ci[2][c] : ci[2][c + 1] + 1] = True
    lo = cin & (c3 < BAND_EXTREMUM_FACTOR * ISOVALUE) & (c3 <= ndimage.minimum_filter(c3, size=3, mode="nearest"))
    hi = ~cin & (c3 > ISOVALUE / BAND_EXTREMUM_FACTOR) & (c3 >= ndimage.maximum_filter(c3, size=3, mode="nearest"))
    extrema = np.argwhere(lo | hi)
    for p in extrema:
        sl = tuple(slice(ci[k][max(p[k] - 1, 0)], ci[k][min(p[k] + 1, len(ci[k]) - 1)] + 1) for k in range(3))
        need[sl] = True
    val = np.zeros(npts)
    known = np.zeros(npts, dtype=bool)
    need = need.ravel()
    evaluated = 0
    cube26 = np.ones((3, 3, 3), dtype=bool)
    face6 = ndimage.generate_binary_structure(3, 1)
    while True:
        q = np.flatnonzero(need & ~known)
        if len(q):
            evaluated += _band_values(q, val, known, layout, shape, axes, coords, basis, wfx)
        k3 = known.reshape(shape)
        ins = k3 & (val.reshape(shape) >= ISOVALUE)
        out = k3 & ~ins
        cut = (_cube_count(ins) > 0) & (_cube_count(out) > 0)
        need = _cube_corners(ndimage.binary_dilation(cut, structure=cube26), shape).ravel()
        if (need & ~known).any():
            continue
        unk = ~k3
        lab, nlab = ndimage.label(unk, structure=face6)
        has_in = np.bincount(lab[unk & ndimage.binary_dilation(ins, structure=face6)], minlength=nlab + 1) > 0
        has_out = np.bincount(lab[unk & ndimage.binary_dilation(out, structure=face6)], minlength=nlab + 1) > 0
        both = has_in & has_out
        both[0] = False
        if both.any():
            need = both[lab].ravel()
            continue
        v3 = val.reshape(shape)
        v3[unk & has_in[lab]] = 1.0
        return v3, {"points_evaluated": int(evaluated), "points_total": npts,
                    "coarse_points": int(crho.size), "extremum_seeds": int(len(extrema))}


def molecular_surface(wfx, basis, spacing, chunk_points=262144, band=True):
    """The rho = ISOVALUE surface surfana builds at this grid spacing: grid,
    marching tetrahedra, bisection, enclosed volume, vertex elimination and facet
    areas. Returns the vertex positions with the surviving ones (live), the
    surviving facets and their areas, the volume and mesh counts, and timings.

    band: evaluate the grid only in a narrow band around the surface (_band_grid);
    False evaluates the whole grid box, as Multiwfn does (the reference)."""
    t = {}
    coords = wfx["coords"]
    atnums = wfx["atnums"]
    t0 = time.perf_counter()
    vdw = np.array([T.VDWR[z] for z in atnums]) / B2A
    org = (coords - VDWMULTI * vdw[:, None]).min(axis=0)
    end = (coords + VDWMULTI * vdw[:, None]).max(axis=0)
    shape = tuple(int(np.floor((end[k] - org[k]) / spacing + 0.5)) + 1 for k in range(3))
    axes = [np.array([_d20_13(org[k] + i * spacing) for i in range(shape[k])]) for k in range(3)]
    band_stats = None
    if not band:
        val = np.empty(shape)
        slab = max(1, chunk_points // (shape[1] * shape[2]))
        yz = np.stack(np.meshgrid(axes[1], axes[2], indexing="ij"), axis=-1).reshape(-1, 2)
        for i0 in range(0, shape[0], slab):
            xs = axes[0][i0 : i0 + slab]
            pts = np.empty((len(xs) * len(yz), 3))
            pts[:, 0] = np.repeat(xs, len(yz))
            pts[:, 1:] = np.tile(yz, (len(xs), 1))
            rho, _, _ = _evaluate(pts, coords, basis, wfx)
            val[i0 : i0 + len(xs)] = rho.reshape(len(xs), shape[1], shape[2])
    else:
        val, band_stats = _band_grid(wfx, basis, shape, axes, chunk_points)
    t["grid"] = time.perf_counter() - t0

    t0 = time.perf_counter()
    width = 32
    while True:
        vtx_a, vtx_b, tri, conn, cpos, _, nint, ok = _march(
            val, ISOVALUE, org, spacing, CORNER_OFFSET, TETRAHEDRA, np.zeros((0, 3)), width
        )
        if ok:
            break
        width *= 2
    t["polygonize"] = time.perf_counter() - t0
    t0 = time.perf_counter()
    pos = _bisect_vertices(vtx_a, vtx_b, val, org, coords, basis, wfx, shape, spacing)
    t["bisect"] = time.perf_counter() - t0
    t0 = time.perf_counter()
    *_, vol, _, _ = _march(val, ISOVALUE, org, spacing, CORNER_OFFSET, TETRAHEDRA, pos, conn.shape[1])
    totvol = vol[0] + vol[1] + vol[2] + vol[3] + nint * spacing**3
    n_before = (len(pos), int(cpos.sum()) // 2, len(tri))

    critmerge = spacing * SPCMERGERATIO
    while True:
        conn_w = np.zeros((len(pos), width), dtype=np.int64)
        conn_w[:, : conn.shape[1]] = conn
        pos_m = pos.copy()
        cpos_m = cpos.copy()
        elim, alltri, elimtri, ok = _eliminate(pos_m, conn_w, cpos_m, tri, critmerge**2)
        if ok:
            break
        width *= 2
    live_tri = alltri[elimtri == 0]
    t["eliminate"] = time.perf_counter() - t0

    p1, p2, p3 = pos_m[live_tri[:, 0]], pos_m[live_tri[:, 1]], pos_m[live_tri[:, 2]]
    va, vb = p2 - p1, p3 - p1
    cross = np.stack([
        va[:, 1] * vb[:, 2] - va[:, 2] * vb[:, 1],
        -(va[:, 0] * vb[:, 2] - va[:, 2] * vb[:, 0]),
        va[:, 0] * vb[:, 1] - va[:, 1] * vb[:, 0],
    ], axis=1)
    area = 0.5 * np.sqrt(cross[:, 0] ** 2 + cross[:, 1] ** 2 + cross[:, 2] ** 2)
    live = np.flatnonzero(elim == 0)
    slots = np.arange(conn_w.shape[1])[None, :] < cpos_m[live][:, None]
    e_after = ((elim[conn_w[live]] == 0) & slots).sum() // 2
    return {
        "pos": pos_m, "live": live, "live_tri": live_tri, "area": area, "volume": float(totvol),
        "grid": list(shape), "vef_before": list(n_before),
        "vef_after": [int(len(live)), int(e_after), int(len(live_tri))], "timings_s": t, "band": band_stats,
    }


def _facet_statistics(val, live, live_tri, area):
    """surfana's statistics (MW/surfana.f90:1188-1325) of a function with values val
    at the vertices: extremes over the live vertices (the first wins ties, as the
    strict comparisons do); facet value = mean of its three vertices; area-weighted
    averages, variances and skewness by sign; Pi, the polarity index and the polar
    and nonpolar areas (ESP). An average over an empty sign is 0/0 = NaN and its
    variance 0, as Multiwfn computes them."""
    v = val[live]
    vmin = v[np.argmin(v)]
    vmax = v[np.argmax(v)]
    fval = (val[live_tri[:, 0]] + val[live_tri[:, 1]] + val[live_tri[:, 2]]) / 3.0
    area_all = area.sum()
    pos_f = fval >= 0
    area_pos = area[pos_f].sum()
    area_neg = area[~pos_f].sum()
    sum_pos = (fval[pos_f] * area[pos_f]).sum()
    sum_neg = (fval[~pos_f] * area[~pos_f]).sum()
    avg_all = (sum_pos + sum_neg) / area_all
    with np.errstate(divide="ignore", invalid="ignore"):
        avg_pos = sum_pos / area_pos
        avg_neg = sum_neg / area_neg
    var_pos = (area[pos_f] * (fval[pos_f] - avg_pos) ** 2).sum() / area_pos if area_pos else 0.0
    var_neg = (area[~pos_f] * (fval[~pos_f] - avg_neg) ** 2).sum() / area_neg if area_neg else 0.0
    var_all = var_pos + var_neg
    with np.errstate(divide="ignore", invalid="ignore"):
        nu = var_pos * var_neg / (var_pos + var_neg) ** 2
    nonpolar = np.abs(fval * AU2KCAL) <= POLAR_KCAL
    return {
        "min": vmin, "max": vmax, "area": area_all, "area_pos": area_pos, "area_neg": area_neg,
        "avg": avg_all, "avg_pos": avg_pos, "avg_neg": avg_neg,
        "var": var_all, "var_pos": var_pos, "var_neg": var_neg, "nu": nu,
        "skew": (area * (fval - avg_all) ** 3).sum() / area_all / var_all**1.5,
        "pi": (np.abs(fval - avg_all) * area).sum() / area_all,
        "mpi": (np.abs(fval) * area).sum() / area_all,
        "area_nonpolar": area[nonpolar].sum(), "area_polar": area[~nonpolar].sum(),
    }


def _surface_density(atnums, volume):
    """Estimated density (M/V) in g/cm^3 from the enclosed volume in Bohr^3."""
    totmass = sum(T.ATMWEI[z] for z in atnums)
    return totmass / AVOGADRO * (1e24 / (volume * B2A**3))


def load_wavefunction(wfx_path):
    """(wfx, basis) of a .wfx, for the surface functions to share one read."""
    wfx = read_wfx(wfx_path)
    return wfx, prepare_basis(wfx)


@limit_blas_threads
def alie_surface(wfx_path, chunk_points=262144, wf=None, band=True):
    """wf: (wfx, basis) from load_wavefunction, instead of reading wfx_path; band: see
    molecular_surface."""
    t0 = time.perf_counter()
    wfx, basis = wf or load_wavefunction(wfx_path)
    if wfx["mo_energy"] is None:
        raise ValueError("wfx has no <Molecular Orbital Energies>")
    load = time.perf_counter() - t0
    surf = molecular_surface(wfx, basis, SPACING, chunk_points, band=band)
    # with wf given the parse happened elsewhere (the runner shares it between engines)
    t = {"load" if wf is None else "load_shared": load, **surf["timings_s"]}

    t0 = time.perf_counter()
    live = surf["live"]
    _, rho_mo, num = _evaluate(surf["pos"][live], wfx["coords"], basis, wfx, with_alie=True)
    with np.errstate(divide="ignore", invalid="ignore"):
        alie_live = np.where(rho_mo == 0.0, 0.0, num / rho_mo)
    alie = np.zeros(len(surf["pos"]))
    alie[live] = alie_live
    t["alie"] = time.perf_counter() - t0

    st = _facet_statistics(alie, live, surf["live_tri"], surf["area"])
    out = {
        "ALIE_Volume": surf["volume"],
        "ALIE_Surface_Density": float(_surface_density(wfx["atnums"], surf["volume"])),
        "ALIE_Minimal_value": float(st["min"] * AU2EV),
        "ALIE_Maximal_value": float(st["max"] * AU2EV),
        "ALIE_Overall_surface_area": float(st["area"]),
        "ALIE_Positive_surface_area": float(st["area_pos"]),
        "ALIE_Negative_surface_area": float(st["area_neg"]),
        "ALIE_Overall_skewness": float(st["skew"]),
    }
    meta = {
        "grid": surf["grid"],
        "vef_before": surf["vef_before"],
        "vef_after": surf["vef_after"],
        "band": surf["band"],
        "average_au": float(st["avg_pos"]),
        "variance_au2": float(st["var"]),
        "timings_s": {k: round(v, 3) for k, v in t.items()},
    }
    return out, meta


@limit_blas_threads
def esp_surface(wfx_path, chunk_points=262144, boys_mode="exact", wf=None, band=True):
    """The production other_esp step ("12\\n0\\n-1\\n-1\\nq\\n": function 12 with
    the default mapped function, ESP, on the rho = 0.001 isosurface at 0.25 Bohr):
    the same surface construction as alie_surface, the total ESP (core/esp.py,
    no EDF term, as Multiwfn) at the surviving vertices, and the 20 values the
    production parser keeps (other.json ESP_*), in the units it reads them: kcal/mol
    for the extremes, Bohr^2 for areas, a.u. for averages, variances and Pi, eV for
    the polarity index, Angstrom^2 for the polar and nonpolar areas. Production
    Multiwfn evaluates the ESP with libreta (iESPcode=2), the engine exactly
    (docs/engine_roadmap/README.md, divergence changelog). wf: (wfx, basis) from
    load_wavefunction, instead of reading wfx_path; band: see molecular_surface."""
    from qtaim_gen.source.core.esp import electrostatic_potential

    t0 = time.perf_counter()
    wfx, basis = wf or load_wavefunction(wfx_path)
    load = time.perf_counter() - t0
    surf = molecular_surface(wfx, basis, ESP_SPACING, chunk_points, band=band)
    # with wf given the parse happened elsewhere (the runner shares it between engines)
    t = {"load" if wf is None else "load_shared": load, **surf["timings_s"]}

    t0 = time.perf_counter()
    live = surf["live"]
    esp = np.zeros(len(surf["pos"]))
    esp[live] = electrostatic_potential(surf["pos"][live], wfx, basis, boys_mode=boys_mode)[2]
    t["esp"] = time.perf_counter() - t0

    st = _facet_statistics(esp, live, surf["live_tri"], surf["area"])
    out = {
        "ESP_Volume": surf["volume"],
        "ESP_Surface_Density": float(_surface_density(wfx["atnums"], surf["volume"])),
        "ESP_Minimal_value": float(st["min"] * AU2KCAL),
        "ESP_Maximal_value": float(st["max"] * AU2KCAL),
        "ESP_Overall_surface_area": float(st["area"]),
        "ESP_Positive_surface_area": float(st["area_pos"]),
        "ESP_Negative_surface_area": float(st["area_neg"]),
        "ESP_Overall_average_value": float(st["avg"]),
        "ESP_Positive_average_value": float(st["avg_pos"]),
        "ESP_Negative_average_value": float(st["avg_neg"]),
        "ESP_Overall_variance": float(st["var"]),
        "ESP_Positive_variance": float(st["var_pos"]),
        "ESP_Negative_variance": float(st["var_neg"]),
        "ESP_Balance_of_charges": float(st["nu"]),
        "ESP_Product_of_sigma": float(st["nu"] * st["var"]),
        "ESP_Internal_charge_separation": float(st["pi"]),
        "ESP_Molecular_polarity_index": float(st["mpi"] * AU2EV),
        "ESP_Nonpolar_surface_area": float(st["area_nonpolar"] * B2A * B2A),
        "ESP_Polar_surface_area": float(st["area_polar"] * B2A * B2A),
        "ESP_Overall_skewness": float(st["skew"]),
    }
    meta = {
        "grid": surf["grid"],
        "vef_before": surf["vef_before"],
        "vef_after": surf["vef_after"],
        "band": surf["band"],
        "boys_mode": boys_mode,
        "timings_s": {k: round(v, 3) for k, v in t.items()},
    }
    return out, meta


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--wfx", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--nthreads", type=int, default=None)
    p.add_argument("--function", choices=("alie", "esp"), default="alie", help="mapped function")
    p.add_argument("--boys_mode", choices=("exact", "multiwfn"), default="exact",
                   help="ESP Boys function: exact, or Multiwfn's Fmch (eleesp1 parity checks)")
    args = p.parse_args(argv)
    if args.nthreads:
        import numba

        numba.set_num_threads(args.nthreads)
    t0 = time.perf_counter()
    if args.function == "alie":
        out, meta = alie_surface(args.wfx)
    else:
        out, meta = esp_surface(args.wfx, boys_mode=args.boys_mode)
    meta["wall_s"] = round(time.perf_counter() - t0, 3)
    out_abs = os.path.abspath(args.out)
    fd, tmp = tempfile.mkstemp(dir=os.path.dirname(out_abs), prefix=os.path.basename(out_abs) + ".", suffix=".tmp")
    os.fchmod(fd, 0o644)
    with os.fdopen(fd, "w") as f:
        json.dump({f"other_{args.function}": out, "_meta": meta}, f, indent=1)
    os.replace(tmp, out_abs)
    return 0


if __name__ == "__main__":
    sys.exit(main())
