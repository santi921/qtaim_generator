"""The MBIS map on a CUDA device (core/gpu_mbis.py): its kernels under numba-cuda's simulator
(no GPU needed), the switch, and with QTAIM_GEN_TEST_DEVICE=cuda the map on that device."""

import gc
import importlib.util
import os
import subprocess
import sys

import numpy as np
import pytest

pytestmark = pytest.mark.skipif(
    any(importlib.util.find_spec(m) is None for m in ("numba", "torch", "numba_cuda")),
    reason="needs numba, torch and numba-cuda")

FIXTURES = os.path.join(os.path.dirname(__file__), "test_files", "charge_engine")
NAMES = ["XeCl4_step2_0_1", "rmechdb_652_step10_0_2"]
SMALL_GRID = (3, 170)  # radial, angular: about 7,000 pairs (the simulator runs 5,000 pairs a second)
DEVICE = os.environ.get("QTAIM_GEN_TEST_DEVICE", "")
on_cuda = pytest.mark.skipif(not DEVICE.startswith("cuda"), reason="needs QTAIM_GEN_TEST_DEVICE=cuda")


def _problem(name, grid_size=None):
    """An MBIS fit of a fixture: Becke-weighted density, pair list, first guess, and (grid,
    coordinates, atomic numbers). grid_size: (radial, angular) points in place of the MBIS
    charge grid."""
    from qtaim_gen.source.core import charge_engine as ce

    wfx = ce.read_wfx(os.path.join(FIXTURES, name, "orca.wfx"))
    basis = ce.prepare_basis(wfx)
    atnums, coords = wfx["atnums"], wfx["coords"]
    rinv, aij = ce.becke_pair_tables(atnums, coords)
    grid, wts = ce.multiwfn_atom_grid(*(grid_size or ce.mbis_grid_size(atnums)), 10.0)
    td = np.zeros((len(atnums), len(wts)))
    for b in range(len(atnums)):
        pts = grid + coords[b]
        td[b] = ce._becke(pts, coords, rinv, aij, ce.BECKE_TOL)[:, b] * wts * ce.density(pts, coords, basis, wfx)[0]
    return td, ce.mbis_pairs(grid, coords, td, atnums), ce.mbis_guesses(atnums)[0][1], (grid, coords, atnums)


def _jac_reference(td, pairs, coords, mshell, pop, sig):
    """_mbis_jac_blocks as _mbis_jacobian_matrix calls it: blocks, dg, the atom pairs and the
    shell table."""
    from qtaim_gen.source.core import charge_engine as ce

    amp, dmax, dmax_atom = ce._mbis_amp_dmax(mshell, pop, sig)
    dist = np.linalg.norm(coords[:, None, :] - coords[None, :, :], axis=2)
    ok = (dmax_atom[:, None] >= 0) & (dmax_atom[None, :] >= 0) & (dist <= (dmax_atom[:, None] + dmax_atom[None, :]) * (1 + 1e-9))
    jj, kk = np.nonzero(ok)
    pair_id = np.full(ok.shape, -1, dtype=np.int64)
    pair_id[jj, kk] = np.arange(len(jj))
    blocks, dg = ce._mbis_jac_blocks(td, pairs[0], pairs[1], pairs[2], mshell, amp, sig, dmax, dmax_atom, pair_id,
                                     len(jj), pairs[3] * ce.MBIS_MAXSHELL)
    return blocks, dg, jj, kk, amp, dmax


def _becke_problem(nat=14, seed=1):
    """A random cluster and points around it (far, near the nuclei, almost on them) with the
    Becke tables: more atoms than BECKE_FIRST, so the cut loop runs."""
    from qtaim_gen.source.core import charge_engine as ce

    rng = np.random.default_rng(seed)
    coords = np.zeros((0, 3))
    while len(coords) < nat:
        c = rng.uniform(-6, 6, 3)
        if len(coords) == 0 or np.linalg.norm(coords - c, axis=1).min() > 1.5:
            coords = np.vstack([coords, c])
    rinv, aij = ce.becke_pair_tables(rng.choice([1, 6, 8, 17, 26, 92], nat), coords)
    pts = np.vstack([rng.uniform(-14, 14, (300, 3)), coords[rng.integers(0, nat, 200)] + rng.normal(0, 0.3, (200, 3)),
                     coords + 1e-3])
    return pts, coords, rinv, aij, ce._becke(pts, coords, rinv, aij, ce.BECKE_TOL)


def _close(new, ref):
    assert np.abs(new - ref).max() <= 1e-11 * np.abs(ref).max()


SIMULATED = """
import sys
import numpy as np
import numba
import torch
assert numba.config.ENABLE_CUDASIM
sys.path.insert(0, sys.argv[1])
import test_gpu_mbis as t
from qtaim_gen.source.core import charge_engine as ce
from qtaim_gen.source.core import gpu_mbis as gm

td, pairs, (mshell, pop, sig), (grid, coords, atnums) = t._problem(sys.argv[2], t.SMALL_GRID)
nat, npts, ns = td.shape[0], len(pairs[0]) - 1, gm.NS
for piece, group in ((16, 4), (gm.MBIS_PIECE, gm.MBIS_GROUP)):
    a = gm._layout(pairs, nat, piece, group)
    assert len(a["group_start"]) > nat or piece > 16
    share = np.zeros(npts)
    partial, grouped = (np.zeros((len(a[k]), 2 * ns)) for k in ("piece_atom", "group_start"))
    total = np.zeros((nat, 2 * ns))
    p, s = pop, sig
    for it in range(2):
        ref_p, ref_s = ce._mbis_cycle(td, pairs, mshell, p, s)
        amp, dmax, dmax_atom = ce._mbis_amp_dmax(mshell, p, s)
        gm._evaluate(a, td.reshape(-1), amp, s, dmax, dmax_atom, share, partial, grouped, total)
        if it == 0:
            first = total.copy()
            total[:] = np.nan
            gm._evaluate(a, td.reshape(-1), amp, s, dmax, dmax_atom, share, partial, grouped, total)
            assert np.array_equal(first, total)
        t._close(total[:, :ns], ref_p)
        t._close(total[:, ns:], ref_s)
        p, s = ce._mbis_step(td, pairs, mshell, p, s)
start = np.arange(0, td.size, 512)
end = np.minimum(start + 512, td.size)
assert len(start) > 2
for pp, ss in ((pop, sig), (p, s)):
    ref = ce.mbis_objective(grid, coords, td, atnums, mshell, pp, ss, block=512)
    amp, dmax, dmax_atom = ce._mbis_amp_dmax(mshell, pp, ss)
    term, part = np.full((td.size, 1), np.nan), np.full((len(start), 1), np.nan)
    gm._objective(grid, coords, td.reshape(-1), amp, ss, dmax, np.where(dmax_atom < 0, -1.0, dmax_atom**2),
                  start, end, term, part)
    assert abs(part[:, 0].sum() - ref) <= 1e-12 * abs(ref)
ref_b, ref_d, jj, kk, amp, dmax = t._jac_reference(td, pairs, coords, mshell, p, s)
tens = [torch.tensor(x) for x in (pairs[0], pairs[1], pairs[2], td.reshape(-1))]
for elements in (4 * int(mshell.sum()) * 300, None):  # several blocks of rows, then one
    sums = gm._jacobian_sums(*tens, mshell, amp, s, dmax, elements)
    new_b, new_d = gm._jacobian_blocks(*sums, mshell, jj, kk)
    t._close(new_b, ref_b)
    t._close(new_d, ref_d)
for nat in (3, 14):
    pts, bcoords, rinv, aij, ref = t._becke_problem(nat)
    assert (ref == 0).any()
    for col in range(0, nat, 4):
        r, part, out = np.empty(ref.shape), np.empty(ref.shape), np.full(len(pts), np.nan)
        gm._launch(gm._becke_column, len(pts), 128, pts, bcoords, rinv, aij, ce.BECKE_TOL, col, r, part, out)
        assert np.abs(out - ref[:, col]).max() <= 1e-12
print("simulated pairs", len(pairs[1]))
"""


def test_kernels_match_the_numba_route_under_the_simulator():
    """The kernels on host arrays (numba-cuda's simulator, set before numba is imported, so in
    a subprocess), along a plain iteration on a small grid: populations and width integrals
    within 1e-11 of the largest, repeated bit for bit, at two piece lengths; the objective
    within 1e-12 at the first guess and after the iteration; the Jacobian's sums within
    1e-11 of the largest, in several blocks of rows and in one; a Becke weight column
    within 1e-12 for 3 and 14 atoms."""
    tests = os.path.dirname(os.path.abspath(__file__))
    env = {k: v for k, v in os.environ.items() if k != "QTAIM_GEN_DEVICE"}
    env.update(NUMBA_ENABLE_CUDASIM="1", CUDA_VISIBLE_DEVICES="", PYTHONPATH=os.path.dirname(tests))
    done = subprocess.run([sys.executable, "-c", SIMULATED, tests, NAMES[1]], env=env, capture_output=True, text=True)
    assert done.returncode == 0, done.stderr[-2000:]
    assert "simulated pairs" in done.stdout


def test_layout_sorts_the_pairs_by_atom_in_point_order():
    """_layout's by-atom arrays against a stable argsort, on a fixture's pair list and on one
    with points without pairs and an atom without pairs."""
    from qtaim_gen.source.core import gpu_mbis as gm

    rng = np.random.default_rng(0)
    counts = rng.integers(0, 4, 500)
    pptr = np.concatenate([[0], np.cumsum(counts)]).astype(np.int64)
    pj = rng.choice([0, 1, 3, 4], pptr[-1]).astype(np.int32)
    cases = [((pptr, pj, rng.random(pptr[-1]), 3), 6), ((np.zeros(4, dtype=np.int64), pj[:0], np.empty(0), 0), 2)]
    td, pairs, _, _ = _problem(NAMES[0], SMALL_GRID)
    cases.append((pairs, td.shape[0]))
    for (pptr, pj, pd, most), nat in cases:
        a = gm._layout((pptr, pj, pd, most), nat, 16, 4)
        order = np.argsort(pj, kind="stable")
        point = np.repeat(np.arange(len(pptr) - 1), np.diff(pptr))
        assert np.array_equal(a["sd"], pd[order]) and np.array_equal(a["sp"], point[order])
        assert a["sp"].dtype == np.int32 and a["sd"].dtype == np.float64
        atom_ptr = np.concatenate([[0], np.cumsum(np.bincount(pj, minlength=nat))])
        for j in range(nat):  # an atom's pieces cover its range, in order
            mine = a["piece_atom"] == j
            assert a["piece_end"][mine].sum() - a["piece_start"][mine].sum() == atom_ptr[j + 1] - atom_ptr[j]
            if mine.any():
                assert a["piece_start"][mine][0] == atom_ptr[j] and a["piece_end"][mine][-1] == atom_ptr[j + 1]
                assert np.array_equal(a["piece_start"][mine][1:], a["piece_end"][mine][:-1])


def test_the_map_stays_on_the_numba_route_off_cuda(monkeypatch):
    from qtaim_gen.source.core import charge_engine as ce

    td, pairs, (mshell, pop, sig), _ = _problem(NAMES[1], SMALL_GRID)
    assert len(pairs[1]) >= ce.GPU_MIN_POINTS
    ref = ce._mbis_cycle(td, pairs, mshell, pop, sig)
    monkeypatch.setenv("QTAIM_GEN_DEVICE", "cpu")
    new = ce._mbis_cycle(td, pairs, mshell, pop, sig)
    assert np.array_equal(new[0], ref[0]) and np.array_equal(new[1], ref[1])


@on_cuda
@pytest.mark.parametrize("name", NAMES)
def test_map_matches_the_numba_route_on_the_device(name, monkeypatch):
    """On the MBIS charge grid, along a plain iteration: within 1e-11 of the largest, repeated
    bit for bit; through the switch; the objective within 1e-12, repeated and through the
    switch; the Jacobian's sums within 1e-11, repeated, and the Jacobian through the switch;
    another density on the same pair list; the layout goes with the pair list."""
    from qtaim_gen.source.core import charge_engine as ce
    from qtaim_gen.source.core import gpu_mbis as gm

    monkeypatch.delenv("QTAIM_GEN_DEVICE", raising=False)
    td, pairs, (mshell, pop, sig), (grid, coords, atnums) = _problem(name)
    key = (id(pairs[1]), DEVICE)
    p, s = pop, sig
    for _ in range(12):
        ref_p, ref_s = ce._mbis_cycle(td, pairs, mshell, p, s)
        amp, dmax, _ = ce._mbis_amp_dmax(mshell, p, s)
        new_p, new_s = gm.mbis_map(td, pairs, amp, s, dmax, DEVICE)
        again = gm.mbis_map(td, pairs, amp, s, dmax, DEVICE)
        assert np.array_equal(again[0], new_p) and np.array_equal(again[1], new_s)
        _close(new_p, ref_p)
        _close(new_s, ref_s)
        p, s = ce._mbis_step(td, pairs, mshell, p, s)
    ref_p, ref_s = ce._mbis_cycle(td, pairs, mshell, pop, sig)
    monkeypatch.setenv("QTAIM_GEN_DEVICE", DEVICE)
    via_p, via_s = ce._mbis_cycle(td, pairs, mshell, pop, sig)
    monkeypatch.delenv("QTAIM_GEN_DEVICE")
    _close(via_p, ref_p)
    _close(via_s, ref_s)
    amp, dmax, dmax_atom = ce._mbis_amp_dmax(mshell, pop, sig)
    ref = ce.mbis_objective(grid, coords, td, atnums, mshell, pop, sig)
    args = (amp, sig, dmax, np.where(dmax_atom < 0, -1.0, dmax_atom**2), 4096, DEVICE)
    new = gm.mbis_objective(grid, coords, td, *args)
    assert new == gm.mbis_objective(grid, coords, td, *args)
    assert abs(new - ref) <= 1e-12 * abs(ref)
    other = td * 0.5  # a density no layout holds
    assert abs(gm.mbis_objective(grid, coords, other, *args)
               - ce.mbis_objective(grid, coords, other, atnums, mshell, pop, sig)) <= 1e-12 * abs(ref)
    monkeypatch.setenv("QTAIM_GEN_DEVICE", DEVICE)
    assert ce.mbis_objective(grid, coords, td, atnums, mshell, pop, sig) == new
    monkeypatch.delenv("QTAIM_GEN_DEVICE")
    ref_b, ref_d, jj, kk, _, _ = _jac_reference(td, pairs, coords, mshell, pop, sig)
    new_b, new_d = gm.mbis_jac_blocks(td, pairs, mshell, amp, sig, dmax, jj, kk, DEVICE)
    again = gm.mbis_jac_blocks(td, pairs, mshell, amp, sig, dmax, jj, kk, DEVICE)
    assert np.array_equal(again[0], new_b) and np.array_equal(again[1], new_d)
    _close(new_b, ref_b)
    _close(new_d, ref_d)
    live, jac = ce._mbis_jacobian_matrix(td, pairs, coords, mshell, pop, sig)
    monkeypatch.setenv("QTAIM_GEN_DEVICE", DEVICE)
    via_live, via = ce._mbis_jacobian_matrix(td, pairs, coords, mshell, pop, sig)
    monkeypatch.delenv("QTAIM_GEN_DEVICE")
    assert np.array_equal(via_live, live)
    _close(via.toarray(), jac.toarray())
    half_p, _ = gm.mbis_map(other, pairs, amp, sig, dmax, DEVICE)
    assert np.abs(half_p - 0.5 * ref_p).max() <= 1e-11 * np.abs(ref_p).max()
    assert key in gm._LAYOUTS
    from qtaim_gen.source.core import gpu_kernels

    gpu_kernels.end_step()  # the end of a device step frees the layouts; the next call rebuilds
    assert not gm._LAYOUTS
    rebuilt_p, _ = gm.mbis_map(other, pairs, amp, sig, dmax, DEVICE)
    assert np.array_equal(rebuilt_p, half_p) and key in gm._LAYOUTS
    del pairs
    gc.collect()
    assert key not in gm._LAYOUTS


@on_cuda
def test_becke_column_matches_the_numba_route_on_the_device(monkeypatch):
    from qtaim_gen.source.core import charge_engine as ce
    from qtaim_gen.source.core import gpu_mbis as gm

    pts, coords, rinv, aij, ref = _becke_problem(14)
    pts = np.tile(pts, (5, 1))  # above GPU_MIN_POINTS
    ref = np.tile(ref, (5, 1))
    for col in (0, 7, 13):
        new = gm.becke_column(pts, coords, rinv, aij, ce.BECKE_TOL, col, DEVICE)
        assert np.array_equal(new, gm.becke_column(pts, coords, rinv, aij, ce.BECKE_TOL, col, DEVICE))
        assert np.abs(new - ref[:, col]).max() <= 1e-12
    monkeypatch.setenv("QTAIM_GEN_DEVICE", DEVICE)
    assert np.array_equal(ce.becke_column(pts, coords, rinv, aij, 7), gm.becke_column(pts, coords, rinv, aij, ce.BECKE_TOL, 7, DEVICE))
    monkeypatch.delenv("QTAIM_GEN_DEVICE")
    assert np.array_equal(ce.becke_column(pts, coords, rinv, aij, 7), ref[:, 7])

