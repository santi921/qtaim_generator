"""The torch route of orbital_values and density_derivatives (core/gpu_kernels.py,
docs/engine_roadmap/gpu_plan.md) against the numba route: roundoff-level agreement in every
mode, and the QTAIM_GEN_DEVICE switch. Runs on the torch CPU device; QTAIM_GEN_TEST_DEVICE
(e.g. cuda) adds the same tests on that device."""

import gc
import importlib.util
import os

import numpy as np
import pytest

pytestmark = pytest.mark.skipif(
    importlib.util.find_spec("numba") is None or importlib.util.find_spec("torch") is None,
    reason="needs numba and torch")

FIXTURES = os.path.join(os.path.dirname(__file__), "test_files", "charge_engine")
NAMES = ["XeCl4_step2_0_1", "rmechdb_652_step10_0_2"]  # closed shell with ECP + EDF, doublet
DEVICES = ["cpu"] + ([os.environ["QTAIM_GEN_TEST_DEVICE"]] if os.environ.get("QTAIM_GEN_TEST_DEVICE") else [])
RTOL = 1e-12  # of the largest reference value of the quantity


def _load(name, nrad=30, nang=170):
    from qtaim_gen.source.core import charge_engine as ce

    wfx = ce.read_wfx(os.path.join(FIXTURES, name, "orca.wfx"))
    basis = ce.prepare_basis(wfx)
    grid, _ = ce.multiwfn_atom_grid(nrad, nang, 10.0)
    return wfx, basis, grid + wfx["coords"][0]


def _close(new, ref, scale=None):
    assert new.shape == ref.shape
    scale = np.abs(ref).max() if scale is None else scale
    assert np.abs(new - ref).max() <= RTOL * scale


def _check_derivatives(new, ref):
    assert list(new) == list(ref)
    for key in ref:
        if key == "cts":
            for a, b in zip(new[key], ref[key], strict=True):
                _close(a, b)
        else:
            # the spin density is a difference of terms as large as the density
            _close(new[key], ref[key], np.abs(ref["rho_mo"]).max() if key == "spin" else None)


@pytest.fixture(autouse=True)
def _numba_route_by_default(monkeypatch):
    monkeypatch.delenv("QTAIM_GEN_DEVICE", raising=False)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("name", NAMES)
def test_orbital_values_match_the_numba_route(name, device):
    from qtaim_gen.source.core import charge_engine as ce
    from qtaim_gen.source.core import gpu_kernels as gk

    wfx, basis, pts = _load(name)
    other = np.ascontiguousarray(basis["ct"][:, :3] * 0.5)
    ref = ce.orbital_values(pts, wfx["coords"], basis)
    _close(gk.orbital_values(pts, wfx["coords"], basis, device=device), ref)
    new = gk.orbital_values(pts, wfx["coords"], basis, cts=(other,), device=device)
    for a, b in zip(new, ce.orbital_values(pts, wfx["coords"], basis, cts=(other,)), strict=True):
        _close(a, b)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("mode", [
    {}, {"hessian": False}, {"extras": False}, {"elf_only": True}, {"hessian": False, "extras": False},
    {"phi2": True, "cts": True}, {"elf_only": True, "phi2": True, "cts": True},
    {"elf_only": True, "phi2": [5, 2, 9]}])
@pytest.mark.parametrize("name", NAMES)
def test_density_derivatives_match_the_numba_route(name, mode, device):
    from qtaim_gen.source.core import gpu_kernels as gk
    from qtaim_gen.source.core import qtaim_engine as qe

    wfx, basis, pts = _load(name)
    mode = dict(mode)
    if mode.get("cts"):
        mode["cts"] = (np.ascontiguousarray(basis["ct"][:, :3] * 0.5),)
    _check_derivatives(gk.density_derivatives(pts, wfx, basis, device=device, **mode),
                       qe.density_derivatives(pts, wfx, basis, **mode))


def test_selected_phi2_columns_are_the_full_selection():
    """The numba route with phi2 = columns: the bits and the memory layout of full[:, columns]."""
    from qtaim_gen.source.core import qtaim_engine as qe

    wfx, basis, pts = _load("rmechdb_652_step10_0_2")
    cols = np.array([5, 2, 9])
    full = qe.density_derivatives(pts, wfx, basis, elf_only=True, phi2=True)
    part = qe.density_derivatives(pts, wfx, basis, elf_only=True, phi2=cols)
    want = full.pop("phi2")[:, cols]
    got = part.pop("phi2")
    assert np.array_equal(got, want) and got.flags["F_CONTIGUOUS"] == want.flags["F_CONTIGUOUS"]
    assert list(part) == list(full) and all(np.array_equal(part[k], full[k]) for k in full)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("name", NAMES)
def test_orbital_products_match_the_numba_route(name, device):
    from qtaim_gen.source.core import charge_engine as ce
    from qtaim_gen.source.core import gpu_kernels as gk

    wfx, basis, pts = _load(name)
    other = np.ascontiguousarray(basis["ct"][:, :3] * 0.5)
    cols = np.array([4, 0, 7])
    phi, vphi = ce.orbital_values(pts, wfx["coords"], basis, cts=(other,))
    weights = (basis["occ_a"], basis["occ_b"], basis["occ"] * 0.3)
    prods, sel, extra = gk.orbital_products(pts, wfx["coords"], basis, weights, cols, (other,), device)
    for got, w in zip(prods, weights, strict=True):
        _close(got, phi ** 2 @ w, np.abs(phi ** 2 @ basis["occ"]).max())
    _close(sel, (phi ** 2)[:, cols])
    _close(extra[0], vphi)
    prods, sel, extra = gk.orbital_products(pts, wfx["coords"], basis, weights[:1], device=device)
    assert len(prods) == 1 and sel is None and extra == []


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("name", NAMES)
def test_density_pass_on_the_device(name, device, monkeypatch):
    from qtaim_gen.source.core import charge_engine as ce

    wfx, basis, pts = _load(name)
    other = np.ascontiguousarray(basis["ct"][:, :3] * 0.5)
    cols = np.array([4, 0, 7])
    ref = ce.density_pass(pts, wfx["coords"], basis, wfx, cols, (other,))
    ref_rho, ref_spin = ce.density(pts, wfx["coords"], basis, wfx)
    assert np.array_equal(ref_rho, ref[0]) and np.array_equal(ref_spin, ref[1])
    monkeypatch.setenv("QTAIM_GEN_DEVICE", device)
    new = ce.density_pass(pts, wfx["coords"], basis, wfx, cols, (other,))
    scale = np.abs(ref[0]).max()
    _close(new[0], ref[0])
    _close(new[1], ref[1], scale)
    _close(new[2], ref[2])
    _close(new[3][0], ref[3][0])
    rho, spin = ce.density(pts, wfx["coords"], basis, wfx)
    _close(rho, ref[0])
    _close(spin, ref[1], scale)


def _mbis_problem(name):
    """The MBIS charge-grid fit of a fixture: Becke-weighted density, pair list, first guess."""
    from qtaim_gen.source.core import charge_engine as ce

    wfx = ce.read_wfx(os.path.join(FIXTURES, name, "orca.wfx"))
    basis = ce.prepare_basis(wfx)
    atnums, coords = wfx["atnums"], wfx["coords"]
    rinv, aij = ce.becke_pair_tables(atnums, coords)
    grid, wts = ce.multiwfn_atom_grid(*ce.mbis_grid_size(atnums), 10.0)
    td = np.zeros((len(atnums), len(wts)))
    for b in range(len(atnums)):
        pts = grid + coords[b]
        td[b] = ce._becke(pts, coords, rinv, aij, ce.BECKE_TOL)[:, b] * wts * ce.density(pts, coords, basis, wfx)[0]
    return td, ce.mbis_pairs(grid, coords, td, atnums), ce.mbis_guesses(atnums)[0][1]


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("name", NAMES)
def test_mbis_map_matches_the_numba_route(name, device, monkeypatch):
    """Along a plain iteration: populations and width integrals within 1e-11 of the largest,
    repeated bit for bit, also with the pairs in many chunks; through the switch too."""
    from qtaim_gen.source.core import charge_engine as ce
    from qtaim_gen.source.core import gpu_kernels as gk

    td, pairs, (mshell, pop, sig) = _mbis_problem(name)
    key = (id(pairs[1]), device)
    for chunk in (gk.MBIS_CHUNK_PAIRS, 20000):
        monkeypatch.setattr(gk, "MBIS_CHUNK_PAIRS", chunk)
        gk._MBIS_PAIRS.pop(key, None)
        p, s = pop, sig
        for _ in range(12):
            ref_p, ref_s = ce._mbis_cycle(td, pairs, mshell, p, s)
            amp, dmax, _ = ce._mbis_amp_dmax(mshell, p, s)
            new_p, new_s = gk.mbis_map(td, pairs, amp, s, dmax, device)
            again = gk.mbis_map(td, pairs, amp, s, dmax, device)
            assert np.array_equal(again[0], new_p) and np.array_equal(again[1], new_s)
            assert np.abs(new_p - ref_p).max() <= 1e-11 * np.abs(ref_p).max()
            assert np.abs(new_s - ref_s).max() <= 1e-11 * np.abs(ref_s).max()
            p, s = ce._mbis_step(td, pairs, mshell, p, s)
        assert len(gk._MBIS_PAIRS[key].chunks) > (1 if chunk == 20000 else 0)
    monkeypatch.setenv("QTAIM_GEN_DEVICE", device)
    via_p, via_s = ce._mbis_cycle(td, pairs, mshell, pop, sig)
    monkeypatch.delenv("QTAIM_GEN_DEVICE")
    ref_p, ref_s = ce._mbis_cycle(td, pairs, mshell, pop, sig)
    assert np.abs(via_p - ref_p).max() <= 1e-11 * np.abs(ref_p).max()
    assert np.abs(via_s - ref_s).max() <= 1e-11 * np.abs(ref_s).max()
    # another density on the same pair list replaces the device copy of the weights
    amp, dmax, _ = ce._mbis_amp_dmax(mshell, pop, sig)
    half_p, _ = gk.mbis_map(td * 0.5, pairs, amp, sig, dmax, device)
    assert np.abs(half_p - 0.5 * ref_p).max() <= 1e-11 * np.abs(ref_p).max()
    del pairs
    gc.collect()
    assert key not in gk._MBIS_PAIRS


@pytest.mark.parametrize("device", DEVICES)
def test_small_blocks_and_a_block_no_primitive_reaches(monkeypatch, device):
    from qtaim_gen.source.core import gpu_kernels as gk
    from qtaim_gen.source.core import qtaim_engine as qe

    wfx, basis, pts = _load("rmechdb_652_step10_0_2", nrad=20, nang=170)
    far = pts[:100] + 1e3
    pts = np.concatenate([pts, far])
    monkeypatch.setattr(gk, "BLOCK_MIN", 64)
    monkeypatch.setattr(gk, "BLOCK_ELEMENTS", 1)
    ref = qe.density_derivatives(pts, wfx, basis, phi2=True)
    new = gk.density_derivatives(pts, wfx, basis, phi2=True, device=device)
    _check_derivatives(new, ref)
    assert not new["phi2"][-100:].any()
    _close(gk.orbital_values(far, wfx["coords"], basis, device=device),
           np.zeros((100, basis["ct"].shape[1])))


def test_the_switch_sends_large_calls_to_the_device(monkeypatch):
    from qtaim_gen.source.core import charge_engine as ce
    from qtaim_gen.source.core import gpu_kernels as gk
    from qtaim_gen.source.core import qtaim_engine as qe

    wfx, basis, pts = _load("rmechdb_652_step10_0_2")
    assert len(pts) >= ce.GPU_MIN_POINTS
    calls = []
    for fn in ("orbital_values", "density_derivatives"):
        real = getattr(gk, fn)
        monkeypatch.setattr(gk, fn, lambda *a, _real=real, _fn=fn, **k: calls.append(_fn) or _real(*a, **k))
    small = pts[: ce.GPU_MIN_POINTS - 1]

    ref_phi = ce.orbital_values(pts, wfx["coords"], basis)
    ref_d = qe.density_derivatives(pts, wfx, basis)
    assert ce.gpu_device(len(pts)) is None and ce.gpu_meta() == {} and not calls

    monkeypatch.setenv("QTAIM_GEN_DEVICE", "cpu")
    ce.orbital_values(small, wfx["coords"], basis)
    qe.density_derivatives(small, wfx, basis)
    assert not calls
    _close(ce.orbital_values(pts, wfx["coords"], basis), ref_phi)
    _check_derivatives(qe.density_derivatives(pts, wfx, basis), ref_d)
    assert calls == ["orbital_values", "density_derivatives"]
    import torch

    assert ce.gpu_meta() == {"device": {"device": "cpu", "torch": torch.__version__}}


def test_the_device_copy_goes_with_its_array():
    from qtaim_gen.source.core import gpu_kernels as gk

    a = np.arange(12.0).reshape(4, 3)
    key = (id(a), "cpu")
    t = gk._on_device(a, "cpu")
    assert gk._on_device(a, "cpu") is t and key in gk._DEVICE_COPIES
    a[0, 0] = 5.0  # a copy, not a view of the host array
    assert t[0, 0] == 0.0
    del a
    gc.collect()
    assert key not in gk._DEVICE_COPIES


def _numbers(obj, path=()):
    if isinstance(obj, dict):
        for k, v in obj.items():
            yield from _numbers(v, path + (k,))
    elif isinstance(obj, (list, tuple)):
        for i, v in enumerate(obj):
            yield from _numbers(v, path + (i,))
    else:
        yield path, obj


@pytest.mark.parametrize("full_set", [0, 1])
@pytest.mark.parametrize("name", NAMES)
def test_charge_engine_run_on_the_device(name, full_set, monkeypatch):
    """The whole engine through the switch, with the Fukui functions: the same keys, every
    stored value within 1e-9 of the numba route (the MBIS fits, which stop at 1e-8 e, within
    1e-6), and the device in the metadata."""
    from qtaim_gen.source.core import charge_engine as ce

    path = os.path.join(FIXTURES, name, "orca.wfx")
    molden = os.path.join(FIXTURES, name, "orca_window.molden.input")
    ref = ce.run(path, full_set=full_set, molden_path=molden)
    monkeypatch.setenv("QTAIM_GEN_DEVICE", "cpu")
    new = ce.run(path, full_set=full_set, molden_path=molden)
    assert ref["_meta"]["fukui"] is not None
    assert new["_meta"].pop("device")["device"] == "cpu"
    ref.pop("_meta")
    new.pop("_meta")
    ref_items, new_items = dict(_numbers(ref)), dict(_numbers(new))
    assert list(new_items) == list(ref_items)
    for key, r in ref_items.items():
        v = new_items[key]
        if isinstance(r, float):
            assert v == pytest.approx(r, abs=1e-6 if str(key[0]).startswith("mbis") else 1e-9, nan_ok=True), key
        else:
            assert v == r, key
