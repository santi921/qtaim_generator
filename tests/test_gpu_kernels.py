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


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("full_set", [0, 1])
@pytest.mark.parametrize("name", NAMES)
def test_charge_engine_run_on_the_device(name, full_set, device, monkeypatch):
    """The whole engine through the switch, with the Fukui functions: the same keys, every
    stored value within 1e-9 of the numba route (the MBIS fits, which stop at 1e-8 e, within
    1e-6), and the device in the metadata."""
    from qtaim_gen.source.core import charge_engine as ce

    path = os.path.join(FIXTURES, name, "orca.wfx")
    molden = os.path.join(FIXTURES, name, "orca_window.molden.input")
    ref = ce.run(path, full_set=full_set, molden_path=molden)
    monkeypatch.setenv("QTAIM_GEN_DEVICE", device)
    new = ce.run(path, full_set=full_set, molden_path=molden)
    assert ref["_meta"]["fukui"] is not None
    assert new["_meta"].pop("device")["device"] == device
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


def test_out_of_device_memory_falls_back_to_the_numba_route(monkeypatch):
    """A device call that runs out of memory is tried once more; if that fails too the caller
    gets the numba route's result and the call is counted in the device metadata. The next
    call goes to the device again, except for the MBIS fit's functions, which stay on the
    numba route until end_step(). Another error is raised."""
    import torch

    from qtaim_gen.source.core import charge_engine as ce
    from qtaim_gen.source.core import gpu_kernels as gk

    wfx, basis, pts = _load(NAMES[0])
    assert len(pts) >= ce.GPU_MIN_POINTS
    ref = ce.orbital_values(pts, wfx["coords"], basis)
    device_values = gk.orbital_values
    calls = []

    def orbital_values(*args):
        calls.append(1)
        raise torch.OutOfMemoryError("CUDA out of memory")

    def mbis_map(*args):
        calls.append(1)
        raise RuntimeError("CUDA error: out of memory")

    monkeypatch.setattr(gk, "orbital_values", orbital_values)
    monkeypatch.setenv("QTAIM_GEN_DEVICE", "cpu")
    gk.release()
    try:
        assert np.array_equal(ce.orbital_values(pts, wfx["coords"], basis), ref)
        assert np.array_equal(ce.orbital_values(pts, wfx["coords"], basis), ref)
        assert len(calls) == 4 and gk.FALLBACKS == {"orbital_values": 2}
        assert gk.device_info("cpu")["out_of_memory"] == ["orbital_values"]
        rho, _, _, _ = ce.density_pass(pts, wfx["coords"], basis, wfx)  # other device functions still run
        _close(rho, ce.density(pts, wfx["coords"], basis, wfx, phi2=ref**2)[0])

        def orbital_values(*args):  # noqa: F811
            calls.append(1)
            if len(calls) == 5:
                raise torch.OutOfMemoryError("CUDA out of memory")
            return device_values(*args)

        monkeypatch.setattr(gk, "orbital_values", orbital_values)
        _close(ce.orbital_values(pts, wfx["coords"], basis), ref)  # the second try succeeds
        assert len(calls) == 6 and gk.FALLBACKS == {"orbital_values": 2}

        del calls[:]
        assert gk.on_device(mbis_map) is None and gk.on_device(mbis_map) is None
        assert len(calls) == 2 and gk.FALLBACKS["mbis_map"] == 1
        gk.end_step()
        assert gk.on_device(mbis_map) is None
        assert len(calls) == 4 and gk.FALLBACKS["mbis_map"] == 2
        gk.release()
        assert not gk.FALLBACKS and "out_of_memory" not in gk.device_info("cpu")

        def orbital_values(*args):  # noqa: F811
            raise RuntimeError("another failure")

        monkeypatch.setattr(gk, "orbital_values", orbital_values)
        with pytest.raises(RuntimeError, match="another failure"):
            ce.orbital_values(pts, wfx["coords"], basis)
    finally:
        gk.release()
