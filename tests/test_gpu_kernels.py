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
    {"phi2": True, "cts": True}, {"elf_only": True, "phi2": True, "cts": True}])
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


@pytest.mark.parametrize("name", NAMES)
def test_charge_engine_run_on_the_device(name, monkeypatch):
    """The whole full_set 0 engine through the switch: every stored value within 1e-9 of the
    numba route, the same keys, and the device in the metadata."""
    from qtaim_gen.source.core import charge_engine as ce

    path = os.path.join(FIXTURES, name, "orca.wfx")
    ref = ce.run(path)
    monkeypatch.setenv("QTAIM_GEN_DEVICE", "cpu")
    new = ce.run(path)
    assert new["_meta"].pop("device")["device"] == "cpu"
    ref["_meta"].pop("timings_s")
    new["_meta"].pop("timings_s")
    ref_items, new_items = dict(_numbers(ref)), dict(_numbers(new))
    assert list(new_items) == list(ref_items)
    for key, r in ref_items.items():
        v = new_items[key]
        if isinstance(r, float):
            assert v == pytest.approx(r, abs=1e-9, nan_ok=True), key
        else:
            assert v == r, key
