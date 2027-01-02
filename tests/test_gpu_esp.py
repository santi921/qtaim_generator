"""The electronic ESP on a CUDA device (core/gpu_esp.py): the kernel under numba-cuda's
simulator (no GPU needed), the switch and the fallback, and with QTAIM_GEN_TEST_DEVICE=cuda
the kernel and CHELPG on that device."""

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
NAMES = ["XeCl4_step2_0_1", "rmechdb_652_step10_0_2"]  # Hermite orders 0-6
DEVICE = os.environ.get("QTAIM_GEN_TEST_DEVICE", "")
on_cuda = pytest.mark.skipif(not DEVICE.startswith("cuda"), reason="needs QTAIM_GEN_TEST_DEVICE=cuda")
RTOL = 1e-12  # of the largest reference value


def _fixture(name):
    """(wfx, basis, CHELPG fit points, ESP pairs) of a fixture."""
    from qtaim_gen.source.core import charge_engine as ce
    from qtaim_gen.source.core import chelpg, esp

    wfx = ce.read_wfx(os.path.join(FIXTURES, name, "orca.wfx"))
    basis = ce.prepare_basis(wfx)
    pts = chelpg.chelpg_points(wfx["coords"], chelpg.chelpg_radii(wfx["atnums"]))
    return wfx, basis, pts, esp.esp_pairs(wfx, basis)


def _take(pairs, keep):
    """The pairs keep (indices, ascending) of a pair list."""
    p_exp, p_ctr, pref, L, off, D = pairs
    noff = np.concatenate([[0], np.cumsum(off[keep + 1] - off[keep])]).astype(np.int64)
    return (p_exp[keep].copy(), p_ctr[keep].copy(), pref[keep].copy(), L[keep].copy(), noff,
            np.concatenate([D[off[k]:off[k + 1]] for k in keep]))


def _synthetic(per_order=3, seed=0):
    """Pairs of every Hermite order 0-10 with random exponents, centres and coefficients, and
    points on both branches of the Boys function: every centre, points near them, and points
    beyond every FAR_T."""
    from qtaim_gen.source.core.esp_hermite import LMAX_PAIR, NTRI

    rng = np.random.default_rng(seed)
    L = np.repeat(np.arange(LMAX_PAIR + 1), per_order).astype(np.int64)
    n = len(L)
    p_ctr = rng.uniform(-1.5, 1.5, (n, 3))
    off = np.concatenate([[0], np.cumsum(NTRI[L])]).astype(np.int64)
    pairs = (rng.uniform(0.2, 4.0, n), p_ctr, rng.uniform(0.5, 2.0, n), L, off, rng.normal(size=off[-1]))
    pts = np.concatenate([p_ctr, rng.uniform(-3.0, 3.0, (12, 3)), rng.uniform(22.0, 30.0, (4, 3))])
    return pts, pairs


def _host(pts, pairs):
    from qtaim_gen.source.core import esp
    from qtaim_gen.source.core.esp_hermite import NTRI, OP_C, OP_DIR, OP_S1, OP_S2

    return esp._esp_e_blocked(np.ascontiguousarray(pts), *pairs, esp.NEAR_TABLE, esp.NEAR_EXP, esp._INV_FACT,
                              esp._RDEN, esp.FAR_T, NTRI, OP_DIR, OP_S1, OP_S2, OP_C, 64)


def _close(new, ref):
    assert new.shape == ref.shape
    assert np.abs(new - ref).max() <= RTOL * np.abs(ref).max()


SIMULATED = """
import sys
import numpy as np
import numba
assert numba.config.ENABLE_CUDASIM
sys.path.insert(0, sys.argv[1])
import test_gpu_esp as t
from qtaim_gen.source.core import esp
from qtaim_gen.source.core import gpu_esp as ge
from qtaim_gen.source.core.gpu_mbis import _launch

def kernel(pts, pairs):
    pts = np.ascontiguousarray(pts)
    out = np.full(len(pts), np.nan)
    _launch(ge._esp_e, len(pts), 8, pts, *pairs, esp.NEAR_TABLE, esp.NEAR_EXP, esp._RDEN, esp.FAR_T, out)
    return out

pts, pairs = t._synthetic()
far = pairs[0][None, :] * ((pairs[1][None, :, :] - pts[:, None, :]) ** 2).sum(axis=2) >= esp.FAR_T[pairs[3]][None, :]
assert far.any(axis=0).all() and (~far).any(axis=0).all()
new = kernel(pts, pairs)
t._close(new, t._host(pts, pairs))
assert np.array_equal(new, kernel(pts, pairs))
n = far.size
_, _, pts, pairs = t._fixture(sys.argv[2])
L = pairs[3]
pairs = t._take(pairs, np.sort(np.concatenate([np.where(L == l)[0][:30] for l in np.unique(L)])))
pts = pts[:: len(pts) // 20]
t._close(kernel(pts, pairs), t._host(pts, pairs))
print("simulated pair-points", n + len(pts) * len(pairs[0]))
"""


def test_kernel_matches_the_numba_route_under_the_simulator():
    """The kernel on host arrays (numba-cuda's simulator, set before numba is imported, so in
    a subprocess) against esp._esp_e_blocked, within 1e-12 of the largest value: random pairs
    of every Hermite order 0-10 at points on both branches of the Boys function (repeated bit
    for bit), and some of a fixture's pairs of each order at some of its CHELPG points."""
    tests = os.path.dirname(os.path.abspath(__file__))
    env = {k: v for k, v in os.environ.items() if k != "QTAIM_GEN_DEVICE"}
    env.update(NUMBA_ENABLE_CUDASIM="1", CUDA_VISIBLE_DEVICES="", PYTHONPATH=os.path.dirname(tests))
    done = subprocess.run([sys.executable, "-c", SIMULATED, tests, NAMES[1]], env=env, capture_output=True, text=True)
    assert done.returncode == 0, done.stderr[-2000:]
    assert "simulated pair-points" in done.stdout


def test_the_esp_stays_on_the_numba_route_off_cuda(monkeypatch):
    """CHELPG uses the device only for a CUDA device, and electrostatic_potential only in
    "exact" mode; without a device argument nothing changes."""
    from qtaim_gen.source.core import chelpg, esp, gpu_kernels

    wfx, basis, pts, pairs = _fixture(NAMES[1])
    ref, _ = chelpg.chelpg(wfx, basis)

    def boom(*args):
        raise AssertionError("device call")

    monkeypatch.setattr(gpu_kernels, "on_device", boom)
    monkeypatch.setenv("QTAIM_GEN_DEVICE", "cpu")
    assert np.array_equal(chelpg.chelpg(wfx, basis)[0], ref)
    few = pts[:64]
    ele = esp.electrostatic_potential(few, wfx, basis, pairs)[1]
    assert np.array_equal(esp.electrostatic_potential(few, wfx, basis, pairs, device="cpu")[1], ele)
    esp.electrostatic_potential(few, wfx, basis, pairs, boys_mode="reference", device="cuda")
    monkeypatch.setenv("QTAIM_GEN_DEVICE", "cuda")
    with pytest.raises(AssertionError, match="device call"):
        chelpg.chelpg(wfx, basis)


def test_out_of_device_memory_falls_back_to_the_numba_route(monkeypatch):
    """A device ESP that runs out of memory: the numba route's values, and the call counted."""
    import torch

    from qtaim_gen.source.core import esp, gpu_esp, gpu_kernels

    wfx, basis, pts, pairs = _fixture(NAMES[1])
    few = pts[:128]
    ref = esp.electrostatic_potential(few, wfx, basis, pairs)
    calls = []

    def esp_e_points(*args):
        calls.append(1)
        raise torch.OutOfMemoryError("CUDA out of memory")

    monkeypatch.setattr(gpu_esp, "esp_e_points", esp_e_points)
    gpu_kernels.release()
    try:
        new = esp.electrostatic_potential(few, wfx, basis, pairs, device="cuda")
        assert all(np.array_equal(a, b) for a, b in zip(new, ref))
        assert len(calls) == 2 and gpu_kernels.FALLBACKS == {"esp_e_points": 1}
    finally:
        gpu_kernels.release()


@on_cuda
@pytest.mark.parametrize("name", NAMES)
def test_kernel_matches_the_numba_route_on_the_device(name, monkeypatch):
    """All of a fixture's pairs at all of its CHELPG points: within 1e-12 of the largest
    value, repeated bit for bit, and the same in several launches."""
    from qtaim_gen.source.core import gpu_esp as ge

    _, _, pts, pairs = _fixture(name)
    new = ge.esp_e_points(pts, pairs, DEVICE)
    _close(new, _host(pts, pairs))
    assert np.array_equal(new, ge.esp_e_points(pts, pairs, DEVICE))
    monkeypatch.setattr(ge, "ESP_CHUNK", 1000)
    assert np.array_equal(new, ge.esp_e_points(pts, pairs, DEVICE))


@on_cuda
def test_every_hermite_order_on_the_device():
    from qtaim_gen.source.core import gpu_esp as ge

    pts, pairs = _synthetic(per_order=20, seed=1)
    _close(ge.esp_e_points(pts, pairs, DEVICE), _host(pts, pairs))


@on_cuda
@pytest.mark.parametrize("name", NAMES)
def test_chelpg_on_the_device(name, monkeypatch):
    """CHELPG with the ESP on the device: the numba route's charges at roundoff level, the
    same fit points and condition number, no fallback."""
    from qtaim_gen.source.core import chelpg, gpu_esp, gpu_kernels

    wfx, basis, pts, _ = _fixture(name)
    ref, ref_meta = chelpg.chelpg(wfx, basis)
    calls = []
    device_esp = gpu_esp.esp_e_points

    def esp_e_points(*args):
        calls.append(len(args[0]))
        return device_esp(*args)

    monkeypatch.setattr(gpu_esp, "esp_e_points", esp_e_points)
    gpu_kernels.release()
    monkeypatch.setenv("QTAIM_GEN_DEVICE", DEVICE)
    new, meta = chelpg.chelpg(wfx, basis)
    assert calls == [len(pts)] and not gpu_kernels.FALLBACKS
    assert np.abs(new - ref).max() <= 1e-10
    assert meta["n_points"] == ref_meta["n_points"] and meta["cond"] == ref_meta["cond"]
