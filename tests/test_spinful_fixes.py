"""Spinful matrix elements, depth fix and out-of-plane final-state phase (toy SOC model)."""

from __future__ import annotations

import contextlib
import io

import numpy as np
import pytest
import torch

import grizzly  # noqa: F401  (chinook compat shims)
import chinook.ARPES_lib as arpes_lib
import chinook.build_lib as build_lib
from chinook.ARPES_lib import Yvect

from grizzly import GrizzlyExperiment, GrizzlyMEv2FeatureError, light_polarizations, mirror_parts, symmetrize

HB2M = 3.80998


def toy_tb():
    """Two p-shell atoms on a square lattice, both on the mirror plane x = 0, at different depths, with SOC."""
    pos = [np.array([0.0, 0.0, 0.0]), np.array([0.0, 1.5, -1.2])]
    orbs = [["21x", "21y", "21z"], ["31x", "31y", "31z"]]
    rng = np.random.default_rng(3)
    H = [[i, i, 0.0, 0.0, 0.0, e] for i, e in enumerate([-0.6, -0.5, -0.9, -0.2, -0.3, -0.1])]
    for d in ([3.0, 0, 0], [0, 3.0, 0]):
        for i in range(3):
            for j in range(3):
                H.append([i, j, *d, rng.normal(0, 0.15)])
                H.append([3 + i, 3 + j, *d, rng.normal(0, 0.1)])
    for i in range(3):
        for j in range(3):
            H.append([i, 3 + j, *(pos[1] - pos[0]), rng.normal(0, 0.2)])
    full = H + [[j, i, -x, -y, -z, np.conj(t)] for i, j, x, y, z, t in H if not (i == j and x == y == z == 0)]
    labels = orbs[0] + orbs[1]
    sym = symmetrize(full, labels, [(-1, 1, 1)], spinful=False, time_reversal=True)
    upper = [h for h in sym if h[0] <= h[1]]
    basis = {"atoms": [0, 1], "Z": {0: 6, 1: 14}, "pos": pos, "orbs": orbs,
             "spin": {"bool": True, "soc": True, "lam": {0: 0.05, 1: 0.1}}}
    ham = {"type": "list", "list": upper, "cutoff": 5.0,
           "spin": {"bool": True, "soc": True, "lam": {0: 0.05, 1: 0.1}}}
    with contextlib.redirect_stdout(io.StringIO()):
        return build_lib.gen_TB(build_lib.gen_basis(basis), ham)


def arpes_dict(pol):
    return {"cube": {"X": [-0.6, 0.6, 9], "Y": [-0.3, 0.3, 3], "kz": 0.0, "E": [-2.0, 1.0, 40]},
            "hv": 30.0, "W": 4.5, "mfp": 5.0, "pol": pol, "T": 30.0,
            "resolution": {"E": 0.05, "k": 0.02}, "SE": ["constant", 0.05], "threads": 0}


def reference_Mk(exp, V0):
    """numpy port of the corrected chinook M_compute (same depth for both spins, kz phase, angular fix)."""
    z = np.array([o.pos[2] for o in exp.basis])
    z = z - z.max()
    pref0 = np.array([o.sigma for o in exp.basis]) * np.exp(-np.abs(z) / (2 * exp.mfp))
    ns = len(exp.TB.basis)
    h = ns // 2
    out = np.zeros_like(exp.Mk)
    for i in np.where(exp.th >= 0)[0]:
        ik, ib, E, th = int(exp.pks[i, 0] // ns), int(exp.pks[i, 0] % ns), exp.pks[i, 3], exp.th[i]
        Y = Yvect(exp.Largs, exp.Margs, th, exp.ph[ik] + np.pi)[exp.orbital_pointers]
        B = np.array([[b[0](E), b[1](E)] for b in exp.Bfuncs])
        ekin = exp.hv - exp.W + E
        kz = np.sqrt(max((ekin + V0) / HB2M - ekin / HB2M * np.sin(th) ** 2, 0.0))
        c = exp.Ev[ik, :, ib] * pref0 * np.exp(-1j * kz * z)
        pref = c[:, None] * B[exp.radint_pointers]
        G = np.einsum("ij,ijkl->ikl", exp.proj_arr, Y * exp.Gbasis)
        out[i, 0] = np.einsum("ij,ijk->k", pref[:h], G[:h])[::-1]
        out[i, 1] = np.einsum("ij,ijk->k", pref[h:], G[h:])[::-1]
    return out


@pytest.fixture(scope="module")
def tb():
    return toy_tb()


def _grizzly(tb, device="cpu", **kw):
    g = GrizzlyExperiment(tb, arpes_dict(light_polarizations(50.0)["LH"]), device=device, **kw)
    with contextlib.redirect_stdout(io.StringIO()):
        g.datacube(use_grizzly_diagonalize=False)
    return g


def test_spinful_matches_stock_chinook(tb):
    with contextlib.redirect_stdout(io.StringIO()):
        ref = arpes_lib.experiment(tb, arpes_dict(light_polarizations(50.0)["LH"]))
        ref.datacube()
    g = _grizzly(tb, depth_fix=False, kz_phase=False, angular_fix=False)
    assert g._exp.spin and np.abs(ref.Mk).max() > 0
    np.testing.assert_allclose(g.Mk, ref.Mk, rtol=0, atol=1e-10 * np.abs(ref.Mk).max())


def test_spinful_fixed_matches_reference(tb):
    g = _grizzly(tb, V0=8.0)
    np.testing.assert_allclose(g.Mk, reference_Mk(g._exp, 8.0), rtol=0, atol=1e-10 * np.abs(g.Mk).max())


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
def test_spinful_cuda_parity(tb):
    np.testing.assert_allclose(_grizzly(tb, device="cuda").Mk, _grizzly(tb).Mk, atol=1e-12)


def _maps(g):
    out = {}
    for name, e in light_polarizations(50.0, "yz").items():
        out[name] = g.spectral({"pol": e})[0]
    return out


def test_mirror_symmetry_with_fixes(tb):
    """Light in the y-z (mirror) plane: LH, LV even and CD odd under kx -> -kx."""
    m = _maps(_grizzly(tb))
    for name in ("LH", "LV"):
        assert mirror_parts(m[name], axis=1)[1] < 1e-12
    assert mirror_parts(m["CP"] - m["CM"], axis=1)[0] < 1e-12
    assert mirror_parts(m["CP"] - m["CM"], axis=1)[1] > 1e-3  # CD is not trivially zero


def test_chinook_depth_breaks_mirror(tb):
    """chinook 1.1.3 attenuates the two spin copies differently: the mirror relation fails without the fix."""
    m = _maps(_grizzly(tb, depth_fix=False, kz_phase=False, angular_fix=False))
    assert mirror_parts(m["LH"], axis=1)[1] > 1e-4


def test_sarpes_rejected(tb):
    d = arpes_dict(light_polarizations(50.0)["LH"])
    d["spin"] = [1, np.array([0.0, 0.0, 1.0])]
    with pytest.raises(GrizzlyMEv2FeatureError):
        with contextlib.redirect_stdout(io.StringIO()):
            GrizzlyExperiment(tb, d, device="cpu")
