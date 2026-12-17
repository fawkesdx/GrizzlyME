"""Angular factor of the dipole matrix element against a convention-free reference.

The plane-wave final state projected on l' is (2l'+1)/(4 pi) P_l'(k.r) (addition theorem), so
A_l'(k, eps, orbital) = int dOmega (2l'+1)/(4 pi) P_l'(k.r) (eps.r) Y_orbital(r) needs no Ylm, Gaunt or
polarization convention. chinook 1.1.3 differs from it (direction rotated by pi about z, eps mirrored x -> -x);
``angular_fix`` removes that.
"""

from __future__ import annotations

import contextlib
import io

import numpy as np
import pytest
from scipy.special import eval_legendre

import grizzly  # noqa: F401  (chinook compat shims)
import chinook.build_lib as build_lib
from chinook.ARPES_lib import pol_2_sph
from chinook.Ylm import Y as Ych

from grizzly import GrizzlyExperiment

ORBS = ["21x", "21y", "21z", "32xy", "32yz", "32xz", "32ZR", "32XY"]


def single_atom_tb():
    """One atom, p and d shells mixed by complex on-site terms, so eigenstates are generic combinations."""
    rng = np.random.default_rng(5)
    n = len(ORBS)
    H = [[i, i, 0.0, 0.0, 0.0, -0.2 * i] for i in range(n)]
    H += [[i, j, 0.0, 0.0, 0.0, complex(*rng.normal(0, 0.1, 2))] for i in range(n) for j in range(i + 1, n)]
    basis = {"atoms": [0], "Z": {0: 26}, "pos": [np.zeros(3)], "orbs": [ORBS], "spin": {"bool": False}}
    ham = {"type": "list", "list": H, "cutoff": 1.0, "spin": {"bool": False}}
    with contextlib.redirect_stdout(io.StringIO()):
        return build_lib.gen_TB(build_lib.gen_basis(basis), ham)


def legendre_A(orb_proj, lp, kdir, eps, n=48):
    x, w = np.polynomial.legendre.leggauss(n)
    ph = np.linspace(0, 2 * np.pi, 2 * n, endpoint=False)
    TH, PH = np.meshgrid(np.arccos(x), ph, indexing="ij")
    W = np.outer(w, np.full(2 * n, np.pi / n))
    r = np.stack([np.sin(TH) * np.cos(PH), np.sin(TH) * np.sin(PH), np.cos(TH)])
    Yorb = sum((a + 1j * b) * Ych(int(l), int(m), TH, PH) for a, b, l, m in orb_proj)
    P = (2 * lp + 1) / (4 * np.pi) * eval_legendre(lp, np.einsum("i,ijk->jk", kdir, r))
    return np.sum(W * P * np.einsum("i,ijk->jk", eps, r) * Yorb)


@pytest.mark.parametrize("fix", [True, False])
def test_angular_factor(fix):
    eps = np.array([0.3 + 0.5j, -0.7 + 0.1j, 0.4 - 0.2j])
    d = {"cube": {"X": [-0.8, 0.6, 3], "Y": [-0.5, 0.7, 3], "kz": 0.0, "E": [-2.0, 0.5, 30]},
         "hv": 40.0, "W": 4.5, "mfp": 5.0, "pol": eps, "T": 30.0,
         "resolution": {"E": 0.05, "k": 0.02}, "SE": ["constant", 0.05], "threads": 0}
    g = GrizzlyExperiment(single_atom_tb(), d, device="cpu", angular_fix=fix)
    with contextlib.redirect_stdout(io.StringIO()):
        g.datacube()
    e, ns = g._exp, len(ORBS)
    M = g.Mk[:, 0] @ pol_2_sph(eps)
    ref = np.zeros_like(M)
    for i in np.where(e.th >= 0)[0]:
        ik, ib, E, th = int(e.pks[i, 0] // ns), int(e.pks[i, 0] % ns), e.pks[i, 3], e.th[i]
        kdir = np.array([np.sin(th) * np.cos(e.ph[ik]), np.sin(th) * np.sin(e.ph[ik]), np.cos(th)])
        for o, orb in enumerate(e.basis):
            B = e.Bfuncs[e.radint_pointers[o]]
            for j, lp in enumerate((orb.l - 1, orb.l + 1)):
                if lp >= 0:
                    ref[i] += e.prefactors[o] * e.Ev[ik, o, ib] * B[j](E) * legendre_A(orb.proj, lp, kdir, eps)
    ref *= np.sqrt(3 / (4 * np.pi))  # pol_2_sph expands eps.r in Y_1u without the sqrt(4 pi / 3)
    assert np.abs(ref).max() > 0
    err = np.abs(M - ref).max() / np.abs(ref).max()
    assert (err < 1e-10) if fix else (err > 1e-2)
