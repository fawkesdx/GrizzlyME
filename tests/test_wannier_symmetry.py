"""Wannier90 importer, band substitution and exact symmetrization on tiny synthetic models."""

from __future__ import annotations

import contextlib
import io

import numpy as np
import pytest

import grizzly  # noqa: F401
import chinook.build_lib as build_lib

from grizzly import compare_bands, substitute_bands, symmetrize, tb_hk, unfold_kgrid, w90_to_chinook
from grizzly.hamiltonian import build_and_diagonalize, extract_hopping_data
from grizzly.symmetry import op_unitary

CELL = np.array([[3.0, 0.0, 0.0], [0.5, 3.2, 0.0], [0.0, 0.0, 15.0]])
FRAC = {"Ga": [0.0, 0.0, 0.5], "As": [0.4, 0.3, 0.45]}
N = 7  # Ga s + As p + Ga p (projection lines on purpose not grouped by atom)


def write_seed(tmp, spinful, rng):
    nw = 2 * N if spinful else N
    (tmp / "x.win").write_text(
        f"num_wann = {nw}\nspinors = {'.true.' if spinful else '.false.'}\n"
        "begin unit_cell_cart\nang\n" + "\n".join(" ".join(map(str, v)) for v in CELL) + "\nend unit_cell_cart\n"
        "begin atoms_frac\n" + "\n".join(f"{e} {' '.join(map(str, f))}" for e, f in FRAC.items()) + "\nend atoms_frac\n"
        "begin projections\nGa: s\nAs: p\nGa: l=1\nend projections\n"
    )
    Rs = [(a, b, 0) for a in (-1, 0, 1) for b in (-1, 0, 1)]
    HR = {}
    for R in Rs:
        if R in HR:
            continue
        M = rng.normal(size=(nw, nw)) + 1j * rng.normal(size=(nw, nw))
        if R == (0, 0, 0):
            M = M + M.conj().T
        HR[R] = 0.2 * M
        HR[tuple(-np.array(R))] = 0.2 * M.conj().T
    deg = {R: (2 if R == (1, 1, 0) or R == (-1, -1, 0) else 1) for R in Rs}
    lines = ["synthetic", str(nw), str(len(Rs)), " ".join(str(deg[R]) for R in Rs)]
    for R in Rs:
        for j in range(nw):
            for i in range(nw):
                t = HR[R][i, j] * deg[R]
                lines.append(f"{R[0]} {R[1]} {R[2]} {i + 1} {j + 1} {t.real:.12f} {t.imag:.12f}")
    (tmp / "x_hr.dat").write_text("\n".join(lines) + "\n")
    # one Wigner-Seitz split pair: H(R=(1,0,0))_{0,1} shared with R + (-1, 1, 0), and its Hermitian partner
    (tmp / "x_wsvec.dat").write_text("## use_ws_distance\n1 0 0 1 2\n2\n0 0 0\n-1 1 0\n-1 0 0 2 1\n2\n0 0 0\n1 -1 0\n")
    return HR


WS = {((1, 0, 0), 0, 1): [(0, 0, 0), (-1, 1, 0)], ((-1, 0, 0), 1, 0): [(0, 0, 0), (1, -1, 0)]}


def w90_hk(HR, k):
    """Wannier90 lattice-gauge H(k) with the same Wigner-Seitz split as the file."""
    n = len(next(iter(HR.values())))
    H = np.zeros((n, n), complex)
    for R, M in HR.items():
        for i in range(n):
            for j in range(n):
                sh = WS.get((R, i, j), [(0, 0, 0)])
                H[i, j] += M[i, j] / len(sh) * sum(np.exp(1j * k @ ((np.array(R) + s) @ CELL)) for s in sh)
    return H


@pytest.mark.parametrize("spinful", [False, True])
def test_w90_import_bands(tmp_path, spinful):
    HR = write_seed(tmp_path, spinful, np.random.default_rng(1))
    b, h, info = w90_to_chinook(tmp_path / "x")
    assert info["spinful"] is spinful and info["species"] == ["As", "Ga"]
    assert b["orbs"] == [["40", "41z", "41x", "41y"], ["41z", "41x", "41y"]]  # grouped by site, W90 order inside
    k = np.random.default_rng(2).normal(size=(6, 3))
    ref = np.array([np.linalg.eigvalsh(w90_hk(HR, kk)) for kk in k])
    np.testing.assert_allclose(np.linalg.eigvalsh(tb_hk(h["list"], info["nbasis"], k)), ref, atol=1e-9)
    with contextlib.redirect_stdout(io.StringIO()):
        TB = build_lib.gen_TB(build_lib.gen_basis(b), h)
    E, _ = build_and_diagonalize(k, extract_hopping_data(TB), device="cpu")
    np.testing.assert_allclose(E.numpy(), ref, atol=1e-9)
    assert compare_bands(h["list"], info["nbasis"], k, ref)["max"] < 1e-9
    zs = [p[2] for p in b["pos"]]
    assert max(zs) == 0.0 and min(zs) < 0


def test_w90_spin_order(tmp_path):
    """Wannier90 spin-up components (odd 1-based index) land in chinook's second (up) half."""
    write_seed(tmp_path, True, np.random.default_rng(1))
    tok = (tmp_path / "x_hr.dat").read_text().splitlines()
    out = tok[:4]
    for ln in tok[4:]:
        f = ln.split()
        i, j = int(f[3]), int(f[4])
        on = f[:3] == ["0", "0", "0"] and i == j
        out.append(" ".join(f[:5] + [("1.0" if i % 2 else "-1.0") if on else "0.0", "0.0"]))
    (tmp_path / "x_hr.dat").write_text("\n".join(out) + "\n")
    _, h, info = w90_to_chinook(tmp_path / "x")
    for i, j, *_, t in h["list"]:
        assert i == j and (t.real > 0) == (i >= N)


def toy_list(rng):
    tau = np.array([[0.0, 0.0, 0.0], [1.4, 0.9, -0.3]])
    a = np.array([[3.0, 0, 0], [0, 3.0, 0], [0, 0, 20.0]])
    H = []
    for i in range(2):
        H.append([i, i, 0.0, 0.0, 0.0, [-1.0, 0.5][i]])
    for R in ([1, 0, 0], [0, 1, 0]):
        for i in range(2):
            d = np.array(R, float) @ a
            t = rng.normal() * 0.3
            H += [[i, i, *d, t], [i, i, *-d, t]]
    for R in ([0, 0, 0], [-1, 0, 0], [0, -1, 0], [-1, -1, 0]):
        d = np.array(R, float) @ a + tau[1] - tau[0]
        t = rng.normal() * 0.4  # real: time-reversal symmetric, so E(-k) = E(k) for the unfolding
        H += [[0, 1, *d, t], [1, 0, *-d, np.conj(t)]]
    return H, a, tau


def test_substitute_bands_self_consistent():
    H, a, tau = toy_list(np.random.default_rng(4))
    grid = (6, 6, 1)
    kf = np.array([(i / 6, j / 6, 0.0) for i in range(6) for j in range(6)])
    recip = 2 * np.pi * np.linalg.inv(a).T
    E = np.linalg.eigvalsh(tb_hk(H, 2, kf @ recip))
    # irreducible half under time reversal, then unfold
    keys = [tuple(np.round(k * 6).astype(int)) for k in kf]
    irr = [n for n, q in enumerate(keys) if q <= tuple(np.mod(-np.array(q), 6))]
    kfull, Efull = unfold_kgrid(kf[irr], E[irr], grid)
    assert len(kfull) == 36
    new = substitute_bands(H, 2, a, tau, grid, kfull, Efull)
    kt = np.random.default_rng(5).normal(size=(8, 3))
    kt[:, 2] = 0
    np.testing.assert_allclose(np.linalg.eigvalsh(tb_hk(new, 2, kt)), np.linalg.eigvalsh(tb_hk(H, 2, kt)), atol=1e-9)
    # shifted energies -> a different model with the shifted spectrum on the grid
    new2 = substitute_bands(H, 2, a, tau, grid, kfull, Efull + [[-0.1, 0.2]], tol=0.0)
    np.testing.assert_allclose(np.linalg.eigvalsh(tb_hk(new2, 2, kfull @ recip)), Efull + [[-0.1, 0.2]], atol=1e-9)


def test_symmetrize_exact():
    labels = ["21x", "21y", "21z", "32xz", "32xy", "32ZR"]
    n = 2 * len(labels)
    rng = np.random.default_rng(7)
    H = []
    for d in ([0, 0, 0], [2.5, 0, 0], [0, 2.5, 0], [1.2, 0.7, -0.4]):
        M = rng.normal(size=(n, n)) + 1j * rng.normal(size=(n, n))
        if d == [0, 0, 0]:
            M = M + M.conj().T
        for i in range(n):
            for j in range(n):
                H.append([i, j, *d, M[i, j]])
                if d != [0, 0, 0]:
                    H.append([j, i, *(-np.array(d, float)), np.conj(M[i, j])])
    sym = symmetrize(H, labels, [(-1, 1, 1), (1, -1, 1)], spinful=True)
    k = np.random.default_rng(8).normal(size=(5, 3))
    Hk = tb_hk(sym, n, k)
    np.testing.assert_allclose(Hk, np.conj(np.transpose(Hk, (0, 2, 1))), atol=1e-12)
    for s in [(-1, 1, 1), (1, -1, 1), (-1, -1, 1)]:
        U = op_unitary(labels, s, True)
        np.testing.assert_allclose(U @ tb_hk(sym, n, k * s) @ U.conj().T, Hk, atol=1e-10)
    T = np.kron(np.array([[0, 1], [-1, 0]]), np.eye(len(labels)))
    np.testing.assert_allclose(T @ np.conj(tb_hk(sym, n, -k)) @ T.T, Hk, atol=1e-10)
    again = tb_hk(symmetrize(sym, labels, [(-1, 1, 1), (1, -1, 1)]), n, k)
    np.testing.assert_allclose(again, Hk, atol=1e-10)
