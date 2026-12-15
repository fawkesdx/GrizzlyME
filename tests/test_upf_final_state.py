"""rad_type='upf': screened-atom continuum final state from a (synthetic) UPF file."""

from __future__ import annotations

import contextlib
import io
import os
from pathlib import Path

import numpy as np
import pytest
from scipy.integrate import solve_ivp
from scipy.special import spherical_jn, spherical_yn

import grizzly  # noqa: F401
import chinook.build_lib as build_lib

from grizzly import GrizzlyExperiment, prepare_me_shell
from grizzly.final_state import RY, AtomContinuum


def _fmt(a):
    return "\n".join(" ".join(f"{x:.12e}" for x in a[i : i + 4]) for i in range(0, len(a), 4))


def write_upf(path: Path, r, D=-5.0, with_beta=True):
    """Tiny norm-conserving-like UPF v2: Gaussian-screened ion, one p projector, s and p pseudo-orbitals."""
    Z = 4.0
    with np.errstate(divide="ignore", invalid="ignore"):
        vloc = np.where(r > 0, -2 * Z * (1 - np.exp(-r / 0.6)) / r, -2 * Z / 0.6)
    rho4 = Z * 4 * r**2 * np.exp(-2 * r)  # integrates to Z (neutral atom)
    chi_s = 2 * r * np.exp(-r)
    chi_p = r**2 * np.exp(-r) / np.sqrt(6.0) * 2
    beta = r**2 * np.exp(-r)
    beta_blk = f'<PP_NONLOCAL>\n<PP_BETA.1 angular_momentum="1">\n{_fmt(beta)}\n</PP_BETA.1>\n<PP_DIJ>\n{D:.6e}\n</PP_DIJ>\n</PP_NONLOCAL>' if with_beta else ""
    path.write_text(
        f'<UPF version="2.0.1">\n<PP_MESH>\n<PP_R>\n{_fmt(r)}\n</PP_R>\n</PP_MESH>\n'
        f"<PP_LOCAL>\n{_fmt(vloc)}\n</PP_LOCAL>\n{beta_blk}\n<PP_PSWFC>\n"
        f'<PP_CHI.1 label="3S" l="0">\n{_fmt(chi_s)}\n</PP_CHI.1>\n'
        f'<PP_CHI.2 label="3P" l="1">\n{_fmt(chi_p)}\n</PP_CHI.2>\n</PP_PSWFC>\n'
        f"<PP_RHOATOM>\n{_fmt(rho4)}\n</PP_RHOATOM>\n</UPF>\n"
    )
    return path


@pytest.fixture(scope="module")
def upf(tmp_path_factory):
    return write_upf(tmp_path_factory.mktemp("upf") / "X.upf", np.arange(0, 20.0 + 1e-9, 0.01))


def test_free_wave_is_bessel(upf):
    a = AtomContinuum(str(upf))
    for l in range(4):
        d, u = a.solve(l, 50.0, free=True)
        k = np.sqrt(50.0 / RY)
        m = a.r > 2.0
        assert abs(np.degrees(d)) < 0.1
        np.testing.assert_allclose(u[m] / (k * a.r[m]), spherical_jn(l, k * a.r[m]), atol=2e-3)


def test_local_phase_shift_vs_ode(upf):
    """Banded finite-difference solve vs an independent adaptive ODE integration of the same potential."""
    a = AtomContinuum(str(upf))
    e, l = 40.0, 2
    k = np.sqrt(e / RY)
    V = lambda x: np.interp(x, a.r, a.vscr) + l * (l + 1) / x**2  # noqa: E731
    r0 = 1e-3
    sol = solve_ivp(lambda x, y: [y[1], (V(x) - e / RY) * y[0]], (r0, a.r[-1]), [r0 ** (l + 1), (l + 1) * r0**l],
                    rtol=1e-10, atol=1e-14, dense_output=True)
    x1, x2 = a.r[-60], a.r[-5]
    M = np.array([[k * x * spherical_jn(l, k * x), -k * x * spherical_yn(l, k * x)] for x in (x1, x2)])
    p, q = np.linalg.solve(M, [sol.sol(x1)[0], sol.sol(x2)[0]])
    dd = np.degrees(np.arctan2(q, p) - a.solve(l, e)[0])
    assert abs((dd + 90) % 180 - 90) < 0.05  # delta is defined modulo pi (sign of u)


def test_zero_projector_equals_local(tmp_path):
    r = np.arange(0, 20.0 + 1e-9, 0.01)
    a0 = AtomContinuum(str(write_upf(tmp_path / "a.upf", r, D=0.0)))
    a1 = AtomContinuum(str(write_upf(tmp_path / "b.upf", r, with_beta=False)))
    assert abs(a0.solve(1, 30.0)[0] - a1.solve(1, 30.0)[0]) < 1e-10
    a2 = AtomContinuum(str(write_upf(tmp_path / "c.upf", r)))
    assert abs(a2.solve(1, 30.0)[0] - a1.solve(1, 30.0)[0]) > 1e-3  # the projector acts


def test_log_grid_resampled(tmp_path, upf):
    rlog = np.exp(np.linspace(np.log(1e-4), np.log(20.0), 1500))
    alog = AtomContinuum(str(write_upf(tmp_path / "log.upf", rlog)))
    alin = AtomContinuum(str(upf))
    for l in (0, 1, 2):
        assert abs(np.degrees(alog.solve(l, 45.0)[0] - alin.solve(l, 45.0)[0])) < 0.2


def _tb():
    basis = {"atoms": [0], "Z": {0: 14}, "pos": [np.zeros(3)], "orbs": [["31x", "31y", "31z"]], "spin": {"bool": False}}
    H = [[i, i, 0.0, 0.0, 0.0, -0.5] for i in range(3)]
    for d in ([3.0, 0, 0], [0, 3.0, 0], [-3.0, 0, 0], [0, -3.0, 0]):
        H += [[i, i, *d, -0.3] for i in range(3)]
    with contextlib.redirect_stdout(io.StringIO()):
        return build_lib.gen_TB(build_lib.gen_basis(basis), {"type": "list", "list": H, "cutoff": 4.0, "spin": {"bool": False}})


def test_experiment_with_upf(upf):
    d = {"cube": {"X": [-0.4, 0.4, 5], "Y": [-0.4, 0.4, 5], "kz": 0.0, "E": [-2.0, 1.0, 20]},
         "hv": 40.0, "W": 4.5, "pol": np.array([1.0, 0.0, 1.0]), "T": 30.0, "resolution": {"E": 0.05, "k": 0.02},
         "SE": ["constant", 0.05], "rad_type": "upf", "rad_args": {0: str(upf), "rmt": {0: 1.5}}}
    g = GrizzlyExperiment(_tb(), d, device="cpu")
    with contextlib.redirect_stdout(io.StringIO()):
        g.datacube()
        I, Ig = g.spectral()
    assert np.isfinite(Ig).all() and Ig.max() > 0
    # same B as the stand-alone solver: l=1 -> l'=0 channel at the first tabulated energy
    a = AtomContinuum(str(upf))
    E0 = g._exp.pks[0, 3]
    b = g._exp.Bfuncs[0][0](E0)
    assert abs(b - a.channel(1, 0, 40.0 - 4.5 + E0, n=3, rmt=1.5)) < 1e-3 * abs(b)
    shell = prepare_me_shell(g._exp)
    assert shell.radint_source in ("upf", "cache")


@pytest.mark.skipif(not os.environ.get("GRIZZLY_TEST_UPF_DIR"), reason="set GRIZZLY_TEST_UPF_DIR to a folder with W_FR.upf")
def test_real_pseudodojo_phase_shifts():
    """Regression: fully relativistic PseudoDojo W (public file, not bundled) at E_kin = 70 eV."""
    a = AtomContinuum(str(Path(os.environ["GRIZZLY_TEST_UPF_DIR"]) / "W_FR.upf"))
    assert abs(np.degrees(a.solve(1, 70.0)[0]) - 149.6) < 0.1
    assert abs(np.degrees(a.solve(3, 70.0)[0]) - 116.7) < 0.1
