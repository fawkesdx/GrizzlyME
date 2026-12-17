"""Physical photoemission final state from a UPF pseudopotential (``rad_type="upf"``).

For each species and outgoing channel l' = l +- 1 the continuum wave u_l'(r) at the photoelectron
energy is the regular solution of the radial equation in the screened neutral atom

    V(r) = V_loc + V_Hartree[rho_val] + V_xc^LDA[rho_val + rho_core]  (+ nonlocal projectors of l', j-averaged)

matched to free waves outside the atom, u -> sin(kr - l'pi/2 + delta_l').  The initial radial function is
the pseudo-atomic wavefunction chi_l(r) = r R_l(r) of the same file.  The radial factor that replaces
chinook's free-electron ``B`` is

    B_l'(E) = (-i)^l' * Int r^2 [u_l'(r) / (k r)] chi_l(r) dr * exp(+i delta_l')

(the bra of the time-reversed scattering state, 4 pi sum (-i)^l' exp(i delta_l') R_l' Y_l'm'(k) Y*_l'm'(r);
this assumes ``angular_fix=True``, the default).  With ``V = 0`` it reduces to chinook's ``j_l'(kr)`` integral.
No adjustable parameter.  Units: Rydberg atomic units internally, Angstrom for ``B`` (as chinook).
"""

from __future__ import annotations

import re
from functools import lru_cache

import numpy as np
from scipy.integrate import trapezoid
from scipy.interpolate import CubicSpline
from scipy.linalg import solve_banded
from scipy.special import spherical_jn, spherical_yn

RY = 13.605693123  # eV
BOHR = 0.529177210903  # Angstrom
_H = 0.01  # bohr, solver grid for non-uniform UPF meshes
_RMAX = 40.0  # bohr, matching radius cap (neutral atom: V_scr ~ 0 well before this)


def _tag(text: str, tag: str):
    """(attribute string, float array) of the first ``<tag ...>values</tag>`` or None."""
    m = re.search(rf"<{tag}(\s[^>]*)?>(.*?)</{tag}>", text, re.S)
    if m is None:
        return None
    return m.group(1) or "", np.array(m.group(2).split(), float)


def _attr(attrs: str, name: str):
    m = re.search(rf'\b{name}\s*=\s*"\s*([^"]*?)\s*"', attrs)
    return m.group(1) if m else None


def read_upf(path: str) -> dict:
    """Parse the parts of a UPF v2 file needed here (norm-conserving; US/PAW augmentation is ignored)."""
    with open(path) as f:
        t = f.read()
    if "<PP_R" not in t or "<UPF" not in t:
        raise ValueError(f"{path}: only UPF version 2 files are supported")
    r = _tag(t, "PP_R")[1]
    out = {
        "r": r,
        "vloc": _tag(t, "PP_LOCAL")[1],
        "rho": _tag(t, "PP_RHOATOM")[1],  # 4 pi r^2 rho_val
        "core": (_tag(t, "PP_NLCC") or ("", np.zeros_like(r)))[1],
    }
    rel_beta = {int(i): float(j) for i, j in re.findall(r'<PP_RELBETA\.(\d+)[^>]*\bjjj="\s*([\d.Ee+-]+)', t)}
    rel_chi = {int(i): float(j) for i, j in re.findall(r'<PP_RELWFC\.(\d+)[^>]*\bjchi="\s*([\d.Ee+-]+)', t)}
    betas = []
    for i in range(1, len(re.findall(r"<PP_BETA\.\d+", t)) + 1):
        attrs, v = _tag(t, rf"PP_BETA\.{i}")
        b = np.zeros_like(r)
        b[: len(v)] = v
        betas.append((int(_attr(attrs, "angular_momentum")), rel_beta.get(i), b))
    out["betas"] = betas
    nb = len(betas)
    out["dij"] = _tag(t, "PP_DIJ")[1].reshape(nb, nb) if nb else np.zeros((0, 0))
    chis = []
    for i in range(1, len(re.findall(r"<PP_CHI\.\d+", t)) + 1):
        attrs, v = _tag(t, rf"PP_CHI\.{i}")
        c = np.zeros_like(r)
        c[: len(v)] = v
        chis.append({"label": _attr(attrs, "label") or "", "l": int(_attr(attrs, "l")), "j": rel_chi.get(i), "chi": c})
    out["chis"] = chis
    return out


def vxc_pz(rho):
    """LDA exchange-correlation potential (Perdew-Zunger 81), Rydberg, rho in e/bohr^3."""
    rho = np.maximum(rho, 1e-30)
    rs = (3.0 / (4 * np.pi * rho)) ** (1 / 3)
    vx = -2.0 * (3.0 * rho / np.pi) ** (1 / 3)
    g, b1, b2 = -0.1423, 1.0529, 0.3334
    A, B, C, D = 0.0311, -0.048, 0.0020, -0.0116
    hi = rs >= 1
    sq = np.sqrt(rs)
    with np.errstate(divide="ignore", invalid="ignore"):
        vc_hi = g * (1 + 7 / 6 * b1 * sq + 4 / 3 * b2 * rs) / (1 + b1 * sq + b2 * rs) ** 2
        vc_lo = A * np.log(rs) + (B - A / 3) + 2 / 3 * C * rs * np.log(rs) + (2 * D - C) / 3 * rs
    return vx + 2.0 * np.where(hi, vc_hi, vc_lo)  # correlation Ha -> Ry


class AtomContinuum:
    """Screened-atom continuum solver for one UPF file."""

    def __init__(self, upf_path: str):
        p = read_upf(upf_path)
        r0 = p["r"]
        h = r0[1] - r0[0]
        if abs(r0[0]) < 1e-12 and np.allclose(np.diff(r0), h, rtol=0, atol=1e-9):
            r = r0[r0 <= _RMAX + 1e-9]  # already a uniform grid from 0 (e.g. ONCVPSP / PseudoDojo)
        else:  # logarithmic grids: resample inside the tabulated range
            h = _H
            r = np.arange(0.0, min(r0[-1], _RMAX) - 1e-9, h)

        def rs(y):
            return np.interp(r, r0, y)

        rho4 = rs(p["rho"])
        q_in = np.cumsum(rho4) * h  # charge inside r
        with np.errstate(divide="ignore", invalid="ignore"):
            g = np.where(r > 0, rho4 / r, 0.0)
            vh = 2.0 * (q_in / r + np.cumsum(g[::-1])[::-1] * h - g * h)  # Ry
            rho = rho4 / (4 * np.pi * r**2)
        vh[0], rho[0] = vh[1], rho[1]
        vloc = rs(p["vloc"])
        self.r, self.h = r, h
        self.vscr = vloc + vh + vxc_pz(rho + rs(p["core"]))
        self.zval = q_in[-1]
        self.betas = [(l, j, rs(b)) for l, j, b in p["betas"]]
        self.dij = p["dij"]
        self.chis = [dict(c, chi=rs(c["chi"])) for c in p["chis"]]

    def solve(self, l: int, ekin_eV: float, rmt: float | None = None, free: bool = False):
        """Regular solution at ``ekin_eV``: ``(delta_l, u)`` with ``u -> sin(kr - l pi/2 + delta)``.

        ``rmt`` (Angstrom) cuts the potential to zero beyond a muffin-tin radius; ``free`` sets V = 0.
        """
        r, h = self.r, self.h
        e = ekin_eV / RY
        k = np.sqrt(e)
        n = len(r)
        V = np.zeros(n) if free else self.vscr.copy()
        if rmt is not None:
            V[r > rmt / BOHR] = 0.0
        with np.errstate(divide="ignore", invalid="ignore"):
            veff = V + l * (l + 1) / r**2
        N = n - 2  # interior points; u(0) = 0, u(r_max) = 1
        ab = np.zeros((3, N))
        ab[0, 1:] = -1 / h**2
        ab[2, :-1] = -1 / h**2
        ab[1] = 2 / h**2 + veff[1:-1] - e

        def lin(rhs):
            return solve_banded((1, 1), ab, rhs)

        rhs0 = np.zeros(N)
        rhs0[-1] = 1 / h**2
        u = np.zeros(n)
        u[-1] = 1.0
        u[1:-1] = lin(rhs0)
        idx = [] if free else [i for i, (lb, _, _) in enumerate(self.betas) if lb == l]
        if idx:
            # separable nonlocal part, j-averaged: V_nl u = sum_ab w_j beta_a D_ab <beta_b|u>
            wj = np.array([1.0 if self.betas[i][1] is None else (2 * self.betas[i][1] + 1) / (2 * (2 * l + 1)) for i in idx])
            Bm = np.array([self.betas[i][2] for i in idx])
            if rmt is not None:
                Bm = Bm * (r <= rmt / BOHR)
            Dm = self.dij[np.ix_(idx, idx)] * wj[:, None]
            W = np.array([np.concatenate([[0], lin(-(Dm[:, a] @ Bm)[1:-1]), [0]]) for a in range(len(idx))])
            ov0 = Bm @ u * h
            ovW = Bm @ W.T * h
            u = u + np.linalg.solve(np.eye(len(idx)) - ovW, ov0) @ W
        if u[3] < 0:
            u = -u
        i1, i2 = n - 60, n - 5
        x1, x2 = k * r[i1], k * r[i2]
        M = np.array(
            [
                [x1 * spherical_jn(l, x1), -x1 * spherical_yn(l, x1)],
                [x2 * spherical_jn(l, x2), -x2 * spherical_yn(l, x2)],
            ]
        )
        a, b = np.linalg.solve(M, [u[i1], u[i2]])
        return float(np.arctan2(b, a)), u / np.hypot(a, b)

    def pick_chi(self, l: int, n: int | None = None) -> np.ndarray:
        """Pseudo-wavefunction chi(r) for angular momentum ``l`` (label n first, then j = l + 1/2)."""
        cands = [c for c in self.chis if c["l"] == l]
        if not cands:
            raise ValueError(f"UPF has no PP_CHI with l={l} (available: {[c['label'] for c in self.chis]})")
        if n is not None and any(c["label"].startswith(str(n)) for c in cands):
            cands = [c for c in cands if c["label"].startswith(str(n))]
        cands.sort(key=lambda c: 0 if c["j"] is None or abs(c["j"] - l - 0.5) < 1e-6 else 1)
        return cands[0]["chi"]

    def channel(self, l: int, lp: int, ekin_eV: float, n: int | None = None, rmt: float | None = None) -> complex:
        """Complex radial factor ``B_l'`` of one outgoing channel (chinook convention, Angstrom units)."""
        if lp < 0:
            return 0.0j
        d, u = self.solve(lp, ekin_eV, rmt=rmt)
        k = np.sqrt(ekin_eV / RY)
        r = self.r[1:]
        val = trapezoid(r**2 * u[1:] / (k * r) * self.pick_chi(l, n)[1:], r)
        return (-1j) ** lp * val * BOHR**2.5 * np.exp(1j * d)


@lru_cache(maxsize=None)
def _atom(path: str) -> AtomContinuum:
    return AtomContinuum(path)


def make_radint_pointer_upf(rad_dict: dict, basis, Eb: tuple, de: float = 0.25):
    """Drop-in for ``chinook.radint_lib.make_radint_pointer`` with ``rad_type="upf"``.

    ``rad_dict["rad_args"]`` maps chinook atom index -> UPF path, plus an optional ``"rmt"``
    entry ``{atom: muffin-tin radius in Angstrom}``.  ``B(E)`` is tabulated every ``de`` eV over ``Eb``
    and interpolated with a cubic spline (same callable API as chinook's ``Bfuncs``).
    """
    args = dict(rad_dict.get("rad_args") or {})
    rmt = args.pop("rmt", {}) or {}
    hv, W = float(rad_dict["hv"]), float(rad_dict["W"])
    n_e = max(4, int(np.ceil((Eb[1] - Eb[0]) / de)) + 1)
    E = np.linspace(Eb[0], Eb[1], n_e)
    ekin = hv - W + E
    if ekin.min() <= 0:
        raise ValueError("rad_type='upf': photoelectron kinetic energy must be positive over the energy window")
    Blist, keys, pointers = [], [], []
    for o in basis:
        key = (int(o.atom), int(o.n), int(o.l))
        if key not in keys:
            if o.atom not in args:
                raise ValueError(f"rad_type='upf': rad_args has no UPF file for atom {o.atom}")
            at = _atom(str(args[o.atom]))
            row = []
            for lp in (o.l - 1, o.l + 1):
                vals = np.array([at.channel(o.l, lp, e, n=o.n, rmt=rmt.get(o.atom)) for e in ekin])
                row.append(CubicSpline(E, vals))
            Blist.append(row)
            keys.append(key)
        pointers.append(keys.index(key))
    return np.array(Blist, dtype=object), np.array(pointers)
