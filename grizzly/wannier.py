"""Wannier90 -> chinook tight-binding model, TB band checks, and band-energy substitution.

Conventions
-----------
* chinook hopping list entry ``[i, j, dx, dy, dz, t]`` adds ``t exp(i k.d)`` to ``H_ij(k)``, with
  ``d = R + tau_j - tau_i`` in Cartesian Angstrom (orbital-position gauge).
* Wannier90 orbital order: projection lines in ``.win`` order, for each line every matching atom in
  ``.win`` order, then the m_r components.  Real harmonics (both conventions Condon-Shortley):
  ``s -> 0``; ``p: m_r = 1..3 = pz, px, py -> 1z 1x 1y``;
  ``d: m_r = 1..5 = dz2, dxz, dyz, dx2-y2, dxy -> 2ZR 2xz 2yz 2XY 2xy``.
* Spinors (``num_wann = 2 x orbitals``) are interleaved in Wannier90 (orbital1 up, orbital1 down, ...).
  chinook's spin-doubled basis is ``[spin down block | spin up block]``; up maps to the second half.
* z is shifted so the topmost orbital sits at z = 0 (surface), deeper orbitals negative.
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np

W90_LABELS = {0: ["0"], 1: ["1z", "1x", "1y"], 2: ["2ZR", "2xz", "2yz", "2XY", "2xy"]}
_L = {"s": 0, "p": 1, "d": 2}
_BOHR = 0.529177210903
_PERIOD_ENDS = (2, 10, 18, 36, 54, 86, 118)


def valence_n(Z: int, l: int) -> int:
    """Principal quantum number of the valence shell with angular momentum ``l`` (s,p: period; d: period-1)."""
    period = next(i + 1 for i, z in enumerate(_PERIOD_ENDS) if Z <= z)
    return period - (l - 1) if l >= 2 else period


def _strip(text: str) -> str:
    return "\n".join(re.split(r"[!#]", ln)[0] for ln in text.splitlines())


def _block(text: str, name: str):
    m = re.search(rf"begin\s+{name}\s*\n(.*?)end\s+{name}", text, re.S | re.I)
    return None if m is None else [ln.split() for ln in m.group(1).strip().splitlines() if ln.strip()]


def read_win(path):
    """``(cell[3,3] Angstrom, atoms [(element, cart Angstrom)], projections [(element, [l, ...])], spinors)``."""
    t = _strip(Path(path).read_text())
    rows = _block(t, "unit_cell_cart")
    scale = 1.0
    if rows and len(rows[0]) == 1:
        scale = _BOHR if rows[0][0].lower().startswith("bohr") else 1.0
        rows = rows[1:]
    cell = np.array(rows, float) * scale
    frac = _block(t, "atoms_frac")
    if frac is not None:
        atoms = [(a[0], np.array(a[1:4], float) @ cell) for a in frac]
    else:
        rows = _block(t, "atoms_cart")
        s = 1.0
        if rows and len(rows[0]) == 1:
            s = _BOHR if rows[0][0].lower().startswith("bohr") else 1.0
            rows = rows[1:]
        atoms = [(a[0], np.array(a[1:4], float) * s) for a in rows]
    atoms = [(re.sub(r"\d+$", "", e), p) for e, p in atoms]
    projs = []
    m = re.search(r"begin\s+projections\s*\n(.*?)end\s+projections", t, re.S | re.I)
    for ln in (m.group(1).strip().splitlines() if m else []):
        if not ln.strip():
            continue
        if ":" not in ln:
            raise ValueError(f"unsupported projection line {ln!r}")
        site, ang = ln.split(":", 1)[:2]
        site = site.strip()
        if "=" in site or ":" in ang:
            raise ValueError(f"only element-name sites with full shells are supported: {ln!r}")
        ls = []
        for tok in re.split(r"[;,]", ang):
            tok = tok.strip().lower()
            if tok in _L:
                ls.append(_L[tok])
            elif re.fullmatch(r"l\s*=\s*[0-2]", tok):
                ls.append(int(tok[-1]))
            elif tok:
                raise ValueError(f"unsupported projection {tok!r} (s, p, d or l=0..2 only)")
        projs.append((site, ls))
    spinors = re.search(r"^\s*spinors\s*[=:]\s*\.?t", t, re.M | re.I) is not None
    return cell, atoms, projs, spinors


def orbital_list(atoms, projections):
    """Wannier90 orbital order: ``[(atom_index, element, l, label_suffix)]``."""
    orbs = []
    for el, ls in projections:
        for ia, (e, _) in enumerate(atoms):
            if e == el:
                for l in ls:
                    orbs += [(ia, el, l, lab) for lab in W90_LABELS[l]]
    return orbs


def read_hr(path):
    """``(num_wann, R[nh,3], i[nh], j[nh], t[nh])`` from ``seed_hr.dat``; t divided by the R degeneracy."""
    tok = Path(path).read_text().split("\n", 1)[1].split()
    nw, nR = int(tok[0]), int(tok[1])
    deg = np.array(tok[2 : 2 + nR], int)
    dat = np.array(tok[2 + nR : 2 + nR + 7 * nR * nw * nw], float).reshape(-1, 7)
    t = (dat[:, 5] + 1j * dat[:, 6]) / np.repeat(deg, nw * nw)
    return nw, dat[:, :3].astype(int), dat[:, 3].astype(int) - 1, dat[:, 4].astype(int) - 1, t


def read_wsvec(path):
    """``{(R1, R2, R3, i, j): [lattice shifts]}`` from ``seed_wsvec.dat`` (``use_ws_distance``)."""
    lines = [ln for ln in Path(path).read_text().splitlines()[1:] if ln.strip()]
    out, i = {}, 0
    while i < len(lines):
        q = [int(x) for x in lines[i].split()]
        n = int(lines[i + 1])
        out[(q[0], q[1], q[2], q[3] - 1, q[4] - 1)] = [tuple(int(x) for x in lines[i + 2 + k].split()) for k in range(n)]
        i += 2 + n
    return out


def w90_to_chinook(seed, n=None, ztop=None, tol=1e-6):
    """Build a chinook model from ``seed.win`` + ``seed_hr.dat`` (+ ``seed_wsvec.dat`` if present).

    Parameters
    ----------
    seed : str or Path
        Path prefix, e.g. ``"wannier/mat"`` for ``wannier/mat.win`` and ``wannier/mat_hr.dat``.
    n : dict, optional
        Principal quantum number per element, ``{"W": 5}``; default from the periodic table.
    ztop : float, optional
        z of the surface (default: topmost orbital).

    Returns
    -------
    basis_dict, hamiltonian_dict, info
        Pass to ``chinook.build_lib.gen_basis`` / ``gen_TB``.  ``info`` holds ``cell``, ``species``
        (chinook atom index -> element, for ``rad_args``), ``labels`` (chinook labels of one spin block),
        ``spinful``, ``hoppings`` (the list), ``nbasis`` and ``tau`` (Cartesian position of every basis
        orbital, for ``substitute_bands``).
    """
    from chinook.atomic_mass import get_num_from_el

    seed = str(seed)
    cell, atoms, projs, _ = read_win(seed + ".win")
    orbs = orbital_list(atoms, projs)
    N = len(orbs)
    nw, R, a, b, h = read_hr(seed + "_hr.dat")
    if nw not in (N, 2 * N):
        raise ValueError(f"num_wann={nw} does not match {N} projected orbitals (or 2x for spinors)")
    spinful = nw == 2 * N
    ws = read_wsvec(seed + "_wsvec.dat") if Path(seed + "_wsvec.dat").exists() else {}

    sites = list(dict.fromkeys(o[0] for o in orbs))  # Wannier90 order of first appearance
    order = [k for ia in sites for k, o in enumerate(orbs) if o[0] == ia]  # chinook basis = orbitals grouped by site
    perm = np.empty(N, int)
    perm[order] = np.arange(N)
    pos = np.array([atoms[o[0]][1] for o in orbs])
    pos[:, 2] -= pos[:, 2].max() if ztop is None else ztop

    if spinful:
        chi = lambda w: perm[w // 2] + (N if w % 2 == 0 else 0)  # noqa: E731
        orb = lambda w: w // 2  # noqa: E731
    else:
        chi = lambda w: perm[w]  # noqa: E731
        orb = lambda w: w  # noqa: E731
    H = {}
    for Rv, i, j, t in zip(R, a, b, h):
        if abs(t) < tol:
            continue
        shifts = ws.get((Rv[0], Rv[1], Rv[2], i, j), [(0, 0, 0)])
        for s in shifts:
            d = (Rv + np.array(s)) @ cell + pos[orb(j)] - pos[orb(i)]
            key = (int(chi(i)), int(chi(j)), *np.round(d, 6))
            H[key] = H.get(key, 0) + t / len(shifts)
    hoppings = [[k[0], k[1], k[2], k[3], k[4], v] for k, v in H.items()]

    species = sorted({o[1] for o in orbs})
    labels, site_orbs = [], []
    for ia in sites:
        el = atoms[ia][0]
        Z = int(get_num_from_el(el))
        labs = [str((n or {}).get(el, valence_n(Z, o[2]))) + o[3] for o in orbs if o[0] == ia]
        site_orbs.append(labs)
        labels += labs
    basis_dict = {
        "atoms": [species.index(atoms[ia][0]) for ia in sites],
        "Z": {i: int(get_num_from_el(e)) for i, e in enumerate(species)},
        "orbs": site_orbs,
        "pos": [pos[order[sum(len(x) for x in site_orbs[:k])]] for k in range(len(sites))],
        "spin": {"bool": spinful, "soc": False, "lam": {i: 0.0 for i in range(len(species))}},
    }
    ham_dict = {"type": "list", "list": hoppings, "cutoff": 1e3, "spin": {"bool": False}}
    tau = pos[order]
    info = {"cell": cell, "species": species, "labels": labels, "spinful": spinful,
            "hoppings": hoppings, "nbasis": nw, "tau": np.vstack([tau, tau]) if spinful else tau}
    return basis_dict, ham_dict, info


def tb_hk(hoppings, nbasis: int, kpts) -> np.ndarray:
    """``H(k)`` (Nk, nb, nb) of a chinook hopping list for Cartesian ``kpts`` (1/Angstrom)."""
    L = np.array(hoppings, dtype=complex)
    i, j = L[:, 0].real.astype(int), L[:, 1].real.astype(int)
    ph = np.exp(1j * np.atleast_2d(kpts) @ L[:, 2:5].real.T) * L[:, 5]
    H = np.zeros((ph.shape[0], nbasis, nbasis), complex)
    np.add.at(H, (slice(None), i, j), ph)
    return H


def compare_bands(hoppings, nbasis: int, kpts, E_ref):
    """TB eigenvalues vs reference (e.g. DFT) bands at the same k: each TB level against the nearest
    reference level.  Returns ``{"offset", "max", "rms"}`` (eV) after removing the median offset."""
    E_tb = np.linalg.eigvalsh(tb_hk(hoppings, nbasis, kpts))
    E_ref = np.asarray(E_ref, float)
    diff = np.array([[e - E_ref[k][np.argmin(abs(E_ref[k] - e))] for e in E_tb[k]] for k in range(len(E_tb))])
    off = float(np.median(diff))
    d = diff - off
    return {"offset": off, "max": float(abs(d).max()), "rms": float(np.sqrt((d**2).mean()))}


def unfold_kgrid(k_frac, E, grid, ops=None):
    """Unfold eigenvalues from irreducible k (fractional, reciprocal basis) to the full ``grid``.

    ``ops``: integer 3x3 matrices acting on fractional k (crystal point operations); time reversal
    (k -> -k) is always added.  Returns ``(k_frac_full[Nk,3], E_full[Nk, nb])`` sorted by grid index.
    """
    grid = np.array(grid, int)
    ops = [np.eye(3, dtype=int)] + [np.array(o, int) for o in (ops or [])]
    ops = ops + [-o for o in ops]
    table = {}
    for kf, e in zip(np.asarray(k_frac, float), E):
        for o in ops:
            key = tuple(int(x) for x in np.mod(np.round(o @ kf * grid), grid))
            table.setdefault(key, e)
    if len(table) != grid.prod():
        raise ValueError(f"unfolding covers {len(table)} of {grid.prod()} grid points; add symmetry operations")
    keys = sorted(table)
    return np.array(keys, float) / grid, np.array([table[q] for q in keys])


def substitute_bands(hoppings, nbasis: int, cell, tau, grid, k_frac, E_new, tol=1e-5):
    """Keep the TB eigenvectors, replace the eigenvalues: ``H'(k) = U(k) diag(E_new) U(k)^+`` on the full
    ``grid`` (``k_frac`` from ``unfold_kgrid``), Fourier transformed back to hoppings with the
    minimum-image ``d`` in the grid supercell (degenerate images share the hopping equally).

    Typical use: Wannierize PBE, substitute hybrid-functional or GW eigenvalues.  ``tau[nbasis, 3]`` are
    the Cartesian orbital positions of the TB model (the ``d`` gauge).  Self-test: ``E_new`` = the TB's own
    eigenvalues must reproduce the model off-grid when its hoppings fit inside the supercell.
    """
    cell = np.asarray(cell, float)
    tau = np.asarray(tau, float)
    grid = np.array(grid, int)
    recip = 2 * np.pi * np.linalg.inv(cell).T
    kc = np.asarray(k_frac, float) @ recip
    _, U = np.linalg.eigh(tb_hk(hoppings, nbasis, kc))
    Hk = np.einsum("kin,kn,kjn->kij", U, np.asarray(E_new, float), U.conj())
    Rs = np.array(np.meshgrid(*[np.arange(g) for g in grid], indexing="ij")).reshape(3, -1).T
    Rc = Rs @ cell
    dtau = tau[None, :, :] - tau[:, None, :]  # tau_j - tau_i
    Hg = Hk * np.exp(-1j * np.einsum("kc,ijc->kij", kc, dtau))
    t = np.einsum("km,kij->mij", np.exp(-1j * kc @ Rc.T), Hg) / len(kc)
    shifts = np.array(np.meshgrid(*[(-1, 0, 1) if g > 1 else (0,) for g in grid], indexing="ij")).reshape(3, -1).T
    S = shifts @ (grid[:, None] * cell)
    out = []
    for m, i, j in zip(*np.nonzero(abs(t) > tol)):
        imgs = Rc[m] + dtau[i, j] + S
        L = np.linalg.norm(imgs, axis=1)
        sel = np.nonzero(L < L.min() + 1e-4)[0]
        out += [[int(i), int(j), *np.round(imgs[s], 6), t[m, i, j] / len(sel)] for s in sel]
    return out
