"""Light geometry and symmetry checks for polarization-dependent ARPES."""

from __future__ import annotations

import numpy as np


def light_polarizations(theta_deg: float, plane: str = "yz", side: int = 1) -> dict:
    """Polarization vectors (sample frame, z = surface normal) for a beam at ``theta_deg`` from the normal.

    ``plane`` is the plane of incidence (``"yz"`` or ``"xz"``); the beam comes from the ``side * y``
    (or ``side * x``) half-space.  Returns ``{"LH": p, "LV": s, "CP": (s + i p)/sqrt2, "CM": (s - i p)/sqrt2}``
    with ``p = q x s`` and ``q`` the propagation direction.  CD = CP - CM.
    """
    t = np.radians(theta_deg)
    if plane == "yz":
        q = np.array([0.0, -side * np.sin(t), -np.cos(t)])
        s = np.array([1.0, 0.0, 0.0])
    elif plane == "xz":
        q = np.array([-side * np.sin(t), 0.0, -np.cos(t)])
        s = np.array([0.0, 1.0, 0.0])
    else:
        raise ValueError("plane must be 'yz' or 'xz'")
    p = np.cross(q, s)
    s, p = s.astype(complex), p.astype(complex)
    return {"LH": p, "LV": s, "CP": (s + 1j * p) / np.sqrt(2), "CM": (s - 1j * p) / np.sqrt(2)}


def polarization_maps(exp, pols: dict) -> dict:
    """Broadened maps ``{name: Ig}`` for each polarization; matrix elements are computed once."""
    return {name: exp.spectral({"pol": e})[1] for name, e in pols.items()}


def mirror_parts(I: np.ndarray, axis: int) -> tuple[float, float]:
    """Relative norms ``(even, odd)`` of ``I`` under ``k -> -k`` along ``axis`` (grid symmetric about 0).

    For a mirror plane containing the plane of incidence: LH and LV are even (odd part ~ 0) and
    CD = CP - CM is odd (even part ~ 0).
    """
    flipped = np.flip(I, axis=axis)
    n = np.linalg.norm(I) + 1e-300
    return float(np.linalg.norm(I + flipped) / (2 * n)), float(np.linalg.norm(I - flipped) / (2 * n))
