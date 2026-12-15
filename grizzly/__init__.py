"""GrizzlyME — GPU-accelerated ARPES matrix elements and spectral assembly."""

import collections
import collections.abc

if not hasattr(collections, "Iterable"):
    collections.Iterable = collections.abc.Iterable

from ._chinook_compat import ensure_chinook_headless_ok

ensure_chinook_headless_ok()

from .future import GrizzlyMEv2FeatureError, require_no_sarpes, require_spinless
from .experiment import GrizzlyExperiment
from .engine import compute_all_Mk, surface_prefactors
from .diagnostics import light_polarizations, mirror_parts, polarization_maps
from .final_state import AtomContinuum, make_radint_pointer_upf
from .symmetry import symmetrize
from .wannier import compare_bands, substitute_bands, tb_hk, unfold_kgrid, w90_to_chinook
from .hamiltonian import solve_H, extract_hopping_data, build_and_diagonalize
from .me_shell import PreparedMeShell, all_Y_torch, prepare_me_shell
from .spectral import (
    compute_fermi_distribution,
    compute_M_factor,
    compute_spectral_intensity,
    gaussian_convolution_3d,
)
from .utils import get_device

__all__ = [
    "GrizzlyExperiment",
    "GrizzlyMEv2FeatureError",
    "require_spinless",
    "require_no_sarpes",
    "compute_all_Mk",
    "surface_prefactors",
    "light_polarizations",
    "mirror_parts",
    "polarization_maps",
    "AtomContinuum",
    "make_radint_pointer_upf",
    "symmetrize",
    "compare_bands",
    "substitute_bands",
    "tb_hk",
    "unfold_kgrid",
    "w90_to_chinook",
    "solve_H",
    "extract_hopping_data",
    "build_and_diagonalize",
    "PreparedMeShell",
    "all_Y_torch",
    "prepare_me_shell",
    "compute_fermi_distribution",
    "compute_M_factor",
    "compute_spectral_intensity",
    "gaussian_convolution_3d",
    "get_device",
]
