# Scope & limits

## Supported (v0.3)

| Feature | Notes |
|---------|--------|
| Spinless TB | `spin={'bool': False}` |
| Spinful TB (SOC) | chinook spin-doubled basis; intensity summed over final spin |
| Depth fix / out-of-plane phase / angular fix | `depth_fix`, `kz_phase`, `V0`, `angular_fix` (on by default) |
| Physical final state | `rad_type='upf'` (UPF v2, norm-conserving) |
| Wannier90 import | s/p/d on element sites, spinors, `use_ws_distance` |
| Symmetrization | mirrors / C2 / inversion + time reversal |
| Hybrid-band substitution | `unfold_kgrid` + `substitute_bands` |
| Momentum cubes | `X`, `Y`, `E` |
| Angle cubes | `Tx`, `Ty`, `E` (uses chinook `gen_all_pol`) |
| Multi-orbital bases | Validated on graphene π and an 8-orbital s/p test model |
| CPU and CUDA | `device='cpu'` / `'cuda'` / `'auto'` |
| Torch radial integrals | `rad_type='slater'` / `'hydrogenic'` |

## Not in v0.3

| Feature | Behavior |
|---------|----------|
| SARPES (spin-resolved detection) | Raises `GrizzlyMEv2FeatureError` |
| Scattering off neighbouring atoms | Not included (atomic final state only) |
| `prepare_me_shell` depth fix / k_z phase | Shell keeps chinook prefactors (TensorSpec integration pending) |
| Torch radial integrals for `grid` / `exec` / `fixed` | Falls back to chinook |
| MPS float64 | Unsupported — use CPU |
| Chinook interactive plot GUI | Unchanged; use your own plotting |
| Bit-identical `Ig` vs scipy `gaussian_filter` | FFT circular vs reflect; small relative difference possible |

## Correctness

Automated tests compare GrizzlyME to chinook on:

- Matrix elements (tight absolute tolerances)
- Raw spectral intensity with shared eigenpairs
- Hamiltonian eigenvalues / eigenvectors

See `tests/` in the repository. Run `pytest tests/ -q` after install.

## What “alpha” means

The accelerated path is exercised and parity-tested for the supported scope. Unusual chinook options (custom `rad_type`, slab truncation) may be untested or rejected. Report issues on GitHub.
