# Changelog

## 0.3.0 (unreleased)

Physical matrix elements from DFT. See [the docs page](website/physical_me.md).

### Added
- **Spinful models** (chinook `spin_double`, SOC): one matrix-element row per final spin, intensity summed over both.
- `GrizzlyExperiment(..., depth_fix=True, kz_phase=True, V0=10.0)`:
  - `depth_fix`: same `exp(-|z|/2λ)` attenuation for both spin copies (works around a chinook 1.1.3 defect that breaks mirror / time-reversal symmetry);
  - `kz_phase`: out-of-plane final-state phase `exp(-i kz_in z)` per orbital, with inner potential `V0`.
- `rad_type="upf"`: screened-atom continuum final state (phase shifts and radial functions) from UPF pseudopotentials (`grizzly.final_state`).
- `grizzly.wannier`: `w90_to_chinook` (hr.dat + wsvec.dat, spinors), `compare_bands`, `unfold_kgrid`, `substitute_bands` (hybrid / GW eigenvalues on PBE eigenvectors), `tb_hk`.
- `grizzly.symmetry.symmetrize`: exact averaging over axis-sign point operations and time reversal.
- `grizzly.diagnostics`: `light_polarizations`, `polarization_maps`, `mirror_parts`.
- `require_no_sarpes`.

### Changed
- Spinful models no longer raise; only spin-resolved detection (SARPES) raises `GrizzlyMEv2FeatureError`.
- **Default output changes** for models whose orbitals are not all at the same z (`depth_fix`, `kz_phase`).
  Pass `depth_fix=False, kz_phase=False` to reproduce stock chinook exactly.
- `scipy` is now a direct dependency (already required by chinook).

## 0.2.1
- Torch `all_Y` / Gaunt setup (`ylm_mode`).

## 0.2.0
- Torch radial integrals for `slater` / `hydrogenic` (`radint_mode`), disk radial cache.
