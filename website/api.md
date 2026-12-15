# API

Public exports from `grizzly`:

| Symbol | Role |
|--------|------|
| `GrizzlyExperiment` | Drop-in wrapper around chinook `experiment` |
| `compute_all_Mk` | Batched matrix elements for valid peaks |
| `solve_H` | Batched H(k) diagonalization |
| `compute_fermi_distribution` | Fermi–Dirac weights |
| `compute_M_factor` | \|M·ε\|² factor (fixed or per-peak pol) |
| `compute_spectral_intensity` | Scatter-add Green’s function peaks |
| `gaussian_convolution_3d` | FFT Gaussian broadening |
| `get_device` | Device selection helper |
| `GrizzlyMEv2FeatureError` | Raised for SARPES / deferred features |
| `w90_to_chinook` | Wannier90 `seed.win` + `seed_hr.dat` → chinook `basis_dict`, `hamiltonian_dict` |
| `compare_bands` | TB eigenvalues vs reference (DFT) bands |
| `symmetrize` | Exact point-group + time-reversal averaging of a hopping list |
| `unfold_kgrid`, `substitute_bands` | Hybrid / GW eigenvalues on Wannier eigenvectors |
| `tb_hk` | H(k) of a chinook hopping list (NumPy) |
| `AtomContinuum`, `make_radint_pointer_upf` | Screened-atom continuum final state (`rad_type='upf'`) |
| `surface_prefactors` | Spin-independent depth attenuation |
| `light_polarizations`, `polarization_maps`, `mirror_parts` | Geometry helper, LH/LV/CP/CM maps, mirror check |
| `prepare_me_shell` | Cached basis-level ME tables + radial-integral backend choice |

Module layout: `grizzly/experiment.py`, `engine.py`, `hamiltonian.py`, `spectral.py`, `me_shell.py`, `radint_cache.py`, `radint_torch.py`, `ylm_torch.py`, `utils.py`, `future.py`, `final_state.py`, `wannier.py`, `symmetry.py`, `diagnostics.py`.
