# Physical matrix elements from DFT

Stock chinook computes ARPES matrix elements with a free-electron (plane-wave) final state and
hydrogen-like radial functions. That is enough for many linear-dichroism trends, but circular
dichroism (CD) depends on the *phases* of the outgoing partial waves, and those come from the
crystal potential. GrizzlyME 0.3 adds a material-independent workflow that keeps chinook's API:

```
DFT (QE) ──► Wannier90 ──► w90_to_chinook ──► [symmetrize] ──► [substitute_bands] ──► GrizzlyExperiment
                                                                                       rad_type="upf"
```

Everything below works for any material, any number of atoms and s/p/d Wannier projections, spinless or
spinor (SOC) models.

## 1. Import a Wannier90 model

```python
import chinook.build_lib as build_lib
from grizzly import w90_to_chinook, compare_bands

basis_dict, ham_dict, info = w90_to_chinook("wannier/mat")   # mat.win, mat_hr.dat (+ mat_wsvec.dat)
TB = build_lib.gen_TB(build_lib.gen_basis(basis_dict), ham_dict)

# check: TB vs DFT eigenvalues at the same k (Cartesian 1/Angstrom); median offset reported separately
print(compare_bands(info["hoppings"], info["nbasis"], kpts, E_dft))
```

Conventions (all handled for you):

* hoppings divided by the `hr.dat` degeneracy; with `use_ws_distance`, each hopping is split equally over
  its Wigner–Seitz images from `seed_wsvec.dat`;
* orbital order: projection lines in `.win` order, every matching atom, then Wannier90's m_r order;
  `p: pz px py → 1z 1x 1y`, `d: dz2 dxz dyz dx2-y2 dxy → 2ZR 2xz 2yz 2XY 2xy` (both Condon–Shortley);
* spinors: Wannier90 interleaves spin (orbital 1 ↑, orbital 1 ↓, …); chinook's spin-doubled basis is
  `[↓ block | ↑ block]`, so ↑ goes to the second half;
* hopping vectors `d = R + τ_j − τ_i` (orbital-position gauge), Cartesian Å;
* z is shifted so the **topmost orbital is at z = 0** (surface), deeper orbitals negative;
* principal quantum numbers default to the valence shell (pass `n={"W": 5}` to override).

Only element-name projection sites with full shells (`s`, `p`, `d`, `l=0..2`) are supported; hybrids,
`mr=` subsets and `f=`/`c=` sites raise a clear error.

## 2. Symmetrize (recommended)

Wannier models break crystal symmetries at the meV level. That mixes near-degenerate states and makes
simulated ARPES visibly asymmetric. Average over the point group and time reversal:

```python
from grizzly import symmetrize
H = symmetrize(info["hoppings"], info["labels"], generators=[(-1, 1, 1)], spinful=info["spinful"])
ham_dict["list"] = H
```

Operations are diagonal sign triples (mirrors, two-fold rotations, inversion); the group is closed
automatically. Time reversal is `T = iσ_y K` (or `K` for spinless models).

## 3. Hybrid / GW band energies (optional)

Quantum ESPRESSO cannot run `nscf` with hybrid functionals, so Wannierize PBE and keep its eigenvectors
while substituting the hybrid eigenvalues on the full k grid of the hybrid run:

```python
from grizzly import unfold_kgrid, substitute_bands
kfull, Efull = unfold_kgrid(k_irr_frac, E_hse_irr, grid=(12, 6, 1), ops=[np.diag([-1, 1, 1])])
H_hse = substitute_bands(H, info["nbasis"], info["cell"], info["tau"], (12, 6, 1), kfull, Efull)
```

`E_hse_irr` must hold, per k point, the hybrid eigenvalues of the bands the Wannier model describes
(same count as the TB basis), on the same energy zero.
Hoppings are rebuilt with the minimum-image `d` in the k-grid supercell (degenerate images split).
**Self-test:** substituting the model's own eigenvalues must reproduce it off-grid. A plain rescaling of
on-site energies and hoppings is usually *not* enough to reproduce hybrid bands.

## 4. Matrix elements with a physical final state

```python
from grizzly import GrizzlyExperiment, light_polarizations, polarization_maps

# chinook atom index -> element is info["species"]; one UPF file per element
rad_args = {i: f"pseudo/{el}.upf" for i, el in enumerate(info["species"])}
ARPES = {"cube": {"X": [-1.0, 1.0, 201], "Y": [0, 0, 1], "kz": 0.0, "E": [-2.0, 0.5, 250]},
         "hv": 60.0, "W": 4.5, "mfp": 5.0, "T": 20.0, "pol": np.array([1, 0, 0]),
         "SE": ["constant", 0.03], "resolution": {"E": 0.03, "k": 0.01},
         "rad_type": "upf", "rad_args": rad_args}

exp = GrizzlyExperiment(TB, ARPES, device="auto", V0=10.0)   # depth_fix, kz_phase, angular_fix on by default
exp.datacube()
maps = polarization_maps(exp, light_polarizations(50.0, plane="yz", side=1))
cd = maps["CP"] - maps["CM"]
```

### What changes relative to stock chinook

| Option | Default | Effect |
|--------|---------|--------|
| spinful models | supported | `M_s = Σ_{orbitals of spin s} …`, intensity `Σ_s |M_s·ε|²` |
| `depth_fix` | `True` | every orbital weighted by `exp(−|z|/2λ)`, same for both spins |
| `kz_phase` | `True` | per-orbital out-of-plane phase `exp(−i k_z,in z)` |
| `angular_fix` | `True` | correct angular factor (below) |
| `V0` | `10.0` eV | inner potential: `k_z,in = sqrt((E_kin + V0)/(ħ²/2m) − k_∥²)` |
| `rad_type="upf"` | opt-in | screened-atom continuum final state (below) |

**Depth fix (chinook 1.1.3 defect).** `orbital.copy()` keeps `slab_index`, so in a spin-doubled basis the
spin-up copies get `depth = z` while the originals keep `depth = 0`. With any orbital below the surface
the two spins are attenuated differently, which breaks mirror and time-reversal symmetry (e.g. LH(k) ≠
LH(−k), and CD picks up an unphysical even part). GrizzlyME uses the same depth for both spins.

**Out-of-plane phase.** In the orbital-position gauge the in-plane phases cancel by momentum conservation,
but the z phase `exp(−i k_z z_orb)` does not; chinook omits it. It matters for multi-layer bases.

**Angular fix (chinook 1.1.3 defect).** chinook takes its dipole Gaunt coefficients from
`sympy.physics.wigner.gaunt(l, 1, l', m, u, −m')`, i.e. with `Y_l',−m'` instead of `Y*_l'm'`, which drops a
factor `(−1)^m'`; that is the same as evaluating the final-state harmonic at `φ + π`. Its `Mk` columns are
ordered `Δm = −1, 0, +1` but `pol_2_sph` returns `Y_11, Y_10, Y_1−1`, which mirrors the light `x → −x`.
Together chinook computes `M(k_x, k_y; ε_x, ε_y, ε_z)` as the correct `M(−k_x, −k_y; −ε_x, ε_y, ε_z)` with the
same initial-state coefficients. This changes linear dichroism and can flip CD. GrizzlyME evaluates at
`φ + π` and reverses the columns; the result equals `⟨k|ε·r|φ⟩` for a plane-wave final state exactly
(`tests/test_angular_convention.py`, which uses the addition theorem and no Ylm/Gaunt convention).

**`rad_type="upf"`.** For each species and outgoing channel `l' = l ± 1`:

* initial radial function: the pseudo-atomic wavefunction `χ_l(r)` of the UPF file (`PP_CHI`; label with
  the orbital's n first, then `j = l + 1/2` for fully relativistic files);
* final radial function: regular continuum solution `u_l'(r)` at `E_kin` in the screened neutral atom
  `V = V_loc + V_H[ρ_val] + V_xc^LDA[ρ_val + ρ_core]` plus the nonlocal projectors of `l'` (j-averaged),
  matched to free waves outside the atom → phase shift `δ_l'` and amplitude together;
* `B_l'(E) = (−i)^l' ∫ r² [u_l'(r)/(kr)] χ_l(r) dr · e^{+iδ_l'}`. This replaces chinook's
  `(−i)^l' ∫ r³ j_l'(kr) R(r) dr` and reduces to it for `V = 0`. The `e^{+iδ}` comes from the bra of the
  time-reversed scattering state, `4π Σ (−i)^l' e^{iδ_l'} R_l' Y_l'm'(k̂) Y*_l'm'(r̂)`; it assumes
  `angular_fix=True` (the default);
* `B(E)` is tabulated every 0.25 eV over the energy window and spline-interpolated, then cached like the
  other radial types.

Options in `rad_args`: `{atom_index: path}` per species and optionally `"rmt": {atom_index: r_MT (Å)}`
(muffin-tin cut; phase shifts are usually insensitive to it). No adjustable parameter.

## 5. Checks

```python
from grizzly import mirror_parts
even, odd = mirror_parts(maps["LH"], axis=1)   # kx -> -kx
```

For a mirror plane that contains the plane of incidence, LH and LV must be even and CD odd. With the
fixes above this holds to machine precision on mirror-symmetric models (see
`tests/test_spinful_fixes.py`). Without `depth_fix` it fails for spinful models with sub-surface orbitals.

## Caveats

* **Energy window.** Include states about 0.5 eV beyond the plotted window (pad `cube["E"]` and crop),
  otherwise truncated Lorentzian tails make vertical stripes.
* UPF v2 only. Designed for norm-conserving pseudopotentials (ONCVPSP / PseudoDojo); for ultrasoft / PAW
  files the augmentation charges are ignored. Logarithmic meshes are resampled.
* Exchange–correlation of the screened atom is LDA (Perdew–Zunger), whatever functional the pseudopotential
  was made with.
* The final state is atomic (single-centre); multiple and single scattering off neighbours is not included.
* Spin-resolved detection (SARPES, `ARPES_dict["spin"]`) is not supported yet.
