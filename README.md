# VASP Python Utility Scripts

Python scripts for VASP pre- and post-processing, developed for computational materials science research on the LANTA HPC cluster.

**Author:** [Thanasee Thanasarnsurapong](https://scholar.google.com/citations?user=4KHXv9gAAAAJ)

---

## Overview

1. **Thermal transport** — force constants, phonon bands, Phono3py/ShengBTE lattice thermal conductivity
2. **Structural analysis** — interatomic distances, vibrational modes
3. **Mechanical properties** — elastic and piezoelectric tensors
4. **Structure preparation** — building and editing POSCARs
5. **MLFF utilities** — training errors, accuracy, `ML_AB` conversion and merging
6. **NEB calculations** — image generation and analysis
7. **Charge density analysis** — CHGCAR analysis, VASPKIT `.grd` plotting
8. **Calculation setup** — MAGMOM, dielectric and Born-charge tags

All scripts are standalone command-line tools with interactive prompts; `-h` prints the usage.

## Requirements

Python 3.8+, NumPy, SciPy, h5py, PyYAML, matplotlib, ASE, spglib, hiPhive, Phonopy/Phono3py

---

## Script Reference

### 1. Thermal Transport Analysis

#### `enforceIFC.py`

Enforces the rotational sum rules (Huang, Born-Huang) on the second-order force constants (IFC2) with [hiPhive](https://hiphive.materialsmodeling.org/). Needs `POSCAR` (primitive cell) and `SPOSCAR` (supercell).

```
Usage: enforceIFC.py <input FORCE_CONSTANTS>
```

The corrected IFC2 replaces the input in the same format (HDF5 or text) and layout (full or compact); the original is kept as `<name>_old<ext>`, and the script stops if that file exists. Compact files use the `primitive_matrix` of a phonopy/phono3py yaml in the working directory (Phonopy `auto` if none). Only the rotational correction is added, so pairs beyond the hiPhive cutoff are unchanged. Without an argument, `FORCE_CONSTANTS` is used; if missing, it is generated with Phonopy 4.x from the `vaspout-*.h5` files and `phonopy_disp.yaml` (`phonopy-init` is skipped if `phonopy_params.yaml` exists).

#### `calRMS.py`
**Inspired by:** [ACS Appl. Energy Mater. 2022, 5, 11, 14522–14530](https://doi.org/10.1021/acsaem.2c03141)

RMS of each 3×3 IFC2 block in `FORCE_CONSTANTS` against the minimum-image interatomic distance in the supercell (`SPOSCAR`), to show how IFC2 decays with distance.

```
Usage: calRMS.py <SPOSCAR> <FORCE_CONSTANTS>
```

**Output:** `RMS_A-B.dat` per element pair — distance (Å), RMS (eV/Å<sup>2</sup>), sorted by distance.

#### `compareIFCs.py`

Compares DFT and MLFF force constants from Phono3py HDF5 files. The order is detected from `force_constants` (2nd, preferred) or `fc3` (3rd); RMSE and maximum |residual| are printed.

```
Usage: compareIFCs.py <DFT input> <MLFF input>
```

**Output:** `2ndIFCs.dat` or `3rdIFCs.dat` — DFT value, MLFF − DFT.

#### `reorderPhonopy.py`
**Inspired by:** [raymond-yiqunwang/phonon_bandplot](https://github.com/raymond-yiqunwang/phonon_bandplot)

Reconnects phonon branches across path-segment boundaries of a Phonopy `band.yaml` (Phonopy connects them only within each segment). The output is ready for `phonopy-bandplot`.

```
Usage: reorderPhonopy.py <input band.yaml> <output band.yaml>
```

The input needs eigenvectors: `phonopy-load --band "<band path>" --band-connection --eigenvectors`.

#### `getQPATH.py`

Writes `QLINES.dat` (same format as `KLINES.dat` from [VASPKIT](https://doi.org/10.1016/j.cpc.2021.108033)) from a `band.dat` made by `phonopy-bandplot --gnuplot`: vertical ticks at the high-symmetry q-points, the outer box and the zero-frequency line, for xmgrace or gnuplot.

```
Usage: getQPATH.py <input band.dat>
```

The frequency window is rounded outward to multiples of 5 THz: f<sub>min</sub> = min(5·floor(min f/5), −5), f<sub>max</sub> = 5·ceil(max f/5) + 5.

#### `convergePhono3py.py`

κ<sub>L</sub> against q-mesh from all [Phono3py](https://phonopy.github.io/phono3py/) `kappa-m*.hdf5` files in the current directory (`--br` and `--lbte`). The temperature is asked once per temperature grid.

```
Usage: convergePhono3py.py
```

The optional 2D renormalization (see below) is asked before the files are read and noted as a `#` line in each output header.

**Output** (Q<sub>x</sub> Q<sub>y</sub> Q<sub>z</sub> xx yy zz yz xz xy): `KappaVsMesh.dat`; `Kappa_RTAVsMesh.dat` (--lbte); `Kappa_intraVsMesh.dat`, `Kappa_interVsMesh.dat` (--br --tt); `Kappa_intra_exactVsMesh.dat`, `Kappa_intra_RTAVsMesh.dat`, `Kappa_interVsMesh.dat` (--lbte --tt). Datasets are written as stored; with --lbte --tt, `kappa` and `kappa_RTA` hold only the intra-band terms.

#### `analyzePhono3py.py`

Mode-resolved thermal transport from one Phono3py 4.x `kappa-mXXX.hdf5` file (`--br`, `--lbte`, `--tt smm19/njc23/ibdb19`).

```
Usage: analyzePhono3py.py <kappa HDF5 file> <gruneisen HDF5 file (optional)>
```

Files are named `<tag>-mXXX.dat` after the input mesh (e.g. `KappaVsT-m111111.dat`); κ<sub>L</sub> tensors are in W/(m·K), Voigt order (xx yy zz yz xz xy). Without a Grüneisen file, the script offers to run `phono3py --mesh <mesh> --gruneisen` (saved as `gruneisen-m<mesh>.hdf5`); a file on another mesh is skipped. The optional 2D renormalization is asked after loading and recorded in `Renorm2D_info.dat`.

- **vs. temperature:** `KappaVsT`, `Kappa_bandVsT` (3 acoustic + summed optical), `ContributeKappaVsT` (%), `CvVsT` (eV/K per cell), `Tau_CRTAVsT`, `Tau_AvgVsT`; `Kappa_RTAVsT`, `Kappa_RTA_bandVsT` (--lbte); `Kappa_intraVsT`, `Kappa_interVsT` (--br --tt); `Kappa_intra_RTAVsT`, `Kappa_intra_exactVsT`, `Kappa_interVsT` (--lbte --tt)
- **vs. frequency:** `GvVsFrequency`, `Gv_amplitudeVsFrequency` (km/s), `GruneisenVsFrequency`; `Gamma_isotopeVsFrequency`, `Tau_isotopeVsFrequency` (--isotope); `PqjVsFrequency` (--full-pp)
- **per temperature** (in `T<value>K/`, e.g. `T300.0K`): `GammaVsFrequency`, `TauVsFrequency`; mode, cumulative and derivative κ<sub>L</sub> vs. frequency and mean free path (`KappaVsFrequency`, `KappaVsMfp`, `cumulative_*`, `derivative_*`), and the same for `Kappa_RTA*` (--lbte); `Gamma_N/U`, `Tau_N/U` (--nu)

**Special cases:**
- `--lbte --reducible-colmat`: only the κ<sub>L</sub>-vs-temperature files are written.
- If `mode_kappa` does not sum to `kappa` (e.g. phono3py-wte `--br`), `ContributeKappaVsT` and `Tau_CRTAVsT` use the sum of `mode_kappa`.
- `--tt` datasets are written as stored, with no derived total (`--br --tt`: `kappa` = intra + inter; `--lbte --tt`: `kappa` = `kappa_intra_exact`).
- Outputs that need a missing dataset (`mode_kappa`, `mode_kappa_RTA`, `gv_by_gv`) are skipped with a warning.

**2D renormalization** (`convergePhono3py.py`, `analyzePhono3py.py`): `POSCAR` is read (a path is asked for if missing; 3D is used if it is not found), then the vacuum direction (a/b/c) and the thickness: t<sub>eff</sub> (atomic span along the layer normal + vdW radii of the two outermost atoms) or a value between the atomic span and the cell height. All κ<sub>L</sub> are multiplied by L<sub>proj</sub>/t, where L<sub>proj</sub> is the projection of the vacuum vector onto the normal. Units stay W/(m·K).

#### `poscar2control.py`

Converts a POSCAR into a `CONTROL.initial` file for [ShengBTE](https://www.shengbte.org/).

```
Usage: poscar2control.py <POSCAR>
```

**Prompts:**
1. 2D (Y/N) and vacuum direction — the sheet is centred at 0.5 and the vacuum vector shrunk so its height equals t<sub>eff</sub> or a custom thickness larger than the atomic span.
2. q-point spacing (2π/Å) → `ngrid`, n<sub>i</sub> = max(1, round(|b<sub>i</sub>|/(2π × spacing))), 1 along the vacuum.
3. Supercell (3 integers) → `scell`; must match the force-constant supercell.
4. Phonon process: 3 → `convergence=.true.`, `nthreads=-1`; 4 → `four_phonon=.true.` with `convergence` and `four_phonon_iteration` `.true.` (CPU) or `.false.` (GPU).

Repeated element blocks are merged into unique `elements`, keeping the atom order. Hard-coded: `lfactor=0.1`, `T=300.`, `scalebroad=1.0`, `nonanalytic=.false.`, `isotopes=.true.`, `autoisotopes=.true.`, `nanowire=.false.`, `onlyharmonic=.false.`.

#### `analyzeShengBTE.py`

Collects ShengBTE output (and, with `4ph`, [FourPhonon](https://github.com/FourPhonon/FourPhonon) four-phonon output) into plot-ready files. Run it in the ShengBTE output directory; an argument not starting with `4` means 3-phonon mode.

```
Usage: analyzeShengBTE.py <3ph/4ph>
```

Only `BTE.omega` and the `T<value>K/` folders are required; other missing inputs are skipped with a warning. κ<sub>L</sub> is written as the full 3×3 tensor (xx xy xz yx yy yz zx zy zz) in W/(m·K); Γ and τ = 1/Γ (τ = 0 for Γ ≤ 0) per branch.

- **vs. temperature:** `Kappa_RTAVsT`, `Kappa_CONVVsT`, `Kappa_bandVsT` (3 acoustic + summed optical), `HeatCapacityVsT` (J/(m<sup>3</sup>·K))
- **vs. frequency:** `GroupVelocityVsFrequency`, `GroupVelocityAmplitudeVsFrequency` (km/s), `GruneisenVsFrequency`, `ScatteringRate_Isotopic*`, `Lifetime_Isotopic*`, `P3*` (total, absorption, emission; scalar total in the header), `P4*` (total, recombination, redistribution, splitting; 4ph)
- **per temperature** (in `T<value>K/`): `CumulativeKappaVsMFP` (nm), `CumulativeKappaVsFrequency`; `ScatteringRate_3ph*`, `Lifetime_3ph*`, `WeightedPhaseSpace_3ph*` (total, `_Absorption`, `_Emission`) and the `_4ph*` versions (total, `_Recombination`, `_Redistribution`, `_Splitting`); `ScatteringRateVsFrequency`, `LifetimeVsFrequency` (3ph + isotope); `ScatteringRateFinalVsFrequency`, `LifetimeFinalVsFrequency` (iterative)

---

### 2. Structural Analysis

#### `calDistance.py`
**Inspired by:** [Jiraroj T-Thienprasert](https://scholar.google.com/citations?user=_U_cXy0AAAAJ)

Minimum-image interatomic distances.

```
Usage: calDistance.py <POSCAR>
```

- **Mode 1** — one atom to all others → `distance-unsorted.dat`, `distance-sorted.dat`
- **Mode 2** — atom pairs → `distance-atom-atom.dat`
- **Mode 3** — atom to the centroid of a group → `distance-atom-molecule.dat`
- **Mode 4** — z separation between the highest substrate atom and the lowest adsorbent atom (printed only), e.g. adsorption height or slab thickness

Groups use free-format selection (`all` not allowed in mode 4). If the POSCAR repeats an element block, atoms are regrouped by element (order prompted), indexes follow the regrouped order, and the regrouped structure is written to `MAPPED.vasp`.

#### `vaspVibration.py`
**Inspired by:** [QijingZheng/VaspVib2XSF](https://github.com/QijingZheng/VaspVib2XSF)

Writes each vibrational mode as `mode_<N>.xsf` for VESTA or XCrySDen.

```
Usage: vaspVibration.py <structure file> <OUTCAR or phonopy YAML> [scaling factor]
       vaspVibration.py <vaspout.h5> [scaling factor]
```

- **OUTCAR Γ modes** (IBRION = 5–8), descending frequency. The mass-weighted eigenvectors are read and divided by √m; the extra "Eigenvectors after division by SQRT(mass)" block written with NWRITE = 3 is ignored.
- **VASP phonon dispersion** (LPHON_DISPERSION), ascending frequency: from OUTCAR (PHON_NWRITE = −3; the structure file is the supercell POSCAR) or `vaspout.h5`. If OUTCAR has both, you choose.
- **Phonopy** `band.yaml`, `mesh.yaml` or `qpoints.yaml` with `--eigenvectors`, ascending frequency.

For q-point data, the q-point is chosen from the high-symmetry points (segment ends and kinks, labelled from `QPOINTS` if present) or from all q-points of a mesh/qpoints file. Bloch phases are applied, and a warning is printed if the modes are complex.

---

### 3. Mechanical Properties

#### `vaspMechanics.py`

Mechanical properties of 2D or 3D materials from the last `TOTAL ELASTIC MODULI` block of `OUTCAR`.

```
Usage: vaspMechanics.py <POSCAR> <OUTCAR>
```

Mechanical stability is checked right after `Elastic.dat` is written; an unstable structure stops the script.

- **2D** (N/m, vacuum along c, layer in the xy plane): lattice type from the spglib layer group; the 2D tensor is averaged over the layer-group operations (`SYMPREC` = 10<sup>−3</sup> Å), and this tensor is written to `Elastic.dat` and used for stability and the angle-dependent Young's modulus E(θ), Poisson's ratio ν(θ) and shear modulus G(θ) → `Elastic.dat`, `Young.dat`, `Poisson.dat`, `Shear.dat`, `Extreme.dat`. Without layer-group support in spglib, the lattice type comes from the cell shape and the tensor is used as read.
- **3D** (GPa): crystal system (spglib); Voigt-Reuss-Hill bulk and shear moduli, E, ν, P-wave modulus, Lamé parameter, Pugh's ratio, sound velocities, Debye temperature, anisotropy indices (A<sub>U</sub>, A<sub>B</sub>, A<sub>G</sub>, A<sub>1–3</sub>) → `Elastic.dat`, `Mechanics.dat`, `Anisotropy.dat`

#### `ElasticTensor2D.py`

2D elastic tensor by the energy-strain method, the stress-strain method, or both.

```
Usage: ElasticTensor2D.py pre  <structure file>   # Generate strained POSCARs
       ElasticTensor2D.py post                    # Fit energies/stresses and extract constants
```

**`pre`:** asks for the method (saved to `METHOD`), detects the 2D lattice type from the spglib layer group (vacuum along c, layer in the xy plane) and writes `unstrain/POSCAR` and `<strain set>/strain<±δ>/POSCAR` for the 8 non-zero strains from −2% to +2% (F = I + ε, fractional coordinates kept); `unstrain/` is the zero-strain point of every set, so run VASP there too. Strain sets: energy — `C11`, `C22`, `C11_C22_2C12`, `C66` (+ `C11_C66_2C16`, `C22_C66_2C26` when the symmetry allows C16 and C26 in the cell's orientation, e.g. oblique cells or a centered-rectangular cell in its rhombic form); stress — `C11`, `C22`, `C66`.

**`post`:** reads energies or stresses from each `OUTCAR` (relaxations must reach the required accuracy, static NSW = 0 runs a converged electronic loop; a set with a missing or unconverged run is skipped; an older `<set>/strain+0.000/` is used if present), fits a quadratic (energy) or a line (stress; needs ENCUT ≈ 1.3 × ENMAX), averages the tensor over the layer-group operations (`SYMPREC` = 10<sup>−3</sup> Å), checks stability and writes E(θ), ν(θ), G(θ) for stable results. A failed or unstable method does not stop the other.

**Output:** `StrainVsEnergy_<set>.dat`, `StrainVsStress_<set>.dat`, `Elastic.dat`, `Young.dat`, `Poisson.dat`, `Shear.dat` — with a `_<method>` suffix, plus `Elastic_compare.dat`, when both methods are used.

#### `vaspPiezoelectric.py`

Piezoelectric stress tensor e (C/m<sup>2</sup>) from `OUTCAR` and strain tensor d = e·C<sup>−1</sup> (pm/V), for 2D (thickness-corrected) or 3D materials.

```
Usage: vaspPiezoelectric.py <POSCAR> <OUTCAR>
```

If the ionic part is present, you choose relaxed-ion (electronic + ionic) or clamped-ion (electronic only); the older VASP label is also read. The elastic tensor comes from `OUTCAR` → `Elastic.dat` (not overwritten) → manual input, with a warning if e and C differ in clamped/relaxed type. Stability is checked before d is computed; an unstable tensor stops the script.

**Output:** `Elastic.dat`, `Piezoelectric_Stress.dat`, `Piezoelectric_Strain.dat`

#### `plotMechanics.py`
**Inspired by:** [Klichchupong Dabsamut](https://scholar.google.com/citations?user=KbqQhGkAAAAJ)

Polar plot of E(θ), ν(θ) or G(θ) for up to 6 2D materials, from `vaspMechanics.py` or `ElasticTensor2D.py` output. Negative ν is shown with a dashed |ν| envelope.

```
Usage: plotMechanics.py <file1> [file2 ... file6]
```

**Output:** `Young.png`, `Poisson.png` or `Shear.png` (300 dpi)

---

### 4. Structure Preparation

These scripts write a VASP5 POSCAR (Direct unless noted) and keep Selective Dynamics.

#### `vaspReformat.py`

Rewrites any POSCAR/CONTCAR (VASP4/5/6, any scaling factor, repeated element blocks) as a standard VASP5 POSCAR.

```
Usage: vaspReformat.py <POSCAR> <output POSCAR>
```

#### `vaspConvert.py`

Converts Direct to Cartesian coordinates, or Cartesian to Direct.

```
Usage: vaspConvert.py <input POSCAR> <output POSCAR>
```

#### `vaspDefect.py`

Applies one point defect type.

```
Usage: vaspDefect.py <input POSCAR> <output POSCAR>
```

1. **Vacancy** — removes the selected atoms
2. **Substitution** — replaces the selected atoms with a new element
3. **Interstitial** — adds one atom at the mean position of ≥ 2 selected atoms or at a fractional (a, b, c) site (flags T T T)
4. **Displacement** — moves atoms above the largest z gap (e.g. an adsorbate) to a new xy site (on top of or between selected atoms, or a fractional a, b), keeping their z; several atoms move rigidly

#### `vaspShift.py`

Shifts the atoms to a standard position.

```
Usage: vaspShift.py <POSCAR> <output POSCAR>
```

- **0 molecule** — centroid to (0.5, 0.5, 0.5)
- **1 nanowire** — origin along the wire, centred across it
- **2 sheet** — centred along the vacuum direction, origin in-plane
- **3 bulk** — selected atom to the origin
- **4 adsorbate** — adsorbate centred at (0.5, 0.5) in ab, c unchanged

#### `vaspVacuum.py`

Adds or rebuilds vacuum along a, b or c.

```
Usage: vaspVacuum.py <POSCAR> <output POSCAR>
```

- **Add** — lengthens the lattice vector by the entered thickness (direction kept)
- **Rebuild** — sets the perpendicular vacuum to the entered thickness; warns if it is not larger than the largest layer spacing in the slab

#### `vaspMirror.py`

Reflects the structure (lattice and atoms) across the XY, XZ or YZ plane. The lattice vector most along the mirror normal is reversed so the cell stays right-handed; for an axis-aligned cell the lattice is unchanged.

```
Usage: vaspMirror.py <POSCAR> <output POSCAR>
```

#### `vaspRotate.py`

Rotates atoms about x, y, z or a custom axis by an angle in degrees (Rodrigues formula).

```
Usage: vaspRotate.py <POSCAR> <output POSCAR>
```

- **Molecules** — all atoms, about the geometric centre, the centre of mass, an atom or a fractional point
- **2D/3D materials** — selected atoms, about their geometric centre or centre of mass

#### `vaspFix.py`

Sets Selective Dynamics flags for atoms chosen by index/label, outside a cutoff radius from a reference centroid, or from `FIXED_ATOMS_LIST`, which is also written for reuse.

```
Usage: vaspFix.py <POSCAR> <output POSCAR>
```

Directions are a/b/c for a Direct POSCAR and x/y/z for a Cartesian one; VASP applies the flags along the lattice vectors, so x/y/z equal a/b/c only for axis-aligned cells.

#### `vaspStrain.py`

Applies a strain tensor (3 diagonal or 9 values, symmetrized) as F = I + ε, keeping fractional coordinates.

```
Usage: vaspStrain.py <POSCAR> <output POSCAR>
```

#### `vaspSupercell.py`
**Inspired by:** [Jiraroj T-Thienprasert](https://scholar.google.com/citations?user=_U_cXy0AAAAJ)

Builds a supercell from a 3-value (diagonal) or 9-value integer matrix, read from `TRANSMAT.in` (a header line, then 3 rows) if present, otherwise prompted and saved to `TRANSMAT`.

```
Usage: vaspSupercell.py <POSCAR> <output POSCAR>
```

#### `vaspUnitcell.py`
**Inspired by:** [VASPKIT](https://vaspkit.com/)

Converts a primitive cell to the conventional cell, or a conventional cell (or supercell) to the spglib standard primitive cell (as VASPKIT task 602), with a along x and b in the xy plane; the detected input type is printed.

```
Usage: vaspUnitcell.py <POSCAR> <output POSCAR>
```

The conventional cell is the spglib standard one (`SYMPREC` = 10<sup>−5</sup> Å), with hexagonal and trigonal cells made rectangular (a, a + 2b, c); a warning is printed above 50 atoms. The cell is built from the input lattice vectors by an exact fractional matrix, so no numerical noise is added; the input positions are kept (not symmetrized), and a new vector parallel to an input vector keeps its slot (e.g. the vacuum vector).

#### `vaspStack.py`

Generates bilayers from one monolayer, for every flip × rotation × shift allowed by its 2D lattice.

```
Usage: vaspStack.py <POSCAR>
```

| Lattice | Shifts | Rotations | Flips |
|---|---|---|---|
| hexagonal | AA, AB, AB′ | 0, 60, 120, 180° | F<sub>0</sub>, F<sub>z</sub> |
| square | AA, AB, AC | 0, 90, 180° | F<sub>0</sub>, F<sub>z</sub>, F<sub>x</sub>, F<sub>xy</sub> (R90 only) |
| rectangular | AA, AB<sub>x</sub>, AB<sub>y</sub>, AC | 0, 180° | F<sub>0</sub>, F<sub>z</sub>, F<sub>x</sub> |
| oblique | AA, AB<sub>x</sub>, AB<sub>y</sub>, AC | 0, 180° | F<sub>0</sub>, F<sub>z</sub> |

Flip/rotation pairs that give the same bilayer as an earlier pair are skipped with a `REMIND!` (F<sub>y</sub> R0 = F<sub>x</sub> R180, F<sub>xy</sub> R0 = F<sub>0</sub> R180, F<sub>xy</sub> R180 = F<sub>0</sub> R0), giving 16, 30, 24 and 16 bilayers. Rotations are clockwise seen from +z.

The interlayer gap is the sum of the vdW radii of the two facing atoms, recomputed after each flip. A warning is printed if the cell is too short along c.

**Output:** `<i>_<flip>_<rot>_<stack>/POSCAR` and `STACK_LIST.dat`

#### `vaspTwist.py`
**Inspired by:** [CellMatch](https://doi.org/10.1016/j.cpc.2015.08.038) and [vasp-grace-tensorpotential](https://github.com/Asif-Iqbal-Bhatti/vasp-grace-tensorpotential/blob/main/src/vasp_grace/moire.py)

Moiré bilayers from exact commensurate supercells: one POSCAR gives a homobilayer, two give a heterobilayer.

```
Usage: vaspTwist.py <POSCAR1> [POSCAR2]
```

- **Homobilayer** — exact CSL angles for hexagonal and square lattices (zero strain, primitive coincidence cell); other lattices use the heterobilayer search.
- **Heterobilayer** — closed-form matching of lattice vectors within `MAX_STRAIN` = 5%; for each angle (0.01°) the smallest cell, plus larger cells with lower strain, is kept.

Limits: `MAX_ATOMS` = 500, θ = 0–180°. Candidates are saved to `TWIST_LIST.dat` with structure snapshots and reused if the next run has the same input. The selected candidates are written for each stacking shift to `<index>_<theta>_<atoms>/<shift_no>_<stacking_label>/POSCAR`, with the gap as in `vaspStack.py`.

#### `vaspAdsorb.py`
**Inspired by:** [Aroon Ananchuensook](https://scholar.google.com/citations?user=6mmg4mUAAAAJ)

Places one or more adsorbent copies on a substrate.

```
Usage: vaspAdsorb.py <substrate POSCAR> <adsorbent POSCAR> <output POSCAR>
```

- **Mode 1, on a site** — for each copy: side (top/bottom), substrate reference height, adsorbent anchor point, and target xy (on top of or between selected atoms, or fractional), at a vertical distance
- **Mode 2, around a target atom** — copies spaced 2π/N around each target atom at a radial distance; the side follows the target height (asked if it lies in the mid-plane)

A negative distance uses the sum of the vdW radii of the facing atoms. Selective Dynamics flags are merged (missing ones set to T); if neither input has them, constraints can be added.

#### `vaspMove.py`

Moves selected atoms by a displacement vector, or moves their centroid to a target point, in Cartesian (Å) or fractional coordinates.

```
Usage: vaspMove.py <input POSCAR> <output POSCAR>
```

---

### 5. MLFF Utilities

#### `mlError.py`

Bayesian error estimates (BEEF) and RMSE from a VASP `ML_LOGFILE`.

```
Usage: mlError.py <ML_LOGFILE>
```

**Output:** `BEEF.dat`, `ERR.dat`

#### `mlRegression.py`

RMSE, MAE and R<sup>2</sup> of MLFF against DFT for energies (meV/atom), forces (eV/Å) and stresses (kbar) from `ML_REG`.

```
Usage: mlRegression.py <ML_REG> [ML_ABN]
```

`ML_ABN` (written with `ML_REG`) gives the atom count of each structure; without it, all structures are assumed to have the same size.

**Output:** `Energy.dat`, `Force.dat`, `Stress.dat`, `ERROR.dat`

#### `mlab2extxyz.py`
**Inspired by:** [utf/pymlff](https://github.com/utf/pymlff)

Converts `ML_AB` to extended XYZ for MACE, NequIP, GPUMD and similar codes. Stress is converted from kbar to eV/Å<sup>3</sup> with the sign flipped (ASE convention).

```
Usage: mlab2extxyz.py <ML_AB input> <output.extxyz>
```

#### `xml2mlab.py`

Converts AIMD `vasprun.xml` files into one `ML_AB`, with a prompted equilibration skip and stride.

```
Usage: xml2mlab.py <vasprun1.xml> [vasprun2.xml ...]
```

Reference energies are 0 and basis sets are dummies (use `ML_MODE = select`); CTIFOR is omitted. Different element sets are merged with a warning.

#### `mergeMLAB.py`
**Inspired by:** [utf/pymlff](https://github.com/utf/pymlff)

Merges `ML_AB` files: unifies elements and basis sets and renumbers configurations.

```
Usage: mergeMLAB.py <ML_AB 1> <ML_AB 2> [ML_AB 3 ...] <output ML_AB>
```

Header conflicts keep the first file's value (with a warning); CTIFOR is dropped unless all configurations have it; mismatched basis sets give a warning to use `ML_MODE = select`.

---

### 6. NEB Calculations

#### `vaspNEB.py`
**Inspired by:** [VTST scripts](https://theory.cm.utexas.edu/vtsttools/scripts.html)

Writes image folders `00`, `01`, … between two endpoints, by [IDPP](https://doi.org/10.1063/1.4878664) (default, needs SciPy) or linear interpolation (`-linear`), with the minimum-image convention.

```
Usage: vaspNEB.py <initial POSCAR> <final POSCAR> <N_images> [-linear]
```

`N_images` counts intermediate images (at most 98). The endpoints must have the same elements and atom counts; if their lattices differ, the cell is interpolated too. Each image is optimized on the IDPP surface separately (no spring forces), giving an initial path. Flags come from the initial POSCAR; coordinates flagged F stay on the linear path during IDPP.

#### `analyzeNEB.py`
**Inspired by:** [VTST scripts](https://theory.cm.utexas.edu/vtsttools/scripts.html)

Analyzes a finished NEB run in the current directory (folders `00`, `01`, …). Every image folder needs an `OUTCAR`; SSNEB (LNEBCELL) is detected from `01/OUTCAR`.

```
Usage: analyzeNEB.py [nj]
```

`nj` is the number of spline points per interval (default 20).

**Output:** `neb.dat` (distance, energy, tangent force), `spline.dat`, `exts.dat` (extrema), `nebef.dat` (maximum force, energies), `movie`, `movie.xyz`, `<img>/fe.dat` (convergence of each interior image); SSNEB adds `nebss.dat`, `spliness.dat`, `extsss.dat`, `nebefs.dat`.

---

### 7. Charge Density Analysis

#### `vaspCharge.py`
**Inspired by:** [VASPKIT](https://vaspkit.com/)

One of ten tasks on a CHGCAR, CHG or PARCHG (non-collinear files are not supported).

```
Usage: vaspCharge.py <CHGCAR>
```

1. Slice → `SLICE_X.grd`, `SLICE_Y.grd`, `CHGSLICE.grd`
2. Total density → `CHGTOT.vasp`
3. Spin density (ISPIN = 2) → `CHGMAG.vasp`
4. Spin-up and spin-down densities (ISPIN = 2) → `CHGUP.vasp`, `CHGDW.vasp`
5. Linear average → `LAVG_X.grd`, `LAVG_Y.grd`, `CHGLAVG.grd`
6. Planar average → `PLANAR_AVERAGE.dat`
7. Macroscopic average (window ≈ one interplanar spacing) → `MACROSCOPIC_AVERAGE.dat`
8. Line profile between two fractional points → `CHG_LINE.dat`
9. Supercell (n<sub>1</sub> × n<sub>2</sub> × n<sub>3</sub>) → `CHGCAR_SUPERCELL.vasp`
10. STM image (Tersoff-Hamann, surface normal c, vacuum on +c; constant height or constant current) → `STM_X.grd`, `STM_Y.grd`, `STM_DENSITY.grd` or `STM_TOPOGRAPHY.grd`

`.vasp` files keep VASP's ρ·V<sub>cell</sub> and have no augmentation block (for visualization, not restarts). Densities in `.grd` and `.dat` files are in e/Å<sup>3</sup>; `.grd` files can be plotted with `plotGrid.py`.

#### `vaspChargeDiff.py`
**Inspired by:** [VASPKIT](https://vaspkit.com/)

Charge-density difference Δρ = ρ<sub>AB</sub> − ρ<sub>A</sub> − ρ<sub>B</sub> from a combined system and its two fragments in the same cell.

```
Usage: vaspChargeDiff.py <CHGCAR_AB> <CHGCAR_A> <CHGCAR_B>
```

The grids must match; a lattice mismatch only warns. For ISPIN = 2 and non-collinear files, only the total density (first block) is used.

**Output:** `CHGDIFF.vasp`

#### `plotGrid.py`

Filled-contour plot of a VASPKIT-style 2D grid (`X.grd`, `Y.grd` and a value grid); the axis labels (X/Y/Z) are prompted.

```
Usage: plotGrid.py <X.grd> <Y.grd> <CHGLAVG.grd> [output prefix]
```

**Output:** `<prefix>.png` (300 dpi) and `<prefix>.dat` (X Y value columns, e.g. for Origin XYZ gridding); the prefix defaults to the value-grid name. Edit `CHGLAVG_LABEL` for a colorbar label other than e/Å<sup>3</sup>.

---

### 8. Calculation Setup

#### `vaspBorn.py`

Ion-clamped dielectric tensor and Born effective charges from a DFPT (`LEPSILON = .TRUE.`) `OUTCAR` or `vasprun.xml`.

```
Usage: vaspBorn.py <OUTCAR or vasprun.xml>
```

**Output:** `INCAR.LR` (`PHON_DIELECTRIC`, `PHON_BORN_CHARGES`) and `BORN` for Phonopy, symmetrized with Phonopy or spglib. Without both, `BORN` lists the raw values of all atoms with a warning; keep only the symmetry-independent atoms.

#### `vaspMagmom.py`

Writes an initial `MAGMOM` from the POSCAR composition into `INCAR`.

```
Usage: vaspMagmom.py <POSCAR>
```

Default moments are magnetic (above 0.6) for the 3d, 4d and 5d transition metals (Sc–Cu, Y–Ag, Hf–Au), the lanthanides Ce–Yb and U, and 0.6 for every other element. An element with default 0.6 and only one atom gets its free-atom unpaired-electron count. Moments follow the POSCAR order as `count*value`. An existing `INCAR` is edited in place (`MAGMOM` set, `NUPDOWN` removed, `ISPIN = 2`); otherwise a spin-polarized template is written. If that `INCAR` sets `LNONCOLLINEAR` or `LSORBIT` to `.TRUE.`, `MAGMOM` gets three values per atom, (0, 0, m) along `SAXIS`, and `ISPIN` is left unchanged.

---

## Design Conventions

- Standalone scripts with a `main()` entry point and NumPy-style docstrings
- Interactive prompts ask again on invalid input, with `readline` line editing
- POSCAR input: VASP4/5/6, any scaling factor, Selective Dynamics, non-orthogonal cells; VASP4 element names come from `POTCAR` (asked for if missing)
- Output POSCARs carry atom labels (e.g. `Mo001`, `S002`); `.dat` files have column headers for xmgrace (except the VTST-style `analyzeNEB.py` files)
- Messages: `ERROR!` stops the script (exit 1) or, at a prompt, asks again; `WARNING!` reports a problem and continues; `REMIND!` notes a default or assumption
- vdW radii (2D thickness, interlayer and adsorption distances): S. Alvarez, *Dalton Trans.* **42**, 8617 (2013); 2.00 Å beyond Rn, with a `REMIND!`
- Molecules, adsorbates, slabs and layers split across the cell boundary are rebuilt in one piece: along each axis, the largest gap between atoms is taken as empty space. Distances between atoms use the minimum-image convention.

---

## License

Developed by [Thanasee Thanasarnsurapong](https://scholar.google.com/citations?user=4KHXv9gAAAAJ) and [Claude](https://claude.ai/). For research and academic use.
