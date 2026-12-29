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

Python 3.8+ and NumPy. Some scripts also need spglib (2.7+ for the layer groups of the 2D scripts), h5py, ASE, matplotlib, SciPy (`vaspNEB.py`), hiPhive (`enforceIFC.py`) and Phonopy/Phono3py. `enforceIFC.py` needs Phonopy 4.x and its newer Python (3.11+ for Phonopy 4.15).

---

## Script Reference

### 1. Thermal Transport Analysis

#### `enforceIFC.py`

Enforces the rotational sum rules (Huang, Born-Huang) on the second-order force constants (IFC2) with [hiPhive](https://hiphive.materialsmodeling.org/). Needs `POSCAR` (primitive cell) and the `SPOSCAR` written by Phonopy/Phono3py; a warning is printed if the IFC2 do not follow its symmetry (> 5%).

```
Usage: enforceIFC.py <input FORCE_CONSTANTS>
```

The corrected IFC2 replaces the input in the same format and layout; the original is kept as `<name>_old<ext>` (the script stops if it exists), and compact files take `primitive_matrix` from a phonopy/phono3py yaml in the working directory. Without an argument, `FORCE_CONSTANTS` is used; if missing, it is written by Phonopy 4.x from `phonopy_params.yaml`, which is first made from `vaspout-sposcar.h5`, the displacement `vaspout-*.h5` files and `phonopy_disp.yaml` if needed.

#### `calRMS.py`
**Inspired by:** [ACS Appl. Energy Mater. 2022, 5, 11, 14522–14530](https://doi.org/10.1021/acsaem.2c03141)

RMS of each 3×3 IFC2 block in `FORCE_CONSTANTS` against the minimum-image interatomic distance in `SPOSCAR`, to show how IFC2 decays with distance.

```
Usage: calRMS.py <SPOSCAR> <FORCE_CONSTANTS>
```

**Output:** `RMS_A-B.dat` per element pair — distance (Å), RMS (eV/Å<sup>2</sup>)

#### `compareIFCs.py`

Compares DFT and MLFF force constants from Phono3py HDF5 files (2nd or 3rd order, detected automatically) and prints the RMSE and maximum |residual|. Both files must come from the same supercell with the same atom order.

```
Usage: compareIFCs.py <DFT input> <MLFF input>
```

**Output:** `2ndIFCs.dat` or `3rdIFCs.dat` — DFT value, MLFF − DFT, count. Symmetry gives many equal values, so every pair is written once (sorted by the DFT value) with the number of times it occurs; use the count as weight in statistics.

#### `reorderPhonopy.py`
**Inspired by:** [raymond-yiqunwang/phonon_bandplot](https://github.com/raymond-yiqunwang/phonon_bandplot)

Reconnects phonon branches across path-segment boundaries of a Phonopy `band.yaml`, ready for `phonopy-bandplot`.

```
Usage: reorderPhonopy.py <input band.yaml> <output band.yaml>
```

The input must be as Phonopy writes it, with eigenvectors: `phonopy-load --band "<band path>" --band-connection --eigenvectors`.

#### `getQPATH.py`

Writes `QLINES.dat` (the format of [VASPKIT](https://doi.org/10.1016/j.cpc.2021.108033) `KLINES.dat`) from a `band.dat` made by `phonopy-bandplot --gnuplot`: high-symmetry ticks, outer box and zero-frequency line for xmgrace or gnuplot. The frequency window is rounded outward to multiples of 5 THz, with 5 THz added at the top and the bottom at −5 THz or lower.

```
Usage: getQPATH.py <input band.dat>
```

#### `convergePhono3py.py`

κ<sub>L</sub> against q-mesh from all [Phono3py](https://phonopy.github.io/phono3py/) `kappa-m*.hdf5` files in the current directory (`--br`, `--lbte`). The temperature is asked once per temperature grid; the optional 2D renormalization (see Design Conventions) is noted in each header. Files that cannot be read are skipped with a warning.

```
Usage: convergePhono3py.py
```

**Output** (Q<sub>x</sub> Q<sub>y</sub> Q<sub>z</sub> xx yy zz yz xz xy): `KappaVsMesh.dat` plus one `*VsMesh.dat` per extra dataset present (`Kappa_RTA`, `Kappa_intra*`, `Kappa_inter`). If a file name has sigma (`--sigma`, `--sigma-cutoff`), `Sigma(THz)` and `Cutoff` are added as the last columns, with one block of rows per sigma (0 = tetrahedron method). `--tt` datasets are written as stored (with --lbte --tt, `kappa` and `kappa_RTA` hold only the intra-band terms).


#### `analyzePhono3py.py`

Mode-resolved thermal transport from one Phono3py 4.x `kappa-mXXX.hdf5` file (`--br`, `--lbte`, `--tt njc23/ibdb19`).

```
Usage: analyzePhono3py.py <kappa HDF5 file> <gruneisen HDF5 file (optional)>
```

Two parts are calculated with the Python API of Phono3py, after all other files are written. They read `phono3py.yaml` or `phono3py_disp.yaml` in the current directory; if something is missing, the part is skipped with a warning.
- **Grüneisen parameters**, if no file on the same mesh is given: need `fc2.hdf5` and `fc3.hdf5` (from the same supercell), and `BORN` if it was used for κ<sub>L</sub>. They are saved in `gruneisen-mXXX.hdf5`.
- **Three-phonon phase space:** needs Phono3py 4.15 or newer, but no force constants.

The optional 2D renormalization is recorded in `Renorm2D_info-mXXX.dat`. κ<sub>L</sub> is in W/(m·K), Voigt order (xx yy zz yz xz xy).

**Output** (`<tag>-mXXX.dat`):
- **vs. temperature:** total, per-band and % κ<sub>L</sub>, C<sub>v</sub>, average lifetimes (`KappaVsT`, `Kappa_bandVsT`, `ContributeKappaVsT`, …)
- **vs. frequency:** group velocity, Grüneisen, isotope scattering, P<sub>qj</sub> (`GvVsFrequency`, `GruneisenVsFrequency`, …)
- **per temperature** (`T<value>K/`): Γ, τ, and mode, cumulative and derivative κ<sub>L</sub> vs. frequency and mean free path
- **phase space** (convention of ShengBTE): `P3_Absorption`, `P3_Emission` and `P3` `VsFrequency` (ps), and per temperature the same for `WP3` (ps<sup>4</sup>); `Qpoints` has the q-point and weight of each row in all files vs. frequency

**Phase space:** every mode is taken at its own frequency, with the tetrahedron method or the sigma of the kappa file. Acoustic modes at Γ and imaginary modes are written as 0. In 2D materials, WP3 does not converge with the mesh, because soft ZA phonons near Γ dominate it: always give the mesh, and compare materials only with a similar q-point spacing.

**Notes:** the mean free path includes isotope and boundary scattering if κ<sub>L</sub> does (Γ and τ do not); a file without `kappa` (or without `group_velocity`, except `--reducible-colmat` files) stops the script; `--tt` datasets are written as stored, with no derived total; `--lbte --reducible-colmat` files give only κ<sub>L</sub> vs. temperature (run Phono3py without this option for all files); `ContributeKappaVsT` and `Tau_CRTAVsT` use the sum of `mode_kappa` if it differs from `kappa`; outputs needing a missing dataset (`mode_kappa`, `mode_kappa_RTA`, `gv_by_gv`) are skipped with a warning.

#### `poscar2control.py`

Converts a POSCAR into `CONTROL.initial` for [ShengBTE](https://www.shengbte.org/), merging repeated element blocks.

```
Usage: poscar2control.py <POSCAR>
```

Asks for 2D and the vacuum direction (vacuum shrunk to the automatic or a manual thickness, see Design Conventions), q-point spacing (→ `ngrid`), supercell (→ `scell`, must match the force constants), LO-TO splitting (→ `nonanalytic`, `epsilon`, `born`) and 3- or 4-phonon settings (CPU or GPU). Other tags are hard-coded (e.g. `T=300.`, `isotopes=.true.`). A 3-phonon file has `nthreads`, so it is for ShengBTE only, not for FourPhonon.

For the LO-TO splitting, ε and Z\* come from the first usable source in the current directory: `BORN`, `OUTCAR` (`LEPSILON = .TRUE.`), or typed values. They must belong to the cell of the POSCAR; in 2D, ε is multiplied by old / new cell height.

#### `analyzeShengBTE.py`

Collects ShengBTE output (and, with `4ph`, [FourPhonon](https://github.com/FourPhonon/FourPhonon) output) into plot-ready files. Run it in the ShengBTE output directory; an argument not starting with `4` means 3-phonon mode.

```
Usage: analyzeShengBTE.py <3ph/4ph>
```

Only `BTE.omega` and the `T<value>K/` folders are required; missing, broken or mismatched inputs are skipped with a warning. κ<sub>L</sub> is the full 3×3 tensor in W/(m·K); τ = 1/Γ (0 for Γ ≤ 0).

**Output:**
- **vs. temperature:** κ<sub>L</sub> (RTA, converged, per band), heat capacity
- **vs. frequency:** group velocity, Grüneisen, isotope scattering, 3- and 4-phonon phase space (`P3*`, `P4*`)
- **per temperature** (`T<value>K/`): cumulative κ<sub>L</sub> vs. MFP and frequency; 3ph/4ph scattering rates, lifetimes and weighted phase space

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
- **Mode 4** — z separation between the highest substrate atom and the lowest adsorbent atom (printed only)

Repeated element blocks are regrouped by element, written to `MAPPED.vasp`, and indexes follow that order.

#### `vaspVibration.py`
**Inspired by:** [QijingZheng/VaspVib2XSF](https://github.com/QijingZheng/VaspVib2XSF)

Writes each vibrational mode as `mode_<N>.xsf` for VESTA or XCrySDen, from OUTCAR Γ modes (IBRION = 5–8), VASP phonon dispersion (LPHON_DISPERSION; OUTCAR with PHON_NWRITE = −3 and the supercell POSCAR, or `vaspout.h5`) or Phonopy `band/mesh/qpoints.yaml` with `--eigenvectors`.

```
Usage: vaspVibration.py <structure file> <OUTCAR or phonopy YAML> [scaling factor]
       vaspVibration.py <vaspout.h5> [scaling factor]
```

For q-point data, the q-point is chosen from the high-symmetry points or the full mesh; Bloch phases are applied.

---

### 3. Mechanical Properties

#### `vaspMechanics.py`

Mechanical properties of 2D or 3D materials from the last `TOTAL ELASTIC MODULI` block of `OUTCAR`; an unstable structure stops the script.

```
Usage: vaspMechanics.py <POSCAR> <OUTCAR>
```

- **2D** (N/m, vacuum along c): lattice type from the spglib layer group, C16 = C26 = 0 unless oblique; E(θ), ν(θ), G(θ) → `Elastic.dat`, `Young.dat`, `Poisson.dat`, `Shear.dat`, `Extreme.dat`
- **3D** (GPa): crystal system; Voigt-Reuss-Hill moduli, E, ν, sound velocities, Debye temperature, anisotropy indices → `Elastic.dat`, `Mechanics.dat`, `Anisotropy.dat`

#### `ElasticTensor2D.py`

2D elastic tensor by the energy-strain method, the stress-strain method, or both.

```
Usage: ElasticTensor2D.py pre  <structure file>   # Generate strained POSCARs
       ElasticTensor2D.py post                    # Fit energies/stresses and extract constants
```

**`pre`:** saves the method to `METHOD`, detects the 2D lattice type (spglib layer group) and writes `unstrain/POSCAR` and `<strain set>/strain<±δ>/POSCAR` for strains from −2% to +2% (extra C16/C26 sets for oblique cells, energy method only); run VASP in `unstrain/` too.

**`post`:** fits energies (quadratic) or stresses (linear; needs ENCUT ≈ 1.3 × ENMAX) from each `OUTCAR`, skipping sets with missing or unconverged runs, sets C16 = C26 = 0 unless the cell is oblique, checks stability and writes E(θ), ν(θ), G(θ) (skipped for an unstable tensor). A failed method does not stop the other.

**Output:** `StrainVsEnergy_<set>.dat`, `StrainVsStress_<set>.dat`, `Elastic.dat`, `Young.dat`, `Poisson.dat`, `Shear.dat` — with a `_<method>` suffix, plus `Elastic_compare.dat`, when both methods are used.

#### `vaspPiezoelectric.py`

Piezoelectric stress tensor e from `OUTCAR` and strain tensor d = e·C<sup>−1</sup> (pm/V), for 2D or 3D materials. 3D: e in C/m<sup>2</sup>, C in GPa; 2D: in-plane e in 10<sup>−10</sup> C/m and C in N/m (multiplied by the cell height along c; the layer must be in the xy plane).

```
Usage: vaspPiezoelectric.py <POSCAR> <OUTCAR>
```

Relaxed-ion or clamped-ion is chosen if the ionic part is present; C comes from `OUTCAR`, `Elastic.dat` or manual input (a 2D C from `OUTCAR` gets C16 = C26 = 0 unless oblique, as in `vaspMechanics.py`; the others are used as given), and an unstable tensor stops the script.

**Output:** `Elastic.dat`, `Piezoelectric_Stress.dat`, `Piezoelectric_Strain.dat`

#### `plotMechanics.py`
**Inspired by:** [Klichchupong Dabsamut](https://scholar.google.com/citations?user=KbqQhGkAAAAJ)

Polar plot of E(θ), ν(θ) or G(θ) for up to 12 2D materials, from `vaspMechanics.py` or `ElasticTensor2D.py` output; negative ν is shown with a dashed |ν| envelope.

```
Usage: plotMechanics.py <file1> [file2 ... file12]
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
2. **Substitution** — replaces the selected atoms with a new element, listed right after the element it replaces
3. **Interstitial** — adds one atom at the mean position of ≥ 2 selected atoms or at a fractional site
4. **Displacement** — moves atoms above the largest z gap (e.g. an adsorbate) rigidly to a new xy site, keeping their z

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

- **Add** — lengthens the lattice vector by the entered thickness
- **Rebuild** — sets the perpendicular vacuum to the entered thickness

#### `vaspMirror.py`

Reflects the structure across the XY, XZ or YZ plane, keeping the cell right-handed.

```
Usage: vaspMirror.py <POSCAR> <output POSCAR>
```

#### `vaspSwap.py`
**Inspired by:** [VASPKIT](https://vaspkit.com/)

Swaps two lattice vectors (as VASPKIT task 405), keeping the cell right-handed; the output is the mirror image of the input (the same structure unless it is chiral).

```
Usage: vaspSwap.py <POSCAR> <output POSCAR>
```

#### `vaspRotate.py`

Rotates atoms about x, y, z or a custom axis by an angle in degrees.

```
Usage: vaspRotate.py <POSCAR> <output POSCAR>
```

- **Molecules** — all atoms, about the geometric centre, the centre of mass, an atom or a fractional point
- **2D/3D materials** — selected atoms, about their geometric centre or centre of mass

#### `vaspFix.py`

Sets Selective Dynamics flags for atoms chosen by index/label, outside a cutoff radius from a reference centroid, or from `FIXED_ATOMS_LIST` (also written for reuse). Directions are a/b/c (Direct) or x/y/z (Cartesian), but VASP applies the flags along the lattice vectors. Existing flags can be reset, kept or extended. Repeated element blocks are regrouped first, and typed indexes follow that output order.

```
Usage: vaspFix.py <POSCAR> <output POSCAR>
```

#### `vaspStrain.py`

Applies a strain tensor (3 diagonal or 9 values, symmetrized) as F = I + ε, keeping fractional coordinates.

```
Usage: vaspStrain.py <POSCAR> <output POSCAR>
```

#### `vaspSupercell.py`
**Inspired by:** [Jiraroj T-Thienprasert](https://scholar.google.com/citations?user=_U_cXy0AAAAJ)

Builds a supercell from a 3- or 9-value integer matrix, read from `TRANSMAT.in` if present, otherwise prompted and saved to `TRANSMAT`.

```
Usage: vaspSupercell.py <POSCAR> <output POSCAR>
```

If the first vector of the supercell is not along x (or the second not in the xy plane), the script asks whether to rotate the lattice. It is a pure rotation: only the lattice lines change. Without an answer (e.g. in a job script), the lattice is not rotated. Supercells for force constants must come from Phonopy/Phono3py.

#### `vaspUnitcell.py`
**Inspired by:** [VASPKIT](https://vaspkit.com/)

Converts a primitive cell to the conventional cell (hexagonal and trigonal made rectangular), or a conventional cell or supercell to the spglib standard primitive cell (as VASPKIT task 602), with a along x; the detected input type is printed.

```
Usage: vaspUnitcell.py <POSCAR> <output POSCAR>
```

The cell is built by an exact fractional matrix with the lattice metric symmetrized over the point group (removes deviations below SYMPREC = 1e-5 Å), so no numerical noise is added; input positions are kept (not symmetrized), and a warning is printed above 50 atoms.

#### `vaspStack.py`

Generates bilayers from one monolayer (vacuum along c, normal to the xy plane), for every z-flip (F<sub>0</sub>, F<sub>z</sub>, and F<sub>z1</sub> for a Janus layer) × point operation of its 2D lattice × stacking shift, and writes only the symmetry-distinct ones.

```
Usage: vaspStack.py <POSCAR>
```

The lattice type and its operations come from the cell shape: rotations R<θ> (clockwise seen from +z) and mirrors M<φ> (mirror line at φ from +x). Shifts are AA, AB, AB′ (hexagonal), AA, AB, AC (square) or AA, AB<sub>x</sub>, AB<sub>y</sub>, AC (rectangular, centered rectangular, oblique). Rotations and mirrors act about the origin of the spglib standard layer-group setting, a highest-symmetry point of the monolayer (the cell origin without spglib). Bilayers that are the same within 0.01 Å are merged (5 remain for MoS<sub>2</sub>); `STACK_LIST.dat` lists the combinations each one stands for.

**Output:** `<i>_<flip>_<operation>_<stack>/POSCAR` and `STACK_LIST.dat`

#### `vaspTwist.py`
**Inspired by:** [CellMatch](https://doi.org/10.1016/j.cpc.2015.08.038) and [vasp-grace-tensorpotential](https://github.com/Asif-Iqbal-Bhatti/vasp-grace-tensorpotential/blob/main/src/vasp_grace/moire.py)

Moiré bilayers from exact commensurate supercells of monolayers with vacuum along z. One POSCAR, or two with the same in-plane lattice and composition, give a homobilayer; otherwise a heterobilayer.

```
Usage: vaspTwist.py <POSCAR1> [POSCAR2]
```

- **Homobilayer** — exact CSL angles for hexagonal and square lattices (zero strain); other lattices use the heterobilayer search
- **Heterobilayer** — lattice-vector matching within 5% strain

Each monolayer is first moved in-plane so its highest-symmetry point (origin of the spglib standard layer-group setting) lies on the twist axis at the cell origin.

Limits: 500 atoms; θ = 0–180° in the heterobilayer search. Candidates are saved to `TWIST_LIST.dat` and reused for the same layers and limits; selected ones are written to `<index>_<theta>_<atoms>/<shift_no>_<stacking_label>/POSCAR`.

#### `vaspAdsorb.py`
**Inspired by:** [Aroon Ananchuensook](https://scholar.google.com/citations?user=6mmg4mUAAAAJ)

Places one or more adsorbent copies on a substrate.

```
Usage: vaspAdsorb.py <substrate POSCAR> <adsorbent POSCAR> <output POSCAR>
```

- **Mode 1, on a site** — for each copy: side, reference height, anchor point and target xy, at a vertical distance
- **Mode 2, around a target atom** — copies spaced 2π/N around each target atom at a radial distance

A negative distance is automatic: touching vdW spheres (mode 1, see Design Conventions) or the sum of the vdW radii of the target and the facing adsorbent atom (mode 2). Missing Selective Dynamics flags are set to T.

#### `vaspMove.py`

Moves selected atoms by a displacement vector, or moves their centroid to a target point, in Cartesian (Å) or fractional coordinates.

```
Usage: vaspMove.py <input POSCAR> <output POSCAR>
```

---

### 5. MLFF Utilities

#### `mlError.py`

Bayesian error estimates (`BEEF`) and training RMSE (`ERR`) from the `ML_LOGFILE` of a training or refit run (`ML_MODE = train` or `refit`).

```
Usage: mlError.py <ML_LOGFILE>
```

**Output:** `BEEF.dat`, `ERR.dat` (each only if its lines exist)

#### `mlRegression.py`

RMSE, MAE and R<sup>2</sup> of MLFF against DFT for energies (meV/atom), forces (eV/Å) and stresses (kbar) from `ML_REG`, which VASP writes for `ML_MODE = train` or `select`. Add the `ML_ABN` of the same run if the structures have different numbers of atoms; without it, energies per atom can be wrong with no warning.

With `ML_ABN`, its energies, forces and stresses are also compared with the DFT values in `ML_REG`. A warning is printed if they do not match: files from different runs, another order of the structures, or another stress order. VASP writes the stress in `ML_REG` in the order XX XY ZX YY YZ ZZ; the blocks of `Stress.dat` are in the order XX YY ZZ XY YZ ZX. In `Stress.dat` files made before 2026-12-29, four block names are wrong: "YY" is XY, "ZZ" is ZX, "XY" is YY and "ZX" is ZZ (RMSE, MAE and R<sup>2</sup> are right).

```
Usage: mlRegression.py <ML_REG> [ML_ABN]
```

**Output:** `Energy.dat`, `Force.dat`, `Stress.dat`, `ERROR.dat`

#### `mlab2extxyz.py`
**Inspired by:** [utf/pymlff](https://github.com/utf/pymlff)

Converts `ML_AB` to extended XYZ for MACE, NequIP, GPUMD and similar codes, with stress in eV/Å<sup>3</sup> (ASE sign convention).

```
Usage: mlab2extxyz.py <ML_AB input> <output.extxyz>
```

MACE looks for `REF_energy`, `REF_forces` and `REF_stress` by default, so run it with `--energy_key energy --forces_key forces --stress_key stress`.

#### `xml2mlab.py`

Converts AIMD `vasprun.xml` files into one `ML_AB`, with a prompted equilibration skip and stride. The runs need the full stress tensor (e.g. ISIF = 2).

```
Usage: xml2mlab.py <vasprun1.xml> [vasprun2.xml ...]
```

Energies (free energy TOTEN) and masses (POMASS) are as in VASP's own `ML_AB`; reference energies are 0 and basis sets are dummies (use `ML_MODE = select`).

#### `mergeMLAB.py`
**Inspired by:** [utf/pymlff](https://github.com/utf/pymlff)

Merges `ML_AB` files: unifies elements and basis sets and renumbers configurations.

```
Usage: mergeMLAB.py <ML_AB 1> <ML_AB 2> [ML_AB 3 ...] <output ML_AB>
```

Header conflicts keep the first file's value; mismatched basis sets give a warning to use `ML_MODE = select`. The script stops if the output file exists.

---

### 6. NEB Calculations

#### `vaspNEB.py`
**Inspired by:** [VTST scripts](https://theory.cm.utexas.edu/vtsttools/scripts.html)

Writes image folders `00`, `01`, … between two endpoints, by [IDPP](https://doi.org/10.1063/1.4878664) (default) or linear interpolation (`-linear`).

```
Usage: vaspNEB.py <initial POSCAR> <final POSCAR> <N_images> [-linear]
```

`N_images` counts intermediate images (at most 98); differing lattices are interpolated too, and flags come from the initial POSCAR.

#### `analyzeNEB.py`
**Inspired by:** [VTST scripts](https://theory.cm.utexas.edu/vtsttools/scripts.html)

Analyzes a finished NEB run in the current directory (every image folder needs an `OUTCAR`; tangent forces need VASP with VTST); SSNEB is detected automatically. `nj` is the number of spline points per interval (default 20).

Without the VTST line `FORCES: max atom`, the maximum force comes from the force tables in `OUTCAR`, with a `REMIND!`: `TOTAL-FORCE` for the end images and `CHAIN + TOTAL` for the inner ones. Frozen directions do not count.

```
Usage: analyzeNEB.py [nj]
```

**Output:** `neb.dat`, `spline.dat`, `exts.dat`, `nebef.dat`, `movie`, `movie.xyz`, `<img>/fe.dat`; SSNEB adds `nebss.dat`, `spliness.dat`, `extsss.dat`, `nebefs.dat`.

---

### 7. Charge Density Analysis

#### `vaspCharge.py`
**Inspired by:** [VASPKIT](https://vaspkit.com/)

One of ten tasks on a CHGCAR, CHG or PARCHG, or one of six on a LOCPOT (non-collinear files are not supported).

```
Usage: vaspCharge.py <CHGCAR or LOCPOT>
```

1. Slice → `SLICE_X.grd`, `SLICE_Y.grd`, `CHGSLICE.grd`
2. Total density → `CHGTOT.vasp`
3. Spin density (ISPIN = 2) → `CHGMAG.vasp`
4. Spin-up and spin-down densities (ISPIN = 2) → `CHGUP.vasp`, `CHGDW.vasp`
5. Linear average → `LAVG_X.grd`, `LAVG_Y.grd`, `CHGLAVG.grd`
6. Planar average against the perpendicular height → `PLANAR_AVERAGE.dat`
7. Macroscopic average → `MACROSCOPIC_AVERAGE.dat`
8. Line profile between two fractional points → `CHG_LINE.dat`
9. Supercell → `CHGCAR_SUPERCELL.vasp`
10. STM image (Tersoff-Hamann, seen from +c; constant height or current) → `STM_X.grd`, `STM_Y.grd`, `STM_DENSITY.grd` or `STM_TOPOGRAPHY.grd`

`.vasp` files keep VASP's ρ·V<sub>cell</sub> without augmentation (for visualization only). Densities in `.grd` and `.dat` files are in e/Å<sup>3</sup>; the `*_X.grd`/`*_Y.grd` coordinate grids, positions and `STM_TOPOGRAPHY.grd` heights are in Å.

**LOCPOT:** a file with `LOCPOT` in its name is read as a potential in eV. Tasks 1, 5, 6, 7 and 8 write `POTSLICE.grd`, `POTLAVG.grd`, `POT_PLANAR_AVERAGE.dat`, `POT_MACROSCOPIC_AVERAGE.dat` and `POT_LINE.dat`. If the two spins differ (`ISPIN = 2` with `LVTOT`), each has three files: `_UP`, `_DW` and `_AVG`.

11. Work function of a slab → `WORK_FUNCTION.dat`, with one value, or one for each side (Janus layers, `LDIPOL = .TRUE.`)

The Fermi energy comes from the `OUTCAR` beside the LOCPOT, or is typed; for a semiconductor, type the VBM energy to get the ionization energy. Use `LVHAR = .TRUE.`: a warning is printed for `LVTOT`, and if the potential is not flat in the vacuum.

#### `vaspChargeDiff.py`
**Inspired by:** [VASPKIT](https://vaspkit.com/)

Charge-density difference Δρ = ρ<sub>AB</sub> − ρ<sub>A</sub> − ρ<sub>B</sub> from a combined system and its two fragments on the same grid; for spin-polarized and non-collinear files only the total density is used. A warning is printed if the cells or the atoms of AB and A + B differ.

```
Usage: vaspChargeDiff.py <CHGCAR_AB> <CHGCAR_A> <CHGCAR_B>
```

**Output:** `CHGDIFF.vasp`

#### `plotGrid.py`

Filled-contour plot of a VASPKIT-style 2D grid (`X.grd`, `Y.grd` and a value grid), with prompted data type and axis labels.

```
Usage: plotGrid.py <X.grd> <Y.grd> <CHGLAVG.grd> [output prefix]
```

1. **Charge density** ρ
2. **Charge density difference** Δρ — red = more charge, white = zero, blue = less
3. **Spin density** ρ<sub>↑</sub> − ρ<sub>↓</sub> — red = spin up, white = zero, blue = spin down

For 2 and 3, the limit of the color bar is asked for; Enter takes the value that 99.5% of the points are below, so a sharp peak near a nucleus does not hide the rest. Use the same limit for maps that are compared. `STM_TOPOGRAPHY.grd` (height) and `POT*.grd` (potential in eV) are recognized by their names, without this question.

A Δρ map is made with `vaspChargeDiff.py` → `CHGDIFF.vasp` → `vaspCharge.py` (task 1 or 5) → `plotGrid.py`; for the spin density, start with task 3 of `vaspCharge.py`.

**Output:** `<prefix>.png` (300 dpi) and `<prefix>.dat` (X Y value, e.g. for Origin)

---

### 8. Calculation Setup

#### `vaspBorn.py`

Ion-clamped dielectric tensor and Born effective charges from a DFPT (`LEPSILON = .TRUE.`) `OUTCAR`, `vasprun.xml` or `vaspout.h5`.

```
Usage: vaspBorn.py <OUTCAR, vasprun.xml or vaspout.h5>
```

**Output:** `INCAR.LR` (`PHON_DIELECTRIC`, `PHON_BORN_CHARGES`) and `BORN` for Phonopy, symmetrized with Phonopy or spglib (raw values of all atoms, with a warning, if neither is installed).

#### `vaspMagmom.py`

Writes an initial collinear `MAGMOM` from the POSCAR composition into `INCAR`, edited in place (`ISPIN = 2`, `NUPDOWN` removed) or written from a template.

```
Usage: vaspMagmom.py <POSCAR>
```

Sc–Cu, Y–Ag, Hf–Au, Ce–Yb and U get magnetic defaults and other elements 0.6 (a single such atom gets its free-atom unpaired-electron count). Non-collinear runs (`LNONCOLLINEAR`, `LSORBIT`) are not supported; a warning is printed.

---

## Design Conventions

- Standalone scripts with a `main()` entry point and short docstrings
- Interactive prompts ask again on invalid input, with `readline` line editing
- POSCAR input: VASP4/5/6, any scaling factor, Selective Dynamics, non-orthogonal cells; VASP4 element names come from `POTCAR`, or are asked for if it is missing
- Output POSCARs carry atom labels, one digit wider than the largest element count (e.g. `Mo01`, `S02`); `.dat` files have column headers for xmgrace
- Exit code: 0 after a normal run or `-h`, 1 after an error, wrong arguments or if nothing was found, so `script.py ... && sbatch job.sh` does not continue after a problem
- Messages: `ERROR!` stops the script (or asks again at a prompt); `WARNING!` reports a problem and continues; `REMIND!` notes a default or assumption
- vdW radii: S. Alvarez, *Dalton Trans.* **42**, 8617 (2013), for all elements with a POTCAR (fractional H, `H.25` to `H1.75`, as H); 2.00 Å (with a `REMIND!`) for Pm, Po, At, Rn, Fr and Ra, which have no Alvarez value
- Automatic gaps (`vaspStack.py`, `vaspTwist.py`, `vaspAdsorb.py` mode 1): the outermost vdW spheres of the two parts just touch
- 2D thickness t (`analyzePhono3py.py`, `convergePhono3py.py`, `poscar2control.py`): automatic (between the outermost vdW sphere surfaces) or manual; a warning is printed if the chosen vacuum direction does not have the largest empty gap
- 2D renormalization (`convergePhono3py.py`, `analyzePhono3py.py`): κ<sub>L</sub> is multiplied by L<sub>proj</sub>/t (cell height / 2D thickness); units stay W/(m·K)
- Structures split across the cell boundary are rebuilt in one piece (the largest gap along each axis is taken as empty space); distances use the minimum-image convention

---

## License

Developed by [Thanasee Thanasarnsurapong](https://scholar.google.com/citations?user=4KHXv9gAAAAJ) and [Claude](https://claude.ai/). For research and academic use.
