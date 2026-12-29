#!/usr/bin/env python

from sys import argv, exit
import os
from types import SimpleNamespace
import readline
import numpy as np
import h5py as h5
try:
    import phono3py
    from phono3py.phonon3.gruneisen import Gruneisen
except ImportError:
    phono3py = None   # only needed for the Gruneisen parameters, P3 and WP3
try:
    from phono3py.interface.phono3py_yaml import Phono3pyYaml
    from phono3py.phonon3.triplets import TripletsAtQ, compute_integration_weights, get_triplets_at_q
    from phonopy.phonon.grid import BZGrid, get_ir_grid_points
    from phonopy.structure.symmetry import Symmetry
except ImportError:
    TripletsAtQ = None   # P3 and WP3 need phono3py 4.15 or newer


def usage():
    """Print usage information and exit."""
    print("""
Usage: analyzePhono3py.py <kappa input> <gruneisen input (optional)>

This script extracts thermal transport properties from a Phono3py kappa HDF5 file.
Frequency-resolved properties are written for each temperature in T<temperature>K folders.

When no Gruneisen file is given, or it does not exist or is on another mesh, the Gruneisen parameters are
calculated with phono3py. This needs fc2.hdf5, fc3.hdf5 and phono3py.yaml or phono3py_disp.yaml in the
current directory (and BORN, if it was used for kappa); otherwise they are skipped.

The three-phonon phase space (P3 and WP3, convention of ShengBTE) is also calculated. It needs phono3py 4.15
or newer and phono3py.yaml or phono3py_disp.yaml in the current directory; otherwise it is skipped.

This script was developed by Thanasee Thanasarnsurapong.
""")
    exit(0 if '-h' in argv or '--help' in argv else 1)


_ELEMENT_SYMBOLS = [
    "H",  "He", "Li", "Be", "B",  "C",  "N",  "O",
    "F",  "Ne", "Na", "Mg", "Al", "Si", "P",  "S",
    "Cl", "Ar", "K",  "Ca", "Sc", "Ti", "V",  "Cr",
    "Mn", "Fe", "Co", "Ni", "Cu", "Zn", "Ga", "Ge",
    "As", "Se", "Br", "Kr", "Rb", "Sr", "Y",  "Zr",
    "Nb", "Mo", "Tc", "Ru", "Rh", "Pd", "Ag", "Cd",
    "In", "Sn", "Sb", "Te", "I",  "Xe", "Cs", "Ba",
    "La", "Ce", "Pr", "Nd", "Pm", "Sm", "Eu", "Gd",
    "Tb", "Dy", "Ho", "Er", "Tm", "Yb", "Lu", "Hf",
    "Ta", "W",  "Re", "Os", "Ir", "Pt", "Au", "Hg",
    "Tl", "Pb", "Bi", "Po", "At", "Rn", "Fr", "Ra",
    "Ac", "Th", "Pa", "U",  "Np", "Pu", "Am", "Cm",
    "Bk", "Cf", "Es", "Fm", "Md", "No", "Lr", "Rf",
    "Db", "Sg", "Bh", "Hs", "Mt", "Ds", "Rg", "Cn",
    "Nh", "Fl", "Mc", "Lv", "Ts", "Og"
]


VDW_RADIUS = {
    'H':  1.20, 'He': 1.43, 'Li': 2.12, 'Be': 1.98, 'B':  1.91, 'C':  1.77,
    'N':  1.66, 'O':  1.50, 'F':  1.46, 'Ne': 1.58, 'Na': 2.50, 'Mg': 2.51,
    'Al': 2.25, 'Si': 2.19, 'P':  1.90, 'S':  1.89, 'Cl': 1.82, 'Ar': 1.83,
    'K':  2.73, 'Ca': 2.62, 'Sc': 2.58, 'Ti': 2.46, 'V':  2.42, 'Cr': 2.45,
    'Mn': 2.45, 'Fe': 2.44, 'Co': 2.40, 'Ni': 2.40, 'Cu': 2.38, 'Zn': 2.39,
    'Ga': 2.32, 'Ge': 2.29, 'As': 1.88, 'Se': 1.82, 'Br': 1.86, 'Kr': 2.25,
    'Rb': 3.21, 'Sr': 2.84, 'Y':  2.75, 'Zr': 2.52, 'Nb': 2.56, 'Mo': 2.45,
    'Tc': 2.44, 'Ru': 2.46, 'Rh': 2.44, 'Pd': 2.15, 'Ag': 2.53, 'Cd': 2.49,
    'In': 2.43, 'Sn': 2.42, 'Sb': 2.47, 'Te': 1.99, 'I':  2.04, 'Xe': 2.06,
    'Cs': 3.48, 'Ba': 3.03, 'La': 2.98, 'Ce': 2.88, 'Pr': 2.92, 'Nd': 2.95,
    'Sm': 2.90, 'Eu': 2.87, 'Gd': 2.83, 'Tb': 2.79, 'Dy': 2.87, 'Ho': 2.81,
    'Er': 2.83, 'Tm': 2.79, 'Yb': 2.80, 'Lu': 2.74, 'Hf': 2.63, 'Ta': 2.53,
    'W':  2.57, 'Re': 2.49, 'Os': 2.48, 'Ir': 2.41, 'Pt': 2.29, 'Au': 2.32,
    'Hg': 2.45, 'Tl': 2.47, 'Pb': 2.60, 'Bi': 2.54, 'Ac': 2.80, 'Th': 2.93,
    'Pa': 2.88, 'U':  2.71, 'Np': 2.82, 'Pu': 2.81, 'Am': 2.83, 'Cm': 3.05,
    'Cf': 3.05,
}


# Column headers and row formats
TENSOR_HEADER = "#  T(K)        xx          yy          zz          yz          xz          xy"
FREQUENCY_HEADER = "#  Frequency(THz) xx            yy             zz           yz            xz            xy"
MFP_HEADER = "#        MFP(A)       xx            yy            zz            yz            xz            xy"
TENSOR = "  %10.3f" * 6
KAPPA_KEYS = ("kappa", "mode_kappa", "kappa_RTA", "mode_kappa_RTA",                  # --br and --lbte
              "kappa_intra", "kappa_inter", "kappa_intra_RTA", "kappa_intra_exact")   # --tt njc23/ibdb19
SPECTRAL_BINS = 200  # bins of the derivative_* files (uniform in frequency, log-spaced in MFP)
PHASE_SPACE_CUTOFF = 0.0   # THz; modes up to this frequency are left out of P3 and WP3


def read_POSCAR(filepath):
    """Read a VASP4/5/6 POSCAR into a dictionary.

    Handles 1 or 3 scaling factors (negative = target volume), Selective Dynamics,
    and Direct or Cartesian input. Lattice vectors are rows, in Å.
    """
    if not os.path.exists(filepath):
        print(f"ERROR!\nFile: {filepath} does not exist.")
        exit(1)

    with open(filepath, 'r') as f:
        lines = f.readlines()

    try:
        # Scaling factor: 1 value, or 3 values for the x, y, z components
        scale = np.array(lines[1].split(), dtype=float)
        if len(scale) not in (1, 3) or not scale.all():
            print("ERROR! The scaling factor must be 1 or 3 non-zero numbers.")
            exit(1)
        lattice_matrix = np.array([line.split()[:3] for line in lines[2:5]], dtype=float)
        if len(scale) == 1 and scale[0] < 0:
            scale = np.cbrt(-scale / np.abs(np.linalg.det(lattice_matrix)))
        lattice_matrix = lattice_matrix * scale

        if lines[5].split()[0].isdecimal():
            # VASP4 has no element line: use POTCAR, or ask
            atom_counts = [int(x) for x in lines[5].split()]
            start = 6
            elements = read_POTCAR(os.path.join(os.path.dirname(os.path.abspath(filepath)), "POTCAR"))
            if elements is None or len(elements) != len(atom_counts):
                elements = [None] * len(atom_counts)
                while None in elements:
                    missing = [i for i, e in enumerate(elements) if e is None]
                    names = input(f"Enter the name of species No. {missing[0] + 1:>3}: ").split()
                    for name, idx in zip(names, missing):
                        if name in _ELEMENT_SYMBOLS:
                            elements[idx] = name
                        else:
                            print("ERROR! The name of species must be a valid element symbol.")
        else:
            # Strip POTCAR suffixes such as '_pv' or '/hash'
            elements = [name.split('/')[0].split('_')[0] for name in lines[5].split()]
            atom_counts = [int(x) for x in lines[6].split()]
            start = 7
        if len(elements) != len(atom_counts):
            raise ValueError
        total_atoms = sum(atom_counts)

        # As in VASP, only the first letter counts: S = Selective dynamics, C or K = Cartesian
        selective_dynamics = lines[start].strip().lower().startswith('s')
        start += selective_dynamics
        is_direct = not lines[start].strip().lower().startswith(('c', 'k'))
        rows = [lines[start + 1 + i].split() for i in range(total_atoms)]
        positions = np.array([row[:3] for row in rows], dtype=float).reshape(total_atoms, 3)
        flags = np.array([row[3:6] for row in rows]).reshape(total_atoms, 3) if selective_dynamics else None
    except (IndexError, ValueError):
        print(f"ERROR!\nFile: {filepath} is incomplete or not in POSCAR format.")
        exit(1)

    if is_direct:
        positions_direct = positions % 1.0
        # A tiny negative value (-1e-17) wraps to exactly 1.0; the second % brings it back to 0
        positions_cartesian = (positions_direct % 1.0) @ lattice_matrix
    else:
        positions_cartesian = positions * scale
        positions_direct = (positions_cartesian @ np.linalg.inv(lattice_matrix)) % 1.0

    return {"lattice_matrix":      lattice_matrix,
            "elements":            elements,
            "atom_counts":         atom_counts,
            "total_atoms":         total_atoms,
            "is_direct":           is_direct,
            "positions_cartesian": positions_cartesian,
            "positions_direct":    positions_direct,
            "species":             [e for e, n in zip(elements, atom_counts) for _ in range(n)],
            "selective_dynamics":  selective_dynamics,
            "flags":               flags}


def read_POTCAR(filepath):
    """Return the element symbols from the TITEL lines, or None if there is no POTCAR."""
    if not os.path.exists(filepath):
        return None

    with open(filepath, 'r') as f:
        names = [line.split()[3] for line in f if line.strip().startswith('TITEL')]
    return [name.split('/')[0].split('_')[0] for name in names]


def unwrap(positions_direct):
    """Return the atoms in one piece, not cut by the cell boundary (fractional).

    Along each axis the largest gap between atoms is taken as the empty space.
    The first atom keeps its coordinates.
    """
    frac = positions_direct % 1.0
    order = np.sort(frac, axis=0)
    gaps = np.diff(order, axis=0, append=order[:1] + 1.0)
    bottom = order[(np.argmax(gaps, axis=0) + 1) % len(order), range(3)]
    unwrapped = (frac - bottom) % 1.0

    return positions_direct[0] + (unwrapped - unwrapped[0])


def vdw_radii(species):
    """Return the Alvarez vdW radius of each atom in Å (2.00 with a REMIND if not tabulated)."""
    # The fractional H of VASP (H.25 to H1.75) has the radius of H
    species = [element.rstrip('.0123456789') for element in species]
    for element in dict.fromkeys(species):
        if element not in VDW_RADIUS:
            print(f"REMIND! No Alvarez vdW radius for {element}. Using 2.00 Angstrom.")
    return np.array([VDW_RADIUS.get(element, 2.00) for element in species])


def get_direction(prompt):
    """Ask for a lattice direction; return its index (0 = a, 1 = b, 2 = c)."""
    print(f"""
Input the direction index of {prompt} direction (1 to 3):
1) a direction
2) b direction
3) c direction""")
    while True:
        try:
            idx = int(input()) - 1
            if 0 <= idx < 3:
                return idx
            print("ERROR! Directions must be between 1 and 3. Try again.")
        except ValueError:
            print("ERROR! Must enter a number. Try again.")


def check_vacuum(poscar, vac_idx):
    """Compare the chosen vacuum direction with the largest empty gap between the atoms.

    Returns None to ask again, or a note for the output ("" if the choice agrees). The
    gaps are measured along the normal of the other two lattice vectors.
    """
    order = np.sort(poscar["positions_direct"] % 1.0, axis=0)
    heights = 1 / np.linalg.norm(np.linalg.inv(poscar["lattice_matrix"]), axis=0)
    gaps = np.diff(order, axis=0, append=order[:1] + 1.0).max(axis=0) * heights
    table = ", ".join(f"{axis} = {gap:.2f} Å" for axis, gap in zip("abc", gaps))
    if gaps.max() < 5:
        print(f"WARNING! The largest empty gap between the atoms is only {gaps.max():.2f} Å. Is this a bulk material?")
    elif np.sum(gaps >= 5) > 1:
        print(f"WARNING! More than one direction has a large empty gap ({table}). Is this a 1D or 0D material?")
    if gaps[vac_idx] > gaps.max() - 0.01:
        return ""

    chosen, detected = "abc"[vac_idx], "abc"[np.argmax(gaps)]
    print(f"WARNING! You chose {chosen}, but the largest empty gap is along {detected} ({table}).")
    while True:
        answer = input(f"Continue with {chosen}? (Y/N): ").strip().lower()
        if answer.startswith('y'):
            return f"WARNING! {chosen} was chosen as the vacuum, but the largest empty gap is along {detected} ({table})"
        if answer.startswith('n'):
            return None
        print("ERROR! Input must be Y or N!")


def compute_2d_thickness(poscar, vac_idx):
    """Return the effective thickness, the atomic span, the cell height (Å) and the edge atoms.

    The thickness is the distance between the outermost vdW sphere surfaces, along the
    normal of the layer: max(height + radius) - min(height - radius).
    """
    normal = np.cross(*np.delete(poscar["lattice_matrix"], vac_idx, axis=0))
    c_proj = abs(poscar["lattice_matrix"][vac_idx] @ normal) / np.linalg.norm(normal)
    heights = unwrap(poscar["positions_direct"])[:, vac_idx] * c_proj
    radii = vdw_radii(poscar["species"])
    top, bottom = np.argmax(heights + radii), np.argmin(heights - radii)
    t_eff = (heights[top] + radii[top]) - (heights[bottom] - radii[bottom])
    edges = f"{poscar['species'][top]} {top + 1} and {poscar['species'][bottom]} {bottom + 1}"
    return t_eff, np.ptp(heights), c_proj, edges


def ask_thickness(t_eff, z_range, c_proj):
    """Ask for the automatic or a manual thickness; return it (Å) and its source."""
    print("\nLayer thickness:")
    print(f"  [1] Auto — vdW effective thickness ({t_eff:.4f} Å)")
    print("  [2] Manual — enter thickness in Å")
    while (choice := input("Select (1 or 2): ").strip()) not in ('1', '2'):
        print("  ERROR! Please enter 1 or 2.")
    if choice == '1':
        return t_eff, "auto (vdW)"

    while True:
        try:
            thickness = float(input("Enter thickness in Angstrom: "))
        except ValueError:
            print("ERROR! Enter a numeric value.")
            continue
        if thickness > 0 and z_range <= thickness <= c_proj:
            return thickness, "manual"
        print(f"ERROR! Thickness must be positive, at least the atomic span ({z_range:.4f} Å) "
              f"and at most the cell height ({c_proj:.4f} Å).")


def ask_dimensionality():
    """Ask for 3D or 2D; return the factor for kappa (cell height / thickness) and its description.

    3D gives 1.0 and None.
    """
    print("\nMaterial dimensionality:")
    print("  [1] 3D — no renormalization")
    print("  [2] 2D — renormalize kappa by layer thickness")
    while (choice := input("Select (1 or 2): ").strip()) not in ('1', '2'):
        print("  ERROR! Please enter 1 or 2.")
    if choice == '1':
        return 1.0, None

    filepath = "POSCAR"
    if not os.path.exists(filepath):
        filepath = input("POSCAR not found in current directory. Enter path to POSCAR: ").strip()
        while not os.path.isfile(filepath):
            print(f"ERROR! POSCAR file '{filepath}' does not exist.")
            filepath = input("Enter path to POSCAR: ").strip()
    poscar = read_POSCAR(filepath)
    while (note := check_vacuum(poscar, vac_idx := get_direction("vacuum"))) is None:
        pass

    direction = "abc"[vac_idx]
    t_eff, z_range, c_proj, edges = compute_2d_thickness(poscar, vac_idx)
    print(f"\nCell height along normal : {c_proj:.4f} Å")
    print(f"Atomic span (z_range)    : {z_range:.4f} Å")
    print(f"Effective thickness      : {t_eff:.4f} Å  (between the outermost vdW spheres: {edges})")
    thickness, source = ask_thickness(t_eff, z_range, c_proj)
    factor = c_proj / thickness

    print("\n  2D renormalization summary:")
    print(f"    Vacuum direction            : {direction}")
    print(f"    Cell height along normal    : {c_proj:.4f} Å")
    print(f"    z range (atom-atom)         : {z_range:.4f} Å")
    print(f"    Thickness                   : {thickness:.4f} Å  [{source}]")
    print(f"    Renormalization factor      : {factor:.6f}")
    print(f"    kappa_2D = kappa_phono3py × {factor:.6f}")
    if note:
        print(f"    {note}")
    return factor, (f"2D renormalization: vacuum = {direction}, L_proj = {c_proj:.4f} A, t = {thickness:.4f} A "
                    f"[{source}, z_range = {z_range:.4f} A], factor = {factor:.6f}" + (f"; {note}" if note else ""))


def read_kappa(filepath):
    """Return the datasets of a phono3py kappa file; missing ones are None."""
    if not os.path.exists(filepath):
        print(f"ERROR!\nFile: {filepath} does not exist.")
        exit(1)
    if not h5.is_hdf5(filepath):
        print(f"ERROR!\nFile: {filepath} is not an HDF5 file.")
        exit(1)

    with h5.File(filepath, 'r') as f:
        data = {key: f[key][()] if key in f else None for key in (
            "frequency", "gamma", "group_velocity", "gv_by_gv", "heat_capacity", "mesh", "temperature", "weight",
            "kappa_unit_conversion", "gamma_isotope", "boundary_mfp", "gamma_N", "gamma_U", "ave_pp",
            "grid_matrix", "grid_point", "qpoint", "sigma", "sigma_cutoff_width", *KAPPA_KEYS)}
    for key in KAPPA_KEYS:
        if data[key] is not None:
            data[key][np.abs(data[key]) < 1e-12] = 0.0
    return data


def read_gruneisen(filepath, shape):
    """Return the mode Gruneisen parameters, or None if they do not fit the kappa file."""
    if not os.path.exists(filepath):
        print(f"\nWARNING! Gruneisen file '{filepath}' does not exist.")
        return None
    if not h5.is_hdf5(filepath):
        print(f"\nWARNING! Gruneisen file '{filepath}' is not an HDF5 file.")
        return None
    with h5.File(filepath, 'r') as f:
        if "gruneisen" not in f:
            print(f"\nWARNING! 'gruneisen' does not exist in '{filepath}'.")
            return None
        gruneisen = f["gruneisen"][()]
    if gruneisen.shape != shape:
        print(f"\nWARNING! Gruneisen data shape {gruneisen.shape} in '{filepath}' does not match "
              f"frequency shape {shape} (different mesh?).")
        return None
    return gruneisen


def find_yaml():
    """Return the name of the phono3py structure file in the current directory, or None."""
    for name in ("phono3py.yaml", "phono3py_disp.yaml"):
        if os.path.exists(name):
            return name
    print("WARNING! phono3py.yaml or phono3py_disp.yaml does not exist in the current directory.")
    return None


def calculate_gruneisen(data):
    """Calculate the mode Gruneisen parameters with phono3py and save them in gruneisen-m*.hdf5; None if it fails."""
    print("\nGruneisen parameter:")
    if phono3py is None:
        print("WARNING! phono3py is not installed.")
        return None
    if (structure_file := find_yaml()) is None:
        return None
    try:
        ph3 = phono3py.load(structure_file, produce_fc=False)
        if ph3.fc2 is None or ph3.fc3 is None:
            print("WARNING! fc2.hdf5 or fc3.hdf5 does not exist in the current directory.")
            return None
        if ph3.fc2.shape[1] != ph3.fc3.shape[1]:
            print("WARNING! The Gruneisen calculation needs the same supercell for fc2 and fc3.")
            return None
        print(f"Calculating Gruneisen parameters of {len(data['weight'])} q-points ...", flush=True)
        is_grg = data["grid_matrix"] is not None   # --grg
        result = Gruneisen(ph3.fc2, ph3.fc3, ph3.supercell, ph3.primitive, nac_params=ph3.nac_params)
        result.set_sampling_mesh(data["grid_matrix" if is_grg else "mesh"], ph3.primitive_symmetry, use_grg=is_grg)
        result.run()
    except Exception as error:   # wrong files: the other outputs do not need this part
        print(f"WARNING! Gruneisen calculation by phono3py failed: {error}")
        return None

    if result.frequencies.shape != data["frequency"].shape:
        print("WARNING! The q-points or bands of the Gruneisen calculation are not those of the kappa file.")
        return None
    difference = np.abs(result.frequencies - data["frequency"]).max()
    if difference > 0.01:
        print(f"WARNING! The frequencies from fc2.hdf5 differ from the kappa file by up to {difference:.2f} THz. "
              "Check fc2.hdf5 and BORN.")
    result.write(f"gruneisen-m{''.join(map(str, data['mesh']))}")
    return np.trace(result.gruneisen_parameters, axis1=2, axis2=3) / 3


def read_grid(data):
    """Return the grid of the Brillouin zone and the frequencies (THz) of all its points, or None.

    The kappa file has the irreducible q-points; the others have the same frequencies by symmetry.
    The lattice and the symmetry come from phono3py.yaml or phono3py_disp.yaml.
    """
    if (structure_file := find_yaml()) is None:
        return None
    structure = Phono3pyYaml()
    structure.read(structure_file)
    primitive, frequency, grid_point = structure.primitive, data["frequency"], data["grid_point"]
    is_grg = data["grid_matrix"] is not None   # --grg
    try:
        grid = BZGrid(data["grid_matrix" if is_grg else "mesh"], lattice=primitive.cell,
                      symmetry_dataset=Symmetry(primitive).dataset, use_grg=is_grg)
    except RuntimeError:   # the mesh does not have the symmetry of this structure
        grid = None
    if grid is not None and grid_point is not None and 3 * len(primitive) == frequency.shape[1]:
        # Row in the kappa file of every grid point
        row = np.full(np.prod(data["mesh"]), -1)
        row[grid.bzg2grg[grid_point]] = np.arange(len(frequency))
        row = row[get_ir_grid_points(grid)[2]]
        if (row.min() >= 0 and np.array_equal(np.bincount(row), data["weight"])
                and np.allclose(grid.addresses[grid_point] @ grid.QDinv.T, data["qpoint"], atol=1e-6)):
            return grid, frequency[row[grid.bzg2grg]]
    print(f"WARNING! The structure in {structure_file} does not fit the q-points of the kappa file.")
    return None


def sum_triplets(g, weight, used, inverse, occupation):
    """Sum the integration weights of one q-point over all pairs of partner modes.

    used (0 or 1) and inverse (1 / frequency) are (partners, triplets, bands), occupation has the temperatures first.
    Returns the sums without and with occupation, (bands, 2) and (temperatures, bands, 2): absorption, emission.
    """
    weight = weight[:, np.newaxis]
    plain, weighted = [], []
    # g[0]: emission, g[1]: absorption with the sign of n' - n'', g[2]: emission + absorption
    for g_plain, g_signed, sign, spontaneous in ((g[2] - g[0], g[1], -1, 0), (g[0], g[0], 1, 1)):
        # First over the bands of one partner, then over the triplets and the bands of the other one
        over2 = (g_plain @ used[1][:, np.newaxis, :, np.newaxis])[..., 0]
        plain.append(np.tensordot(used[0] * weight, over2, axes=((0, 1), (0, 2))))
        over2 = (g_signed @ inverse[1][:, np.newaxis, :, np.newaxis])[..., 0]
        over1 = (inverse[0][:, np.newaxis, np.newaxis] @ g_signed)[:, :, 0]
        weighted.append(np.tensordot((occupation[:, 0] + spontaneous) * inverse[0] * weight, over2, axes=((1, 2), (0, 2)))
                        + sign * np.tensordot(occupation[:, 1] * inverse[1] * weight, over1, axes=((1, 2), (0, 2))))
    return np.stack(plain, axis=-1), np.stack(weighted, axis=-1)


def calculate_phase_space(data):
    """Calculate the three-phonon phase space; return P3 (ps), WP3 (ps^4) and a note for the files, or None.

    P3 is (q-points, bands, channels), WP3 has the temperatures first. The normalization is that of ShengBTE.
    """
    print("\nThree-phonon phase space (P3 and WP3):")
    if TripletsAtQ is None:
        print("WARNING! Phase space needs phono3py 4.15 or newer. It is skipped.")
        return None
    if (result := read_grid(data)) is None:
        print("         Phase space is skipped.")
        return None

    grid, frequency = result
    grid_point, temperature, weight, sigma = (data[key] for key in ("grid_point", "temperature", "weight", "sigma"))
    # The acoustic modes at Gamma and imaginary modes are left out, also as partners
    gamma = np.flatnonzero((grid.addresses == 0).all(axis=1))[0]
    frequency[gamma, np.argsort(np.abs(frequency[gamma]))[:3]] = 0
    is_mode = frequency > PHASE_SPACE_CUTOFF
    n_left_out = weight @ (~is_mode[grid_point]).sum(axis=1) - 3
    if n_left_out > 0:
        print(f"WARNING! {n_left_out} of {weight.sum() * frequency.shape[1]} modes are imaginary or below the cutoff "
              f"({PHASE_SPACE_CUTOFF:g} THz). Their P3 and WP3 are written as 0.")
    inverse = is_mode / np.where(is_mode, frequency, 1)
    with np.errstate(over='ignore'):
        occupation = np.array([1 / np.expm1(47.99243 / T * np.where(is_mode, frequency, 1)) if T > 0 else 0 * inverse
                               for T in temperature])

    print(f"Calculating P3 and WP3 of {len(grid_point)} q-points at {len(temperature)} temperatures ...", flush=True)
    n_grid, n_band = float(weight.sum()), frequency.shape[1]
    p3 = np.zeros((len(grid_point), n_band, 3))
    wp3 = np.zeros((len(temperature), *p3.shape))
    for i, point in enumerate(grid_point):
        triplets = TripletsAtQ(*get_triplets_at_q(point, grid))
        partners = triplets.triplets[:, 1:].T
        step = max(1, int(1e9 / (24 * partners.shape[1] * n_band ** 2)))   # at most 1 GB of integration weights
        for start in range(0, n_band, step):
            bands = slice(start, start + step)
            g = compute_integration_weights(triplets, SimpleNamespace(frequencies=frequency), grid,
                                            frequency[point, bands], sigma, sigma_cutoff=data["sigma_cutoff_width"],
                                            is_collision_matrix=True, symmetrize_tetrahedra=sigma is None).g
            p3[i, bands, :2], wp3[:, i, bands, :2] = sum_triplets(
                g, triplets.weights, is_mode[partners].astype(float), inverse[partners], occupation[:, partners])
    p3[..., :2] *= is_mode[grid_point][..., np.newaxis] / (np.array([4, 2]) * np.pi * n_grid ** 2 * n_band ** 3)
    wp3 *= inverse[grid_point][..., np.newaxis] / (2 * n_grid * (2 * np.pi) ** 4)
    # Processes that are not allowed have rounding noise (1e-50) instead of 0
    is_allowed = p3 > 1e-12 * p3.max()
    p3 *= is_allowed
    wp3 *= is_allowed
    p3[..., 2] = (2 * p3[..., 0] + p3[..., 1]) / 3
    wp3[..., 2] = wp3[..., 0] + wp3[..., 1]

    total = weight @ p3[..., 2].sum(axis=1)
    print(f"P3 summed over the Brillouin zone: {total:.4e} ps")
    method = "symmetrized tetrahedron method" if sigma is None else f"Gaussian with sigma = {sigma:g} THz"
    return p3, wp3, (f"# Mesh {' x '.join(map(str, data['mesh']))}, {method}, cutoff {PHASE_SPACE_CUTOFF:g} THz, "
                     f"phono3py {phono3py.__version__}\n# P3 summed over the Brillouin zone: {total:.4e} ps")


def outpath(kappa_file, tag, folder=""):
    """Return the output name, e.g. kappa-m111111.hdf5 with KappaVsT gives KappaVsT-m111111.dat.

    Files go to the current directory (or its folder), even if the input is somewhere else.
    """
    stem = os.path.splitext(os.path.basename(kappa_file))[0]
    # Without 'kappa' in the input name, every output would get the same name
    name = stem.replace('kappa', tag, 1) if 'kappa' in stem else f"{tag}-{stem}"
    return os.path.join(folder, name + ".dat")


def write_table(filepath, title, header, row, x, y, by_band=False):
    """Write x and the columns of y, with one printf format for the whole row.

    by_band: y is (n, nBand, ...) with one block per band, and x is (n,) or (n, nBand).
    """
    with open(filepath, 'w') as o:
        o.write(title + "\n")
        if not by_band:
            o.write(header + "\n")
            np.savetxt(o, np.column_stack([x, y]), fmt=row)
            o.write("\n")
            return
        for band in range(y.shape[1]):
            o.write(f"\n# Band-Index: {band + 1}\n{header}\n")
            np.savetxt(o, np.column_stack([x if x.ndim == 1 else x[:, band], y[:, band]]), fmt=row)
            if x.ndim == 1 or band == y.shape[1] - 1:
                o.write("\n")


def spectral_density(x, kappa, is_log):
    """Return the bin centres and d(kappa)/dx; modes with x = 0 are left out of log bins."""
    if is_log:
        kappa, x = kappa[x > 0], x[x > 0]
        if len(x) == 0:
            return np.zeros(SPECTRAL_BINS), np.zeros((SPECTRAL_BINS, 6))
        edges = np.geomspace(x.min(), x.max() * (1 + 1e-12), SPECTRAL_BINS + 1)
        centres = np.sqrt(edges[1:] * edges[:-1])
    else:
        edges = np.linspace(min(x.min(), 0), x.max(), SPECTRAL_BINS + 1)
        centres = (edges[1:] + edges[:-1]) / 2
    bins = np.clip(np.searchsorted(edges, x, side='right') - 1, 0, SPECTRAL_BINS - 1)
    density = np.zeros((SPECTRAL_BINS, 6))
    np.add.at(density, bins, kappa)
    return centres, density / np.diff(edges)[:, np.newaxis]


def write_modes(kappa_file, name, folder, frequency, mean_freepath, kappa):
    """Write the modal, cumulative and spectral kappa of one temperature against frequency and MFP."""
    modes = kappa.reshape(-1, 6)
    for tag, x, title, header, first, density in (
            ("Frequency", frequency, "Frequency", FREQUENCY_HEADER, " %10.5f", "frequency) (W/m-K/THz"),
            ("Mfp", mean_freepath, "Mean free path", MFP_HEADER, " %14.4f", "MFP) (W/m-K/A")):
        write_table(outpath(kappa_file, f"{name}Vs{tag}", folder), f"# Thermal conductivity(W/m-K) vs {title}",
                    header, first + TENSOR, x, kappa, by_band=True)
        order = np.argsort(x, axis=None)
        write_table(outpath(kappa_file, f"cumulative_{name}Vs{tag}", folder), f"# Thermal conductivity(W/m-K) vs {title}",
                    header, first + TENSOR, x.ravel()[order], np.cumsum(modes[order], axis=0))
        write_table(outpath(kappa_file, f"derivative_{name}Vs{tag}", folder),
                    f"# Spectral thermal conductivity d(kappa)/d({density}) vs {title}",
                    header, first + "  %12.4e" * 6, *spectral_density(x.ravel(), modes, is_log=tag == "Mfp"))


def lifetime(gamma):
    """Return the lifetime (ps) from gamma (THz): 1 / (2 * 2 pi * gamma), or 0 where gamma is 0."""
    with np.errstate(divide='ignore'):
        return np.where(gamma > 0, 1 / (4 * np.pi * gamma), 0.0)


def write_scattering(kappa_file, name, folder, frequency, gamma):
    """Write gamma and the lifetime of every mode against frequency."""
    write_table(outpath(kappa_file, f"Gamma{name}VsFrequency", folder), "# Scattering rate vs Frequency",
                "#  Frequency(THz) Gamma(ps-1)", " %10.5f   %14.4e", frequency, gamma, by_band=True)
    write_table(outpath(kappa_file, f"Tau{name}VsFrequency", folder), "# Lifetime vs Frequency",
                "#  Frequency(THz)    Tau(ps)", " %10.5f  %14.4f", frequency, lifetime(gamma), by_band=True)


def write_phase_space(kappa_file, data, p3, wp3, note):
    """Write P3, WP3 of every temperature, and the q-point of each row."""
    write_table(outpath(kappa_file, "Qpoints"), "# q-point of each row in the files vs Frequency",
                "#  grid_point      q_x          q_y          q_z     weight", " %10d" + " %12.8f" * 3 + " %8d",
                data["grid_point"], np.column_stack([data["qpoint"], data["weight"]]))
    for name, unit, folder, values in [("P3", "ps", "", p3)] + [("WP3", "ps^4", f"T{T}K", x)
                                                                for T, x in zip(data["temperature"], wp3)]:
        for i, channel in enumerate(("_Absorption", "_Emission", "")):
            write_table(outpath(kappa_file, f"{name}{channel}VsFrequency", folder),
                        f"# Three-phonon phase space vs Frequency ({channel[1:].lower() or 'total'})\n{note}",
                        f"#  Frequency(THz) {name}({unit})", " %10.5f   %14.4e", data["frequency"], values[..., i],
                        by_band=True)


def check_datasets(data):
    """Stop without kappa, warn about outputs that are skipped, and return True for a reducible file.

    --lbte --reducible-colmat writes frequency on all grid points but gamma on the irreducible
    ones. Then only the kappa tensors are written.
    """
    if data["kappa"] is None:
        print("ERROR! 'kappa' does not exist in the kappa file.")
        exit(1)
    n_frequency, n_weight = len(data["frequency"]), len(data["weight"])
    if n_frequency != n_weight:
        print("WARNING! 'frequency' and 'weight' have different numbers of q-points "
              f"({n_frequency} vs {n_weight}),")
        print("         as in kappa files from --lbte --reducible-colmat.")
        print("         Only kappa tensors vs temperature "
              "(KappaVsT, Kappa_RTAVsT, Kappa_intra*VsT, Kappa_interVsT) are written.")
        print("         For all files, run phono3py without this option. kappa is the same (phono3py 4.8.1 or newer).")
        return True
    if data["group_velocity"] is None:
        print("ERROR! 'group_velocity' does not exist in the kappa file.")
        exit(1)

    for key, name in (("mode_kappa", "Kappa"), ("mode_kappa_RTA", "Kappa_RTA")):
        if data[key] is None and (key == "mode_kappa" or data["kappa_RTA"] is not None):
            contribution = ", ContributeKappaVsT" if key == "mode_kappa" else ""
            print(f"WARNING! '{key}' does not exist in the kappa file.")
            print(f"         Skipped: {name}_bandVsT{contribution} and in each T*K folder")
            print(f"         {name}Vs{{Frequency,Mfp}}, {{cumulative,derivative}}_{name}Vs{{Frequency,Mfp}}.")
    for key in ("gv_by_gv", "kappa_unit_conversion"):
        if data[key] is None:
            print(f"WARNING! '{key}' does not exist in the kappa file.")
            print("         Skipped: Tau_CRTAVsT")
            break
    return False


def main():
    """Read the kappa file, ask for the 2D renormalization, and write all data files."""
    if '-h' in argv or '--help' in argv or len(argv) < 2 or len(argv) > 3:
        usage()

    kappa_file = argv[1]
    data = read_kappa(kappa_file)
    is_reducible = check_datasets(data)
    temperature, weight, frequency = data["temperature"], data["weight"], data["frequency"]

    factor, renorm_info = ask_dimensionality()
    if renorm_info is not None:
        # All components are scaled, as in the phono3py output; only the in-plane ones have a meaning
        for key in KAPPA_KEYS:
            if data[key] is not None:
                data[key] = data[key] * factor
        with open(outpath(kappa_file, "Renorm2D_info"), 'w') as o:
            o.write("# 2D thermal conductivity renormalization\n"
                    f"# {renorm_info}\n"
                    "# All kappa values in this run have been multiplied by (L_proj / t).\n"
                    "# Formula: k_2D = k_phono3py * L_proj / t\n"
                    "#   L_proj   = projection of the vacuum lattice vector onto the layer normal (Angstrom)\n"
                    "#   t        = layer thickness (Angstrom): between the outermost vdW sphere surfaces, or manual\n"
                    "#   r_vdW    = Alvarez (2013) van der Waals radii\n")

    # Kappa tensors, written as they are in the kappa file
    for key in KAPPA_KEYS:
        if data[key] is not None and not key.startswith("mode"):
            write_table(outpath(kappa_file, key.capitalize().replace("rta", "RTA") + "VsT"),
                        "# Thermal conductivity(W/m-K) vs Temperature", TENSOR_HEADER, "%7.1f " + TENSOR,
                        temperature, data[key])
    if is_reducible:
        print("\nConvert HDF5 file to DAT files ... Finished!")
        return

    gruneisen = read_gruneisen(argv[2], frequency.shape) if len(argv) == 3 else None

    # Mode-resolved kappa, divided by the number of q-points
    modes = {name: data[key] / weight.sum() for name, key in (("Kappa", "mode_kappa"), ("Kappa_RTA", "mode_kappa_RTA"))
             if data[key] is not None}
    for name, kappa in modes.items():
        # The optical bands are added up
        bands = kappa.sum(axis=1)
        bands = np.concatenate([bands[:, :3], bands[:, 3:].sum(axis=1, keepdims=True)], axis=1)
        write_table(outpath(kappa_file, f"{name}_bandVsT"),
                    "# Thermal conductivity(W/m-K) vs Temperature\n# Sum all optical branch to one",
                    TENSOR_HEADER, "%7.1f " + TENSOR, temperature, bands, by_band=True)

    kappa_total = data["kappa"]
    if "Kappa" in modes:
        # In phono3py-wte files kappa = kappa_P + kappa_C, but mode_kappa holds only the P term
        mode_sum = modes["Kappa"].sum(axis=(1, 2))
        if np.abs(mode_sum - kappa_total).max() > 1e-8 * max(np.abs(kappa_total).max(), 1e-12):
            kappa_total = mode_sum
            print("WARNING! mode_kappa does not add up to kappa "
                  "(e.g. phono3py-wte --br file, where kappa = kappa_P + kappa_C).")
            print("         ContributeKappaVsT and Tau_CRTA use the sum of mode_kappa; KappaVsT still writes kappa.")
        reference = np.where(np.abs(kappa_total) < 1e-12, np.nan, kappa_total)
        write_table(outpath(kappa_file, "ContributeKappaVsT"), "# Contributed thermal conductivity(%) vs Temperature",
                    TENSOR_HEADER, "%7.1f " + TENSOR, temperature,
                    np.nan_to_num(modes["Kappa"].sum(axis=1) / reference[:, np.newaxis] * 100), by_band=True)

    # MFP (Å) = |v| (Å/ps) * tau (ps), with all the scattering that is in kappa; 1 Å/ps = 0.1 km/s
    tau = lifetime(data["gamma"])
    speed = np.linalg.norm(data["group_velocity"], axis=-1)
    gamma_total, extra = data["gamma"], []
    if data["gamma_isotope"] is not None:
        gamma_total = gamma_total + data["gamma_isotope"]
        extra.append("isotope")
    # In micrometers; phono3py writes 1e6 when --bmfp is not used
    if data["boundary_mfp"] is not None and data["boundary_mfp"] < 1e6:
        gamma_total = gamma_total + speed / (4 * np.pi * data["boundary_mfp"] * 1e4)
        extra.append("boundary")
    mean_freepath = speed * lifetime(gamma_total)
    if extra:
        print(f"REMIND! The mean free path includes {' and '.join(extra)} scattering, as kappa does.")
        print("        Gamma, Tau and Tau_Avg are phonon-phonon only.")
    write_table(outpath(kappa_file, "GvVsFrequency"), "# Group Velocity(km/s) vs Frequency",
                "#  Frequency(THz)    x               y               z", " %10.5f" + "  %14.4f" * 3,
                frequency, data["group_velocity"] * 0.1, by_band=True)
    write_table(outpath(kappa_file, "Gv_amplitudeVsFrequency"), "# Group Velocity amplitude(km/s) vs Frequency",
                "#  Frequency(THz)    |v|", " %10.5f  %14.4f", frequency, speed * 0.1, by_band=True)
    if data["ave_pp"] is not None:
        write_table(outpath(kappa_file, "PqjVsFrequency"), "# Averaged phonon-phonon interaction",
                    "#   Frequency(THz)  PP(eV^2)", " %10.5f      %14.4e", frequency, data["ave_pp"], by_band=True)
    if data["gamma_isotope"] is not None:
        write_scattering(kappa_file, "_isotope", "", frequency, data["gamma_isotope"])

    # Heat capacity per unit cell, and the lifetime averaged over all modes
    write_table(outpath(kappa_file, "CvVsT"), "# Heat capacity vs Temperature", "#  T(K)    Cv(eV/K)", "  %7.1f   %12.4e",
                temperature, np.einsum('tqb,q->t', data["heat_capacity"], weight) / weight.sum())
    write_table(outpath(kappa_file, "Tau_AvgVsT"), "# Lifetime vs Temperature", "#  T(K)          Tau(ps)",
                "  %7.1f  %14.4f", temperature, np.einsum('tqb,q->t', tau, weight) / (weight.sum() * tau.shape[2]))

    # Constant lifetime that gives the RTA kappa: kappa / sum(C * v * v). It does not depend on the thickness
    if data["gv_by_gv"] is not None and data["kappa_unit_conversion"] is not None:
        if data["kappa_RTA"] is not None:
            kappa_total = data["kappa_RTA"]
        elif "Kappa" not in modes and data["kappa_intra"] is not None:
            kappa_total = data["kappa_intra"]
        kappa_per_tau = (data["kappa_unit_conversion"] * 2 * np.pi / weight.sum()
                         * np.einsum('tqb,qbi->ti', data["heat_capacity"], data["gv_by_gv"]))
        with np.errstate(divide='ignore', invalid='ignore'):
            tau_CRTA = np.where(kappa_per_tau > 0, kappa_total / factor / kappa_per_tau, 0.0)
        write_table(outpath(kappa_file, "Tau_CRTAVsT"), "# Lifetime(ps) vs Temperature",
                    "#  T(K)           xx            yy            zz            yz            xz            xy",
                    "  %7.1f  " + "%14.4f" * 6, temperature, tau_CRTA)

    for t, value in enumerate(temperature):
        folder = f"T{value}K"
        os.makedirs(folder, exist_ok=True)
        for name, kappa in modes.items():
            write_modes(kappa_file, name, folder, frequency, mean_freepath[t], kappa[t])
        write_scattering(kappa_file, "", folder, frequency, data["gamma"][t])
        if data["gamma_N"] is not None and data["gamma_U"] is not None:
            write_scattering(kappa_file, "_N", folder, frequency, data["gamma_N"][t])
            write_scattering(kappa_file, "_U", folder, frequency, data["gamma_U"][t])

    # Last, so all other files are already written if the job stops here
    if gruneisen is None:
        gruneisen = calculate_gruneisen(data)
    if gruneisen is None:
        print("         GruneisenVsFrequency output is skipped.")
    else:
        write_table(outpath(kappa_file, "GruneisenVsFrequency"), "# Gruneisen parameter vs Frequency",
                    "#  Frequency(THz) Gruneisen", " %10.5f   %14.8f", frequency, gruneisen, by_band=True)
    phase_space = calculate_phase_space(data)
    if phase_space is not None:
        write_phase_space(kappa_file, data, *phase_space)
        if renorm_info is not None:
            print("REMIND! In a 2D material, WP3 grows with a denser mesh (soft ZA modes near Gamma).")
            print("        Always give the mesh, and compare WP3 only at a similar q-point spacing.")

    print("\nConvert HDF5 file to DAT files ... Finished!")


if __name__ == "__main__":
    main()
