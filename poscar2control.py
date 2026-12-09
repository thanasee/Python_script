#!/usr/bin/env python

from sys import argv, exit
import os
import readline
import numpy as np


def usage():
    """Print usage information and exit."""
    print("""
Usage: poscar2control.py <input>

This script convert POSCAR format to CONTROL format for ShengBTE.

This script was developed by Thanasee Thanasarnsurapong.
""")
    exit(0)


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


def read_POSCAR(filepath):
    """Read a VASP POSCAR file and return its contents as a dictionary.

    Supports both VASP4 (no element line) and VASP5 (with element line) formats,
    scalar and negative (volume-based) scaling factors, a 3-component scaling
    vector, Selective Dynamics, and both Direct and Cartesian coordinate modes.

    Parameters
    ----------
    filepath : str
        Path to the POSCAR file to read.

    Returns
    -------
    dict with keys:
        lattice_matrix      : np.ndarray, shape (3, 3)  — lattice vectors in Å
        elements            : list[str]                 — element symbols
        atom_counts         : list[int]                 — number of atoms per element
        total_atoms         : int                       — total number of atoms
        is_direct           : bool                      — whether Direct coordinates are used
        positions_cartesian : np.ndarray, shape (N, 3)  — Cartesian coordinates in Å
        positions_direct    : np.ndarray, shape (N, 3)  — fractional coordinates
        species             : list[str]                 — element symbol per atom
        selective_dynamics  : bool                      — whether Selective Dynamics is present
        flags               : np.ndarray or None        — T/F flags per atom, or None
    """
    if not os.path.exists(filepath):
        print(f"ERROR!\nFile: {filepath} does not exist.")
        exit(1)

    with open(filepath, 'r') as poscar:
        lines = poscar.readlines()

    # Parse the scaling factor (line 2):
    # - 1 value  : uniform scalar; negative means target volume in Å**3
    # - 3 values : per-axis scale applied row-wise to the lattice matrix
    if len(lines[1].split()) == 1:
        raw_scale = float(lines[1])
        raw_lattice_matrix = np.array([[float(x) for x in line.split()]
                                       for line in lines[2:5]])
        if raw_scale < 0:
            volume = np.abs(np.linalg.det(raw_lattice_matrix))
            scale = np.cbrt(np.abs(raw_scale) / volume)
        elif raw_scale == 0:
            print("ERROR! The scaling factor must be not zero.")
            exit(1)
        else:
            scale = raw_scale
        lattice_matrix = raw_lattice_matrix * scale
    elif len(lines[1].split()) == 3:
        scale = np.array(list(map(float, lines[1].split())))
        lattice_matrix = np.array([[float(x) * scale[i] for i, x in enumerate(line.split())]
                                   for line in lines[2:5]])
    else:
        print("ERROR! The scaling factor must be 1 or 3 components.")
        exit(1)

    # Detect VASP4 vs VASP5 format by checking whether line 6 starts with a number.
    # VASP4 has no element-symbol line, so the user is prompted for species names.
    is_number = lines[5].split()[0].isdecimal()
    if is_number:
        # VASP4 format: no element line -> try POTCAR, else prompt user
        atom_counts = [int(x) for x in lines[5].split()]
        potcar_path = os.path.join(os.path.dirname(os.path.abspath(filepath)), "POTCAR")
        elements = read_POTCAR(potcar_path)
        if elements is None or len(elements) != len(atom_counts):
            elements = [None] * len(atom_counts)
            while None in elements:
                missing = [i for i, e in enumerate(elements) if e is None]
                names = input(f"Enter the name of species No. {missing[0] + 1:>3}: ").strip().split()
                for name, idx in zip(names, missing):
                    if name in _ELEMENT_SYMBOLS:
                        elements[idx] = name
                    else:
                        print("ERROR! The name of species must be a valid element symbol.")
        atom_counts = [int(x) for x in lines[5].split()]
        selective_dynamics = lines[6].lower().startswith('s')
        position_start = 8 if selective_dynamics else 7
    else:
        # VASP5 format: element symbols present.
        # Strip potential PAW/GGA suffixes such as '_pv' or '/GGA'.
        names = lines[5].split()
        elements = [name.split('/')[0].split('_')[0] for name in names]
        atom_counts = [int(x) for x in lines[6].split()]
        selective_dynamics = lines[7].lower().startswith('s')
        position_start = 9 if selective_dynamics else 8

    # Read atomic positions
    total_atoms = sum(atom_counts)
    position_stop = position_start + total_atoms
    positions = np.array([[float(x) for x in lines[i].split()[:3]]
                          for i in range(position_start, position_stop)])

    # Build a per-atom species list (e.g. ['Mo', 'Mo', 'S', 'S', 'S'])
    species = [x for i, x in enumerate(elements)
               for _ in range(atom_counts[i])]

    # Read Selective Dynamics T/F flags if present
    flags = None
    if selective_dynamics:
        flags = np.array([[x for x in lines[i].split()[3:6]]
                          for i in range(position_start, position_stop)])

    # Convert coordinates to both Direct and Cartesian representations
    is_direct = lines[position_start - 1].strip().lower().startswith('d')
    if is_direct:
        positions_direct = positions % 1.0
        positions_cartesian = direct_to_cartesian(lattice_matrix, positions_direct)
    else:
        positions_cartesian = positions * scale
        positions_direct = cartesian_to_direct(lattice_matrix, positions_cartesian)

    return {"lattice_matrix":      lattice_matrix,
            "elements":            elements,
            "atom_counts":         atom_counts,
            "total_atoms":         total_atoms,
            "is_direct":           is_direct,
            "positions_cartesian": positions_cartesian,
            "positions_direct":    positions_direct,
            "species":             species,
            "selective_dynamics":  selective_dynamics,
            "flags":               flags if selective_dynamics else None}


def read_POTCAR(filepath):
    """Read element symbols from a POTCAR file's TITEL lines.

    Parameters
    ----------
    filepath : str
        Path to the POTCAR file.

    Returns
    -------
    elements : list[str] or None
        Element symbols in POTCAR order (PAW suffixes stripped), or None
        if the POTCAR file does not exist.
    """
    if not os.path.exists(filepath):
        elements = None
        return elements

    with open(filepath, 'r') as f:
        names = [line.split()[3] for line in f if line.strip().startswith('TITEL')]
    elements = [name.split('/')[0].split('_')[0] for name in names]
    return elements


def direct_to_cartesian(lattice_matrix, positions_direct):
    """Convert fractional (Direct) coordinates to Cartesian coordinates.

    Uses the relation:  r_cart = r_direct @ lattice_matrix

    Parameters
    ----------
    lattice_matrix    : np.ndarray, shape (3, 3) — row vectors of the lattice in Å
    positions_direct  : np.ndarray, shape (N, 3) — fractional coordinates

    Returns
    -------
    positions_cartesian : np.ndarray, shape (N, 3) — Cartesian coordinates in Å
    """

    positions = positions_direct % 1.0
    positions_cartesian = positions @ lattice_matrix

    return positions_cartesian


def cartesian_to_direct(lattice_matrix, positions_cartesian):
    """Convert Cartesian coordinates to fractional (Direct) coordinates.

    Uses the relation:  r_direct = r_cart @ lattice_matrix⁻¹

    Parameters
    ----------
    lattice_matrix      : np.ndarray, shape (3, 3) — row vectors of the lattice in Å
    positions_cartesian : np.ndarray, shape (N, 3) — Cartesian coordinates in Å

    Returns
    -------
    positions_direct : np.ndarray, shape (N, 3) — fractional coordinates in [0, 1)
    """

    positions_direct = (positions_cartesian @ np.linalg.inv(lattice_matrix)) % 1.0

    return positions_direct


def get_vacuum_index():
    """
    Prompt the user to specify whether the system is a 2D material.

    If 2D, asks for the vacuum direction (a, b, or c) and returns the
    corresponding axis index. If 3D, returns None.

    Returns
    -------
    int or None
        0 for a, 1 for b, 2 for c, or None for 3D bulk material.
    """
    while True:
        dim = input("2D materials or not (Y/N): ").strip().lower()
        if dim.startswith('y'):
            while True:
                vacuum = input("Enter vacuum direction (a/b/c): ").strip().lower()
                if vacuum in ("a", "b", "c"):
                    break
                else:
                    print("ERROR! Input must be a, b, or c!")
            return {"a": 0, "b": 1, "c": 2}[vacuum]
        elif dim.startswith('n'):
            return None
        else:
            print("ERROR! Input must be Y or N!")


def unwrap(positions_direct):
    """Reconstruct a contiguous cluster by unwrapping periodic boundary conditions.

    Along each axis, the largest gap between atoms is taken as the empty space
    (vacuum, or the space around a small group), and the atoms are made
    contiguous across it. Works for any thickness smaller than the cell and
    does not depend on atom order. Atom[0] keeps its original coordinate.

    Parameters
    ----------
    positions_direct : np.ndarray (N, 3) — fractional coordinates in [0, 1)

    Returns
    -------
    reference : np.ndarray (3,)   — fractional coordinate of atom[0]
    unwrapped : np.ndarray (N, 3) — unwrapped fractional coordinates
    """

    reference = np.copy(positions_direct[0])
    unwrapped = np.empty_like(positions_direct)
    for i in range(3):
        frac = positions_direct[:, i] % 1.0
        order = np.sort(frac)
        gaps = np.diff(np.append(order, order[0] + 1.0))
        bottom = order[(np.argmax(gaps) + 1) % len(order)]
        unwrapped[:, i] = reference[i] + ((frac - bottom) % 1.0 - (frac[0] - bottom) % 1.0)

    return reference, unwrapped


def shift_sheet(positions_direct, vacuum):
    """Shift a 2D sheet so the vacuum direction is centered at 0.5 and the
    periodic directions start at origin.

    Intended for 2D periodic systems (monolayers, slabs) where the structure
    is periodic in two directions and has vacuum in one direction.
    The user is prompted to select the vacuum direction.

    Parameters
    ----------
    positions_direct : np.ndarray (N, 3) — fractional coordinates in [0, 1)
    vacuum           : int, axis index of vacuum direction (0, 1, or 2)

    Returns
    -------
    np.ndarray (N, 3) — shifted fractional coordinates in [0, 1)
    """

    reference, unwrapped = unwrap(positions_direct)
    center = np.mean(unwrapped, axis=0)
    periodic = [i for i in range(3) if i != vacuum]
    new = np.copy(unwrapped)
    new[:, periodic] = unwrapped[:, periodic] - reference[periodic]
    new[:, vacuum]   = unwrapped[:, vacuum] - center[vacuum] + 0.5

    return new % 1.0


VDW_RADIUS = {
    'H':  1.20, 'He': 1.43, 'Li': 2.12, 'Be': 1.98, 'B':  1.91, 'C':  1.77,
    'N':  1.66, 'O':  1.50, 'F':  1.46, 'Ne': 1.58, 'Na': 2.50, 'Mg': 2.51,
    'Al': 2.25, 'Si': 2.19, 'P':  1.90, 'S':  1.89, 'Cl': 1.82, 'Ar': 1.83,
    'K':  2.73, 'Ca': 2.62, 'Sc': 2.58, 'Ti': 2.46, 'V':  2.42, 'Cr': 2.45,
    'Mn': 2.45, 'Fe': 2.44, 'Co': 2.40, 'Ni': 2.40, 'Cu': 2.38, 'Zn': 2.39,
    'Ga': 2.32, 'Ge': 2.29, 'As': 1.88, 'Se': 1.82, 'Br': 1.86, 'Kr': 1.95,
    'Rb': 3.21, 'Sr': 2.84, 'Y':  2.75, 'Zr': 2.52, 'Nb': 2.56, 'Mo': 2.45,
    'Tc': 2.44, 'Ru': 2.46, 'Rh': 2.44, 'Pd': 2.15, 'Ag': 2.53, 'Cd': 2.49,
    'In': 2.43, 'Sn': 2.42, 'Sb': 2.47, 'Te': 1.99, 'I':  2.04, 'Xe': 2.06,
    'Cs': 3.48, 'Ba': 3.03, 'La': 2.98, 'Ce': 2.88, 'Pr': 2.92, 'Nd': 2.95,
    'Pm': 2.90, 'Sm': 2.87, 'Eu': 2.83, 'Gd': 2.79, 'Tb': 2.87, 'Dy': 2.81,
    'Ho': 2.76, 'Er': 2.75, 'Tm': 2.73, 'Yb': 2.76, 'Lu': 2.68, 'Hf': 2.63,
    'Ta': 2.53, 'W':  2.57, 'Re': 2.49, 'Os': 2.48, 'Ir': 2.41, 'Pt': 2.29,
    'Au': 2.32, 'Hg': 2.45, 'Tl': 2.47, 'Pb': 2.60, 'Bi': 2.54, 'Po': 2.80,
    'At': 2.93, 'Rn': 2.02,
}


def compute_2d_thickness(lattice_matrix, species, positions_cartesian, vac_idx):
    """Compute the effective 2D layer thickness using Alvarez vdW radii.

    Atomic positions are projected onto the unit normal of the ab-plane to
    correctly handle non-orthogonal cells where the c vector is tilted.
    The renormalization factor accounts for this tilt.

    Thickness formula:
        t_eff = z_range + r_vdW_top + r_vdW_bottom

    Renormalization factor:
        factor_2d = (c · n̂) / t_eff
        where n̂ = (a × b) / |a × b|  (unit normal to the ab-plane)

    Parameters
    ----------
    lattice_matrix      : ndarray, shape (3, 3) — row vectors of the lattice in Å
    species             : list of str, element symbol per atom
    positions_cartesian : ndarray, shape (N, 3) — Cartesian coordinates in Å
    vac_idx            : int, axis index of vacuum direction (0, 1, or 2)

    Returns
    -------
    factor_2d : float, renormalization factor to convert 3D to effective 2D properties
    t_eff     : float, effective 2D layer thickness in Å (vdW-corrected)
    c_proj     : float, projection of the lattice vector along vac_idx onto the normal in Å
    z_range    : float, atomic span along the normal in Å (max - min of projected positions)
    projected  : ndarray, shape (N,), atomic positions projected onto the normal in Å
    """

    # Unit normal to the ab-plane
    in_plane = [i for i in range(3) if i != vac_idx]
    area_vector = np.cross(lattice_matrix[in_plane[0]], lattice_matrix[in_plane[1]])
    vector_n    = area_vector / np.linalg.norm(area_vector)

    # Projection of c onto the normal (scalar thickness of the periodic cell)
    c_proj = np.abs(lattice_matrix[vac_idx] @ vector_n)

    # Project all atomic positions onto the normal
    projected = positions_cartesian @ vector_n

    # Identify outermost atoms
    idx_top = np.argmax(projected)
    idx_bot = np.argmin(projected)
    z_range = projected[idx_top] - projected[idx_bot]

    # vdW radii; fall back to 2.00 Å if element not in table
    for element in dict.fromkeys((species[idx_top], species[idx_bot])):
        if element not in VDW_RADIUS:
            print(f"REMIND! No Alvarez vdW radius for {element}. Using 2.00 Angstrom.")
    r_top = VDW_RADIUS.get(species[idx_top], 2.00)
    r_bot = VDW_RADIUS.get(species[idx_bot], 2.00)

    t_eff     = z_range + r_top + r_bot
    factor_2d = c_proj / t_eff

    return factor_2d, t_eff, c_proj, z_range, projected


def get_vacuum_thickness(lattice_matrix, species, positions_cartesian, positions_direct, vac_idx):
    """
    Reduce the vacuum gap along vac_idx to a target thickness.

    Computes the effective 2D layer thickness (vdW-corrected) and offers
    it as the default new cell length along vac_idx. Rescales the lattice
    vector and atomic positions (already centered at 0.5 by shift_sheet)
    accordingly. The thickness must be larger than the atomic span; a value
    equal to or smaller than the span leaves no vacuum, so atoms would touch or
    overlap across the periodic boundary. Invalid values are asked for again.

    Parameters
    ----------
    lattice_matrix      : ndarray, shape (3, 3) — row vectors of the lattice in Å
    species             : list of str, element symbol per atom
    positions_cartesian : ndarray, shape (N, 3) — Cartesian coordinates in Å
    positions_direct    : ndarray, shape (N, 3) — fractional coordinates in [0, 1)
    vac_idx             : int, axis index of vacuum direction (0, 1, or 2)

    Returns
    -------
    lattice_matrix   : ndarray (3, 3), with lattice_matrix[vac_idx] rescaled
    positions_direct : ndarray (N, 3), rescaled along vac_idx, wrapped to [0,1)
    """
    _, t_eff, c_proj, z_range, _ = compute_2d_thickness(lattice_matrix, species, positions_cartesian, vac_idx)

    print(f"Effective 2D thickness: {t_eff:.6f} Angstrom")
    print(f"Atomic span (z_range):  {z_range:.6f} Angstrom")

    while True:
        choice = input("Use effective thickness as new cell thickness? (Y/N): ").strip().lower()
        if choice.startswith('y'):
            new_length = t_eff
            if new_length > z_range + 1e-4:
                break
            else:
                print(f"ERROR! Effective thickness ({new_length:.6f} Å) is not "
                      f"larger than the atomic span ({z_range:.6f} Å).")
                print("Please enter a custom value instead.")
                choice = 'n'  # fall through to manual entry below

        if choice.startswith('n'):
            print(f"REMIND! The cell thickness must be larger than the atomic span ({z_range:.6f} Å).")
            while True:
                try:
                    new_length = float(input("Enter target cell thickness in Angstrom: "))
                    if new_length > z_range + 1e-4:   # tolerance: span carries float error
                        break
                    else:
                        print(f"ERROR! Target thickness ({new_length:.6f} Å) must be "
                              f"larger than the atomic span ({z_range:.6f} Å). Try again.")
                except ValueError:
                    print("ERROR! Invalid input. Please enter a number.")
            break

        print("ERROR! Input must be Y or N!")

    scale_factor = new_length / c_proj

    new_lattice_matrix = lattice_matrix.copy()
    new_lattice_matrix[vac_idx] *= scale_factor

    new_positions_direct = positions_direct.copy()
    new_positions_direct[:, vac_idx] = 0.5 + (new_positions_direct[:, vac_idx] - 0.5) / scale_factor
    new_positions_direct %= 1.0

    return new_lattice_matrix, new_positions_direct


def get_ngrid(reciprocal_matrix, index):
    """
    Prompt the user for a q-point spacing and compute the q-point mesh.

    The mesh size along each reciprocal direction is computed as:
        n_i = round(|b_i| / (spacing * 2π))
    where |b_i| is the length of the i-th reciprocal lattice vector in
    units of 2π/Å and spacing is in units of 2π/Å.
    The vacuum direction (if any) is forced to 1.

    Parameters
    ----------
    reciprocal_matrix : ndarray (3, 3), reciprocal lattice vectors as rows
                        in units of 2π/Å
    index             : int or None, axis index of the vacuum direction,
                        or None for 3D

    Returns
    -------
    ngrid : list of int, q-point mesh size [n1, n2, n3]
    """
    while True:
        spacing = input("Enter q-point spacing in 2π/Å: ").strip()
        try:
            qspacing = float(spacing) * 2 * np.pi
            if qspacing > 0:
                ngrid = []
                for i in range(3):
                    if i == index:
                        ngrid.append(1)
                    else:
                        n = max(1, int(np.round(np.linalg.norm(reciprocal_matrix[i]) / qspacing)))
                        ngrid.append(n)
                return ngrid
            else:
                print("ERROR! Spacing must be positive.")
        except ValueError:
            print("ERROR! Invalid input. Please enter a number.")


def get_supercell_matrix():
    """
    Prompt the user for a supercell matrix used in the force constant calculation.

    Expects 3 positive integers corresponding to the supercell expansion
    along each lattice direction, matching the supercell used in VASP
    for the force constant calculation.

    Returns
    -------
    supercell_matrix : str, space-separated integers e.g. "4 4 4"
    """
    while True:
        supercell_matrix = input("Enter Supercell Matrix (3 elements): ")
        try:
            check_supercell = np.array(list(map(int, supercell_matrix.split())))
            if len(check_supercell) == 3 and all(val > 0 for val in check_supercell):
                return supercell_matrix
            else:
                print("ERROR! Input must be 3 components and positive integers!")
        except ValueError:
            print("ERROR! Invalid input. Please enter integer numbers separated by spaces.")


def get_phonon_flags():
    """
    Prompt the user for the phonon process order and generate the
    corresponding ShengBTE &flags namelist block.

    For 3-phonon: sets convergence=.true. and nthreads=-1 (use all threads).
    For 4-phonon: asks for CPU or GPU parallelization. CPU sets
    convergence=.true., GPU sets convergence=.false. (iterative solver
    not supported on GPU).

    Returns
    -------
    str : the closing portion of the &flags namelist block including &end
    """
    while True:
        n_phonon = input("Enter n phonon process: ")
        try:
            n_phonon = int(n_phonon)
            if n_phonon == 3:
                return """        convergence=.true.
        nthreads=-1
&end"""
            elif n_phonon == 4:
                while True:
                    device = input("Enter parallel devices (CPU/GPU): ").strip().upper()
                    if device.startswith('C'):
                        print("Your parallel devices use CPU.")
                        convergence = '.true.'
                        break
                    elif device.startswith('G'):
                        print("Your parallel devices use GPU.")
                        convergence = '.false.'
                        break
                    else:
                        print("ERROR! Input must be CPU or GPU!")
                return f"""        convergence={convergence}
        four_phonon=.true.
        four_phonon_iteration={convergence}
&end"""
            else:
                print("ERROR! Input must be 3 or 4!")
        except ValueError:
            print("ERROR! Invalid input. Please enter integer numbers.")


def write_CONTROL(filepath, lattice_matrix, species, positions_direct,
                  ngrid, supercell_matrix, phonon_flags):
    """
    Write the ShengBTE CONTROL file in Fortran namelist format.

    Constructs the &allocations, &crystal, &parameters, and &flags
    namelists and writes them to the specified file. The lattice factor
    lfactor is set to 0.1 to convert Angstrom to nanometers as required
    by ShengBTE. Elements are the unique species in first-appearance order;
    atom order is kept so types/positions match the force constant files.

    Parameters
    ----------
    filepath         : str, output file path
    lattice_matrix   : ndarray (3, 3), lattice vectors as rows in Angstrom
    species          : list of str, element symbol per atom
    positions_direct : ndarray (N, 3), fractional coordinates in [0, 1)
    ngrid            : list of int, q-point mesh [n1, n2, n3]
    supercell_matrix : str, space-separated supercell expansion integers
    phonon_flags     : str, closing &flags namelist content including &end
    """
    elements = list(dict.fromkeys(species))
    total_atoms = len(species)
    elements_str = " ".join([f'"{element}"' for element in elements])
    types = " ".join([str(elements.index(s) + 1) for s in species])

    control = "&allocations"
    control += f"""\n        nelements= {len(elements)},
        natoms= {total_atoms},
        ngrid(:)= {ngrid[0]} {ngrid[1]} {ngrid[2]}
&end
&crystal
        lfactor={.1:.16f},
"""

    for i, vec in enumerate(lattice_matrix, 1):
        control += f"        lattvec(:,{i})= {vec[0]:.16f}  {vec[1]:.16f}  {vec[2]:.16f},\n"

    control += f"""        elements= {elements_str}
        types= {types},
"""

    for i, position in enumerate(positions_direct, 1):
        comma = "," if i < total_atoms else ""
        control += f"        positions(:,{i})= {position[0]:.16f}  {position[1]:.16f}  {position[2]:.16f}{comma}\n"

    control += f"""        scell(:)= {supercell_matrix}
&end
&parameters
        T=300.
        scalebroad=1.0
&end
&flags
        nonanalytic=.false.
        isotopes=.true.
        autoisotopes=.true.
        nanowire=.false.
        onlyharmonic=.false.
"""
    control += phonon_flags

    with open(filepath, 'w') as o:
        o.write(control)


def main():
    """
    Parses arguments, reads the POSCAR, collects user inputs interactively, and writes the CONTROL file.
    """
    if '-h' in argv or '--help' in argv or len(argv) != 2:
        usage()

    poscar = read_POSCAR(argv[1])
    vac_idx = get_vacuum_index()

    if vac_idx is not None:
        shifted_positions_direct = shift_sheet(poscar["positions_direct"], vac_idx)
        shifted_positions_cartesian = direct_to_cartesian(poscar["lattice_matrix"], shifted_positions_direct)
        new_lattice_matrix, new_positions_direct = get_vacuum_thickness(poscar["lattice_matrix"], poscar["species"], shifted_positions_cartesian, shifted_positions_direct, vac_idx)
    else:
        new_lattice_matrix = poscar["lattice_matrix"]
        new_positions_direct = poscar["positions_direct"]

    reciprocal_matrix = 2. * np.pi * np.linalg.inv(new_lattice_matrix).T
    ngrid = get_ngrid(reciprocal_matrix, vac_idx)
    supercell_matrix = get_supercell_matrix()
    phonon_flags = get_phonon_flags()

    output_file = "CONTROL.initial"
    write_CONTROL(output_file, new_lattice_matrix, poscar["species"],
                  new_positions_direct, ngrid, supercell_matrix, phonon_flags)

    print(f"Written: {output_file}")


if __name__ == "__main__":
    main()
