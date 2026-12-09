#!/usr/bin/env python

from sys import argv, exit
import os
import readline
import numpy as np


def usage():
    """Print usage information and exit."""
    print("""
Usage: vaspAdsorb.py <substrate input> <adsorbent input> <output>

This script design to prepare position file for adsorption calculation
which has 2 main functions:
  1) adsorb on specific site
  2) adsorb around target atom
This script support VASP5 position file format (i.e. POSCAR).

This script was inspired by Aroon Ananchuensook
and developed by Thanasee Thanasarnsurapong.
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


def check_elements(elements):
    """Check for duplicate element symbols and prompt the user for a canonical order.

    If duplicate symbols are found (e.g. ['Mo', 'S', 'Mo']), the user is asked
    to specify the desired ordering of the unique species. An empty input accepts
    the default order (first-occurrence order).

    Parameters
    ----------
    elements : list[str] — element symbols as parsed from the POSCAR

    Returns
    -------
    list[str] or None
        The user-specified element order if duplicates were found, else None.
    """

    unique_elements = list(dict.fromkeys(elements))

    if len(elements) != len(unique_elements):
        print("\nFound duplicated elements in POSCAR!")
        print("Unique elements: [" + " ".join(unique_elements) + "]")
        while True:
            sort_elements = input("Enter the desired element order (separate by space): ").split()
            if len(sort_elements) == 0:
                print("WARNING! Empty input — using default unique element order.")
                return unique_elements.copy()
            if (len(sort_elements) == len(unique_elements) and
                    set(sort_elements) == set(unique_elements)):
                return sort_elements
            print("ERROR! The species do not match the unique elements. Try again.")
    else:
        return None


def mapping_elements(elements, atom_counts, positions_cartesian, positions_direct,
                     species, selective_dynamics, flags, sort_elements=None):
    """Re-order atoms so that each element block is contiguous and sorted canonically.

    Groups atomic positions by element symbol, resolves any duplicate element
    entries via check_elements(), and returns arrays sorted according to the
    specified (or user-supplied) element order. This is required because some
    POSCARs interleave atoms of the same species across multiple blocks.

    Parameters
    ----------
    elements            : list[str]            — element symbols from POSCAR
    atom_counts         : list[int]            — atoms per element block
    positions_cartesian : np.ndarray (N, 3)    — Cartesian coordinates in Å
    positions_direct    : np.ndarray (N, 3)    — fractional coordinates
    species             : list[str]            — per-atom element labels
    selective_dynamics  : bool                 — whether Selective Dynamics is used
    flags               : np.ndarray or None   — per-atom T/F flags
    sort_elements       : list[str] or None    — explicit element order (optional)

    Returns
    -------
    dict with keys:
        elements            : list[str]
        atom_counts         : list[int]
        positions_cartesian : np.ndarray (N, 3)
        positions_direct    : np.ndarray (N, 3)
        species             : list[str]
        flags               : np.ndarray or None
    """

    new_elements = elements.copy()
    new_atom_counts = atom_counts.copy()
    new_positions_cartesian = positions_cartesian.copy()
    new_positions_direct = positions_direct.copy()
    new_species = species.copy()
    new_flags = flags.copy() if selective_dynamics else None

    # Group positions and flags by element symbol
    elements_positions_cartesian = {}
    elements_positions_direct = {}
    elements_species = {}
    elements_flags = {} if selective_dynamics else None
    for idx in range(len(new_species)):
        element = new_species[idx]
        elements_positions_cartesian.setdefault(element, []).append(
            new_positions_cartesian[idx])
        elements_positions_direct.setdefault(element, []).append(
            new_positions_direct[idx])
        elements_species.setdefault(element, []).append(new_species[idx])
        if selective_dynamics and new_flags is not None:
            elements_flags.setdefault(element, []).append(new_flags[idx])

    # Resolve canonical element order (prompts user if duplicates exist)
    if sort_elements is None:
        sort_elements = check_elements(elements)
    if sort_elements is None:
        sort_elements = list(dict.fromkeys(elements))

    # Rebuild arrays in the resolved order
    if sort_elements is not None:
        sort_positions_cartesian = []
        sort_positions_direct = []
        sort_species = []
        sort_flags = [] if selective_dynamics else None
        sort_atom_counts = []
        for element in sort_elements:
            sort_positions_cartesian.extend(elements_positions_cartesian[element])
            sort_positions_direct.extend(elements_positions_direct[element])
            sort_species.extend(elements_species[element])
            if selective_dynamics:
                sort_flags.extend(elements_flags[element])
            sort_atom_counts.append(len(elements_positions_direct[element]))

        new_positions_cartesian = np.array(sort_positions_cartesian, dtype=float)
        new_positions_direct = np.array(sort_positions_direct, dtype=float)
        new_species = list(sort_species)
        if selective_dynamics:
            new_flags = np.array(sort_flags)
        new_atom_counts = sort_atom_counts
        new_elements = sort_elements

    return {"elements":            new_elements,
            "atom_counts":         new_atom_counts,
            "positions_cartesian": new_positions_cartesian,
            "positions_direct":    new_positions_direct,
            "species":             new_species,
            "flags":               new_flags if selective_dynamics else None}


def define_labels(elements, atom_counts):
    """Generate per-atom labels used as comments in the POSCAR position block.

    Labels take the form '<Symbol><index>' with the index zero-padded to the
    width of the largest atom count plus one (e.g. 'Mo01', 'S003').

    Parameters
    ----------
    elements    : list[str]  — element symbols in canonical order
    atom_counts : list[int]  — number of atoms per element

    Returns
    -------
    labels : list[str] — one label per atom in the same order as the position arrays
    """

    digits = len(str(max(atom_counts))) + 1
    labels = [f"{symbol}{str(counter).zfill(digits)}"
              for symbol, number in zip(elements, atom_counts)
              for counter in range(1, number + 1)]

    return labels


def write_POSCAR(filepath, lattice_matrix, elements, atom_counts, positions_cartesian,
                 positions_direct, selective_dynamics, flags, labels, direct=True):
    """Write a VASP5-format POSCAR file with Direct coordinates.

    The scale factor is always written as 1.0 because lattice vectors are
    already stored in absolute Å units. Atom labels are appended as inline
    comments after each position line for readability.

    Parameters
    ----------
    filepath            : str
    lattice_matrix      : np.ndarray (3, 3)  — lattice vectors in Å
    elements            : list[str]          — element symbols in canonical order
    atom_counts         : list[int]          — atoms per element
    positions_cartesian : np.ndarray (N, 3)  — Cartesian coordinates in Å
    positions_direct    : np.ndarray (N, 3)  — fractional coordinates
    selective_dynamics  : bool
    flags               : np.ndarray or None — per-atom T/F flags
    labels              : list[str]          — per-atom comment labels
    direct              : bool               — True for Direct, False for Cartesian
    """

    with open(filepath, 'w') as o:
        o.write("Generated by vaspAdsorb.py\n")
        o.write(f"   {1.0:.14f}\n")
        for lattice in lattice_matrix:
            o.write(f"   {lattice[0]:20.16f}  {lattice[1]:20.16f}  {lattice[2]:20.16f}\n")
        o.write("   " + "    ".join(elements) + " \n")
        o.write("     " + "    ".join(map(str, atom_counts)) + "\n")
        if selective_dynamics:
            o.write("Selective dynamics\n")
        o.write("Direct\n" if direct else "Cartesian\n")
        positions = positions_direct.copy() if direct else positions_cartesian.copy()
        for i, position in enumerate(positions):
            o.write(f"{position[0]:20.16f}{position[1]:20.16f}{position[2]:20.16f}")
            if selective_dynamics:
                o.write(f"   {flags[i, 0]:s}   {flags[i, 1]:s}   {flags[i, 2]:s}")
            o.write(f"   {labels[i]:>6s}\n")


def select_index(total_atoms, species, prompt=None, allow_all=True):
    """Prompt the user to select atoms by element symbol and/or atom index.

    Accepts free-format input mixing element symbols (e.g. 'C'), single indexes
    (e.g. '3'), ranges (e.g. '1-4'), and the keyword 'all'. Repeats the prompt
    on invalid or empty input. Duplicates are removed, keeping the input order.

    Parameters
    ----------
    total_atoms : int       — total number of atoms (used for bounds checking)
    species     : list[str] — per-atom element label (used for symbol selection)
    prompt      : str       — message printed before the input prompt
    allow_all   : bool      — whether the keyword 'all' is permitted (default True)

    Returns
    -------
    selected_atoms : list[int] — 0-based indexes of the chosen atoms
    """

    if prompt != None:
        print(prompt)
    else:
        print(f"""
Input element-symbol and/or atom-indexes to choose ({1:>3} to {total_atoms:>3})
(Free-format input, e.g., 1 3 1-4 C H all)""")
    while True:
        selected_atoms = []
        input_select = input().split()
        valid = True

        for select in input_select:
            if 'all' in select:
                if not allow_all:
                    print("ERROR! Cannot use 'all' in this session. TRY AGAIN!")
                    valid = False
                    break
                selected_atoms.extend(range(total_atoms))
                break
            if select.isnumeric() or '-' in select:
                try:
                    if '-' in select:
                        start, end = map(int, select.split('-'))
                        if start < end:
                            selected_atoms.extend(range(start - 1, end))
                        else:
                            selected_atoms.extend(range(end - 1, start))
                    else:
                        selected_atoms.append(int(select) - 1)
                except ValueError:
                    print(f"  ERROR! '{select}' is not a valid index or range. TRY AGAIN!")
                    valid = False
                    break
            else:
                if select not in species:
                    print(f"  ERROR! '{select}' is not a species in this structure. TRY AGAIN!")
                    valid = False
                    break
                if select not in _ELEMENT_SYMBOLS:
                    print(f"  ERROR! '{select}' is not a valid element name. TRY AGAIN!")
                    valid = False
                    break
                selected_atoms.extend([i for i, label in enumerate(species) if label == select])

        if not valid:
            continue

        selected_atoms = list(dict.fromkeys(selected_atoms))
        if len(selected_atoms) == 0:
            print("ERROR! No atoms selected! TRY AGAIN!")
        elif not all(0 <= idx < total_atoms for idx in selected_atoms):
            print("ERROR! Wrong input atom-indexes! TRY AGAIN!")
        else:
            break

    return selected_atoms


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


def input_direct(lattice_matrix):
    """Prompt the user for a position in fractional (a, b) coordinates and convert to Cartesian.

    The c component is fixed to 0.0. Input is validated to be a non-negative decimal number.

    Parameters
    ----------
    lattice_matrix : np.ndarray (3, 3) — lattice vectors in Å

    Returns
    -------
    np.ndarray (3,) — Cartesian coordinates in Å with z = 0
    """

    coords = np.zeros(3)
    for i, direction in enumerate(('a', 'b')):
        while True:
            try:
                coords[i] = float(input(f"Enter position in {direction} direction (direct): "))
                break
            except ValueError:
                print("ERROR! Wrong input! Try again")

    return direct_to_cartesian(lattice_matrix, coords)


def select_side():
    """Prompt the user to select which side of the substrate to place the adsorbent.

    Returns
    -------
    int : 1 for top (+z), -1 for bottom (-z)
    """

    print("""
Side of substrate to place adsorbent
1) Top side
2) Bottom side""")
    while True:
        option = input("Enter choice: ")
        if option == '1':
            return 1
        elif option == '2':
            return -1
        else:
            print("ERROR! Choose again")


def get_vdw_radius(element):
    """Look up the Alvarez van der Waals radius for an element.

    Parameters
    ----------
    element : str — element symbol

    Returns
    -------
    float — van der Waals radius in Angstrom, or 2.00 (with a REMIND) if not tabulated
    """
    if element not in VDW_RADIUS:
        print(f"REMIND! No Alvarez vdW radius for {element}. Using 2.00 Angstrom.")
    return VDW_RADIUS.get(element, 2.00)


def input_distance(prompt):
    """Prompt the user for a distance in Angstrom.

    Any finite number is accepted (e.g. '2.5', '-1', '3e0'). A negative value
    means the distance is defined automatically from vdW radii by the caller.
    Text that is not a number, 'nan' and 'inf' are rejected and the prompt is
    repeated.

    Parameters
    ----------
    prompt : str — message shown at the input prompt

    Returns
    -------
    float — the distance in Angstrom
    """

    while True:
        text = input(prompt).strip()
        try:
            value = float(text)
        except ValueError:
            print("ERROR! Distance must be a number. Try again.")
            continue
        if not np.isfinite(value):
            print("ERROR! Distance must be a finite number. Try again.")
            continue
        return value


def place_onsite(lattice_matrix_substrate, total_atoms_substrate, total_atoms_adsorbent, positions_substrate,
                 positions_adsorbent, species_substrate, species_adsorbent, selective_dynamics, flags_adsorbent):
    """Place one or more adsorbent copies on user-selected substrate sites.

    The user selects a side (top/bottom) per copy, a reference height method,
    an xy anchor point on the adsorbent, and a target site on the substrate.
    The adsorbent is translated so its anchor lands at the target site at the
    specified vertical distance on the chosen side.

    Parameters
    ----------
    lattice_matrix_substrate : np.ndarray (3, 3)
    total_atoms_substrate    : int
    total_atoms_adsorbent    : int
    positions_substrate      : np.ndarray (N, 3) — Cartesian coordinates in Å
    positions_adsorbent      : np.ndarray (M, 3) — Cartesian coordinates in Å
    species_substrate        : list[str]
    species_adsorbent        : list[str]
    selective_dynamics       : bool
    flags_adsorbent          : np.ndarray or None

    Returns
    -------
    dict with keys:
        positions_adsorbent : np.ndarray (M*N, 3)
        species_adsorbent   : list[str]
        flags_adsorbent     : np.ndarray or None
        number_adsorbent    : int
    """

    # Input number of adsorbents
    while True:
        try:
            number_adsorbent = int(input("Enter number of adsorbent: "))
            if number_adsorbent > 0:
                break
            print("ERROR! Number of adsorbent must be positive integer")
        except ValueError:
            print("ERROR! Invalid input! Please enter a number.")

    # Input vertical distance (negative = auto from vdW radii)
    delta = input_distance("Enter distance between substrate and adsorbent (Angstrom): ")
    auto_delta = (delta < 0.)

    new_positions_adsorbent = []
    new_species_adsorbent = []
    new_flags_adsorbent = [] if selective_dynamics else None

    for n in range(number_adsorbent):

        # Choose side for this copy
        side = select_side()
        side_label_sub = "highest" if side == 1 else "lowest"
        side_label_ads = "lowest"  if side == 1 else "highest"

        # Choose substrate z reference
        print(f"""
Method of reference height of substrate
1) {side_label_sub} atom in substrate
2) selected atom in substrate
3) average height from atoms in substrate""")
        # substrate_idx is the substrate atom whose vdW radius is used when the
        # distance is defined automatically.
        outermost_idx = np.argmax(positions_substrate[:, 2]) if side == 1 else np.argmin(positions_substrate[:, 2])
        while True:
            option_height = input("Enter choice: ")
            if option_height == '1':
                substrate_idx = outermost_idx
                z_substrate = positions_substrate[substrate_idx, 2]
                break
            elif option_height == '2':
                while True:
                    try:
                        select_substrate = int(input(f"Select atom in substrate ({1:>3} to {total_atoms_substrate:>3}): "))
                        if 0 <= select_substrate - 1 < total_atoms_substrate:
                            break
                        print("ERROR! WRONG No. of atom in substrate!")
                    except ValueError:
                        print("ERROR! Invalid input! Please enter a number.")
                substrate_idx = select_substrate - 1
                z_substrate = positions_substrate[substrate_idx, 2]
                break
            elif option_height == '3':
                substrate_idx = outermost_idx
                z_substrate = np.mean(positions_substrate[:, 2])
                if auto_delta:
                    print(f"REMIND! Auto distance uses the vdW radius of the {side_label_sub} atom "
                          f"({species_substrate[substrate_idx]}), measured from the average height.")
                break
            else:
                print("ERROR! Choose again")

        # Reference atom of adsorbent in z
        reference_adsorbent = np.zeros(3)
        reference_idx = np.argmin(positions_adsorbent[:, 2]) if side == 1 else np.argmax(positions_adsorbent[:, 2])
        ref_z = positions_adsorbent[reference_idx, 2]
        reference_adsorbent[2] = ref_z

        if auto_delta:
            delta = get_vdw_radius(species_substrate[substrate_idx]) + get_vdw_radius(species_adsorbent[reference_idx])
            print(f"Auto-defined distance for adsorbent {n+1:>2}: {delta:.3f} Angstrom "
                  f"({species_substrate[substrate_idx]}-{species_adsorbent[reference_idx]} vdW radii)")


        # Set distance in z component
        distance = np.zeros(3)
        distance[2] = z_substrate - ref_z + side * delta

        # Choose reference xy position of adsorbent
        if total_atoms_adsorbent == 1:
            reference_adsorbent[:2] = positions_adsorbent[0, :2]
        else:
            print(f"""
Choices of selecting the drop point of adsorbent
1) center of adsorbent
2) selected atom in adsorbent or {side_label_ads} atom in adsorbent""")
            while True:
                option_point = input("Enter choice: ")
                if option_point == '1':
                    reference_adsorbent[:2] = np.mean(positions_adsorbent, axis=0)[:2]
                    break
                elif option_point == '2':
                    ref_atoms = [i + 1 for i in range(total_atoms_adsorbent)
                                 if np.isclose(positions_adsorbent[i, 2], ref_z)]
                    if len(ref_atoms) == 1:
                        select_adsorbent = ref_atoms[0] - 1
                    else:
                        print(f"The {side_label_ads} atom in adsorbent : {ref_atoms}")
                        for j in range(total_atoms_adsorbent):
                            print(f"{species_adsorbent[j]} atom : {j + 1:>3}")
                        while True:
                            try:
                                select_adsorbent = int(input(f"Select atom in adsorbent (  1 to {total_atoms_adsorbent:>3}): "))
                                if 0 <= select_adsorbent - 1 < total_atoms_adsorbent:
                                    select_adsorbent -= 1
                                    break
                                print('ERROR! WRONG No. of atom in adsorbent!')
                            except ValueError:
                                print("ERROR! Invalid input! Please enter a number.")
                    reference_adsorbent[:2] = positions_adsorbent[select_adsorbent][:2]
                    break
                else:
                    print("ERROR! Choose again")

        # Choose target xy site on substrate
        print(f"""
Choices of positioning adsorbent for adsorbent {n+1:>2}
1) Choose atoms surround the positioning point
   If 1 atom means ontop that atom
   If 2 or more atoms mean on top of center point of these atoms
2) Custom position in Direct coordinate""")
        while True:
            option_position = input("Enter choice: ")
            if option_position == '1':
                prompt = (f"\nInput element-symbol and/or atom-indexes to choose "
                          f"({1:>3} to {total_atoms_substrate:>3})\n"
                          f"(Free-format input, e.g., 1 3 1-4 C H all)")
                selected_atoms = select_index(total_atoms_substrate, species_substrate, prompt)
                selected_positions_direct = cartesian_to_direct(lattice_matrix_substrate,
                                                                positions_substrate[selected_atoms])
                _, selected_positions_unwrapped = unwrap(selected_positions_direct)
                centroid_direct = np.mean(selected_positions_unwrapped, axis=0)
                target = direct_to_cartesian(lattice_matrix_substrate, centroid_direct)
                break
            elif option_position == '2':
                target = input_direct(lattice_matrix_substrate)
                break
            else:
                print("ERROR! Choose again")

        distance[:2] = target[:2] - reference_adsorbent[:2]
        new_positions_adsorbent.append(positions_adsorbent + distance)
        new_species_adsorbent.extend(species_adsorbent)
        if selective_dynamics:
            new_flags_adsorbent.append(flags_adsorbent)

    return {"positions_adsorbent": np.vstack(new_positions_adsorbent),
            "species_adsorbent":   new_species_adsorbent,
            "flags_adsorbent":     np.vstack(new_flags_adsorbent) if selective_dynamics else None,
            "number_adsorbent":    number_adsorbent}


def place_around(lattice_matrix_substrate, total_atoms_substrate, positions_substrate, positions_adsorbent,
                 species_substrate, species_adsorbent, selective_dynamics, flags_adsorbent):
    """Place adsorbent copies symmetrically around one or more chosen substrate atoms.

    The user enters the number of target atoms and one radial distance, then for
    each target chooses the atom, the number of copies, and the initial site. The
    copies of a target are distributed evenly at angle intervals of 2π/copies
    around it, starting from the initial site direction. The side (top/bottom) is detected
    from the target atom z relative to the substrate mean z; the user is prompted
    if the target lies within 0.01 Å of the mean. The adsorbent lowest atom (top)
    or highest atom (bottom) is aligned to the target atom z.

    Parameters
    ----------
    lattice_matrix_substrate : np.ndarray (3, 3)
    total_atoms_substrate    : int
    positions_substrate      : np.ndarray (N, 3) — Cartesian coordinates in Å
    positions_adsorbent      : np.ndarray (M, 3) — Cartesian coordinates in Å
    species_substrate        : list[str]
    species_adsorbent        : list[str]
    selective_dynamics       : bool
    flags_adsorbent          : np.ndarray or None

    Returns
    -------
    dict with keys:
        positions_adsorbent : np.ndarray (M*total, 3)
        species_adsorbent   : list[str]
        flags_adsorbent     : np.ndarray or None
        number_adsorbent    : int — total number of adsorbent copies placed
    """

    reference_adsorbent = np.mean(positions_adsorbent, axis=0)

    # Input number of target atoms
    while True:
        try:
            number_targets = int(input("Enter number of target atoms: "))
            if number_targets > 0:
                break
            print("ERROR! Number of target atoms must be positive integer")
        except ValueError:
            print("ERROR! Invalid input! Please enter a number.")

    # Input radial distance (shared by all targets; negative = auto from vdW radii)
    delta = input_distance("Enter radial distance from target atom (Angstrom): ")
    auto_delta = (delta < 0.)

    z_mean = np.mean(positions_substrate[:, 2])
    total_adsorbent = 0

    new_positions_adsorbent = []
    new_species_adsorbent = []
    new_flags_adsorbent = [] if selective_dynamics else None

    for t in range(number_targets):
        print(f"\nTarget atom {t+1:>2}")

        # Choose target atom
        while True:
            try:
                target_atom = int(input(f"Select target atom in substrate ({1:>3} to {total_atoms_substrate:>3}): ")) - 1
                if 0 <= target_atom < total_atoms_substrate:
                    break
                print("ERROR! WRONG No. of atom in substrate!")
            except ValueError:
                print("ERROR! Invalid input! Please enter a number.")
        target_center = positions_substrate[target_atom, :]

        # Input number of adsorbents around this target
        while True:
            try:
                number_adsorbent = int(input(f"Enter number of adsorbents around target {t+1:>2}: "))
                if number_adsorbent > 0:
                    break
                print("ERROR! Number of adsorbents must be positive integer")
            except ValueError:
                print("ERROR! Invalid input! Please enter a number.")
        angle_step = 2 * np.pi / number_adsorbent
        total_adsorbent += number_adsorbent

        # Detect side from substrate mean z; prompt if target lies in the mean plane
        if target_center[2] > z_mean + 1e-2:
            side = 1
        elif target_center[2] < z_mean - 1e-2:
            side = -1
        else:
            side = select_side()
        facing_idx = np.argmin(positions_adsorbent[:, 2]) if side == 1 else np.argmax(positions_adsorbent[:, 2])
        reference_adsorbent[2] = positions_adsorbent[facing_idx, 2]

        # Choose initial adsorption site direction
        print(f"""
Choices of define initial adsorption site of target {t+1:>2}
1) Choose atoms surround the positioning point
   If 1 atom means ontop that atom
   If 2 or more atoms mean on top of center point of these atoms
2) Custom position in Direct coordinate""")
        while True:
            option_site = input("Enter choice: ")
            if option_site == '1':
                prompt = (f"\nInput element-symbol and/or atom-indexes to choose "
                          f"({1:>3} to {total_atoms_substrate:>3})\n"
                          f"(Free-format input, e.g., 1 3 1-4 C H all)")
                selected_atoms = select_index(total_atoms_substrate, species_substrate, prompt)
                selected_positions_direct = cartesian_to_direct(lattice_matrix_substrate,
                                                                positions_substrate[selected_atoms])
                _, selected_positions_unwrapped = unwrap(selected_positions_direct)
                centroid_direct = np.mean(selected_positions_unwrapped, axis=0)
                target_initial = direct_to_cartesian(lattice_matrix_substrate, centroid_direct)
                break
            elif option_site == '2':
                target_initial = input_direct(lattice_matrix_substrate)
                break
            else:
                print("ERROR! Choose again")

        # Compute initial displacement direction, by minimum image across the a/b edges
        xy_distance = target_initial[:2] - target_center[:2]
        inplane = lattice_matrix_substrate[:2, :2]
        xy_direct = xy_distance @ np.linalg.inv(inplane)
        xy_direct -= np.round(xy_direct)
        xy_distance = xy_direct @ inplane
        norm = np.linalg.norm(xy_distance)
        if norm == 0:
            print("ERROR! Initial site cannot be the same as the target atom.")
            exit(1)
        xy_unit = xy_distance / norm

        if auto_delta:
            delta = get_vdw_radius(species_substrate[target_atom]) + get_vdw_radius(species_adsorbent[facing_idx])
            print(f"Auto-defined radial distance for target {t+1:>2}: {delta:.3f} Angstrom "
                  f"({species_substrate[target_atom]}-{species_adsorbent[facing_idx]} vdW radii)")

        distance = np.zeros(3)
        distance[:2] = delta * xy_unit

        for i in range(number_adsorbent):
            rotate_matrix = rotation_matrix(i, angle_step)

            displacement = rotate_matrix @ distance
            new_site = target_center + displacement

            rotate_position_adsorbent = ((positions_adsorbent - reference_adsorbent)
                                         @ rotate_matrix.T + reference_adsorbent)
            translate = new_site - reference_adsorbent

            new_positions_adsorbent.append(rotate_position_adsorbent + translate)
            new_species_adsorbent.extend(species_adsorbent)
            if selective_dynamics:
                new_flags_adsorbent.append(flags_adsorbent)

    return {"positions_adsorbent": np.vstack(new_positions_adsorbent),
            "species_adsorbent":   new_species_adsorbent,
            "flags_adsorbent":     np.vstack(new_flags_adsorbent) if selective_dynamics else None,
            "number_adsorbent":    total_adsorbent}


def rotation_matrix(i, angle_step):
    """Construct a rotation matrix for rotation about the z-axis.

    Uses the Rodrigues rotation formula:
        R = cos θ · I + sin θ · (u×) + (1 − cos θ) · u⊗u
    where u = [0, 0, 1] and θ = i × angle_step.

    Parameters
    ----------
    i          : int   — copy index (0-based)
    angle_step : float — angular increment in radians (2π / number_adsorbent)

    Returns
    -------
    rotate : np.ndarray (3, 3) — rotation matrix
    """

    degree = i * angle_step

    # define trigonometry functions
    sin = np.sin(degree)
    cos = np.cos(degree)
    u = np.array([0., 0., 1.]) # unit vector along z-axis

    # Matrix of rotation
    rotate = cos * np.eye(3) + sin * np.cross(np.eye(3), u) + (1 - cos) * np.outer(u, u)

    return rotate


def select_direction():
    """Prompt the user to select which directions to fix in Selective Dynamics.

    The output POSCAR is written in Direct coordinates, so index 1/2/3 sets the
    flag of the a/b/c lattice direction. Accepts free-format input: single
    indexes (e.g. '1'), ranges (e.g. '1-3' or '3-1'), and the keyword 'all'.
    Any invalid token rejects the whole line and the prompt is repeated, so a
    partly valid line (e.g. '1 x') is never accepted as just '1'. Duplicates
    are removed.

    Returns
    -------
    fix_coordinates : list[int] — 0-based flag column indexes (subset of [0, 1, 2])
    """

    print("""
Input the lattice direction index to fix (1 to 3):
1) a direction
2) b direction
3) c direction
(Free-format input, e.g., 1 3 1-3 all)""")
    while True:
        fix_coordinates = []
        valid = True

        for coordinate in input().split():
            if coordinate.lower() == 'all':
                fix_coordinates.extend([0, 1, 2])
            elif '-' in coordinate:
                try:
                    start, end = map(int, coordinate.split('-'))
                except ValueError:
                    print(f"ERROR! '{coordinate}' is not a valid range. Try again.")
                    valid = False
                    break
                low, high = min(start, end), max(start, end)
                fix_coordinates.extend(range(low - 1, high))
            elif coordinate.isdecimal():
                fix_coordinates.append(int(coordinate) - 1)
            else:
                print(f"ERROR! '{coordinate}' is not a direction index. Try again.")
                valid = False
                break

        if not valid:
            continue
        fix_coordinates = list(dict.fromkeys(fix_coordinates))
        if fix_coordinates and all(0 <= idx < 3 for idx in fix_coordinates):
            return fix_coordinates
        print("ERROR! Directions must be between 1 and 3. Try again.")


def main():
    """
    Parse arguments, read substrate and adsorbent POSCARs, select placement method,
    assemble combined structure, handle Selective Dynamics, write output POSCAR,
    and display summary table.
    """

    if '-h' in argv or '--help' in argv or len(argv) != 4:
        usage()

    substrate = read_POSCAR(argv[1])
    adsorbent = read_POSCAR(argv[2])

    # Rebuild the substrate and adsorbent as one piece each, in case either crosses
    # its cell boundary (so "highest/lowest atom" and the molecule shape are correct).
    # Use @ lattice_matrix, not direct_to_cartesian(), which would wrap them again.
    _, substrate_direct = unwrap(substrate["positions_direct"])
    substrate["positions_cartesian"] = substrate_direct @ substrate["lattice_matrix"]
    _, adsorbent_direct = unwrap(adsorbent["positions_direct"])
    adsorbent["positions_cartesian"] = adsorbent_direct @ adsorbent["lattice_matrix"]

    # Resolve Selective Dynamics flags
    selective_dynamics_substrate = substrate["selective_dynamics"]
    selective_dynamics_adsorbent = adsorbent["selective_dynamics"]
    selective_dynamics = selective_dynamics_substrate or selective_dynamics_adsorbent
    flags_substrate = substrate["flags"]
    flags_adsorbent = adsorbent["flags"]
    if selective_dynamics:
        if selective_dynamics_substrate and not selective_dynamics_adsorbent:
            flags_adsorbent = np.full((adsorbent["total_atoms"], 3), 'T')
        elif selective_dynamics_adsorbent and not selective_dynamics_substrate:
            flags_substrate = np.full((substrate["total_atoms"], 3), 'T')

    # Choose placement method
    print("""
Method of positioning adsorbent
1) On site
2) Around target atom""")
    while True:
        option = input("Enter choice: ")
        if option == '1':
            place = place_onsite(substrate["lattice_matrix"], substrate["total_atoms"], adsorbent["total_atoms"],
                                 substrate["positions_cartesian"], adsorbent["positions_cartesian"], substrate["species"],
                                 adsorbent["species"], selective_dynamics, flags_adsorbent)
            break
        elif option == '2':
            place = place_around(substrate["lattice_matrix"], substrate["total_atoms"], substrate["positions_cartesian"],
                                 adsorbent["positions_cartesian"], substrate["species"], adsorbent["species"],
                                 selective_dynamics, flags_adsorbent)
            break
        else:
            print("ERROR! Wrong choice")

    # Assemble combined structure
    number_adsorbent = place["number_adsorbent"]
    new_positions_cartesian = np.vstack((substrate["positions_cartesian"], place["positions_adsorbent"]))
    new_species = substrate["species"] + place["species_adsorbent"]
    new_total_atoms_adsorbent = adsorbent["total_atoms"] * number_adsorbent
    new_atom_counts_adsorbent = [count * number_adsorbent for count in adsorbent["atom_counts"]]
    total_atoms = substrate["total_atoms"] + new_total_atoms_adsorbent
    atom_counts = substrate["atom_counts"] + new_atom_counts_adsorbent
    elements = substrate["elements"] + adsorbent["elements"]

    # Resolve Selective Dynamics flags for combined structure
    if selective_dynamics:
        new_flags = np.vstack((flags_substrate, place["flags_adsorbent"]))
    else:
        # Prompt user for optional selective dynamics
        while True:
            selective = input("Want to selective dynamic? (Y/N): ").strip().upper()
            if selective.startswith('Y'):
                selective_dynamics = True
                new_flags = np.full((total_atoms, 3), 'T')
                fix_prompt = (f"\nInput element-symbol and/or atom-indexes to choose "
                              f"(  1 to {total_atoms:>3})\n"
                              f"(Free-format input, e.g., 1 3 1-4 C H all)")
                species = substrate["species"] + adsorbent["species"] * number_adsorbent
                fixed_atoms = select_index(total_atoms, species, fix_prompt)
                fix_coordinates = select_direction()
                for atom in fixed_atoms:
                    for direction in fix_coordinates:
                        new_flags[atom][direction] = 'F'
                break
            elif selective.startswith('N'):
                new_flags = None
                break
            else:
                print("ERROR! Wrong input selective dynamic mode")

    # Convert to direct and map elements
    new_positions_direct = cartesian_to_direct(substrate["lattice_matrix"], new_positions_cartesian)
    mapping = mapping_elements(elements, atom_counts, new_positions_cartesian, new_positions_direct,
                               new_species, selective_dynamics, new_flags)
    labels = define_labels(mapping["elements"], mapping["atom_counts"])
    write_POSCAR(argv[3], substrate["lattice_matrix"], mapping["elements"], mapping["atom_counts"],
                 mapping["positions_cartesian"], mapping["positions_direct"], selective_dynamics,
                 mapping["flags"], labels)

    # Summary
    print(f"\nAdsorption structure written to: {argv[3]}")
    print("-" * 49)
    print("  Element  |  Substrate  |  Adsorbent  |  Total")
    print("-" * 49)
    for element, count in zip(mapping["elements"], mapping["atom_counts"]):
        n_sub = sum(1 for s in substrate["species"] if s == element)
        n_ads = count - n_sub
        print(f"  {element:<9}|  {n_sub:<11}|  {n_ads:<11}|  {count}")
    print("-" * 49)
    print(f"  Total    |  {substrate['total_atoms']:<11}|  {new_total_atoms_adsorbent:<11}|  {total_atoms}")
    print("-" * 49 + "\n")


if __name__ == "__main__":
    main()
