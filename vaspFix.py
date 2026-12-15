#!/usr/bin/env python

from sys import argv, exit
import os
import readline
import numpy as np


def usage():
    """Print usage information and exit."""
    print("""
Usage: vaspFix.py <input> <output>

This script support VASP5 Structure file format (i.e. POSCAR)
for fix atom in Structure file.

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

    return {"elements":           new_elements,
            "atom_counts":        new_atom_counts,
            "positions_cartesian": new_positions_cartesian,
            "positions_direct":   new_positions_direct,
            "species":            new_species,
            "flags":              new_flags if selective_dynamics else None}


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
    filepath           : str
    lattice_matrix     : np.ndarray (3, 3)  — lattice vectors in Å
    elements           : list[str]          — element symbols in canonical order
    atom_counts        : list[int]          — atoms per element
    positions_cartesian: np.ndarray (N, 3)  — Cartesian coordinates in Å
    positions_direct   : np.ndarray (N, 3)  — fractional coordinates
    selective_dynamics : bool
    flags              : np.ndarray or None  — per-atom T/F flags
    labels             : list[str]          — per-atom comment labels
    direct             : bool               — True for Direct coordinates, False for Cartesian
    """

    with open(filepath, 'w') as o:
        o.write("Generated by vaspFix.py\n")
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


def minimum_image_distances(diff_cartesian, lattice_matrix):
    """Return the exact minimum-image length of each displacement vector.

    Each vector is first wrapped to fractional components in [-0.5, 0.5).
    For a strongly skewed cell the nearest image can still lie more than one
    cell away, so all images within the range that can possibly be shorter
    are checked: an image k gives a shorter vector only if
    |f_i + k_i| <= |d| |b_i| for every axis, where b_i are the reciprocal
    vectors (without 2 pi), so |k_i| <= ceil(|d|max |b_i| + 0.5). For normal
    cells this is the usual 27-image search.

    Parameters
    ----------
    diff_cartesian : np.ndarray, shape (M, 3) — displacement vectors in Å
    lattice_matrix : np.ndarray, shape (3, 3) — row vectors of the lattice in Å

    Returns
    -------
    np.ndarray, shape (M,) — minimum-image distances in Å
    """

    inverse = np.linalg.inv(lattice_matrix)
    diff_direct = diff_cartesian @ inverse
    diff_direct -= np.round(diff_direct)
    diff_wrapped = diff_direct @ lattice_matrix
    if len(diff_wrapped) == 0:
        return np.zeros(0)

    radius = np.max(np.linalg.norm(diff_wrapped, axis=1))
    reciprocal_lengths = np.linalg.norm(inverse, axis=0)   # |b_i|, columns of L^-1
    n_max = np.ceil(radius * reciprocal_lengths + 0.5).astype(int)
    klm = np.array([[k, l, m] for k in range(-n_max[0], n_max[0] + 1)
                              for l in range(-n_max[1], n_max[1] + 1)
                              for m in range(-n_max[2], n_max[2] + 1)])
    image_offsets = klm @ lattice_matrix

    images = diff_wrapped[:, np.newaxis, :] + image_offsets[np.newaxis, :, :]
    return np.linalg.norm(images, axis=2).min(axis=1)


def refix(total_atoms, selective_dynamics, flags):
    """Initialise Selective Dynamics flags and ask how to proceed when they already exist.

    If Selective Dynamics is not present in the input, all flags are set to
    'T T T' (fully free) and the script proceeds normally to the fix-mode prompt.
    If Selective Dynamics is already present, the user chooses one of three actions:
      Y — reset every flag to T T T, then re-apply fixes from scratch
      A — keep existing flags and layer additional fixes on top
      N — keep existing flags unchanged and skip straight to output

    Parameters
    ----------
    total_atoms        : int                       — total number of atoms
    selective_dynamics : bool                      — whether input has Selective Dynamics
    flags              : np.ndarray (N, 3) or None — existing T/F flags, or None

    Returns
    -------
    flags : np.ndarray (N, 3) — initialised or updated flags array
    skip  : bool              — True if the user chose N (bypass fix-mode selection)
    """

    # Ensure selective dynamics flags are initialized
    skip = False
    if not selective_dynamics:
        flags = np.full((total_atoms, 3), 'T')
    else:
        while True:
            print("""
Selective Dynamics already present in input
  Y) Reset all flags to T T T, then re-apply fixes
  A) Keep existing flags and add more fixes on top
  N) Keep existing flags as-is and skip to output""")
            option_refix = input("Choice (Y/A/N): ").strip().upper()
            if option_refix == 'Y':
                flags = np.full((total_atoms, 3), 'T')
                break
            elif option_refix == 'A':
                break  # keep flags, proceed to fix mode selection
            elif option_refix == 'N':
                skip = True  # skip selection, jump straight to output
                break
            else:
                print("ERROR! Enter Y, A, or N.")
    return flags, skip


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


def select_radius(lattice_matrix, total_atoms, positions_cartesian, species):
    """Select atoms that lie outside a cutoff radius from a reference point.

    The reference point is the centroid of a user-specified set of atoms,
    unwrapped across periodic boundaries with unwrap() before averaging, so
    any group smaller than the cell stays intact. Distances use the exact
    minimum-image convention (minimum_image_distances()), so atoms near cell
    boundaries are handled in any cell, including strongly skewed ones.

    Parameters
    ----------
    lattice_matrix      : np.ndarray (3, 3) — lattice vectors in Å (used for PBC)
    total_atoms         : int               — total number of atoms
    positions_cartesian : np.ndarray (N, 3) — Cartesian coordinates in Å
    species             : list[str]         — per-atom element label

    Returns
    -------
    selected_atoms : list[int] — 0-based indexes of atoms outside the cutoff radius
    """

    targets = select_index(total_atoms, species, f"""
Choose reference point
Input element-symbol and/or atom-indexes to choose ({1:>3} to {total_atoms:>3})
(Free-format input, e.g., 1 3 1-4 C H all)""")

    # Unwrap the selected atoms into one piece before averaging
    targets_direct = cartesian_to_direct(lattice_matrix, positions_cartesian[targets])
    _, unwrapped = unwrap(targets_direct)
    reference_point = direct_to_cartesian(lattice_matrix, np.mean(unwrapped, axis=0))

    while True:
        try:
            input_radius = float(input("Input cutoff radius in Angstrom (select atoms outside cutoff radius): "))
        except ValueError:
            print("ERROR! Input cutoff radius must be a positive number.")
            continue
        if input_radius > 0:
            break
        print("ERROR! Input cutoff radius must be a positive number.")

    min_distances = minimum_image_distances(positions_cartesian - reference_point, lattice_matrix)
    selected_atoms = [index for index, distance in enumerate(min_distances) if distance > input_radius]

    return selected_atoms


def select_file(total_atoms, labels):
    """Read Selective Dynamics flags from a FIXED_ATOMS_LIST file.

    Tries the default filename 'FIXED_ATOMS_LIST' in the current directory
    first. On failure, atom-count mismatch, or label mismatch, the user is
    prompted for the correct path and the check is retried. The file lists
    atoms in output (element-grouped) order, the same order used by the
    prompts and the output POSCAR.

    Parameters
    ----------
    total_atoms : int       — expected number of atoms (used to validate the file)
    labels      : list[str] — per-atom labels in output order (used to validate the file)

    Returns
    -------
    flags : np.ndarray (N, 3) — T/F flag strings in output order
    """

    select_file = 'FIXED_ATOMS_LIST'
    while True:
        try:
            with open(select_file, 'r') as s:
                file_lines = s.readlines()
        except FileNotFoundError:
            select_file = input("Enter your FIXED_ATOMS_LIST path: ")
            continue

        rows = [line.split() for line in file_lines[3:] if line.strip()]
        if len(rows) != total_atoms:
            print("ERROR! The numbers of atom in FIXED_ATOMS_LIST and POSCAR files not match!")
        elif [row[1] for row in rows] != labels:
            print("ERROR! The atom labels in FIXED_ATOMS_LIST and POSCAR files not match!")
        else:
            return np.array([row[2:5] for row in rows])
        select_file = input("Enter your FIXED_ATOMS_LIST path: ")


def select_direction(is_direct=True):
    """Prompt the user to choose which directions to fix.

    The prompt labels follow the input POSCAR: lattice directions (a, b, c)
    for Direct input, Cartesian directions (x, y, z) for Cartesian input.
    Either way, index 1/2/3 sets the 1st/2nd/3rd Selective Dynamics flag.
    Accepts free-format input: single indexes (e.g. '1'), ranges (e.g. '1-3'
    or '3-1'), and the keyword 'all'. Any invalid token rejects the whole
    line and the prompt is repeated, so a partly valid line (e.g. '1 x') is
    never accepted as just '1'. Duplicates are removed.

    Parameters
    ----------
    is_direct : bool — whether the input POSCAR uses Direct coordinates

    Returns
    -------
    fix_coordinates : list[int] — 0-based flag column indexes (0, 1, 2)
    """
    if is_direct:
        print("""
Input the lattice direction index to fix (1 to 3):
1) a direction
2) b direction
3) c direction
(Free-format input, e.g., 1 3 1-3 all)""")
    else:
        print("""
Input the Cartesian direction index to fix (1 to 3):
1) x direction
2) y direction
3) z direction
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


def fix_mode(lattice_matrix, total_atoms, positions_cartesian, species, flags, labels, is_direct=True):
    """Prompt the user to choose a fixing method and return the updated flags array.

    Three selection methods are available:
      1 — by atom index or element symbol  (calls select_index)
      2 — by cutoff radius from a centroid (calls select_radius)
      3 — read flags directly from file    (calls select_file, returns immediately)

    For modes 1 and 2, the user is also asked which directions to fix
    via select_direction(), and the chosen atoms are set to 'F' accordingly.
    All arrays are in output (element-grouped) order, so typed indexes match
    the labels in the output POSCAR and FIXED_ATOMS_LIST.

    Parameters
    ----------
    lattice_matrix      : np.ndarray (3, 3) — lattice vectors in Å
    total_atoms         : int               — total number of atoms
    positions_cartesian : np.ndarray (N, 3) — Cartesian coordinates in Å
    species             : list[str]         — per-atom element label
    flags               : np.ndarray (N, 3) — current T/F flags to be modified
    labels              : list[str]         — per-atom labels (mode 3 check)
    is_direct           : bool              — whether the input POSCAR uses Direct coordinates (prompt labels)

    Returns
    -------
    flags : np.ndarray (N, 3) — updated flags with selected atoms/directions set to 'F'
    """
    print("""
Choices of fixing atoms method
1) Atomic Indexes/Labels
2) Cutoff Radius From Reference Point
3) Read From FIXED_ATOMS_LIST File""")

    while True:
        fix_mode = input("Enter choice: ")

        if fix_mode == '1':
            selected_atoms = select_index(total_atoms, species)
            break
        elif fix_mode == '2':
            selected_atoms = select_radius(lattice_matrix, total_atoms, positions_cartesian, species)
            break
        elif fix_mode == '3':
            flags = select_file(total_atoms, labels)
            return flags
        else:
            print("ERROR! Must choose fixing atoms method")

    fix_coordinates = select_direction(is_direct)

    for atom in selected_atoms:
        for direction in fix_coordinates:
            flags[atom][direction] = 'F'

    return flags


def write_selected(flags, labels, is_direct=True):
    """Write the FIXED_ATOMS_LIST file summarising the current fix status.

    The file lists every atom's 1-based index, label, and its three
    Selective Dynamics flags, in output POSCAR order. The column header
    follows the input POSCAR: a b c for Direct input, x y z for Cartesian
    input (the same labels as the direction prompt). It can be used as
    input to Mode 3 of fix_mode() in a future run; the header is skipped
    when it is read back, so either label set is accepted.

    Parameters
    ----------
    flags     : np.ndarray (N, 3) — T/F flag strings per atom
    labels    : list[str]         — per-atom labels (e.g. 'Mo01', 'S003')
    is_direct : bool              — whether the input POSCAR uses Direct coordinates (header labels)
    """
    axes = "a  b  c" if is_direct else "x  y  z"
    select_file = "FIXED_ATOMS_LIST"
    with open(select_file, 'w') as o:
        o.write("#                Fix Status\n")
        o.write(f"#Index   LABEL   {axes}\n")
        o.write("#--------------------------\n")
        for i in range(len(flags)):
            o.write(f"{i + 1:5}   {labels[i]}    {flags[i, 0]}  {flags[i, 1]}  {flags[i, 2]}\n")


def main():
    """Parse arguments, fix selected atoms, and write outputs."""

    if '-h' in argv or '--help' in argv or len(argv) != 3:
        usage()

    poscar = read_POSCAR(argv[1])

    # Resolve the output element order first; repeated element blocks are regrouped,
    # and every prompt, label and FIXED_ATOMS_LIST index follows this output order.
    sort_elements = check_elements(poscar["elements"])
    elements = sort_elements if sort_elements is not None else poscar["elements"]
    order = [i for element in elements
             for i, symbol in enumerate(poscar["species"]) if symbol == element]
    species = [poscar["species"][i] for i in order]
    atom_counts = [species.count(element) for element in elements]
    positions_cartesian = poscar["positions_cartesian"][order]
    positions_direct = poscar["positions_direct"][order]
    labels = define_labels(elements, atom_counts)

    flags, skip = refix(poscar["total_atoms"], poscar["selective_dynamics"], poscar["flags"])
    if poscar["selective_dynamics"]:
        flags = flags[order]       # existing flags are in input order; a reset is all T anyway
    if not skip:
        flags = fix_mode(poscar["lattice_matrix"], poscar["total_atoms"], positions_cartesian,
                         species, flags, labels, poscar["is_direct"])
    mapping = mapping_elements(elements, atom_counts, positions_cartesian, positions_direct,
                               species, True, flags, elements)
    write_POSCAR(argv[2], poscar["lattice_matrix"], mapping["elements"], mapping["atom_counts"],
                 mapping["positions_cartesian"], mapping["positions_direct"], True,
                 mapping["flags"], labels)
    write_selected(mapping["flags"], labels, poscar["is_direct"])


if __name__ == "__main__":
    main()
