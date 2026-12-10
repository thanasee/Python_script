#!/usr/bin/env python

from sys import argv, exit
from fractions import Fraction
import os
import readline
import numpy as np
import spglib


def usage():
    """Print usage information and exit."""
    print("""
Usage: vaspUnitcell.py <input> <output>

This script toggles the unit cell of a structure:
a primitive cell is written as the conventional cell (rectangular or square
for 2D and hexagonal lattices), and a conventional cell or supercell is written
as the spglib standard primitive cell. The output is a VASP5 POSCAR with a
along x and b in the xy plane, keeping the input atomic positions.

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


def exact_transform(lattice_matrix, target_lattice, ratio):
    """Express a target lattice as M @ lattice_matrix with M snapped to exact fractions.

    A target vector parallel to an input vector is put back in that slot
    (keeps the vacuum axis of a 2D cell), and the cell is kept right-handed.

    Parameters
    ----------
    lattice_matrix : np.ndarray (3, 3) — input lattice vectors in Å (rows)
    target_lattice : np.ndarray (3, 3) — target lattice vectors in the input frame (rows)
    ratio          : float             — expected |det M| (target atoms / input atoms)

    Returns
    -------
    transform : np.ndarray (3, 3) — M, target = M @ lattice_matrix
    """

    raw_transform = target_lattice @ np.linalg.inv(lattice_matrix)
    transform = np.array([[float(Fraction(x).limit_denominator(12)) for x in row]
                          for row in raw_transform])
    if (np.abs(transform - raw_transform).max() > 1e-3 or
            not np.isclose(abs(np.linalg.det(transform)), ratio)):
        print("ERROR! Cannot build an exact transformation to the unit cell. "
              "Check SYMPREC or the input structure.")
        exit(1)

    # Put target vectors parallel to an input vector back in the same slot
    order, fixed = [None] * 3, []
    for i, row in enumerate(transform):
        k = np.flatnonzero(row)
        if len(k) == 1 and abs(row[k[0]]) == 1 and order[k[0]] is None:
            order[k[0]] = i
            fixed.append(k[0])
            transform[i] *= row[k[0]]
    rest = [i for i in range(3) if i not in order]
    for slot in range(3):
        if order[slot] is None:
            order[slot] = rest.pop(0)
    transform = transform[order]

    # Keep a right-handed cell
    if np.linalg.det(transform @ lattice_matrix) < 0:
        free = [slot for slot in range(3) if slot not in fixed]
        if len(free) >= 2:
            transform[[free[0], free[1]]] = transform[[free[1], free[0]]]
        else:
            transform *= -1

    return transform


def find_unitcell(lattice_matrix, positions_direct, species, symprec=1e-5):
    """Find the exact transformations to the primitive and conventional cells.

    The primitive cell is the spglib standard primitive cell. The conventional
    cell is the spglib standard conventional cell, except for hexagonal and
    trigonal lattices, whose hexagonal cell is made rectangular (a, a + 2b, c).
    Both are rotated back to the input frame and passed to exact_transform().
    The input metric tensor G = L @ L.T is symmetrized over the point group
    (operations of the standard setting from the spglib database, written in
    the input basis), which removes a small lattice distortion of the input.

    Parameters
    ----------
    lattice_matrix   : np.ndarray (3, 3) — input lattice vectors in Å (rows)
    positions_direct : np.ndarray (N, 3) — input fractional coordinates
    species          : list[str]         — per-atom element symbols
    symprec          : float             — spglib symmetry tolerance in Å

    Returns
    -------
    dict with keys:
        primitive     : np.ndarray (3, 3) — M, primitive = M @ lattice_matrix
        conventional  : np.ndarray (3, 3) — M, conventional = M @ lattice_matrix
        metric        : np.ndarray (3, 3) — symmetrized metric tensor of the input lattice (Å^2)
        mapping       : np.ndarray (N,)   — primitive-atom index of each input atom
        international : str               — space-group symbol
        number        : int               — space-group number
    """

    numbers = [_ELEMENT_SYMBOLS.index(s) + 1 for s in species]
    cell = (lattice_matrix, positions_direct, numbers)
    dataset = spglib.get_symmetry_dataset(cell, symprec=symprec)
    primitive = spglib.standardize_cell(cell, to_primitive=True, no_idealize=False, symprec=symprec)
    if dataset is None or primitive is None:
        print(f"ERROR! spglib could not find the symmetry (SYMPREC = {symprec}).")
        exit(1)
    get = lambda key: getattr(dataset, key) if hasattr(dataset, key) else dataset[key]

    # Standard cells (rotated, idealized) -> input frame; hexagonal -> rectangular
    rotation = get("std_rotation_matrix")
    conventional_lattice = np.array(get("std_lattice"))

    # Symmetrized metric: point operations W of the standard setting, written in the
    # input basis as S^T W S^-T with standard = S @ lattice_matrix (S exact fractions)
    standard = np.array([[float(Fraction(x).limit_denominator(12)) for x in row]
                         for row in conventional_lattice @ rotation @ np.linalg.inv(lattice_matrix)])
    operations = np.unique(spglib.get_symmetry_from_database(get("hall_number"))["rotations"], axis=0)
    metric = lattice_matrix @ lattice_matrix.T
    metric = sum(w.T @ metric @ w for w in
                 (standard.T @ op @ np.linalg.inv(standard.T) for op in operations)) / len(operations)
    n_conventional = len(get("std_types"))
    if 143 <= get("number") <= 194:
        conventional_lattice = np.array([[1, 0, 0], [1, 2, 0], [0, 0, 1]]) @ conventional_lattice
        n_conventional *= 2

    return {"primitive":     exact_transform(lattice_matrix, primitive[0] @ rotation,
                                             len(primitive[2]) / len(species)),
            "conventional":  exact_transform(lattice_matrix, conventional_lattice @ rotation,
                                             n_conventional / len(species)),
            "metric":        metric,
            "mapping":       np.array(get("mapping_to_primitive")),
            "international": get("international"),
            "number":        get("number")}


def build_lattice(metric, transform):
    """Build the new lattice with a along x and b in the xy plane.

    The new metric tensor is M @ G @ M.T, with the exact M and the symmetrized
    input metric G from find_unitcell(). Its Cholesky decomposition gives the
    lower-triangular lattice (a along x, b in the xy plane; the same rotation
    as a QR decomposition, but zeros in G stay exact). Components below
    1e-10 Å are set to zero.

    Parameters
    ----------
    metric    : np.ndarray (3, 3) — symmetrized metric tensor of the input lattice (Å^2)
    transform : np.ndarray (3, 3) — M, new = M @ lattice_matrix

    Returns
    -------
    new_lattice : np.ndarray (3, 3) — new lattice vectors in Å (rows)
    """

    new_lattice = np.linalg.cholesky(transform @ metric @ transform.T)
    new_lattice[np.abs(new_lattice) < 1e-10] = 0.0
    new_lattice += 0.0

    return new_lattice


def reduce_atoms(mapping, unitcell, new_lattice, selective_dynamics):
    """Keep one input atom per primitive atom and express it in the primitive cell.

    The first atom (in input order) of each group of translation-equivalent
    atoms is kept with its input position, transformed by the integer matrix
    M^-1. Fractional coordinates within 1e-10 of 0 or 1 are set to zero.

    Parameters
    ----------
    mapping            : dict              — output of mapping_elements()
    unitcell           : dict              — output of find_unitcell()
    new_lattice        : np.ndarray (3, 3) — primitive lattice vectors in Å (rows)
    selective_dynamics : bool              — whether Selective Dynamics is used

    Returns
    -------
    dict with keys:
        elements            : list[str]
        atom_counts         : list[int]
        positions_cartesian : np.ndarray (n, 3)
        positions_direct    : np.ndarray (n, 3)
        species             : list[str]
        flags               : np.ndarray or None
    """

    inverse = np.rint(np.linalg.inv(unitcell["primitive"]))
    positions_direct = (mapping["positions_direct"] @ inverse) % 1.0
    positions_direct[(positions_direct < 1e-10) | (positions_direct > 1.0 - 1e-10)] = 0.0
    positions_direct += 0.0
    keep = [np.flatnonzero(unitcell["mapping"] == i)[0]
            for i in dict.fromkeys(unitcell["mapping"])]
    keep.sort()

    flags = None
    if selective_dynamics:
        for i in dict.fromkeys(unitcell["mapping"]):
            group = mapping["flags"][unitcell["mapping"] == i]
            if not (group == group[0]).all():
                print(f"WARNING! Equivalent atoms have different Selective Dynamics flags; "
                      f"those of atom No. {np.flatnonzero(unitcell['mapping'] == i)[0] + 1} are kept.")
        flags = mapping["flags"][keep]

    species = [mapping["species"][i] for i in keep]
    elements = [e for e in mapping["elements"] if e in species]
    atom_counts = [species.count(e) for e in elements]
    positions_direct = positions_direct[keep]
    positions_cartesian = positions_direct @ new_lattice

    return {"elements":            elements,
            "atom_counts":         atom_counts,
            "positions_cartesian": positions_cartesian,
            "positions_direct":    positions_direct,
            "species":             species,
            "flags":               flags}


def expand_atoms(mapping, unitcell, new_lattice, selective_dynamics):
    """Replicate the primitive input atoms into the conventional cell.

    Every input atom is repeated over the lattice translations inside the
    conventional cell (integer M, as in vaspSupercell.py) and transformed by
    M^-1. Fractional coordinates within 1e-10 of 0 or 1 are set to zero.

    Parameters
    ----------
    mapping            : dict              — output of mapping_elements()
    unitcell           : dict              — output of find_unitcell()
    new_lattice        : np.ndarray (3, 3) — conventional lattice vectors in Å (rows)
    selective_dynamics : bool              — whether Selective Dynamics is used

    Returns
    -------
    dict with keys:
        elements            : list[str]
        atom_counts         : list[int]
        positions_cartesian : np.ndarray (n, 3)
        positions_direct    : np.ndarray (n, 3)
        species             : list[str]
        flags               : np.ndarray or None
    """

    transform = np.rint(unitcell["conventional"]).astype(int)
    replicas = int(round(abs(np.linalg.det(transform))))

    # Lattice translations inside the conventional cell (bounded by its 8 corners)
    corners = np.array([[i, j, k] for i in range(2) for j in range(2) for k in range(2)]) @ transform
    ranges = [range(lo, hi + 1) for lo, hi in zip(corners.min(axis=0), corners.max(axis=0))]
    points = np.array([[i, j, k] for i in ranges[0] for j in ranges[1] for k in ranges[2]])
    adj = np.rint(np.linalg.inv(transform) * replicas).astype(int)
    frac_points = points @ adj
    grid = points[np.all((frac_points >= 0) & (frac_points < replicas), axis=1)]

    inverse = np.linalg.inv(transform)
    positions_direct = ((mapping["positions_direct"][:, np.newaxis, :] + grid[np.newaxis, :, :])
                        @ inverse).reshape(-1, 3) % 1.0
    positions_direct[(positions_direct < 1e-10) | (positions_direct > 1.0 - 1e-10)] = 0.0
    positions_direct += 0.0

    species = np.repeat(mapping["species"], len(grid)).tolist()
    flags = None
    if selective_dynamics:
        flags = np.repeat(mapping["flags"], len(grid), axis=0)
    elements = list(mapping["elements"])
    atom_counts = [count * len(grid) for count in mapping["atom_counts"]]
    positions_cartesian = positions_direct @ new_lattice

    return {"elements":            elements,
            "atom_counts":         atom_counts,
            "positions_cartesian": positions_cartesian,
            "positions_direct":    positions_direct,
            "species":             species,
            "flags":               flags}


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
        o.write("Generated by vaspUnitcell.py\n")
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


def main():
    """Parses command-line arguments and writes the toggled unit-cell POSCAR.
    """
    if '-h' in argv or '--help' in argv or len(argv) != 3:
        usage()

    unformat = read_POSCAR(argv[1])
    mapping = mapping_elements(unformat["elements"], unformat["atom_counts"], unformat["positions_cartesian"],
                               unformat["positions_direct"], unformat["species"], unformat["selective_dynamics"],
                               unformat["flags"])
    unitcell = find_unitcell(unformat["lattice_matrix"], mapping["positions_direct"], mapping["species"])
    is_primitive = np.isclose(abs(np.linalg.det(unitcell["primitive"])), 1.0)
    is_conventional = np.isclose(abs(np.linalg.det(unitcell["conventional"])), 1.0)
    source = "primitive" if is_primitive else "conventional" if is_conventional else "non-primitive"
    target = "conventional" if is_primitive else "primitive"

    new_lattice = build_lattice(unitcell["metric"], unitcell[target])
    if is_primitive:
        new = expand_atoms(mapping, unitcell, new_lattice, unformat["selective_dynamics"])
    else:
        new = reduce_atoms(mapping, unitcell, new_lattice, unformat["selective_dynamics"])

    print(f"\nSpace group: {unitcell['international']} ({unitcell['number']})")
    print(f"Detected {source} cell ({len(mapping['species'])} atoms) -> "
          f"Converting to {target} cell ({len(new['species'])} atoms).\n")
    if is_primitive and is_conventional:
        print("REMIND! The primitive and conventional cells are the same; "
              "the input is rewritten in the standard setting.")
    if target == "conventional" and len(new["species"]) > 50:
        print(f"WARNING! The conventional cell is large ({len(new['species'])} atoms > 50).")

    labels = define_labels(new["elements"], new["atom_counts"])
    write_POSCAR(argv[2], new_lattice, new["elements"], new["atom_counts"],
                 new["positions_cartesian"], new["positions_direct"], unformat["selective_dynamics"],
                 new["flags"], labels)


if __name__ == "__main__":
    main()
