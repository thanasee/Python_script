#!/usr/bin/env python

from sys import argv, exit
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


def mapping_elements(poscar, sort_elements=None):
    """Return a copy of poscar with the atoms grouped by element.

    The order is sort_elements if given; otherwise it is asked for when an
    element block is repeated (e.g. Mo S Mo).
    """
    unique_elements = list(dict.fromkeys(poscar["elements"]))
    if sort_elements is None and len(unique_elements) != len(poscar["elements"]):
        print("\nFound duplicated elements in POSCAR!")
        print("Unique elements: [" + " ".join(unique_elements) + "]")
        while True:
            sort_elements = input("Enter the desired element order (separate by space): ").split()
            if not sort_elements:
                print("WARNING! Empty input — using default unique element order.")
                break
            if sorted(sort_elements) == sorted(unique_elements):
                break
            print("ERROR! The species do not match the unique elements. Try again.")

    elements = sort_elements or unique_elements
    order = [i for e in elements for i, s in enumerate(poscar["species"]) if s == e]
    species = [poscar["species"][i] for i in order]
    return {**poscar,
            "elements":            elements,
            "atom_counts":         [species.count(e) for e in elements],
            "positions_cartesian": poscar["positions_cartesian"][order],
            "positions_direct":    poscar["positions_direct"][order],
            "species":             species,
            "flags":               poscar["flags"][order] if poscar["selective_dynamics"] else None}


def write_POSCAR(filepath, poscar, direct=True):
    """Write a VASP5 POSCAR with an atom label (e.g. Mo01) after each position."""
    digits = len(str(max(poscar["atom_counts"]))) + 1
    labels = [f"{e}{i:0{digits}d}" for e, n in zip(poscar["elements"], poscar["atom_counts"])
              for i in range(1, n + 1)]
    positions = poscar["positions_direct"] if direct else poscar["positions_cartesian"]

    with open(filepath, 'w') as o:
        o.write("Generated by vaspUnitcell.py\n")
        o.write(f"   {1.0:.14f}\n")
        for vector in poscar["lattice_matrix"]:
            o.write("   " + "  ".join(f"{x:20.16f}" for x in vector) + "\n")
        o.write("   " + "    ".join(poscar["elements"]) + " \n")
        o.write("     " + "    ".join(map(str, poscar["atom_counts"])) + "\n")
        if poscar["selective_dynamics"]:
            o.write("Selective dynamics\n")
        o.write("Direct\n" if direct else "Cartesian\n")
        for i, (position, label) in enumerate(zip(positions, labels)):
            o.write("".join(f"{x:20.16f}" if -10 < x < 100 else f" {x:20.16f}" for x in position))
            if poscar["selective_dynamics"]:
                o.write("".join(f"   {flag}" for flag in poscar["flags"][i]))
            o.write(f"   {label:>6s}\n")


def order_vectors(transform, lattice_matrix):
    """Return transform with its rows in the best slots, for a right-handed cell.

    A row that is equal (±) to an input vector goes back to the slot of that vector,
    so the vacuum axis of a 2D cell is kept. The other rows fill the empty slots.
    """
    slots, rest = [None] * 3, []
    for row in transform:
        k = np.flatnonzero(row)
        if len(k) == 1 and abs(row[k[0]]) == 1 and slots[k[0]] is None:
            slots[k[0]] = row * row[k[0]]
        else:
            rest.append(row)
    free = [i for i in range(3) if slots[i] is None]
    for i, row in zip(free, rest):
        slots[i] = row
    transform = np.array(slots)

    if np.linalg.det(transform @ lattice_matrix) < 0:
        if len(free) >= 2:
            transform[free[:2]] = transform[free[1::-1]]
        else:
            transform = -transform
    return transform


def find_unitcell(poscar, symprec=1e-5):
    """Find the primitive and conventional cells with spglib.

    Primitive: the spglib standard primitive cell. Conventional: the spglib standard
    cell, made rectangular (a, a + 2b, c) for hexagonal and trigonal lattices.
    Both are returned as exact matrices M, with new lattice = M @ input lattice.
    The metric tensor G = L @ L.T is averaged over the point group, which removes a
    small distortion of the input lattice.
    """
    lattice_matrix = poscar["lattice_matrix"]
    cell = (lattice_matrix, poscar["positions_direct"],
            [poscar["elements"].index(e) + 1 for e in poscar["species"]])
    dataset = spglib.get_symmetry_dataset(cell, symprec=symprec)
    primitive = spglib.standardize_cell(cell, to_primitive=True, no_idealize=False, symprec=symprec)
    if dataset is None or primitive is None:
        print(f"ERROR! spglib could not find the symmetry (SYMPREC = {symprec}).")
        exit(1)

    def get(key):
        # Older spglib returns a dictionary
        return getattr(dataset, key) if hasattr(dataset, key) else dataset[key]

    # The input and the standard cell in whole numbers of primitive vectors
    # (std_rotation_matrix turns the spglib cells back to the input frame)
    to_primitive = np.linalg.inv(primitive[0] @ get("std_rotation_matrix"))
    raw_input = lattice_matrix @ to_primitive
    raw_standard = get("std_lattice") @ get("std_rotation_matrix") @ to_primitive
    cells, standard = np.rint(raw_input), np.rint(raw_standard)
    replicas = round(abs(np.linalg.det(cells)))
    if (max(np.abs(cells - raw_input).max(), np.abs(standard - raw_standard).max()) > 1e-3
            or replicas * len(primitive[2]) != poscar["total_atoms"]):
        print("ERROR! Cannot build an exact transformation to the unit cell. "
              "Check SYMPREC or the input structure.")
        exit(1)
    # Exact matrices in the input basis: whole numbers / replicas
    inverse = np.rint(np.linalg.inv(cells) * replicas)
    standard = standard @ inverse

    # Point operations W of the standard cell, written in the input basis
    basis = standard.T / replicas
    operations = np.unique(spglib.get_symmetry_from_database(get("hall_number"))["rotations"], axis=0)
    operations = [basis @ w @ np.linalg.inv(basis) for w in operations]
    metric = lattice_matrix @ lattice_matrix.T
    metric = sum(w.T @ metric @ w for w in operations) / len(operations)

    if 143 <= get("number") <= 194:
        standard = np.array([[1, 0, 0], [1, 2, 0], [0, 0, 1]]) @ standard
    return {"primitive":     order_vectors(inverse / replicas, lattice_matrix),
            "conventional":  order_vectors(standard / replicas, lattice_matrix),
            "metric":        metric,
            "mapping":       np.array(get("mapping_to_primitive")),
            "international": get("international"),
            "number":        get("number")}


def build_lattice(metric, transform):
    """Return the new lattice M @ L with a along x and b in the xy plane.

    It is the Cholesky factor of the new metric tensor M @ G @ M.T, so zeros stay
    exact. Components below 1e-10 Å are set to zero.
    """
    new_lattice = np.linalg.cholesky(transform @ metric @ transform.T)
    new_lattice[np.abs(new_lattice) < 1e-10] = 0.0
    return new_lattice


def reduce_atoms(poscar, unitcell):
    """Keep the first atom of each group of translation-equivalent atoms.

    Returns the input index and the new fractional position of each atom.
    """
    groups = [np.flatnonzero(unitcell["mapping"] == i) for i in dict.fromkeys(unitcell["mapping"])]
    if poscar["selective_dynamics"]:
        for group in groups:
            if (poscar["flags"][group] != poscar["flags"][group[0]]).any():
                print(f"WARNING! Equivalent atoms have different Selective Dynamics flags; "
                      f"those of atom No. {group[0] + 1} are kept.")
    atoms = sorted(group[0] for group in groups)
    return atoms, poscar["positions_direct"][atoms] @ np.rint(np.linalg.inv(unitcell["primitive"]))


def expand_atoms(poscar, unitcell):
    """Repeat every atom over the primitive cells inside the conventional cell.

    Returns the input index and the new fractional position of each atom.
    """
    transform = np.rint(unitcell["conventional"]).astype(int)
    replicas = round(abs(np.linalg.det(transform)))
    corners = np.indices((2, 2, 2)).reshape(3, -1).T @ transform
    low, high = corners.min(axis=0), corners.max(axis=0)
    cells = np.indices(high - low + 1).reshape(3, -1).T + low
    inside = cells @ np.rint(np.linalg.inv(transform) * replicas).astype(int)
    cells = cells[np.all((inside >= 0) & (inside < replicas), axis=1)]

    # A value just below 1 counts as 0, so Direct and Cartesian input give the same atom order
    positions = poscar["positions_direct"] - np.floor(poscar["positions_direct"] + 1e-5)
    positions = (positions[:, np.newaxis, :] + cells) @ np.linalg.inv(transform)
    return np.repeat(np.arange(poscar["total_atoms"]), replicas), positions.reshape(-1, 3)


def build_unitcell(poscar, unitcell, target):
    """Return the structure in the target cell ("primitive" or "conventional")."""
    lattice_matrix = build_lattice(unitcell["metric"], unitcell[target])
    atoms, positions_direct = (expand_atoms if target == "conventional" else reduce_atoms)(poscar, unitcell)
    positions_direct = positions_direct % 1.0
    positions_direct[(positions_direct < 1e-10) | (positions_direct > 1.0 - 1e-10)] = 0.0

    species = [poscar["species"][i] for i in atoms]
    return {**poscar,
            "lattice_matrix":      lattice_matrix,
            "atom_counts":         [species.count(e) for e in poscar["elements"]],
            "total_atoms":         len(species),
            "positions_cartesian": positions_direct @ lattice_matrix,
            "positions_direct":    positions_direct,
            "species":             species,
            "flags":               poscar["flags"][atoms] if poscar["selective_dynamics"] else None}


def main():
    """Detect the type of the input cell and write the other one."""
    if '-h' in argv or '--help' in argv or len(argv) != 3:
        usage()

    poscar = mapping_elements(read_POSCAR(argv[1]))
    unitcell = find_unitcell(poscar)
    is_primitive, is_conventional = [np.isclose(abs(np.linalg.det(unitcell[key])), 1.0)
                                     for key in ("primitive", "conventional")]
    source = "primitive" if is_primitive else "conventional" if is_conventional else "non-primitive"
    target = "conventional" if is_primitive else "primitive"
    new = build_unitcell(poscar, unitcell, target)

    print(f"\nSpace group: {unitcell['international']} ({unitcell['number']})")
    print(f"Detected {source} cell ({poscar['total_atoms']} atoms) -> "
          f"Converting to {target} cell ({new['total_atoms']} atoms).\n")
    if is_primitive and is_conventional:
        print("REMIND! The primitive and conventional cells are the same; "
              "the input is rewritten in the standard setting.")
    if target == "conventional" and new["total_atoms"] > 50:
        print(f"WARNING! The conventional cell is large ({new['total_atoms']} atoms > 50).")
    write_POSCAR(argv[2], new)


if __name__ == "__main__":
    main()
