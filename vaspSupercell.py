#!/usr/bin/env python

from sys import argv, exit
import os
import readline
import numpy as np


def usage():
    """Print usage information and exit."""
    print("""
Usage: vaspSupercell.py <input> <output>
 
This script supports VASP5 structure file format (i.e. POSCAR)
for extending a structure file from a unit cell to a supercell.
 
The expansion matrix can be specified as:
  3 components  ->  diagonal matrix  S_xx S_yy S_zz
  9 components  ->  full 3×3 matrix  S_xx S_xy S_xz  S_yx S_yy S_yz  S_zx S_zy S_zz
If the supercell is not aligned, the script asks whether to rotate it (a along x, b in the xy plane).
 
This script was inspired by Jiraroj T-Thienprasert
and developed by Thanasee Thanasarnsurapong.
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
        o.write("Generated by vaspSupercell.py\n")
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


def build_expansion():
    """Return the integer expansion matrix and its determinant (number of unit cells).

    Read from TRANSMAT.in (one comment line, then 3 rows of 3 integers) if present;
    otherwise, or if that is invalid, asked for and saved to TRANSMAT.
    """
    expansion_matrix = None
    if os.path.exists("TRANSMAT.in"):
        with open("TRANSMAT.in", 'r') as f:
            rows = [line.split('#')[0].split() for line in f.readlines()[1:]]
        rows = [row for row in rows if row]
        if [len(row) for row in rows] != [3, 3, 3]:
            print("WARNING! Invalid TRANSMAT.in: must contain 9 components (3 per row).")
        else:
            try:
                expansion_matrix = np.array(rows, dtype=int)
            except ValueError:
                print("WARNING! Invalid TRANSMAT.in: components must be integer numbers.")

    prompted = False
    while expansion_matrix is None or round(np.linalg.det(expansion_matrix)) < 1:
        if expansion_matrix is not None:
            print("ERROR! Invalid expansion matrix: determinant must be a positive integer.")
            expansion_matrix = None
        if not prompted:
            print("""
Expansion matrix components:
 3 components  ->  S_xx S_yy S_zz  (diagonal)
 9 components  ->  S_xx S_xy S_xz  S_yx S_yy S_yz  S_zx S_zy S_zz  (full 3×3)
Enter expansion matrix (separate by space):""")
            prompted = True
        try:
            values = np.array(input().split(), dtype=int)
        except ValueError:
            print("ERROR! Invalid input. Please enter integer numbers separated by spaces.")
            continue
        if len(values) in (3, 9):
            expansion_matrix = np.diag(values) if len(values) == 3 else values.reshape(3, 3)
        else:
            print("ERROR! Input must be 3 or 9 components!")

    if prompted:
        with open("TRANSMAT", 'w') as f:
            f.write("# Supercell expansion matrix\n")
            for row in expansion_matrix:
                f.write(f" {row[0]:>6d} {row[1]:>6d} {row[2]:>6d}\n")
    else:
        print("\nExpansion matrix read from: TRANSMAT.in")

    return expansion_matrix, round(np.linalg.det(expansion_matrix))


def build_supercell(poscar, expansion_matrix, replicas):
    """Repeat the unit cell to fill the supercell (lattice S @ L, S = expansion matrix)."""
    # Unit cells inside the supercell, searched in the box around its 8 corners
    corners = np.indices((2, 2, 2)).reshape(3, -1).T @ expansion_matrix
    low, high = corners.min(axis=0), corners.max(axis=0)
    cells = np.indices(high - low + 1).reshape(3, -1).T + low
    # Integer test for 0 <= cell @ S^-1 < 1, using S^-1 = adjugate / replicas
    adjugate = np.rint(np.linalg.inv(expansion_matrix) * replicas).astype(int)
    inside = cells @ adjugate
    cells = cells[np.all((inside >= 0) & (inside < replicas), axis=1)]

    # Move atoms into the unit cell first (a value just below 1 counts as 0), so that
    # Direct and Cartesian input give the same atom order
    unit_matrix, positions = poscar["lattice_matrix"], poscar["positions_cartesian"]
    positions = positions - np.floor(positions @ np.linalg.inv(unit_matrix) + 1e-5) @ unit_matrix

    # Every atom is followed by its copies, in the order of the unit cells
    lattice_matrix = expansion_matrix @ unit_matrix
    positions_cartesian = (positions[:, np.newaxis, :] + cells @ unit_matrix).reshape(-1, 3)

    return {**poscar,
            "lattice_matrix":      lattice_matrix,
            "atom_counts":         [count * replicas for count in poscar["atom_counts"]],
            "total_atoms":         poscar["total_atoms"] * replicas,
            "positions_cartesian": positions_cartesian,
            "positions_direct":    (positions_cartesian @ np.linalg.inv(lattice_matrix)) % 1.0,
            "species":             [symbol for symbol in poscar["species"] for _ in range(replicas)],
            "flags":               np.repeat(poscar["flags"], replicas, axis=0) if poscar["selective_dynamics"] else None}


def align_lattice(lattice_matrix):
    """Ask whether to rotate the lattice so that a is along x and b in the xy plane; return the lattice.

    The new lattice is the Cholesky factor of the metric tensor: a pure rotation with c towards +z,
    so the handedness and the fractional coordinates stay. Nothing is asked if it is aligned.
    """
    a, b = lattice_matrix[:2]
    tilt = np.hypot(a[1], a[2])
    is_along_x, is_in_plane = a[0] > 0 and tilt < 1e-4, abs(b[2]) < 1e-4
    if is_along_x and is_in_plane:
        return lattice_matrix

    print("")
    if not is_along_x:
        print(f"The first lattice vector is {np.degrees(np.arctan2(tilt, a[0])):.3f}° away from the x axis.")
    if not is_in_plane:
        print(f"The second lattice vector is {np.degrees(np.arctan2(abs(b[2]), np.hypot(b[0], b[1]))):.3f}° out of the xy plane.")
    try:
        while not (answer := input("Rotate the lattice so that a is along x and b is in the xy plane? (Y/N): ")
                   .strip().upper()).startswith(('Y', 'N')):
            print("ERROR! Input must be Y or N!")
    except EOFError:
        print("\nREMIND! No answer was given. The lattice is not rotated.")
        return lattice_matrix
    if answer.startswith('N'):
        return lattice_matrix

    rotated = np.linalg.cholesky(lattice_matrix @ lattice_matrix.T) * [1, np.sign(np.linalg.det(lattice_matrix)), 1]
    rotated[np.abs(rotated) < 1e-10] = 0.0
    print("REMIND! The lattice was rotated. Cartesian tensors and directions of the unit cell\n"
          "        (e.g. BORN, elastic tensor, strain) do not fit this supercell.")
    return rotated


def main():
    """Read the unit cell, build the supercell, and write the output with a summary."""
    if '-h' in argv or '--help' in argv or len(argv) != 3:
        usage()

    unitcell = read_POSCAR(argv[1])
    expansion_matrix, replicas = build_expansion()
    supercell = mapping_elements(build_supercell(unitcell, expansion_matrix, replicas))
    supercell["lattice_matrix"] = align_lattice(supercell["lattice_matrix"])
    supercell["positions_cartesian"] = supercell["positions_direct"] @ supercell["lattice_matrix"]
    write_POSCAR(argv[2], supercell)

    print(f"\nSupercell written to: {argv[2]}")
    print(f"Expansion matrix determinant: {replicas}")
    print("-" * 39)
    print("  Element  |  Unit cell  |  Supercell")
    print("-" * 39)
    for element, count in zip(supercell["elements"], supercell["atom_counts"]):
        print(f"  {element:<9}|  {count // replicas:<11}|  {count}")
    print("-" * 39)
    print(f"  Total    |  {unitcell['total_atoms']:<11}|  {supercell['total_atoms']}")
    print("-" * 39 + "\n")


if __name__ == "__main__":
    main()
