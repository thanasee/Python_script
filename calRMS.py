#!/usr/bin/env python

from sys import argv, exit
from itertools import combinations_with_replacement
import os
import readline
import numpy as np


def usage():
    """Print usage information and exit."""
    print("""
Usage: calRMS.py <input SPOSCAR> <input FORCE_CONSTANTS>

This script calculate RMS of 2nd order of IFCs
and compare with distance between atoms in the supercell (SPOSCAR),
the same supercell as the FORCE_CONSTANTS file.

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


def minimum_image_distances(diff_cartesian, lattice_matrix):
    """Return the exact minimum-image length (Å) of each vector, for any cell shape.

    After wrapping, image k can only be shorter if |k_i| <= |d| |b_i| + 0.5, where b_i are
    the reciprocal vectors without 2 pi. For normal cells this gives the usual 27 images.
    """
    inverse = np.linalg.inv(lattice_matrix)
    diff_direct = diff_cartesian @ inverse
    diff_wrapped = (diff_direct - np.round(diff_direct)) @ lattice_matrix

    radius = np.linalg.norm(diff_wrapped, axis=1).max(initial=0.0)
    n_max = np.ceil(radius * np.linalg.norm(inverse, axis=0) + 0.5).astype(int)
    images = (np.indices(2 * n_max + 1).reshape(3, -1).T - n_max) @ lattice_matrix
    return np.linalg.norm(diff_wrapped[:, np.newaxis, :] + images, axis=2).min(axis=1)


def read_FORCE_CONSTANTS(filepath, total_atoms):
    """Read a phonopy FORCE_CONSTANTS file, full or compact.

    Returns the first and second atom (0-based) and the RMS (eV/Å^2) of every 3x3 block,
    each with one row per first atom. Older files give only the number of atoms in line 1.
    """
    if not os.path.exists(filepath):
        print(f"ERROR!\nFile: {filepath} does not exist.")
        exit(1)

    with open(filepath, 'r') as f:
        header, values = f.readline().split(), f.read().split()

    try:
        n_first, n_atoms = [int(x) for x in (header * 2 if len(header) == 1 else header)]
        if n_atoms != total_atoms:
            print(f"ERROR! The number of atoms in POSCAR ({total_atoms}) "
                  f"and FORCE_CONSTANTS ({n_atoms}) do not match.")
            exit(1)
        # One block is 2 atom indexes and 9 force constants
        blocks = np.array(values[:n_first * n_atoms * 11], dtype=float).reshape(n_first, n_atoms, 11)
        indexes = blocks[:, :, :2].astype(int) - 1
        if indexes.min() < 0 or indexes.max() >= total_atoms:
            raise ValueError
    except ValueError:
        print(f"ERROR!\nFile: {filepath} is incomplete or not in FORCE_CONSTANTS format.")
        exit(1)

    return indexes[:, :, 0], indexes[:, :, 1], np.sqrt(np.mean(blocks[:, :, 2:] ** 2, axis=2))


def main():
    """Write the RMS of each force-constant block against the distance, per element pair."""
    if '-h' in argv or '--help' in argv or len(argv) != 3:
        usage()

    # Keep the atom order of the POSCAR: the FORCE_CONSTANTS indexes refer to it
    poscar = read_POSCAR(argv[1])
    first, second, rms = read_FORCE_CONSTANTS(argv[2], poscar["total_atoms"])
    positions = poscar["positions_cartesian"]
    distances = np.array([minimum_image_distances(positions[j] - positions[i], poscar["lattice_matrix"])
                          for i, j in zip(first, second)])

    # Leave out the block of an atom with itself, and sort by distance
    others = first != second
    order = np.argsort(distances[others], kind="stable")
    first, second, distances, rms = [x[others][order] for x in (first, second, distances, rms)]
    species = np.array(poscar["species"])

    for a, b in combinations_with_replacement(dict.fromkeys(poscar["elements"]), 2):
        is_pair = ((species[first] == a) & (species[second] == b)) | ((species[first] == b) & (species[second] == a))
        with open(f"RMS_{a}-{b}.dat", 'w') as o:
            o.write("# Distance vs RMS of 2nd IFCs\n")
            o.write("#   Distance      RMS\n")
            for distance, value in zip(distances[is_pair], rms[is_pair]):
                o.write(f"  {distance:>12.8f}  {value:>12.8f}\n")


if __name__ == "__main__":
    main()
