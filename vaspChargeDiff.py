#!/usr/bin/env python

from sys import argv, exit
import os
import re
import readline
import numpy as np


def usage():
    """Print usage information and exit."""
    print("""
Usage: vaspChargeDiff.py <CHGCAR_AB> <CHGCAR_A> <CHGCAR_B>

Computes Delta_rho = rho_AB - rho_A - rho_B and writes CHGDIFF.vasp.
CHGCAR_AB is the combined system; CHGCAR_A/B are the isolated fragments in
the same cell. All three must share the same grid dimensions.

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


def read_CHGCAR(filepath):
    """Return the header of a CHGCAR as read_POSCAR does, plus its total density (density x cell volume).

    This is the first grid; the magnetization grids after it (1 if ISPIN = 2, 3 if non-collinear) are not used.
    """
    chgcar = read_POSCAR(filepath)
    with open(filepath, 'r') as f:
        text = f.read()

    # A blank line and the grid size open the first grid; the same size opens the next ones
    size = re.search(r'\n\s*\n *(\d+ +\d+ +\d+) *\n', text)
    if not size:
        print(f"ERROR!\nNo density grid found in {filepath}.")
        exit(1)
    ngrid = tuple(int(n) for n in size[1].split())
    n_values = np.prod(ngrid)
    blocks = re.split(rf'\n *{size[1]} *\n', text[size.start():])[1:]
    # PAW occupancies follow the grid in a CHGCAR; without them, only magnetic moments can follow
    try:
        values = np.fromstring(blocks[0].split('augmentation')[0], sep=' ')
    except ValueError as err:
        print(f"ERROR!\n{filepath} cannot be read ({err}).")
        exit(1)
    if not 0 <= len(values) - n_values <= 3 * chgcar["total_atoms"]:
        print(f"ERROR! Grid block declared {n_values} values "
              f"(NGXF*NGYF*NGZF = {ngrid}) but {len(values)} were read.")
        exit(1)

    print(f"Read {filepath}: grid {ngrid}, {chgcar['total_atoms']} atoms")
    if len(blocks) > 1:
        kind = "spin-polarized (ISPIN = 2)" if len(blocks) == 2 else "non-collinear"
        print(f"REMIND! {filepath} is {kind}; only the total density (first block) is used.")
    return {**chgcar, "grid": values[:n_values].reshape(ngrid, order='F')}


def write_CHGCAR(filepath, chgcar, *grids):
    """Write the structure and one or two grids, without PAW occupancies: for VESTA, not for restarting VASP."""
    with open(filepath, 'w') as o:
        o.write("Generated by vaspChargeDiff.py\n")
        o.write(f"   {1.0:.8f}\n")
        for row in chgcar["lattice_matrix"]:
            o.write("    " + "".join(f"{x:>13.8f}" for x in row) + "\n")
        o.write("   " + "  ".join(chgcar["elements"]) + "\n")
        o.write("   " + "  ".join(str(count) for count in chgcar["atom_counts"]) + "\n")
        o.write("Direct\n")
        for position in chgcar["positions_direct"]:
            o.write("  " + "".join(f"{x:>10.6f}" for x in position) + "\n")
        for grid in grids:
            o.write("\n" + "".join(f"{n:>5}" for n in grid.shape) + "\n")
            values = grid.ravel(order='F').tolist()
            for start in range(0, len(values), 500000):
                part = values[start:start + 500000]
                lines, rest = divmod(len(part), 5)
                o.write(("%19.11E" * 5 + "\n") * lines % tuple(part[:5 * lines]))
                if rest:
                    o.write("%19.11E" * rest % tuple(part[-rest:]) + "\n")


def check_fragments(combined, fragments):
    """Stop if the grids differ; warn if the cells differ or if A and B together do not have the atoms of AB."""
    shapes = [chgcar["grid"].shape for chgcar in (combined, *fragments)]
    if len(set(shapes)) > 1:
        print("ERROR! Grid mismatch: AB{}, A{}, B{} must be identical for a charge-density difference.".format(*shapes))
        exit(1)
    for label, fragment in zip("AB", fragments):
        if not np.allclose(combined["lattice_matrix"], fragment["lattice_matrix"], atol=1e-4):
            print(f"WARNING! lattice vectors of CHGCAR_{label} differ from "
                  f"CHGCAR_AB; the difference may not be physically "
                  f"meaningful. Continuing anyway.")

    # Distance (Å) from every atom of AB to the nearest atom of the same element in A or B
    species = np.array(fragments[0]["species"] + fragments[1]["species"])
    shift = combined["positions_direct"][:, np.newaxis] - np.vstack([f["positions_direct"] for f in fragments])
    distance = np.linalg.norm((shift - np.round(shift)) @ combined["lattice_matrix"], axis=2)
    distance[np.array(combined["species"])[:, np.newaxis] != species] = np.inf
    if len(species) != combined["total_atoms"] or distance.min(axis=1).max() > 0.01:
        print("WARNING! The atoms of A and B together are not the atoms of AB (within 0.01 Å).\n"
              "         Check the order of the files, and keep the atoms of A and B at their positions in AB.")


def main():
    """Read the three files, check them and write the difference."""
    if '-h' in argv or '--help' in argv or len(argv) != 4:
        usage()

    combined, *fragments = [read_CHGCAR(filepath) for filepath in argv[1:]]
    check_fragments(combined, fragments)
    write_CHGCAR("CHGDIFF.vasp", combined, combined["grid"] - fragments[0]["grid"] - fragments[1]["grid"])
    print("Wrote CHGDIFF.vasp")


if __name__ == '__main__':
    main()
