#!/usr/bin/env python

from sys import argv, exit
import os
import re
import readline
import numpy as np
from itertools import groupby
from collections import Counter


def usage():
    """Print usage information and exit."""
    print("""
Usage: vaspMagmom.py <POSCAR>

This script writes an initial collinear MAGMOM tag to INCAR based on element composition
read from a POSCAR/CONTCAR file, using standard per-element default moments.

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

_ELEMENT_UNPAIRED = [
    1.0,  0.6,  1.0,  0.6,  1.0,  2.0,  3.0,  2.0,
    1.0,  0.6,  1.0,  0.6,  1.0,  2.0,  3.0,  2.0,
    1.0,  0.6,  1.0,  0.6,  1.0,  2.0,  3.0,  6.0,
    5.0,  4.0,  3.0,  2.0,  1.0,  0.6,  1.0,  2.0,
    3.0,  2.0,  1.0,  0.6,  1.0,  0.6,  1.0,  2.0,
    5.0,  6.0,  5.0,  4.0,  3.0,  0.6,  1.0,  0.6,
    1.0,  2.0,  3.0,  2.0,  1.0,  0.6,  1.0,  0.6,
    1.0,  2.0,  3.0,  4.0,  5.0,  6.0,  7.0,  8.0,
    5.0,  4.0,  3.0,  2.0,  1.0,  0.6,  1.0,  2.0,
    3.0,  4.0,  5.0,  4.0,  3.0,  2.0,  1.0,  0.6,
    1.0,  2.0,  3.0,  2.0,  1.0,  0.6,  1.0,  0.6,
    1.0,  2.0,  3.0,  4.0,  5.0,  6.0,  7.0,  8.0,
    5.0,  4.0,  3.0,  2.0,  1.0,  0.6,  1.0,  2.0,
    3.0,  4.0,  5.0,  4.0,  3.0,  2.0,  1.0,  0.6,
    1.0,  2.0,  3.0,  2.0,  1.0,  0.6
]

_ELEMENT_MAGMOM = [
    0.6,  0.6,  0.6,  0.6,  0.6,  0.6,  0.6,  0.6,
    0.6,  0.6,  0.6,  0.6,  0.6,  0.6,  0.6,  0.6,
    0.6,  0.6,  0.6,  0.6,  1.0,  2.0,  3.0,  5.0,
    5.0,  5.0,  3.0,  2.0,  1.0,  0.6,  0.6,  0.6,
    0.6,  0.6,  0.6,  0.6,  0.6,  0.6,  1.0,  2.0,
    3.0,  4.0,  5.0,  4.0,  3.0,  2.0,  1.0,  0.6,
    0.6,  0.6,  0.6,  0.6,  0.6,  0.6,  0.6,  0.6,
    0.6,  1.0,  2.0,  3.0,  4.0,  5.0,  7.0,  7.0,
    6.0,  5.0,  4.0,  3.0,  2.0,  1.0,  0.6,  2.0,
    3.0,  4.0,  5.0,  4.0,  3.0,  2.0,  1.0,  0.6,
    0.6,  0.6,  0.6,  0.6,  0.6,  0.6,  0.6,  0.6,
    0.6,  0.6,  0.6,  2.0,  0.6,  0.6,  0.6,  0.6,
    0.6,  0.6,  0.6,  0.6,  0.6,  0.6,  0.6,  0.6,
    0.6,  0.6,  0.6,  0.6,  0.6,  0.6,  0.6,  0.6,
    0.6,  0.6,  0.6,  0.6,  0.6,  0.6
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


def build_magmom(species):
    """Return the MAGMOM value in the atom order of the POSCAR, e.g. '3*5.0 6*0.6'.

    Elements without a magnetic default (0.6) use the number of unpaired electrons of the
    free atom if there is only one such atom, because an isolated atom can keep its moment.
    """
    counts = Counter(species)
    groups = []
    for element, atoms in groupby(species):
        moment = 0.6
        if element in _ELEMENT_SYMBOLS:
            index = _ELEMENT_SYMBOLS.index(element)
            moment = _ELEMENT_MAGMOM[index]
            if moment == 0.6 and counts[element] == 1:
                moment = _ELEMENT_UNPAIRED[index]
        groups.append(f"{len(list(atoms))}*{moment:.1f}")
    return " ".join(groups)


def set_tags(text, tags):
    """Return the INCAR text with the given tags set; the value None removes a tag.

    Tags can share a line (';'), continue on the next line ('\\') or be followed by a comment
    ('#' or '!'). Missing tags are added at the end, and repeated ones are written once.
    """
    if text and not text.endswith('\n'):
        text += '\n'
    missing = {tag: value for tag, value in tags.items() if value is not None}
    lines = []
    for line in re.findall(r'(?:[^#!\n]*\\[ \t]*\n)*[^\n]*\n', text):
        code = re.split('[#!]', line)[0]
        statements = code.split(';')
        kept, is_changed = [], False
        for statement in statements:
            tag, _, value = statement.partition('=')
            tag = tag.strip().upper()
            if tag not in tags:
                kept.append(statement.strip())
            elif tag in missing and value.split() == missing[tag].split():
                kept.append(statement.strip())
                del missing[tag]
            else:
                is_changed = True
                if tag in missing:
                    kept.append(f"{tag} = {missing.pop(tag)}")
        if not is_changed:
            lines.append(line)
            continue

        # A comment after a single tag described the old value, so it goes too
        comment = line[len(code):].strip() if len(statements) > 1 else ''
        line = f"{' ; '.join(filter(None, kept))} {comment}".strip()
        if line:
            lines.append(line + '\n')

    return ''.join(lines + [f"{tag} = {value}\n" for tag, value in missing.items()])


def main():
    """Write MAGMOM and ISPIN = 2 to INCAR in place, or to a new INCAR from the template."""
    if '-h' in argv or '--help' in argv or len(argv) != 2:
        usage()

    magmom = build_magmom(read_POSCAR(argv[1])["species"])

    if os.path.exists("INCAR"):
        with open("INCAR", 'r') as f:
            text = f.read()
        noncollinear = re.search(r'(?:^|;)[ \t]*(LNONCOLLINEAR|LSORBIT)[ \t]*=[ \t]*\.?T',
                                 re.sub('[#!].*', '', text), re.IGNORECASE | re.MULTILINE)
        if noncollinear:
            print(f"WARNING! {noncollinear.group(1).upper()} is on in INCAR: VASP needs 3 MAGMOM values per atom,")
            print("         but this script writes only 1. Please correct MAGMOM before running VASP.")
        # NUPDOWN fixes the total moment and conflicts with MAGMOM
        text = set_tags(text, {"NUPDOWN": None, "MAGMOM": magmom, "ISPIN": "2"})
    else:
        text = f"""ISMEAR = 0
SIGMA = 0.05
LWAVE = .FALSE.
LCHARG = .FALSE.
ISPIN = 2
MAGMOM = {magmom}
IBRION = 2
NSW = 200
NELMIN = 5
EDIFF = 1E-5
EDIFFG = -1E-2
ENCUT = 520
"""

    with open("INCAR", 'w') as o:
        o.write(text)


if __name__ == "__main__":
    main()
