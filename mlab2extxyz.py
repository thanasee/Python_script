#!/usr/bin/env python

from sys import argv, exit
import os
import re
import numpy as np

# 1 kbar in eV/A^3, with the elementary charge e = 1.602176634e-19 C
_KBAR_TO_EV_PER_A3 = 1.0 / (1.602176634e-19 / 1e-10 ** 3) * 1e8


def usage():
    """Print usage information and exit."""
    print("""
Usage: mlab2extxyz.py <ML_AB input> <output.extxyz>

This script exports ML_AB data file to extended XYZ (.extxyz) format.
It automatically converts stress from kbar to eV/A^3
with a negative sign applied.

Stress conversion:
    stress(eV/A^3) = - stress(kbar) / (e * angstrom ** 3) * 1e8

This script was developed by Thanasee Thanasarnsurapong.
""")
    exit(0 if '-h' in argv or '--help' in argv else 1)


def read_sections(text):
    """Return the sections of a part of ML_AB as {title: data}.

    A title is followed by a line of dashes, and the data end at a line of '=' or '*'.
    """
    parts = re.split(r'\n *-{20,} *\n', text)
    return {title.split('\n')[-1].strip(): re.split(r'\n *[=*]{20,}', data)[0] for title, data in zip(parts, parts[1:])}


def convert_configuration(text, number):
    """Return one configuration of ML_AB as an extxyz frame."""
    sections = read_sections(text)
    for title, name in (("System name", "system name"),
                        ("The number of atoms", "number of atoms"),
                        ("Atom types and atom numbers", "atom types and atom numbers"),
                        ("Primitive lattice vectors (ang.)", "lattice vectors"),
                        ("Atomic positions (ang.)", "atomic positions"),
                        ("Total energy (eV)", "total energy"),
                        ("Forces (eV ang.^-1)", "forces"),
                        ("XX YY ZZ", "stress"),
                        ("XY YZ ZX", "stress")):
        if title not in sections:
            print(f"ERROR! Cannot find {name} for configuration {number}.")
            exit(1)

    try:
        n_atoms = int(sections["The number of atoms"])
        counts = [line.split() for line in sections["Atom types and atom numbers"].splitlines()]
        species = [symbol for symbol, count in counts for _ in range(int(count))]
        energy = float(sections["Total energy (eV)"])
        lattice, positions, forces, normal, shear = (
            np.array(sections[title].split(), dtype=float).reshape(n_rows, 3)
            for title, n_rows in (("Primitive lattice vectors (ang.)", 3), ("Atomic positions (ang.)", n_atoms),
                                  ("Forces (eV ang.^-1)", n_atoms), ("XX YY ZZ", 1), ("XY YZ ZX", 1)))
    except ValueError:
        print(f"ERROR! Cannot read configuration {number} (file cut off, or numbers printed as ****).")
        exit(1)
    if len(species) != n_atoms:
        print(f"ERROR! The number of expanded species does not match the number of atoms in configuration {number}.")
        exit(1)

    # VASP: compression is positive; extxyz (ASE): compression is negative
    (xx, yy, zz), (xy, yz, zx) = -normal[0] * _KBAR_TO_EV_PER_A3, -shear[0] * _KBAR_TO_EV_PER_A3
    lattice_text = ' '.join(f'{x:.16f}' for x in lattice.ravel())
    stress_text = ' '.join(f'{x:.16f}' for x in (xx, xy, zx, xy, yy, yz, zx, yz, zz))
    system_name = sections["System name"].strip().replace('"', "'")
    header = (f'{n_atoms}\nLattice="{lattice_text}" Properties=species:S:1:pos:R:3:forces:R:3 energy={energy:.16f} '
              f'stress="{stress_text}" pbc="T T T" config_index={number} system_name="{system_name}"\n')
    row = '%2s' + ' %20.16f' * 6 + '\n'
    return header + ''.join(row % (symbol, *values)
                            for symbol, values in zip(species, np.hstack((positions, forces)).tolist()))


def main():
    """Convert every configuration of ML_AB to an extxyz frame."""
    if '-h' in argv or '--help' in argv or len(argv) != 3:
        usage()

    if not os.path.exists(argv[1]):
        print(f"ERROR!\nFile: {argv[1]} does not exist.")
        exit(1)
    with open(argv[1], 'r', errors='replace') as f:
        configurations = f.read().split("Configuration num.")[1:]
    if not configurations:
        print("ERROR! No configuration blocks are found in ML_AB file.")
        exit(1)

    frames = [convert_configuration(text, number) for number, text in enumerate(configurations, start=1)]
    with open(argv[2], 'w') as o:
        o.writelines(frames)
    print(f'\nWrite {len(frames)} configurations to {argv[2]}\n')


if __name__ == '__main__':
    main()
