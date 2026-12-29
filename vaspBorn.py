#!/usr/bin/env python

from sys import argv, exit
import os
import re
import xml.etree.ElementTree as ET
import numpy as np


def usage():
    """Print usage information and exit."""

    print("""
Usage: vaspBorn.py <OUTCAR, vasprun.xml or vaspout.h5>

This script reads a VASP OUTCAR, vasprun.xml or vaspout.h5 file and extracts:
  - Static (ion-clamped) dielectric tensor
  - Born effective charge tensors for each ion

Output files:
  - INCAR.LR : PHON_DIELECTRIC and PHON_BORN_CHARGES tags for VASP
  - BORN     : NAC parameters for phonopy/phono3py, symmetrized,
               with the DFPT cell taken as the primitive cell
               (uses phonopy, or spglib if phonopy is not installed;
               without both, raw tensors of all atoms are written)

This script was developed by Thanasee Thanasarnsurapong.
""")
    exit(0 if '-h' in argv or '--help' in argv else 1)


def stop_missing(name, source):
    """Stop, because the file has no linear-response results."""
    print(f"ERROR!\nNo {name} found in {source}.\nMake sure the calculation used LEPSILON=.TRUE.")
    exit(1)


def read_OUTCAR(filepath):
    """Return epsilon, Z* and the initial structure (lattice, direct positions, elements) from OUTCAR."""
    with open(filepath, 'r', errors='replace') as f:
        text = f.read()

    # Other tables have the same title without "in DFT" (no local field effects, ionic contribution)
    tables = re.findall(r'MACROSCOPIC STATIC DIELECTRIC TENSOR.*including local field effects in DFT.*\n'
                        r'.*\n((?:.*\n){3})', text)
    if not tables:
        stop_missing("dielectric tensor", "OUTCAR")
    # Title, dashes, then "ion N" and the lines "1 Zxx Zxy Zxz", "2 ...", "3 ..." for every ion
    charges = re.search(r'BORN EFFECTIVE CHARGES(?!.*excluding).*\n(?: *-+ *\n)*'
                        r'((?:\s*ion +\d+ *\n(?: *[123] .*\n){3})+)', text)
    if not charges:
        stop_missing("Born effective charges", "OUTCAR")
    epsilon = np.array(tables[-1].split(), dtype=float).reshape(3, 3)
    borns = np.array(re.findall(r'^ *[123] +(\S+) +(\S+) +(\S+)', charges[1], re.MULTILINE), dtype=float).reshape(-1, 3, 3)

    # The first structure of the file; the numbers can touch each other, e.g. -12.345678901-10.123456789
    elements = re.findall(r'VRHFIN *= *([A-Z][a-z]?)', text)
    counts = re.search(r'ions per type *=(.*)', text)
    lattice, positions = (re.search(rf'{title}.*\n((?:.*\n){{{n}}})', text) for title, n in (
        ('direct lattice vectors', 3), ('position of ions in fractional coordinates', len(borns))))
    if not (counts and lattice and positions) or len(elements) < len(counts[1].split()):
        print("ERROR!\nCould not read the structure from OUTCAR.")
        exit(1)
    lattice, positions = (np.array([re.findall(r'-?\d+\.\d+', line)[:3] for line in table[1].splitlines()], dtype=float)
                          for table in (lattice, positions))
    return epsilon, borns, (lattice, positions, repeat_elements(elements, counts[1].split()))


def read_vasprun(filepath):
    """Return epsilon, Z* and the initial structure from vasprun.xml."""
    try:
        root = ET.parse(filepath).getroot()
    except ET.ParseError as err:
        print(f"ERROR!\nFailed to parse vasprun.xml: {err}")
        exit(1)

    def read_array(path):
        return np.array([v.text.split() for v in root.findall(f"{path}/v")], dtype=float).reshape(-1, 3)

    epsilon = read_array(".//varray[@name='epsilon']")
    if len(epsilon) < 3:
        stop_missing("dielectric tensor", "vasprun.xml")
    borns = read_array(".//array[@name='born_charges']/set").reshape(-1, 3, 3)
    if len(borns) == 0:
        stop_missing("Born effective charges", "vasprun.xml")
    lattice = read_array("structure[@name='initialpos']/crystal/varray[@name='basis']")
    positions = read_array("structure[@name='initialpos']/varray[@name='positions']")
    elements = [row.find('c').text.strip() for row in root.findall("atominfo/array[@name='atoms']/set/rc")]
    if len(lattice) != 3 or len(positions) == 0 or not elements:
        print("ERROR!\nCould not read the structure from vasprun.xml.")
        exit(1)
    return epsilon[-3:], borns, (lattice, positions, elements)


def read_vaspout(filepath):
    """Return epsilon, Z* and the input structure from vaspout.h5."""
    try:
        import h5py
    except ImportError:
        print("ERROR!\nh5py is required to read vaspout.h5 (pip install h5py).")
        exit(1)

    with h5py.File(filepath, 'r') as f:
        names = [f'results/linear_response/{name}' for name in ('electron_dielectric_tensor', 'born_charges')]
        if not all(name in f for name in names):
            print("ERROR!\nvaspout.h5 does not contain Born effective charges and a dielectric tensor.\n"
                  "Run VASP with LEPSILON = .TRUE. (or LCALCEPS).")
            exit(1)
        epsilon, borns = f[names[0]][()], f[names[1]][()]
        poscar = {name: data[()] for name, data in f['input/poscar'].items() if hasattr(data, 'shape')}

    # A negative scale is the volume of the cell
    lattice, positions, scale = poscar['lattice_vectors'], poscar['position_ions'], float(poscar['scale'])
    lattice = lattice * (scale if scale > 0 else np.cbrt(-scale / abs(np.linalg.det(lattice))))
    if not poscar['direct_coordinates']:
        positions = positions * scale @ np.linalg.inv(lattice)
    elements = [name.decode().strip() for name in poscar['ion_types']]
    # vaspout.h5 has Z* transposed relative to OUTCAR and vasprun.xml
    return epsilon, borns.transpose(0, 2, 1), (lattice, positions, repeat_elements(elements, poscar['number_ion_types']))


def repeat_elements(elements, counts):
    """Return the element of every ion."""
    return [element for element, count in zip(elements, counts) for _ in range(int(count))]


def write_INCAR_LR(epsilon, borns):
    """Write the VASP tags; every line has one row of a tensor, as in OUTCAR (row = field direction)."""
    epsilon_text, borns_text = ('\\\n'.join('  '.join(f'{x:>12.8f}' for x in row) for tensor in tensors for row in tensor)
                                for tensors in ([epsilon], borns))
    with open('INCAR.LR', 'w') as o:
        o.write(f"PHON_DIELECTRIC = \\\n{epsilon_text}\n\nPHON_BORN_CHARGES = \\\n{borns_text}\n")


def symmetrize(epsilon, borns, lattice, positions, elements, symprec=1e-5):
    """Return the symmetrized epsilon, Z* of the independent atoms and their indexes, as phonopy does.

    Both are averaged over the symmetry operations, and the mean Z* is subtracted (acoustic sum rule).
    """
    import spglib
    numbers = np.array([sorted(set(elements)).index(element) + 1 for element in elements])
    dataset = spglib.get_symmetry_dataset((lattice, positions, numbers), symprec=symprec)
    if dataset is None:
        rotations, translations, equivalent = [np.eye(3)], [np.zeros(3)], range(len(numbers))
    else:
        # spglib 2.5 changed the dictionary to an object
        data = dataset if isinstance(dataset, dict) else vars(dataset)
        rotations, translations, equivalent = (data[key] for key in ('rotations', 'translations', 'equivalent_atoms'))

    new_epsilon, new_borns = np.zeros((3, 3)), np.zeros_like(borns)
    for rotation, translation in zip(rotations, translations):
        cartesian = lattice.T @ rotation @ np.linalg.inv(lattice.T)
        new_epsilon += cartesian @ epsilon @ np.linalg.inv(cartesian)
        # The atom at each new position
        shift = positions - (positions @ rotation.T + translation)[:, np.newaxis]
        distance = np.linalg.norm((shift - np.round(shift)) @ lattice, axis=2)
        distance[numbers[:, np.newaxis] != numbers] = np.inf
        new_borns[distance.argmin(axis=1)] += cartesian @ borns @ cartesian.T
    new_borns /= len(rotations)
    new_borns -= new_borns.mean(axis=0)
    if np.abs(borns - new_borns).max() > 0.1:
        print("WARNING! Symmetry of the Born effective charges is largely broken "
              "(change > 0.1 e after symmetrization).")
    independent = [i for i, first in enumerate(equivalent) if i == first]
    return new_epsilon / len(rotations), new_borns[independent], independent


def write_BORN(epsilon, borns, lattice, positions, elements):
    """Write the BORN file of phonopy, with phonopy, spglib or, without both, the raw tensors of all atoms."""
    try:
        from phonopy.structure.atoms import PhonopyAtoms
        from phonopy.file_IO import get_BORN_lines
        lines = get_BORN_lines(PhonopyAtoms(symbols=elements, cell=lattice, scaled_positions=positions), borns, epsilon)
    except ImportError:
        note = ''
        try:
            epsilon, borns, indexes = symmetrize(epsilon, borns, lattice, positions, elements)
            print("phonopy is not installed. BORN is symmetrized with spglib.")
        except ImportError:
            print("WARNING! phonopy and spglib are not installed.\n"
                  "BORN lists the raw (not symmetrized) epsilon and Z* of ALL atoms.\n"
                  "phonopy reads only the symmetry-independent atoms: "
                  "delete the lines of equivalent atoms before use.")
            indexes, note = range(len(borns)), ' (raw, not symmetrized)'
        lines = ['# epsilon and Z* of atoms ' + ' '.join(str(i + 1) for i in indexes) + note]
        lines += [('%13.8f ' * 9) % tuple(tensor.ravel()) for tensor in [epsilon, *borns]]
    with open('BORN', 'w') as o:
        o.write('\n'.join(lines) + '\n')


def main():
    """Read the file by its name or first bytes, and write INCAR.LR and BORN."""
    if '-h' in argv or '--help' in argv or len(argv) != 2:
        usage()

    filepath = argv[1]
    if not os.path.exists(filepath):
        print(f"ERROR!\nFile: {filepath} does not exist.")
        exit(1)
    with open(filepath, 'rb') as f:
        start = f.read(8)
    if filepath.endswith('.h5') or start == b'\x89HDF\r\n\x1a\n':
        read_file = read_vaspout
    elif filepath.endswith('.xml') or start.lstrip().startswith(b'<'):
        read_file = read_vasprun
    else:
        read_file = read_OUTCAR
    try:
        epsilon, borns, structure = read_file(filepath)
    except (OSError, KeyError, ValueError) as err:
        print(f"ERROR!\n{filepath} cannot be read ({err}).")
        exit(1)
    if len(structure[2]) != len(borns):
        print(f"ERROR!\nNumber of ions ({len(structure[2])}) does not match "
              f"number of Born charge tensors ({len(borns)}).")
        exit(1)

    write_INCAR_LR(epsilon, borns)
    write_BORN(epsilon, borns, *structure)


if __name__ == '__main__':
    main()
