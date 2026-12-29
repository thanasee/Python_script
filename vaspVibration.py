#!/usr/bin/env python

from sys import argv, exit
import os
import re
import readline
import numpy as np
import h5py
from ase import Atoms
from ase.io import read

# A complex number of VASP: 0.123456 -0.654321i
COMPLEX = re.compile(r'([-+]?\d+\.\d+(?:[eE][-+]?\d+)?)\s*([-+]\d+\.\d+(?:[eE][-+]?\d+)?)i')


def usage():
    """Print usage information and exit."""
    print("""
Usage: vaspVibration.py <POSCAR input> <input file> [scaling factor]
       vaspVibration.py <vaspout.h5> [scaling factor]

This script extracts vibrational modes and writes them in XSF format.
Supports VASP (OUTCAR: Γ modes of the dynamical matrix or phonon dispersion with PHON_NWRITE = -3;
vaspout.h5: phonon dispersion) and Phonopy (band.yaml/mesh.yaml/qpoints.yaml) outputs with write eigenvectors.
For a phonon dispersion, <POSCAR input> is the supercell POSCAR of the VASP run.
With vaspout.h5 the primitive cell is read from the file, so no POSCAR is needed.

This script was developed by Thanasee Thanasarnsurapong.
""")
    exit(0 if '-h' in argv or '--help' in argv else 1)


def read_text(filepath):
    """Return the text of a file."""
    if not os.path.exists(filepath):
        print(f"ERROR!\nFile: {filepath} does not exist.")
        exit(1)
    with open(filepath, 'r', errors='replace') as f:
        return f.read()


def read_structure(poscar_file):
    """Return the structure; format='vasp' is given, so any file name works."""
    read_text(poscar_file)
    try:
        return read(poscar_file, format='vasp')
    except Exception as err:
        print(f"ERROR!\nFile: {poscar_file} cannot be read as POSCAR ({err}).")
        exit(1)


def choose_qpoint(qpoints, labels, candidates, kind, source):
    """Return the index of a q-point; ask if there is more than one different candidate."""
    unique = []
    for i in candidates:
        if not unique or np.abs(qpoints[unique] - qpoints[i]).max(axis=1).min() > 1e-6:
            unique.append(i)
    if len(unique) == 1:
        return unique[0]

    print(f"\nFound {len(unique)} {kind} in {source}:")
    for n, i in enumerate(unique, start=1):
        print(f"  {n:>3d}) {labels[i]:<8s} [" + "".join(f"{x:10.6f}" for x in qpoints[i]) + " ]")
    while True:
        try:
            choice = int(input(f"Enter the q-point index (1 to {len(unique)}): "))
        except ValueError:
            print("ERROR! Must enter a number. Try again.")
            continue
        if 1 <= choice <= len(unique):
            return unique[choice - 1]
        print("ERROR! Index out of range. Try again.")


def get_displacements(eigenvectors, masses):
    """Return the real displacements (band, atom, xyz) = eigenvectors / sqrt(mass).

    The global phase of each mode is removed first; the sign of a real mode is kept.
    """
    modes = []
    for vector in eigenvectors:
        z = vector.flat[np.abs(vector).argmax()]
        if abs(z.real) < 1e-4 * abs(z):
            # Purely imaginary: a rounded -0 or +0 real part must not change the sign
            theta = np.sign(z.imag) * np.pi / 2
        else:
            theta = (np.angle(z) + np.pi / 2) % np.pi - np.pi / 2
        modes.append(vector * np.exp(-1j * theta))
    if np.abs(np.imag(modes)).max() > 1e-4:
        print("WARNING! Eigenvectors at this q-point are complex. Only the real part is written.")
    return np.real(modes) / np.sqrt(masses[:, np.newaxis])


def read_qpoint_labels(filepath, qpoints):
    """Return the labels of the q-points from a line-mode QPOINTS file ('' without a label)."""
    labels = [''] * len(qpoints)
    lines = read_text(filepath).splitlines() if os.path.exists(filepath) else []
    if len(lines) > 4 and lines[2].strip().lower().startswith('l') and lines[3].strip()[:1].lower() not in ('c', 'k'):
        for line in lines[4:]:
            match = re.match(r'\s*(\S+)\s+(\S+)\s+(\S+)\s+!?\s*(\S.*)', line)
            try:
                coordinate = [float(x) for x in match.groups()[:3]]
            except (AttributeError, ValueError):
                continue
            for i in np.flatnonzero(np.abs(qpoints - coordinate).max(axis=1) < 1e-4):
                labels[i] = match[4].strip()
    return labels


def get_dispersion_modes(lattice_matrix, symbols, positions_direct, qpoints, eigenvectors, source):
    """Choose a q-point of a VASP phonon dispersion; return the primitive cell and the displacements.

    The candidates are both ends of every segment and the points where the path turns.
    """
    steps = np.diff(qpoints, axis=0)
    lengths = np.linalg.norm(steps, axis=1)
    candidates = [i for i in range(len(qpoints)) if i in (0, len(qpoints) - 1) or min(lengths[i - 1:i + 1]) < 1e-6
                  or np.abs(steps[i - 1] / lengths[i - 1] - steps[i] / lengths[i]).max() > 1e-3]
    labels = read_qpoint_labels(os.path.join(os.path.dirname(os.path.abspath(source)), 'QPOINTS'), qpoints)
    kind = "q-points" if len(candidates) == len(qpoints) else "high-symmetry q-points"
    chosen = choose_qpoint(qpoints, labels, candidates, kind, source)

    # VASP eigenvectors belong to the stored positions, so moving an ion into the cell changes its phase
    shift = np.floor(positions_direct)
    structure = Atoms(symbols, scaled_positions=positions_direct - shift, cell=lattice_matrix, pbc=True)
    phase = np.exp(-2j * np.pi * shift @ qpoints[chosen])
    return structure, get_displacements(eigenvectors[chosen] * phase[:, np.newaxis], structure.get_masses())


def read_rows(text, title, skip=1):
    """Return the lines of numbers below a title, up to the first other line."""
    rows = []
    for line in text.partition(title)[2].splitlines()[skip:]:
        try:
            rows.append([float(x) for x in line.split()])
        except ValueError:
            break
        if not rows[-1]:
            rows.pop()
            break
    return rows


def read_outcar_dispersion(text, blocks, structure, source):
    """Return the primitive cell and the displacements of a phonon dispersion in OUTCAR (PHON_NWRITE = -3)."""
    _, title, cell = text.rpartition('Primitive cell\n')
    lattice, positions, ions = (read_rows(cell if title else "", name, skip) for name, skip in (
        ('direct lattice vectors', 1), ('position of ions in fractional coordinates', 1),
        ('ion indices of the primitive-cell ions', 2)))
    if len(lattice) < 3 or not ions or len(positions) < len(ions):
        print("ERROR!\nPrimitive cell not found in OUTCAR.")
        exit(1)
    n_atoms = len(ions)
    symbols = [structure.symbols[int(ion) - 1] for _, ion in ions]

    qpoints = np.array([block.splitlines()[1].split()[1:4] for block in blocks], dtype=float)
    try:
        # Each block has 3N lines (x, y, z of ion 1, ...) with one complex number per band
        eigenvectors = np.array([COMPLEX.findall(block) for block in blocks], dtype=float) @ [1, 1j]
        eigenvectors = eigenvectors.reshape(len(blocks), n_atoms, 3, -1).transpose(0, 3, 1, 2)
    except ValueError:
        print("ERROR!\nUnexpected eigenvector layout in the OUTCAR phonon dispersion.")
        exit(1)
    return get_dispersion_modes(np.array(lattice)[:3, :3], symbols, np.array(positions[:n_atoms]), qpoints,
                                eigenvectors, source)


def read_modes_outcar(filepath, structure):
    """Return the structure, the displacements and True if the modes are in ascending order.

    OUTCAR can have the modes at Gamma (highest first) and a phonon dispersion (lowest first).
    """
    text = read_text(filepath)
    n_ions = re.search(r'NIONS =\s*(\d+)', text)
    if not n_ions:
        print("ERROR!\n'NIONS' not found in OUTCAR.")
        exit(1)
    if int(n_ions[1]) != len(structure):
        print("ERROR!\nShape mismatch between eigenvectors and atomic positions.")
        exit(1)

    # The dispersion section ends at a line of dashes
    sections = re.split(r'\n *Phonons *\n', text)
    blocks = re.split(r'\n *-+ *(?:\n|$)', sections[-1])[0].split('q-point No.')[1:] if len(sections) > 1 else []
    has_dispersion = any(COMPLEX.search(block) for block in blocks)
    if len(sections) > 1 and not has_dispersion:
        print("WARNING! Phonon dispersion in OUTCAR has no eigenvectors (needs PHON_NWRITE = -3 or vaspout.h5).")
    _, has_gamma, gamma = text.rpartition('Eigenvectors and eigenvalues of the dynamical matrix')
    if has_dispersion and has_gamma:
        print("""
Found both Γ modes and phonon dispersion in OUTCAR
  1) Γ modes of the dynamical matrix (POSCAR cell)
  2) Phonon dispersion (primitive cell)""")
        while (choice := input("Enter choice: ").strip()) not in ('1', '2'):
            print("ERROR! Must choose 1 or 2. Try again.")
        has_dispersion = choice == '2'
    if has_dispersion:
        return (*read_outcar_dispersion(text, blocks, structure, filepath), True)

    # A mode has a frequency line, a title line and one line per ion: X Y Z dx dy dz
    mode = re.compile(r'\s*\d+ f(?:  |/i)=.*2PiTHz.*\n.*\n((?:.*\n){%d})' % len(structure))
    position, modes = gamma.find('\n', gamma.find('\n') + 1), []
    while match := mode.match(gamma, max(position, 0)):
        modes.append([line.split()[3:6] for line in match[1].splitlines()])
        position = match.end()
    try:
        modes = np.array(modes, dtype=float).reshape(-1, len(structure), 3)
    except ValueError:
        modes = []
    if len(modes) == 0:
        print("ERROR!\nEigenvector block not found in OUTCAR.")
        exit(1)
    return structure, modes / np.sqrt(structure.get_masses()[:, np.newaxis]), False


def read_modes_h5(filepath):
    """Return the primitive cell and the displacements of the phonon dispersion in vaspout.h5."""
    if not os.path.exists(filepath):
        print(f"ERROR!\nFile: {filepath} does not exist.")
        exit(1)
    with h5py.File(filepath, 'r') as f:
        if 'results/phonons/eigenvectors' not in f:
            print("ERROR!\nNo phonon dispersion (LPHON_DISPERSION) found in vaspout.h5.")
            exit(1)
        group = f['results/phonons']
        # (q-point, band, ion, xyz, real and imaginary part)
        eigenvectors, qpoints = group['eigenvectors'][()] @ [1, 1j], group['qpoint_coords'][()]
        cell = {key: group[f'primitive/{key}'][()] for key in ('lattice_vectors', 'scale', 'position_ions',
                                                               'ion_types', 'number_ion_types')}
    symbols = [name.decode().strip() for name, count in zip(cell['ion_types'], cell['number_ion_types'])
               for _ in range(count)]
    return get_dispersion_modes(cell['lattice_vectors'] * cell['scale'], symbols, cell['position_ions'], qpoints,
                                eigenvectors, filepath)


def read_list(text, key):
    """Return the items of a list ('- item' lines) below a key of a yaml file."""
    match = re.search(rf'^{key}:.*\n((?: *- .*\n)*)', text, re.MULTILINE)
    return [line.strip()[1:].strip() for line in match[1].splitlines()] if match else []


def read_modes_phonopy(filepath, structure):
    """Return the displacements at a q-point of band.yaml, mesh.yaml or qpoints.yaml of phonopy."""
    header, _, body = read_text(filepath).partition('phonon:')
    blocks = body.split('q-position:')[1:]
    if not blocks:
        print("ERROR!\nNo q-point data found in YAML file.")
        exit(1)
    qpoints = np.array([block.split(']')[0].strip(' [').split(',') for block in blocks], dtype=float)
    labels = [re.search(r'\n *label: *(.*)|$', block.partition('band:')[0])[1] or '' for block in blocks]
    labels = [label.strip(' \'"') for label in labels]

    # In band.yaml, both ends of every segment are the high-symmetry points
    sizes = [int(size) for size in read_list(header, 'segment_nqpoint')]
    is_band = sum(sizes) == len(blocks)
    candidates = range(len(blocks))
    if is_band:
        candidates = [i for end, size in zip(np.cumsum(sizes), sizes) for i in (end - size, end - 1)]
        # Phonopy 4 writes the labels in the header, as one [start, end] pair per segment
        names = [name.strip(' \'"') for pair in read_list(header, 'labels') for name in pair.strip('[] ').split(',')]
        if len(names) == len(candidates):
            for i, name in zip(candidates, names):
                labels[i] = labels[i] or name
    chosen = choose_qpoint(qpoints, labels, candidates, "high-symmetry q-points" if is_band else "q-points", filepath)

    # Each component of an eigenvector is written as [ real, imaginary ]
    n_bands = blocks[chosen].count('frequency:')
    pairs = re.findall(r'\[ *([^][, ]+) *, *([^][, ]+) *\]', blocks[chosen].partition('band:')[2])
    if not pairs:
        print("ERROR!\nNo eigenvectors found in YAML file. Rerun Phonopy with --eigenvectors.")
        exit(1)
    if len(pairs) != 3 * n_bands * len(structure):
        print("ERROR!\nShape mismatch between eigenvectors and atomic positions.")
        exit(1)
    eigenvectors = (np.array(pairs, dtype=float) @ [1, 1j]).reshape(n_bands, len(structure), 3)
    # Bloch phase exp(2 pi i q.r) at the positions that are written, also for atoms outside the cell
    phase = np.exp(2j * np.pi * structure.get_scaled_positions(wrap=False) @ qpoints[chosen])
    return get_displacements(eigenvectors * phase[:, np.newaxis], structure.get_masses())


def write_xsf(filepath, structure, displacements):
    """Write one mode: the cell, and the position and the displacement of every atom."""
    number = "{:20.16f}".format
    lines = ["CRYSTAL", "PRIMVEC"] + [" ".join(map(number, vector)) for vector in structure.cell]
    lines += ["PRIMCOORD", f"{len(structure):3d} 1"]
    lines += [f"{symbol:3s}" + " ".join(map(number, [*position, *displacement])) for symbol, position, displacement
              in zip(structure.get_chemical_symbols(), structure.positions, displacements)]
    with open(filepath, 'w') as o:
        o.write("\n".join(lines))


def main():
    """Read the modes and write every mode to mode_N.xsf (N = 1 is the lowest frequency)."""
    # The structure file is not needed before vaspout.h5
    files = argv[1:2] if len(argv) > 1 and argv[1].endswith(".h5") else argv[1:3]
    options = argv[1 + len(files):]
    is_complete = len(files) == 2 or (files and files[0].endswith(".h5"))
    if '-h' in argv or '--help' in argv or not is_complete or len(options) > 1:
        usage()
    try:
        scale = float(np.asarray_chkfinite(options or ["1"], dtype=float)[0])
    except ValueError:
        print(f"ERROR! Scaling factor '{options[0]}' is not a number.")
        usage()

    is_ascending = True
    if files[-1].endswith(".h5"):
        if len(files) == 2:
            print(f"WARNING! {files[0]} is not used: the primitive cell is read from {files[1]}.")
        structure, modes = read_modes_h5(files[-1])
    else:
        structure = read_structure(files[0])
        if files[1].endswith(".yaml"):
            modes = read_modes_phonopy(files[1], structure)
        else:
            structure, modes, is_ascending = read_modes_outcar(files[1], structure)

    digits = len(str(len(modes)))
    for number, mode in enumerate(modes if is_ascending else modes[::-1], start=1):
        write_xsf(f"mode_{number:0{digits}d}.xsf", structure, mode * scale)


if __name__ == '__main__':
    main()
