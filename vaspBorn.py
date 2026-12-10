#!/usr/bin/env python

from sys import argv, exit
import os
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
    exit(0)


def read_OUTCAR(filepath):
    """Read Born effective charges and static dielectric tensor from OUTCAR.

    Parses the OUTCAR written by a VASP DFPT run (LEPSILON=.TRUE.).
    The ion-clamped (electronic) dielectric tensor is read from the
    ``MACROSCOPIC STATIC DIELECTRIC TENSOR (including local field effects
    in DFT)`` block.  Born effective charges are read from the
    ``BORN EFFECTIVE CHARGES`` block.

    Parameters
    ----------
    filepath : str
        Path to the OUTCAR file.

    Returns
    -------
    dielectric : numpy.ndarray, shape (3, 3)
        Ion-clamped dielectric tensor, dimensionless.
    born_charges : numpy.ndarray, shape (NIONS, 3, 3)
        Born effective charge tensor for each ion, in units of
        elementary charge (e).
    nions : int
        Number of ions in the cell.
    cell : tuple
        (lattice, fractional positions, symbols) of the initial structure.
    """

    with open(filepath, 'r') as f:
        lines = f.readlines()

    # ── Dielectric tensor ─────────────────────────────────────────────────────
    # Match the DFT local-field block only; the "excluding local field
    # effects" and "IONIC CONTRIBUTION" blocks share the same prefix.
    dielectric = None
    i = 0
    while i < len(lines):
        if ('MACROSCOPIC STATIC DIELECTRIC TENSOR' in lines[i]
                and 'including local field effects in DFT' in lines[i]):
            # Skip the header line and the separator line
            j = i + 2
            block = []
            while j < len(lines) and len(block) < 3:
                parts = lines[j].split()
                if len(parts) == 3:
                    try:
                        block.append([float(x) for x in parts])
                    except ValueError:
                        pass
                j += 1
            if len(block) == 3:
                dielectric = np.array(block)
        i += 1

    if dielectric is None:
        print("ERROR!\nNo dielectric tensor found in OUTCAR.\n"
              "Make sure the calculation used LEPSILON=.TRUE.")
        exit(1)

    # ── Born effective charges ────────────────────────────────────────────────
    born_charges = []
    i = 0
    while i < len(lines):
        if 'BORN EFFECTIVE CHARGES' in lines[i] and 'ion' not in lines[i].lower():
            # Format: header, blank/separator, then repeated:
            #   "ion   N"
            #   "   1  Zxx  Zxy  Zxz"
            #   "   2  Zyx  Zyy  Zyz"
            #   "   3  Zzx  Zzy  Zzz"
            j = i + 1
            # Skip separator lines
            while j < len(lines) and lines[j].strip().startswith('-'):
                j += 1
            while j < len(lines):
                # Check for "ion   N" marker
                if lines[j].strip().lower().startswith('ion'):
                    # Read the 3×3 tensor for this ion
                    tensor = []
                    k = j + 1
                    while k < len(lines) and len(tensor) < 3:
                        parts = lines[k].split()
                        if len(parts) == 4:
                            try:
                                tensor.append([float(x) for x in parts[1:4]])
                            except ValueError:
                                pass
                        k += 1
                    if len(tensor) == 3:
                        born_charges.append(np.array(tensor))
                    j = k
                elif lines[j].strip().startswith('-') or not lines[j].strip():
                    j += 1
                else:
                    break
            break
        i += 1

    if not born_charges:
        print("ERROR!\nNo Born effective charges found in OUTCAR.\n"
              "Make sure the calculation used LEPSILON=.TRUE.")
        exit(1)

    nions = len(born_charges)
    born_charges = np.array(born_charges)  # shape (NIONS, 3, 3)

    # ── Structure (first occurrence = initial structure) ──────────────────────
    types, counts, lattice, positions = [], None, None, None
    for i, line in enumerate(lines):
        if 'VRHFIN' in line:
            types.append(line.split('=')[1].split(':')[0].strip())
        elif 'ions per type' in line and counts is None:
            counts = [int(x) for x in line.split('=')[1].split()]
        elif 'direct lattice vectors' in line and lattice is None:
            lattice = [[float(x) for x in lines[i + k].split()[:3]] for k in (1, 2, 3)]
        elif 'position of ions in fractional coordinates' in line and positions is None:
            positions = [[float(x) for x in lines[i + k].split()[:3]] for k in range(1, nions + 1)]

    if counts is None or lattice is None or positions is None or len(types) < len(counts):
        print("ERROR!\nCould not read the structure from OUTCAR.")
        exit(1)

    symbols = [s for s, n in zip(types, counts) for _ in range(n)]
    if len(symbols) != nions:
        print(f"ERROR!\nNumber of ions ({len(symbols)}) does not match "
              f"number of Born charge tensors ({nions}).")
        exit(1)

    return dielectric, born_charges, nions, (lattice, positions, symbols)


def read_vasprun(filepath):
    """Read Born effective charges and static dielectric tensor from vasprun.xml.

    Parses the vasprun.xml produced by a VASP DFPT run (LEPSILON=.TRUE.).
    The ion-clamped (electronic) dielectric tensor is read from the
    ``<varray name="epsilon">`` block.  Born effective charges are read
    from the ``<array name="born_charges">`` block.

    Parameters
    ----------
    filepath : str
        Path to the vasprun.xml file.

    Returns
    -------
    dielectric : numpy.ndarray, shape (3, 3)
        Ion-clamped dielectric tensor, dimensionless.
    born_charges : numpy.ndarray, shape (NIONS, 3, 3)
        Born effective charge tensor for each ion, in units of
        elementary charge (e).
    nions : int
        Number of ions in the cell.
    cell : tuple
        (lattice, fractional positions, symbols) of the initial structure.
    """

    try:
        tree = ET.parse(filepath)
    except ET.ParseError as err:
        print(f"ERROR!\nFailed to parse vasprun.xml: {err}")
        exit(1)

    root = tree.getroot()

    # ── Dielectric tensor ─────────────────────────────────────────────────────
    # <varray name="epsilon"> holds the ion-clamped (electronic) dielectric
    # tensor written by LEPSILON=.TRUE.
    dielectric = None

    for varray in root.iter('varray'):
        if varray.get('name') == 'epsilon':
            rows = []
            for v in varray.findall('v'):
                rows.append([float(x) for x in v.text.split()])
            if len(rows) == 3:
                dielectric = np.array(rows)

    if dielectric is None:
        print("ERROR!\nNo dielectric tensor found in vasprun.xml.\n"
              "Make sure the calculation used LEPSILON=.TRUE.")
        exit(1)

    # ── Born effective charges ────────────────────────────────────────────────
    # Located in <array name="born_charges"> under <calculation>
    born_charges = []

    for array in root.iter('array'):
        if array.get('name') == 'born_charges':
            for set_elem in array.iter('set'):
                tensor = []
                for v in set_elem.findall('v'):
                    tensor.append([float(x) for x in v.text.split()])
                if len(tensor) == 3:
                    born_charges.append(np.array(tensor))

    if not born_charges:
        print("ERROR!\nNo Born effective charges found in vasprun.xml.\n"
              "Make sure the calculation used LEPSILON=.TRUE.")
        exit(1)

    nions = len(born_charges)
    born_charges = np.array(born_charges)  # shape (NIONS, 3, 3)

    # ── Structure ─────────────────────────────────────────────────────────────
    structure = root.find("structure[@name='initialpos']")
    atoms = root.find("atominfo/array[@name='atoms']/set")
    if structure is None or atoms is None:
        print("ERROR!\nCould not read the structure from vasprun.xml.")
        exit(1)

    lattice = [[float(x) for x in v.text.split()]
               for v in structure.find("crystal/varray[@name='basis']")]
    positions = [[float(x) for x in v.text.split()]
                 for v in structure.find("varray[@name='positions']")]
    symbols = [rc.find('c').text.strip() for rc in atoms]

    if len(symbols) != nions:
        print(f"ERROR!\nNumber of ions ({len(symbols)}) does not match "
              f"number of Born charge tensors ({nions}).")
        exit(1)

    return dielectric, born_charges, nions, (lattice, positions, symbols)


def read_vaspout(filepath):
    """Read Born effective charges and static dielectric tensor from vaspout.h5.

    Follows phonopy's get_born_vaspout(). The ion-clamped dielectric tensor
    is results/linear_response/electron_dielectric_tensor. Born effective
    charges are results/linear_response/born_charges, stored transposed
    relative to vasprun.xml and OUTCAR, so each tensor is transposed back.
    The structure comes from input/poscar. h5py is needed only here.

    Parameters
    ----------
    filepath : str
        Path to the vaspout.h5 file.

    Returns
    -------
    dielectric : numpy.ndarray, shape (3, 3)
        Ion-clamped dielectric tensor, dimensionless.
    born_charges : numpy.ndarray, shape (NIONS, 3, 3)
        Born effective charge tensor for each ion, in units of
        elementary charge (e), in the same orientation as vasprun.xml.
    nions : int
        Number of ions in the cell.
    cell : tuple
        (lattice, fractional positions, symbols) of the input structure.
    """

    try:
        import h5py
    except ImportError:
        print("ERROR!\nh5py is required to read vaspout.h5 (pip install h5py).")
        exit(1)

    with h5py.File(filepath, 'r') as f:
        linear_response = f.get('results/linear_response')
        if (linear_response is None or 'born_charges' not in linear_response
                or 'electron_dielectric_tensor' not in linear_response):
            print("ERROR!\nvaspout.h5 does not contain Born effective charges and a dielectric tensor.\n"
                  "Run VASP with LEPSILON = .TRUE. (or LCALCEPS).")
            exit(1)

        # born_charges[i] is stored as Z*^T relative to vasprun.xml/OUTCAR
        born_charges = np.array(linear_response['born_charges'][()]).transpose(0, 2, 1)
        dielectric = np.array(linear_response['electron_dielectric_tensor'][()])

        poscar = f['input/poscar']
        scale = float(poscar['scale'][()])
        lattice = np.array(poscar['lattice_vectors'][()])
        if scale < 0:
            # Negative scale is the target volume
            lattice = lattice * (abs(scale) / abs(np.linalg.det(lattice))) ** (1. / 3.)
        else:
            lattice = lattice * scale

        positions = np.array(poscar['position_ions'][()])
        if not int(poscar['direct_coordinates'][()]):
            positions = (positions * scale) @ np.linalg.inv(lattice)

        types = [t.decode().strip() if isinstance(t, bytes) else str(t).strip()
                 for t in poscar['ion_types'][()]]
        counts = poscar['number_ion_types'][()]
        symbols = [t for t, n in zip(types, counts) for _ in range(int(n))]

    nions = len(born_charges)
    if len(symbols) != nions:
        print(f"ERROR!\nNumber of ions ({len(symbols)}) does not match "
              f"number of Born charge tensors ({nions}).")
        exit(1)

    return dielectric, born_charges, nions, (lattice.tolist(), positions.tolist(), symbols)


def format_val(x):
    """Format a single float value for INCAR.LR output.

    Parameters
    ----------
    x : float
        Value to format.

    Returns
    -------
    str
        String representation with 8 decimal places.
    """

    return f'{x:>12.8f}'


def write_INCAR_LR(dielectric, born_charges, nions, output_file='INCAR.LR'):
    """Write PHON_DIELECTRIC and PHON_BORN_CHARGES tags to INCAR.LR.

    The output format follows the Phono3py INCAR backslash-continuation
    convention.  Each tag is written as::

        PHON_DIELECTRIC = \\
        e00  e10  e20 \\
        e01  e11  e21 \\
        e02  e12  e22

        PHON_BORN_CHARGES = \\
        Z1_00  Z1_10  Z1_20 \\
        ...
        ZN_02  ZN_12  ZN_22

    where columns of each tensor are written as successive lines
    (i.e. line i contains column i: ``tensor[:, i]``), matching the
    format expected by Phono3py.

    Parameters
    ----------
    dielectric : numpy.ndarray, shape (3, 3)
        Static dielectric tensor, dimensionless.
    born_charges : numpy.ndarray, shape (NIONS, 3, 3)
        Born effective charge tensors, in units of elementary charge (e).
    nions : int
        Number of ions in the cell.
    output_file : str, optional
        Path to the output file.  Default is ``'INCAR.LR'``.
    """

    lines = []

    # ── PHON_DIELECTRIC ───────────────────────────────────────────────────────
    lines.append('PHON_DIELECTRIC = \\')
    dielectric_strings = []
    for i in range(3):
        dielectric_strings.append('  '.join(map(format_val, dielectric[:, i])))
    lines.append('\\\n'.join(dielectric_strings))
    lines.append('')

    # ── PHON_BORN_CHARGES ─────────────────────────────────────────────────────
    lines.append('PHON_BORN_CHARGES = \\')
    born_strings = []
    for b in born_charges:
        for i in range(3):
            born_strings.append('  '.join(map(format_val, b[:, i])))
    lines.append('\\\n'.join(born_strings))
    lines.append('')

    with open(output_file, 'w') as f:
        f.write('\n'.join(lines))


def symmetrize_born(dielectric, born_charges, cell, symprec=1e-5):
    """Symmetrize epsilon and Z* with spglib, following phonopy's get_BORN_lines.

    The DFPT cell is taken as the primitive cell.  epsilon is averaged over
    the point group; each Z* is averaged over the space-group operations
    (R Z R^-1 carried onto the mapped atom), then the mean Z* is subtracted
    so that the charges sum to zero (acoustic sum rule).

    Parameters
    ----------
    dielectric : numpy.ndarray, shape (3, 3)
        Dielectric tensor.
    born_charges : numpy.ndarray, shape (NIONS, 3, 3)
        Born effective charge tensors.
    cell : tuple
        (lattice, fractional positions, symbols) of the DFPT cell.
    symprec : float, optional
        Symmetry tolerance in Angstrom.  Default is 1e-5 (phonopy default).

    Returns
    -------
    tuple or None
        (epsilon, Z* of the independent atoms, indices of the independent
        atoms), or None if spglib is not installed.
    """

    try:
        import spglib
    except ImportError:
        return None

    lattice = np.array(cell[0], dtype=float)
    positions = np.array(cell[1], dtype=float)
    symbols = cell[2]
    numbers = np.array([sorted(set(symbols)).index(s) + 1 for s in symbols])
    nions = len(symbols)

    dataset = spglib.get_symmetry_dataset((lattice, positions, numbers), symprec=symprec)
    if dataset is None:
        # No symmetry found: identity only, every atom is independent
        rotations = np.array([np.eye(3, dtype=int)])
        translations = np.zeros((1, 3))
        equivalent_atoms = np.arange(nions)
    elif hasattr(dataset, 'rotations'):     # spglib >= 2.5 (dataset object)
        rotations = np.array(dataset.rotations)
        translations = np.array(dataset.translations)
        equivalent_atoms = np.array(dataset.equivalent_atoms)
    else:                                   # older spglib (dict)
        rotations = np.array(dataset['rotations'])
        translations = np.array(dataset['translations'])
        equivalent_atoms = np.array(dataset['equivalent_atoms'])

    # Fractional rotation R -> Cartesian S = L^T R (L^T)^-1 (lattice vectors as rows of L)
    LT = lattice.T
    LT_inv = np.linalg.inv(LT)

    # ── Dielectric tensor: average over the point group ───────────────────────
    point_group = np.unique(rotations, axis=0)
    epsilon = np.zeros((3, 3))
    for r in point_group:
        S = LT @ r @ LT_inv
        epsilon += S @ dielectric @ np.linalg.inv(S)
    epsilon /= len(point_group)

    # ── Born charges: average over the space group ────────────────────────────
    borns = np.zeros_like(born_charges, dtype=float)
    for r, t in zip(rotations, translations):
        S = LT @ r @ LT_inv
        new_positions = positions @ r.T + t
        for i, p in enumerate(new_positions):
            diff = positions - p
            diff -= np.round(diff)
            dist = np.linalg.norm(diff @ lattice, axis=1)
            dist[numbers != numbers[i]] = np.inf
            j = np.argmin(dist)
            borns[j] += S @ born_charges[i] @ S.T
    borns /= len(rotations)
    borns -= borns.mean(axis=0)  # acoustic sum rule: sum of Z* = 0

    if np.abs(born_charges - borns).max() > 0.1:
        print("WARNING! Symmetry of the Born effective charges is largely broken "
              "(change > 0.1 e after symmetrization).")

    independent = [i for i, e in enumerate(equivalent_atoms) if i == e]

    return epsilon, borns[independent], independent


def format_BORN(epsilon, borns, indices, note=''):
    """Return the lines of a phonopy BORN file.

    Line 1 is a comment (phonopy then uses its default unit conversion
    factor), line 2 holds the 9 components of epsilon, and each following
    line holds the 9 components of Z* of one atom (row by row).

    Parameters
    ----------
    epsilon : numpy.ndarray, shape (3, 3)
        Dielectric tensor.
    borns : numpy.ndarray, shape (N, 3, 3)
        Born effective charge tensors of the listed atoms.
    indices : list of int
        0-based indices of the listed atoms.
    note : str, optional
        Text appended to the comment line.

    Returns
    -------
    list of str
    """

    lines = ['# epsilon and Z* of atoms ' + ' '.join(str(i + 1) for i in indices) + note]
    lines.append(('%13.8f ' * 9) % tuple(np.ravel(epsilon)))
    for z in borns:
        lines.append(('%13.8f ' * 9) % tuple(np.ravel(z)))

    return lines


def write_BORN(dielectric, born_charges, cell, output_file='BORN'):
    """Write phonopy BORN: symmetrized epsilon and Z* of independent atoms (phonopy-vasp-born format).

    Uses phonopy if installed, otherwise spglib with the same symmetrization.
    Without either, the raw epsilon and Z* of all atoms are written and a
    WARNING is printed, because phonopy reads only the independent atoms.
    """

    lattice, positions, symbols = cell

    try:
        from phonopy.structure.atoms import PhonopyAtoms
        from phonopy.file_IO import get_BORN_lines
    except ImportError:
        result = symmetrize_born(dielectric, born_charges, cell)
        if result is not None:
            print("phonopy is not installed. BORN is symmetrized with spglib.")
            lines = format_BORN(*result)
        else:
            print("WARNING! phonopy and spglib are not installed.\n"
                  "BORN lists the raw (not symmetrized) epsilon and Z* of ALL atoms.\n"
                  "phonopy reads only the symmetry-independent atoms: "
                  "delete the lines of equivalent atoms before use.")
            lines = format_BORN(dielectric, born_charges, range(len(born_charges)),
                                ' (raw, not symmetrized)')
    else:
        unitcell = PhonopyAtoms(symbols=symbols, cell=lattice, scaled_positions=positions)
        lines = get_BORN_lines(unitcell, born_charges, dielectric)

    with open(output_file, 'w') as f:
        f.write('\n'.join(lines) + '\n')


def main():
    """
    Parse arguments, read the specified VASP output file, extract the dielectric tensor and Born effective charges, and write INCAR.LR and BORN.
    """

    if '-h' in argv or '--help' in argv or len(argv) != 2:
        usage()

    filepath = argv[1]

    if not os.path.exists(filepath):
        print(f"ERROR!\nFile: {filepath} does not exist.")
        exit(1)

    filename = os.path.basename(filepath)
    with open(filepath, 'rb') as f:
        is_hdf5 = f.read(8) == b'\x89HDF\r\n\x1a\n'

    # Dispatch by filename
    if filename.endswith('.h5') or is_hdf5:
        dielectric, born_charges, nions, cell = read_vaspout(filepath)
    elif filename == 'vasprun.xml':
        dielectric, born_charges, nions, cell = read_vasprun(filepath)
    elif filename == 'OUTCAR':
        dielectric, born_charges, nions, cell = read_OUTCAR(filepath)
    else:
        # Try to detect by content
        with open(filepath, 'r') as f:
            first_line = f.readline()
        if first_line.strip().startswith('<'):
            dielectric, born_charges, nions, cell = read_vasprun(filepath)
        else:
            dielectric, born_charges, nions, cell = read_OUTCAR(filepath)

    write_INCAR_LR(dielectric, born_charges, nions)
    write_BORN(dielectric, born_charges, cell)


if __name__ == '__main__':
    main()
