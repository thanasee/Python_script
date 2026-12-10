#!/usr/bin/env python

from sys import argv, exit
import os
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


def _looks_like_grid_header(line, expected_ngrid=None):
    """Check whether a line is an 'NGXF NGYF NGZF' grid header.

    Parameters
    ----------
    line : str
        Line to test.
    expected_ngrid : tuple of int, optional
        If given, the three values must also match it.

    Returns
    -------
    bool
        True if ``line`` holds three positive integers (matching
        ``expected_ngrid`` when given).
    """
    tokens = line.split()
    if len(tokens) != 3 or not all(t.isdigit() for t in tokens):
        return False
    dims = tuple(int(t) for t in tokens)
    if any(d <= 0 for d in dims):
        return False
    if expected_ngrid is not None and dims != expected_ngrid:
        return False
    return True


def _read_grid_block(lines, line_idx):
    """Read one density grid block from a CHGCAR.

    Parameters
    ----------
    lines : list of str
        File contents.
    line_idx : int
        Index of the 'NGXF NGYF NGZF' header line.

    Returns
    -------
    ngrid : tuple of int
        Grid dimensions (NGXF, NGYF, NGZF).
    grid : ndarray, shape ngrid
        Values reshaped in Fortran order (x fastest), as VASP writes them.
    line_idx : int
        Index of the first line after the block.
    """
    ngrid = tuple(int(x) for x in lines[line_idx].split()[:3])
    n_values = ngrid[0] * ngrid[1] * ngrid[2]
    line_idx += 1

    values = []
    while len(values) < n_values:
        values.extend(float(x) for x in lines[line_idx].split())
        line_idx += 1

    if len(values) != n_values:
        print(f"ERROR! Grid block declared {n_values} values "
              f"(NGXF*NGYF*NGZF = {ngrid}) but {len(values)} were read.")
        exit(1)

    grid = np.array(values[:n_values]).reshape(ngrid, order='F')
    return ngrid, grid, line_idx


def _skip_augmentation(lines, line_idx, total_atoms):
    """Skip a PAW 'augmentation occupancies' block if one follows a grid.

    Parameters
    ----------
    lines : list of str
        File contents.
    line_idx : int
        Index of the first line after a density grid.
    total_atoms : int
        Number of atoms (one augmentation sub-block per atom).

    Returns
    -------
    line_idx : int
        Index after the block, or unchanged if no block is present.
    """
    peek = line_idx
    while peek < len(lines) and lines[peek].strip() == '':
        peek += 1
    if peek >= len(lines) or not lines[peek].strip().lower().startswith('augmentation occupancies'):
        return line_idx

    line_idx = peek
    for _ in range(total_atoms):
        header = lines[line_idx].split()
        n_values = int(header[-1])
        line_idx += 1
        count = 0
        while count < n_values:
            count += len(lines[line_idx].split())
            line_idx += 1
    return line_idx


def _detect_spin(lines, line_idx, ngrid, total_atoms):
    """Detect whether more density blocks follow the total density, without reading them.

    In a spin-polarized CHGCAR the first augmentation block is followed by a
    line of per-atom magnetic moments (N values; 3N values for a non-collinear
    run) and then the next 'NGXF NGYF NGZF' header. Only these few lines are
    scanned; the magnetization grids themselves are never parsed.

    Parameters
    ----------
    lines : list of str
        File contents.
    line_idx : int
        Index of the first line after the total density (and its augmentation).
    ngrid : tuple of int
        Grid dimensions the next header must match.
    total_atoms : int
        Number of atoms, used to tell N from 3N moments.

    Returns
    -------
    ispin : int
        1 if no further density block, else 2.
    noncollinear : bool
        True if the moment line holds 3N values (LNONCOLLINEAR/LSORBIT).
    """
    n_moments = 0
    for peek in range(line_idx, len(lines)):
        if _looks_like_grid_header(lines[peek], ngrid):
            noncollinear = (total_atoms > 0 and n_moments == 3 * total_atoms)
            return 2, noncollinear
        tokens = lines[peek].split()
        try:
            [float(t) for t in tokens]
        except ValueError:
            return 1, False
        n_moments += len(tokens)
        if n_moments > 3 * total_atoms:
            # More numbers than a moment line can hold: not a moment line
            return 1, False
    return 1, False


def read_CHGCAR(filepath):
    """Read a CHGCAR-format volumetric file (CHGCAR, CHG, PARCHG).

    Parameters
    ----------
    filepath : str
        Path to the file (VASP4/5/6 header).

    Returns
    -------
    chgcar : dict
        Keys: lattice_matrix, elements, atom_counts, total_atoms,
        positions_direct, ngrid, ispin (1 or 2), noncollinear (bool),
        density_tot.

    Notes
    -----
    Grid values are returned as stored, rho(r) * V_cell, so they can be
    written back out with no renormalization. Only the first block, the
    total density, is read: it is the total charge for ISPIN = 1, ISPIN = 2
    and non-collinear (LSORBIT/LNONCOLLINEAR) files alike. Magnetization
    blocks are detected (ispin, noncollinear) but not parsed.
    """
    if not os.path.exists(filepath):
        print(f"ERROR!\nFile: {filepath} does not exist.")
        exit(1)

    with open(filepath, 'r') as f:
        lines = f.readlines()

    # ---- structural header (same layout as POSCAR) ----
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

    total_atoms = sum(atom_counts)
    position_stop = position_start + total_atoms
    positions = np.array([[float(x) for x in lines[i].split()[:3]]
                          for i in range(position_start, position_stop)])
    # CHGCAR atomic positions are always Direct (fractional) coordinates.
    positions_direct = positions % 1.0

    # ---- volumetric grid(s) ----
    line_idx = position_stop
    while lines[line_idx].strip() == '':
        line_idx += 1

    ngrid, density_tot, line_idx = _read_grid_block(lines, line_idx)
    line_idx = _skip_augmentation(lines, line_idx, total_atoms)

    # Further blocks are magnetization only; detect them for reporting, do not read them
    ispin, noncollinear = _detect_spin(lines, line_idx, ngrid, total_atoms)

    return {"lattice_matrix":    lattice_matrix,
            "elements":          elements,
            "atom_counts":       atom_counts,
            "total_atoms":       total_atoms,
            "positions_direct":  positions_direct,
            "ngrid":             ngrid,
            "ispin":             ispin,
            "noncollinear":      noncollinear,
            "density_tot":       density_tot}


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


def write_CHGCAR(filepath, lattice_matrix, elements, atom_counts,
                 positions_direct, ngrid, density_tot, density_mag=None):
    """Write a CHGCAR-format file with one or two density grids.

    Parameters
    ----------
    filepath : str
        Output path.
    lattice_matrix : ndarray, shape (3, 3)
        Lattice vectors (Å) as rows.
    elements : list of str
        Element symbols.
    atom_counts : list of int
        Atoms per element.
    positions_direct : ndarray, shape (N, 3)
        Fractional coordinates.
    ngrid : tuple of int
        Grid dimensions.
    density_tot : ndarray
        Total density, rho(r) * V_cell.
    density_mag : ndarray, optional
        Magnetization density; written as a second block if given.

    Notes
    -----
    Written in x-fastest order with no PAW augmentation block: fine for
    visualization (e.g. VESTA), not for restarting VASP.
    """
    with open(filepath, 'w') as o:
        o.write("Generated by vaspChargeDiff.py\n")
        o.write(f"   {1.0:.8f}\n")
        for row in lattice_matrix:
            o.write(f"    {row[0]:>13.8f}{row[1]:>13.8f}{row[2]:>13.8f}\n")
        o.write("   " + "  ".join(elements) + "\n")
        o.write("   " + "  ".join(str(c) for c in atom_counts) + "\n")
        o.write("Direct\n")
        for pos in positions_direct:
            o.write(f"  {pos[0]:>10.6f}{pos[1]:>10.6f}{pos[2]:>10.6f}\n")
        o.write("\n")

        def _write_grid(grid):
            o.write(f"{ngrid[0]:>5}{ngrid[1]:>5}{ngrid[2]:>5}\n")
            flat = grid.flatten(order='F')
            for i in range(0, len(flat), 5):
                o.write("".join(f"{v:>19.11E}" for v in flat[i:i + 5]) + "\n")

        _write_grid(density_tot)
        if density_mag is not None:
            o.write("\n")
            _write_grid(density_mag)


def task_charge_difference(chgcar_AB, chgcar_A, chgcar_B):
    """Compute the charge-density difference Δρ = ρ_AB - ρ_A - ρ_B.

    Parameters
    ----------
    chgcar_AB, chgcar_A, chgcar_B : dict
        read_CHGCAR outputs for the combined system and the two isolated
        fragments in the same cell, e.g. adsorbate (A) + substrate (B).

    Returns
    -------
    diff : ndarray
        Difference of the total densities, rho(r) * V_cell.

    Notes
    -----
    Grid dimensions must match (hard error); a lattice mismatch beyond
    1e-4 Å only warns. For ISPIN = 2 and non-collinear inputs only the
    total density is differenced; the magnetization blocks are not read.
    """
    if not (chgcar_AB["ngrid"] == chgcar_A["ngrid"] == chgcar_B["ngrid"]):
        print(f"ERROR! Grid mismatch: AB{chgcar_AB['ngrid']}, "
              f"A{chgcar_A['ngrid']}, B{chgcar_B['ngrid']} must be "
              f"identical for a charge-density difference.")
        exit(1)

    for label, other in (("A", chgcar_A), ("B", chgcar_B)):
        if not np.allclose(chgcar_AB["lattice_matrix"], other["lattice_matrix"], atol=1e-4):
            print(f"WARNING! lattice vectors of CHGCAR_{label} differ from "
                  f"CHGCAR_AB; the difference may not be physically "
                  f"meaningful. Continuing anyway.")

    return chgcar_AB["density_tot"] - chgcar_A["density_tot"] - chgcar_B["density_tot"]


def main():
    """Parse arguments, read the three CHGCARs, compute the difference, and write output."""
    if '-h' in argv or '--help' in argv or len(argv) != 4:
        usage()

    path_AB, path_A, path_B = argv[1], argv[2], argv[3]

    chgcar_AB = read_CHGCAR(path_AB)
    chgcar_A = read_CHGCAR(path_A)
    chgcar_B = read_CHGCAR(path_B)
    for path, chgcar in ((path_AB, chgcar_AB), (path_A, chgcar_A), (path_B, chgcar_B)):
        print(f"Read {path}: grid {chgcar['ngrid']}, {chgcar['total_atoms']} atoms")
        if chgcar["noncollinear"]:
            print(f"REMIND! {path} is non-collinear; only the total density (first block) is used.")
        elif chgcar["ispin"] == 2:
            print(f"REMIND! {path} is spin-polarized (ISPIN = 2); only the total density (first block) is used.")

    diff = task_charge_difference(chgcar_AB, chgcar_A, chgcar_B)

    out_path = "CHGDIFF.vasp"
    write_CHGCAR(out_path, chgcar_AB["lattice_matrix"], chgcar_AB["elements"],
                chgcar_AB["atom_counts"], chgcar_AB["positions_direct"],
                chgcar_AB["ngrid"], diff)
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
