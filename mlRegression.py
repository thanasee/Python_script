#!/usr/bin/env python

from sys import argv, exit
import os
import re
import numpy as np

# VASP writes the stress in ML_REG in the order XX XY ZX YY YZ ZZ. These indexes give XX YY ZZ XY YZ ZX, as in ML_ABN.
STRESS_ORDER = [0, 3, 5, 1, 4, 2]


def usage():
    """Print usage information and exit."""
    print("""
Usage: mlRegression.py <ML_REG input> [ML_ABN input]

This script extracts energies, forces, and stress from ML_REG file.
Output files can be plotted by xmgrace.

ML_ABN (optional) must be the one written together with ML_REG.
It gives the number of atoms of each structure for energies per atom,
and its energies, forces and stresses are compared with the DFT values
in ML_REG. A WARNING is printed if they do not match.
Without ML_ABN, all structures are assumed to have the same number of atoms.

This script was developed by Thanasee Thanasarnsurapong.
""")
    exit(0 if '-h' in argv or '--help' in argv else 1)


def read_text(filepath):
    """Return the text of a file."""
    if not os.path.exists(filepath):
        print(f"ERROR!\nFile: {filepath} does not exist.")
        exit(1)
    with open(filepath, 'r') as f:
        return f.read()


def read_section(text, title):
    """Return one section of ML_REG as an (n, 2) array: DFT and MLFF.

    A section is a title, a line of dashes and the data, up to a line of '='.
    """
    if title not in text:
        print(f"ERROR! The '{title}' section was not found in the ML_REG file.")
        exit(1)
    rows = []
    for line in text.rpartition(title)[2].splitlines()[2:]:
        if line.strip().startswith('='):
            break
        if line.strip():
            rows.append(line.split())
    try:
        return np.array(rows, dtype=float).reshape(len(rows), 2)
    except ValueError:
        print(f"ERROR! The '{title}' section cannot be read (file cut off, or numbers printed as ****).")
        exit(1)


def read_atom_counts(text):
    """Return the number of atoms of each structure in ML_ABN."""
    counts = re.findall(r'The number of atoms *\n.*\n *(\d+)', text)
    return np.array(counts, dtype=int)


def check_reference(text, energy, force, stress):
    """Compare the DFT values of ML_REG with ML_ABN (text), and print a WARNING if they do not match.

    ML_REG has only 6 digits, so large values can differ by 5e-6 of the value.
    """
    tolerance = {"rtol": 1e-5, "atol": 1e-3}
    dashes = r' *\n *-+ *\n'
    patterns = (rf'Total energy \(eV\){dashes}([^=*]*)', rf'Forces \(eV ang\.\^-1\){dashes}([^=*]*)',
                rf'XX YY ZZ{dashes}(.*{dashes} *XY YZ ZX{dashes}.*)')
    differ = []
    for name, unit, pattern, dft in zip(("energies", "forces", "stresses"), ("eV", "eV/Å", "kbar"), patterns,
                                        (energy, force, stress)):
        values = re.sub(r'-{5,}|XY YZ ZX', '', ' '.join(re.findall(pattern, text))).split()
        try:
            reference = np.array(values, dtype=float).reshape(dft.shape)
        except ValueError:
            print(f"WARNING! The {name} in ML_ABN cannot be read, so they are not compared with ML_REG.")
            differ.append("unread")
            continue
        if not np.allclose(dft, reference, **tolerance):
            print(f"WARNING! The {name} in ML_REG and ML_ABN do not match "
                  f"(largest difference: {np.abs(dft - reference).max():.4g} {unit}).")
            differ.append(name)
    if "forces" in differ:
        print("         The files are from different runs, or the structures are in another order. "
              "Use the ML_ABN written together with ML_REG.")
    elif "stresses" in differ:
        in_order = [np.sort(values.reshape(-1, 6)) for values in (stress, reference)]
        if np.allclose(*in_order, **tolerance):
            print("         The values are the same, but ML_REG does not have the order XX XY ZX YY YZ ZZ. "
                  "The component names in Stress.dat are wrong.")
    elif not differ:
        print("The DFT values in ML_REG and ML_ABN match (stress order in ML_REG: XX XY ZX YY YZ ZZ).")


def compute_errors(data):
    """Return the RMSE, the MAE and R-square = 1 - SS_res / SS_tot."""
    dft, mlff = data[:, 0], data[:, 1]
    # R-square is not defined if all DFT values are the same (e.g. one structure)
    with np.errstate(divide='ignore', invalid='ignore'):
        r2 = 1 - np.sum((dft - mlff) ** 2) / np.sum((dft - np.mean(dft)) ** 2)
    return np.sqrt(np.mean((dft - mlff) ** 2)), np.mean(np.abs(dft - mlff)), r2


def write_blocks(filepath, titles, data, number):
    """Write one DFT and MLFF block per title; data is (n, len(titles), 2)."""
    with open(filepath, 'w') as o:
        for i, title in enumerate(titles):
            o.write("\n" * (i > 0) + f"# {title}\n#  DFT              MLFF\n")
            np.savetxt(o, data[:, i], fmt=f" {number}   {number}")


def main():
    """Read ML_REG, write the DFT and MLFF values, and calculate the errors."""
    if '-h' in argv or '--help' in argv or len(argv) not in (2, 3):
        usage()

    text = read_text(argv[1])
    energy, force, stress = [read_section(text, title)
                             for title in ("Total energies (eV)", "Forces (eV ang.^-1)", "Stress (kbar)")]
    n = len(energy)
    if n == 0:
        print("ERROR! No energies found. Check ML_REG structure.")
        exit(1)

    if len(argv) == 3:
        reference_text = read_text(argv[2])
        atom_counts = read_atom_counts(reference_text)
        if len(atom_counts) != n:
            print(f"ERROR! {argv[2]} has {len(atom_counts)} configurations but {argv[1]} has {n}.")
            exit(1)
    else:
        atom_counts = np.full(n, len(force) // (3 * n))
    if len(force) != 3 * atom_counts.sum():
        print(f"ERROR! Force count ({len(force)}) does not match 3 * total atoms ({3 * atom_counts.sum()}). "
              "Check ML_REG structure.")
        if len(argv) == 2:
            print("       If the structures have different numbers of atoms, give ML_ABN too.")
        exit(1)
    if len(stress) != 6 * n:
        print(f"ERROR! Stress count ({len(stress)}) does not match 6 * energy_count ({6 * n}). Check ML_REG structure.")
        exit(1)
    stress = stress.reshape(-1, 6, 2)[:, STRESS_ORDER].reshape(-1, 2)
    if len(argv) == 3:
        check_reference(reference_text, energy[:, 0], force[:, 0], stress[:, 0])

    energy = energy / atom_counts[:, np.newaxis]
    write_blocks("Energy.dat", ["Total energies per atom(eV atom^-1)"], energy[:, np.newaxis], "%14.6f")
    write_blocks("Force.dat", [f"Forces (eV ang.^-1) along {axis} direction" for axis in "XYZ"],
                 force.reshape(-1, 3, 2), "%14.6E")
    write_blocks("Stress.dat", [f"Stress (kbar) along {axis} component" for axis in ("XX", "YY", "ZZ", "XY", "YZ", "ZX")],
                 stress.reshape(-1, 6, 2), "%14.6E")

    names = ("energy per atom", "force", "stress")
    units = ("(meV atom^-1)", "(eV ang.^-1)", "(kbar)")
    errors = [compute_errors(data) for data in (energy, force, stress)]
    lines = [f"{f'{label} of {name} {unit}':<37} : {error[i] * scale:>7.3f}" for i, label in enumerate(("RMSE", "MAE"))
             for name, unit, error, scale in zip(names, units, errors, (1e3, 1, 1))]
    lines += [f"{f'R-square score of {name}':<37} : {error[2]:>7.4f}" for name, error in zip(names, errors)]
    with open("ERROR.dat", 'w') as o:
        o.write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == '__main__':
    main()
