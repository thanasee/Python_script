#!/usr/bin/env python

from sys import argv, exit
import os
import readline
import numpy as np
from ase.io import read

# Columns of VASP (xx, yy, zz, xy, yz, zx) in Voigt order (1, 2, 3, 4, 5, 6)
VOIGT = [0, 1, 2, 4, 5, 3]


def usage():
    """Print usage information and exit."""
    print("""
Usage: vaspPiezoelectric.py <POSCAR input> <OUTCAR input>

This script gets piezoelectric stress tensor from OUTCAR file
and calculates piezoelectric strain tensor by getting elastic coefficients.
If the ionic part is found, you choose electronic + ionic (relaxed-ion) or electronic only (clamped-ion);
otherwise electronic only (clamped-ion) is used.
Elastic tensor is read from OUTCAR (last TOTAL ELASTIC MODULI block) -> Elastic.dat -> manual input.
For 2D, C16 and C26 from OUTCAR are set to 0 unless the lattice is oblique (as in vaspMechanics.py).

This script was developed by Thanasee Thanasarnsurapong.
""")
    exit(0 if '-h' in argv or '--help' in argv else 1)


def read_files(poscar_file, outcar_file):
    """Return the structure and the lines of OUTCAR."""
    for filepath in (poscar_file, outcar_file):
        if not os.path.exists(filepath):
            print(f"ERROR!\nFile: {filepath} does not exist.")
            exit(1)
    try:
        # format='vasp', so any file name works
        structure = read(poscar_file, format='vasp')
    except Exception as err:
        print(f"ERROR!\nFile: {poscar_file} cannot be read as POSCAR ({err}).")
        exit(1)
    with open(outcar_file, 'r', errors='replace') as f:
        return structure, f.readlines()


def ask_choice(menu):
    """Show a menu and return 1 or 2."""
    print(menu)
    while (choice := input("Enter choice: ").strip()) not in ('1', '2'):
        print("ERROR! Choose again.")
    return choice


def read_tensor(lines, index, name, labels):
    """Return the table below line index of OUTCAR, with the columns in Voigt order."""
    rows = [line.split() for line in lines[index + 3:index + 3 + len(labels)]]
    try:
        if [row[0] for row in rows] != labels:
            raise ValueError
        return np.array([row[1:] for row in rows], dtype=float).reshape(-1, 6)[:, VOIGT]
    except (IndexError, ValueError):
        print(f"ERROR!\nThe '{name}' section in the OUTCAR file has an unexpected format.")
        exit(1)


def read_piezo_stress(lines):
    """Return e (C/m^2) and its label, relaxed-ion (electronic + ionic) or clamped-ion (electronic only)."""
    electronic, older, ionic = names = ('PIEZOELECTRIC TENSOR (including local field effects)',
                                        'PIEZOELECTRIC TENSOR for field in x, y, z',
                                        'PIEZOELECTRIC TENSOR IONIC CONTR')
    # VASP prints every table in (e Angst) and in (C/m^2)
    titles = {i: ' '.join(line.split()) for i, line in enumerate(lines) if 'PIEZOELECTRIC' in line and '(C/m^2)' in line}
    indexes = {name: [i for i, title in titles.items() if name in title] for name in names}

    if not indexes[electronic]:
        if not indexes[older]:
            print(f"ERROR!\nThe '{electronic}' section in C/m^2 was not found in the OUTCAR file.")
            exit(1)
        print(f"WARNING! '{electronic}' (C/m^2) was not found.\n"
              f"         Using '{older}' (C/m^2) as the electronic part (older VASP label).")
        electronic = older
    e_electronic = read_tensor(lines, indexes[electronic][0], electronic, ['x', 'y', 'z'])
    print(f"The '{electronic}' section was found in the OUTCAR file.")

    if not indexes[ionic]:
        print(f"WARNING! The '{ionic}' section was not found.\n"
              "Piezoelectric stress tensor = electronic only (clamped-ion).")
        return e_electronic, 'clamped-ion'
    e_ionic = read_tensor(lines, indexes[ionic][-1], ionic, ['x', 'y', 'z'])
    print(f"The '{ionic}' section was found in the OUTCAR file.")
    if ask_choice("Include the ionic contribution?\n1) Yes, electronic + ionic (relaxed-ion)\n"
                  "2) No, electronic only (clamped-ion)") == '1':
        print("Piezoelectric stress tensor = electronic + ionic (relaxed-ion).")
        return e_electronic + e_ionic, 'relaxed-ion'
    print("Piezoelectric stress tensor = electronic only (clamped-ion).")
    return e_electronic, 'clamped-ion'


def read_elastic(lines):
    """Return C, its source and its label.

    C is 6x6 in GPa or 3x3 in N/m (2D), from OUTCAR, Elastic.dat or the user, in this order.
    The last table of OUTCAR includes the ionic relaxation if VASP prints it.
    """
    name = 'TOTAL ELASTIC MODULI (kBar)'
    indexes = [i for i, line in enumerate(lines) if name in line]
    if indexes:
        is_relaxed = len(indexes) > 1 or any('ELASTIC MODULI' in line and 'IONIC' in line for line in lines)
        label = 'relaxed-ion' if is_relaxed else 'clamped-ion'
        elastic = read_tensor(lines, indexes[-1], name, ['XX', 'YY', 'ZZ', 'XY', 'YZ', 'ZX'])[VOIGT] / 10  # kBar to GPa
        print(f"The '{name}' section was found in the OUTCAR file "
              f"({len(indexes)} block(s), using the last one: {label}).")
        return elastic, 'OUTCAR', label

    print(f"WARNING! The '{name}' section was not found in the OUTCAR file.\n"
          "Read Elastic coefficient from another instead.")
    if not os.path.exists('Elastic.dat'):
        return ask_elastic(), 'manual', 'unknown'
    try:
        elastic = np.loadtxt('Elastic.dat', ndmin=2)
    except ValueError:
        elastic = np.empty(0)
    if elastic.shape not in ((3, 3), (6, 6)):
        print("ERROR!\nElastic.dat must contain a 3x3 (N/m) or 6x6 (GPa) matrix.")
        exit(1)
    print("Elastic tensor was read from Elastic.dat " + (
        "(3x3, N/m). Your material should be 2D materials." if len(elastic) == 3 else "(6x6, GPa)."))
    return elastic, 'Elastic.dat', 'unknown'


def ask_elastic():
    """Ask for the elastic tensor on one line: 9 numbers (N/m) or 36 numbers (GPa)."""
    print("""Enter elastic tensor manually:
For 2D materials (N/m)
C11 C12 C16
C12 C22 C26
C16 C26 C66
For 3D materials, or 2D materials as VASP cell tensor (GPa)
C11 C12 C13 C14 C15 C16
C12 C22 C23 C24 C25 C26
C13 C23 C33 C34 C35 C36
C14 C24 C34 C44 C45 C46
C15 C25 C35 C45 C55 C56
C16 C26 C36 C46 C56 C66""")
    while True:
        try:
            values = np.asarray_chkfinite(input().split(), dtype=float)
        except ValueError:
            print("ERROR! Input must be numbers. Enter again.")
            continue
        if len(values) in (9, 36):
            return values.reshape(int(len(values) ** 0.5), -1)
        print("ERROR! Input must be 9 or 36 components. Enter again.")


def get_2d_lattice_type(lattice_matrix, length_tol=1e-4, angle_tol=1e-2):
    """Return the 2D lattice type from the shape of the a and b vectors only.

    The vectors are reduced first (shortest vectors, gamma 60-90 degrees), so the
    result does not depend on the choice of cell.
    """
    a, b = lattice_matrix[:2]
    while True:
        if a @ a > b @ b:
            a, b = b, a
        ratio = (a @ b) / (a @ a)
        # Rounding errors at exactly 1/2 (hexagonal cells) would repeat this loop forever
        if abs(ratio) < 0.5 + 1e-9:
            break
        b = b - np.round(ratio) * a

    dot = abs(a @ b)
    gamma = np.degrees(np.arccos(min(dot / np.sqrt((a @ a) * (b @ b)), 1)))
    equal_length = np.isclose(np.linalg.norm(a), np.linalg.norm(b), rtol=length_tol, atol=0)
    if abs(gamma - 90) <= angle_tol:
        return 'square' if equal_length else 'rectangular'
    if equal_length and abs(gamma - 60) <= angle_tol:
        return 'hexagonal'
    if equal_length or np.isclose(2 * dot, a @ a, rtol=length_tol, atol=0):
        return 'centered_rectangular'
    return 'oblique'


def get_2d_symmetry(lattice_matrix, positions_direct, numbers, symprec=1e-3):
    """Return the 2D lattice type and a short text with the layer group (vacuum along c).

    Layer groups 1-7 are oblique, 8-48 rectangular (centered if the symbol starts with c),
    49-64 square and 65-80 hexagonal. Without spglib 2.7+, only the cell shape is used.
    """
    try:
        import spglib
        get_layer = spglib.get_symmetry_layerdataset
    except (ImportError, AttributeError):
        print("WARNING! spglib with layer-group support (get_symmetry_layerdataset) was not found.")
        print("         The lattice type is taken from the cell shape.")
        return get_2d_lattice_type(lattice_matrix), "from cell shape only"

    dataset = get_layer((lattice_matrix, positions_direct, numbers), aperiodic_dir=2, symprec=symprec)
    if dataset is None:
        print("WARNING! spglib could not find the layer group. The lattice type is taken from the cell shape.")
        return get_2d_lattice_type(lattice_matrix), "from cell shape only"

    number, symbol = dataset.number, dataset.international.strip()
    if number <= 7:
        lattice_type = 'oblique'
    elif number <= 48:
        lattice_type = 'centered_rectangular' if symbol.startswith('c') else 'rectangular'
    else:
        lattice_type = 'square' if number <= 64 else 'hexagonal'
    return lattice_type, f"layer group No. {number}, {symbol}"


def convert_to_2d(structure, e, elastic, source):
    """Return e (10^-10 C/m) and C (N/m) of the components 1, 2, 6, the cell height and the lattice type.

    C16 and C26 of an OUTCAR tensor are 0 unless the cell is oblique, as in vaspMechanics.py.
    """
    lattice_matrix = np.array(structure.cell)
    normal = np.cross(*lattice_matrix[:2])
    normal /= np.linalg.norm(normal)
    height = abs(lattice_matrix[2] @ normal)
    if abs(normal[2]) < 1 - 1e-6:
        print("WARNING! The a and b vectors are not in the xy plane; the in-plane xx, yy, xy components")
        print("         of the VASP tensor do not describe the layer. Rotate the cell so c is along z.")

    if elastic.shape == (6, 6):
        elastic = elastic[np.ix_([0, 1, 5], [0, 1, 5])] * height / 10  # GPa*Angstrom to N/m
    description = ""
    if source == 'OUTCAR':
        lattice_type, group = get_2d_symmetry(lattice_matrix, structure.get_scaled_positions(), structure.numbers)
        description = f"{lattice_type} ({group})"
        print(f"This material is {description}.")
        if lattice_type != 'oblique':
            elastic[2, :2] = elastic[:2, 2] = 0
    return e[:, [0, 1, 5]] * height, elastic, height, description


def format_tensor(tensor):
    """Return the rows of a tensor as text, with 0.0000 in place of -0.0000."""
    tensor = np.where(np.abs(tensor) < 5e-5, 0, tensor)
    return "\n".join("   " + " ".join(f"{value:>11.4f}" for value in row) for row in tensor)


def write_tensor(filepath, title, symbol, tensor, write_file=True):
    """Write a tensor with the names of its components, and show it on the screen."""
    columns = "126" if tensor.shape[1] == 3 else "123456"
    if symbol == "C":
        # The elastic tensor is symmetric, so C21 is written as C12
        names = [[f"C{min(i, j)}{max(i, j)}" for j in columns] for i in columns]
    else:
        names = [[f"{symbol}{i}{j}" for j in columns] for i in "123"]
    indent = "#     " if symbol == "C" and columns == "126" else "#       "
    text = f"# {title}\n" + "".join(indent + "         ".join(row) + "\n" for row in names) + f"\n{format_tensor(tensor)}\n"
    if write_file:
        with open(filepath, 'w') as o:
            o.write(text)
    else:
        print(f"{filepath} was used as input and is not overwritten.")
    print("\n" + text)


def main():
    """Read e and C, and calculate the piezoelectric strain tensor d = e C^-1."""
    if '-h' in argv or '--help' in argv or len(argv) != 3:
        usage()

    structure, lines = read_files(argv[1], argv[2])
    e, label = read_piezo_stress(lines)
    elastic, source, elastic_label = read_elastic(lines)
    if elastic_label == 'unknown':
        print(f"WARNING! Check that the elastic tensor from {source} is {label}, the same as e.")
    elif elastic_label != label:
        print(f"WARNING! e is {label} but the elastic tensor is {elastic_label}; d mixes both.")

    title, e_unit, threshold, to_pm_per_V = "Elastic tensor(GPa)", "C/m^2", 1e-5, 1e3
    if ask_choice("Choices of type of material\n1) 2D materials\n2) bulk (3D) materials") == '1':
        e, elastic, height, description = convert_to_2d(structure, e, elastic, source)
        title = "Elastic tensor(N/m)" + (f"\n# {description}" if description else "")
        e_unit, threshold, to_pm_per_V = "10^-10 C/m", 1e-5 * height, 1e2
    elif elastic.shape != (6, 6):
        print("ERROR!\nElastic tensor for 3D materials must be 6x6. Got shape:", elastic.shape)
        exit(1)

    write_tensor('Elastic.dat', title, "C", elastic, source != 'Elastic.dat')
    write_tensor('Piezoelectric_Stress.dat', f"Piezoelectric Stress({e_unit}), {label}", "e", e)
    if np.linalg.eigvalsh(elastic).min() <= threshold:
        print("This material is mechanically unstable!!")
        exit(1)
    print("This material is mechanically stable.")
    write_tensor('Piezoelectric_Strain.dat', f"Piezoelectric Strain(pm/V), e: {label}, C: {elastic_label} ({source})",
                 "d", e @ np.linalg.inv(elastic) * to_pm_per_V)


if __name__ == '__main__':
    main()
