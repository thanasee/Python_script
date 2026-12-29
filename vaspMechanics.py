#!/usr/bin/env python

from sys import argv, exit
import os
import readline
import numpy as np
from ase.io import read

# Columns of VASP (xx, yy, zz, xy, yz, zx) in Voigt order (1, 2, 3, 4, 5, 6)
VOIGT = [0, 1, 2, 4, 5, 3]

# Planck (J s), Boltzmann (J/K) and Avogadro (1/mol) constants
_H, _KB, _AVOGADRO = 6.62607015e-34, 1.380649e-23, 6.02214076e23


def usage():
    """Print usage information and exit."""
    print("""
Usage: vaspMechanics.py <POSCAR input> <OUTCAR input>

This script calculates Young's modulus and Poisson's Ratio as functions of crystal orientation.
Output files can plot by Origin Program or plotMechanics.py script. (For 2D)
Check mechanical stability too.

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


def read_elastic(lines):
    """Return the 6x6 elastic tensor (GPa); the last table of OUTCAR includes the ionic relaxation."""
    name = 'TOTAL ELASTIC MODULI (kBar)'
    indexes = [i for i, line in enumerate(lines) if name in line]
    if not indexes:
        print(f"ERROR! The '{name}' section was not found in the OUTCAR file.")
        exit(1)
    if len(indexes) > 1:
        print(f"Found {len(indexes)} '{name}' sections; using the last one (relaxed-ion).")
    return read_tensor(lines, indexes[-1], name, ['XX', 'YY', 'ZZ', 'XY', 'YZ', 'ZX'])[VOIGT] * 0.1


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


def convert_to_2d(structure, elastic):
    """Return the 3x3 elastic tensor (N/m), the cell height (nm) and the lattice type.

    C16 and C26 are 0 unless the cell is oblique.
    """
    lattice_matrix = np.array(structure.cell)
    normal = np.cross(*lattice_matrix[:2])
    normal /= np.linalg.norm(normal)
    height = abs(lattice_matrix[2] @ normal) * 0.1
    if abs(normal[2]) < 1 - 1e-6:
        print("WARNING! The a and b vectors are not in the xy plane; the in-plane xx, yy, xy components")
        print("         of the VASP tensor do not describe the layer. Rotate the cell so c is along z.")

    elastic = elastic[np.ix_([0, 1, 5], [0, 1, 5])] * height
    lattice_type, group = get_2d_symmetry(lattice_matrix, structure.get_scaled_positions(), structure.numbers)
    print(f"This material is {lattice_type} ({group}).")
    if lattice_type != 'oblique':
        elastic[2, :2] = elastic[:2, 2] = 0
    return elastic, height, f"{lattice_type} ({group})"


def get_crystal_system(structure, symprec=1e-3):
    """Return the crystal system from the space group number."""
    import spglib
    space_group = spglib.get_spacegroup((np.array(structure.cell), structure.get_scaled_positions(), structure.numbers),
                                        symprec=symprec)
    number = int(space_group.split('(')[-1].strip(')'))
    for first, name in ((195, 'Cubic'), (168, 'Hexagonal'), (149, 'Trigonal I'), (143, 'Trigonal II'),
                        (89, 'Tetragonal I'), (75, 'Tetragonal II'), (16, 'Orthorhombic'), (3, 'Monoclinic')):
        if number >= first:
            return name
    return 'Triclinic'


def format_tensor(tensor):
    """Return the rows of a tensor as text, with 0.0000 in place of -0.0000."""
    tensor = np.where(np.abs(tensor) < 5e-5, 0, tensor)
    return "\n".join("   " + " ".join(f"{value:>11.4f}" for value in row) for row in tensor)


def write_elastic(title, elastic):
    """Write the elastic tensor with the names of its components to Elastic.dat and show it."""
    indexes = "126" if len(elastic) == 3 else "123456"
    names = "".join("#     " + "         ".join(f"C{min(i, j)}{max(i, j)}" for j in indexes) + "\n" for i in indexes)
    text = f"# {title}\n{names}\n{format_tensor(elastic)}\n"
    with open('Elastic.dat', 'w') as o:
        o.write(text)
    print("\n" + text)


def check_stability(elastic, threshold):
    """Stop if an eigenvalue of the elastic tensor is not positive."""
    if np.linalg.eigvalsh(elastic).min() <= threshold:
        print("This material is mechanically unstable!!")
        exit(1)
    print("This material is mechanically stable.")


def compute_directional_properties(elastic_tensor):
    """Return the angles (degrees), Young's modulus, Poisson's ratio and shear modulus.

    They come from the compliance tensor S = C^-1 rotated in the plane.
    """
    degrees = np.arange(0.0, 360.0, 0.1)
    sin, cos = np.sin(np.radians(degrees)), np.cos(np.radians(degrees))
    (S11, S12, S16), (_, S22, S26), (_, _, S66) = np.linalg.inv(elastic_tensor)

    A = (S11 * cos**4 + S22 * sin**4 + (2 * S12 + S66) * cos**2 * sin**2
         + 2 * S16 * cos**3 * sin + 2 * S26 * cos * sin**3)
    B = ((S11 + S22 - S66) * cos**2 * sin**2 + S12 * (cos**4 + sin**4)
         + (S26 - S16) * (cos**3 * sin - cos * sin**3))
    C = (4 * (S11 + S22 - 2 * S12) * cos**2 * sin**2 + S66 * (cos**2 - sin**2)**2
         + 4 * (S26 - S16) * (cos**3 * sin - cos * sin**3))
    return degrees, 1 / A, -B / A, 1 / C


def write_2d_properties(elastic):
    """Write E, v and G for all angles, and their largest and smallest values to Extreme.dat."""
    degrees, young, poisson, shear = compute_directional_properties(elastic)
    is_negative = (poisson < 0).any()
    poisson_columns = [degrees, poisson, np.abs(poisson)] if is_negative else [degrees, poisson]
    for filepath, title, row, columns in (
            ("Young.dat", "Young's Modulus\n#  Degree(°)  Y(N/m)", " %6.1f      %12.8f", [degrees, young]),
            ("Poisson.dat", "Poisson's Ratio\n#  Degree(°) v" + ("             |v|" if is_negative else ""),
             " %6.1f    %12.8f   %12.8f" if is_negative else " %6.1f   %12.8f", poisson_columns),
            ("Shear.dat", "Shear modulus\n#  Degree(°)  G(N/m)", " %6.1f      %12.8f", [degrees, shear])):
        with open(filepath, 'w') as o:
            np.savetxt(o, np.column_stack(columns), fmt=row, header=f"# {title}", comments="")

    texts = []
    for name, values, unit in (("Young's modulus", young, " N/m"), ("Poisson's ratio", poisson, ""),
                               ("Shear modulus", shear, " N/m")):
        # Rounded, so that the smallest angle is given if a value is the same at several angles
        rounded = np.round(values, 9)
        texts.append("".join(f"{label} {name}: {values[i]:.4f}{unit} at {degrees[i]:.1f} degrees\n"
                             for label, i in (("Max", rounded.argmax()), ("Min", rounded.argmin()))))
    with open("Extreme.dat", 'w') as o:
        o.write("# Extreme values of directional mechanical properties\n" + "\n".join(texts))
    print("\n" + "\n".join(texts), end="")


def write_3d_properties(elastic, structure):
    """Write the Voigt-Reuss-Hill moduli, sound velocities, Debye temperature and anisotropy indices."""
    # Sums of the 11, 22, 33 components, of the 12, 13, 23 components and of the 44, 55, 66 components
    (C_axial, C_mixed, C_shear), (S_axial, S_mixed, S_shear) = (
        (np.trace(tensor[:3, :3]), tensor[0, 1] + tensor[0, 2] + tensor[1, 2], np.trace(tensor[3:, 3:]))
        for tensor in (elastic, np.linalg.inv(elastic)))
    B_V, G_V = (C_axial + 2 * C_mixed) / 9, (C_axial - C_mixed + 3 * C_shear) / 15
    B_R, G_R = 1 / (S_axial + 2 * S_mixed), 15 / (4 * (S_axial - S_mixed) + 3 * S_shear)
    B, G = (B_V + B_R) / 2, (G_V + G_R) / 2

    volume = structure.get_volume() * 1e-30                                       # m^3
    density = structure.get_masses().sum() * 1e-3 / _AVOGADRO / volume            # kg/m^3
    v_t, v_l = np.sqrt(G * 1e9 / density), np.sqrt((B + 4 * G / 3) * 1e9 / density)
    v_m = np.cbrt(3 / (2 / v_t ** 3 + 1 / v_l ** 3))
    debye = _H / _KB * np.cbrt(3 * len(structure) / (4 * np.pi * volume)) * v_m

    C = elastic
    properties = [("Voigt's Bulk modulus", "B_V", B_V, " GPa"), ("Reuss' Bulk modulus", "B_R", B_R, " GPa"),
                  ("Voigt's Shear Modulus", "G_V", G_V, " GPa"), ("Reuss' Shear Modulus", "G_R", G_R, " GPa"),
                  ("Bulk Modulus", "B", B, " GPa"), ("Shear Modulus", "G", G, " GPa"),
                  ("Young's Modulus", "E", 9 * B * G / (3 * B + G), " GPa"),
                  ("Poisson's Ratio", "v", (3 * B - 2 * G) / (2 * (3 * B + G)), ""),
                  ("P-wave Modulus", "M", B + 4 * G / 3, " GPa"),
                  ("Lamé's first parameter", "L", B - 2 * G / 3, " GPa"), ("Pugh's Ratio", "P", B / G, ""),
                  ("Transverse sound velocity", "v_t", v_t, " m/s"), ("Longitudinal sound velocity", "v_l", v_l, " m/s"),
                  ("Mean sound velocity", "v_m", v_m, " m/s"), ("Debye temperature", "θ_D", debye, " K")]
    anisotropy = [("Bulk Anisotropy", "A_B", (B_V - B_R) / (B_V + B_R), ""),
                  ("Shear Anisotropy", "A_G", (G_V - G_R) / (G_V + G_R), ""),
                  ("Universal Anisotropy", "A_U", 5 * G_V / G_R + B_V / B_R - 6, ""),
                  ("(100) Planar Shear Anisotropy", "A_1", 4 * C[3, 3] / (C[0, 0] + C[2, 2] - 2 * C[0, 2]), ""),
                  ("(010) Planar Shear Anisotropy", "A_2", 4 * C[4, 4] / (C[1, 1] + C[2, 2] - 2 * C[1, 2]), ""),
                  ("(001) Planar Shear Anisotropy", "A_3", 4 * C[5, 5] / (C[0, 0] + C[1, 1] - 2 * C[0, 1]), "")]
    for filepath, title, rows in (("Mechanics.dat", "Mechanical properties", properties),
                                  ("Anisotropy.dat", "Anisotropic analysis", anisotropy)):
        text = f"# {title}\n" + "".join(f"{name:<30}{f'({symbol})':<5}: {value:>10.4f}{unit}\n"
                                        for name, symbol, value, unit in rows)
        with open(filepath, 'w') as o:
            o.write(text)
        print("\n" + text, end="")
    print()


def main():
    """Read the elastic tensor, check the stability and calculate the 2D or 3D properties."""
    if '-h' in argv or '--help' in argv or len(argv) != 3:
        usage()

    structure, lines = read_files(argv[1], argv[2])
    elastic = read_elastic(lines)
    if ask_choice("Choices of type of material\n1) 2D materials\n2) bulk materials") == '1':
        elastic, height, description = convert_to_2d(structure, elastic)
        write_elastic(f"Elastic tensor(N/m)\n# {description}", elastic)
        check_stability(elastic, 1e-5 * height)
        write_2d_properties(elastic)
    else:
        write_elastic("Elastic tensor(GPa)", elastic)
        print(f"This material is {get_crystal_system(structure)}")
        check_stability(elastic, 1e-5)
        write_3d_properties(elastic, structure)


if __name__ == '__main__':
    main()
