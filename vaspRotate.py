#!/usr/bin/env python

from sys import argv, exit
import os
import readline
import numpy as np


def usage():
    """Print usage information and exit."""
    print("""
Usage: vaspRotate.py <input> <output>

This script rotate atoms in POSCAR/CONTCAR file.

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

# Standard atomic weights (amu); most stable isotope for elements without one
_ATOMIC_MASS = [
      1.0080,   4.0026,   6.9400,   9.0122,  10.8100,  12.0110,  14.0070,  15.9990,
     18.9984,  20.1797,  22.9898,  24.3050,  26.9815,  28.0850,  30.9738,  32.0600,
     35.4500,  39.9480,  39.0983,  40.0780,  44.9559,  47.8670,  50.9415,  51.9961,
     54.9380,  55.8450,  58.9332,  58.6934,  63.5460,  65.3800,  69.7230,  72.6300,
     74.9216,  78.9710,  79.9040,  83.7980,  85.4678,  87.6200,  88.9058,  91.2240,
     92.9064,  95.9500,  97.9072, 101.0700, 102.9055, 106.4200, 107.8682, 112.4140,
    114.8180, 118.7100, 121.7600, 127.6000, 126.9045, 131.2930, 132.9055, 137.3270,
    138.9055, 140.1160, 140.9077, 144.2420, 144.9128, 150.3600, 151.9640, 157.2500,
    158.9254, 162.5000, 164.9303, 167.2590, 168.9342, 173.0540, 174.9668, 178.4900,
    180.9479, 183.8400, 186.2070, 190.2300, 192.2170, 195.0840, 196.9666, 200.5920,
    204.3800, 207.2000, 208.9804, 208.9824, 209.9872, 222.0176, 223.0197, 226.0254,
    227.0277, 232.0377, 231.0359, 238.0289, 237.0482, 244.0642, 243.0614, 247.0703,
    247.0703, 251.0796, 252.0830, 257.0951, 258.0984, 259.1010, 262.1100, 267.1220,
    268.1260, 271.1340, 270.1330, 269.1338, 278.1560, 281.1650, 281.1660, 285.1770,
    286.1820, 289.1900, 289.1940, 293.2040, 293.2080, 294.2140
]

_MASS = dict(zip(_ELEMENT_SYMBOLS, _ATOMIC_MASS))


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


def mapping_elements(poscar, sort_elements=None):
    """Return a copy of poscar with the atoms grouped by element.

    The order is sort_elements if given; otherwise it is asked for when an
    element block is repeated (e.g. Mo S Mo).
    """
    unique_elements = list(dict.fromkeys(poscar["elements"]))
    if sort_elements is None and len(unique_elements) != len(poscar["elements"]):
        print("\nFound duplicated elements in POSCAR!")
        print("Unique elements: [" + " ".join(unique_elements) + "]")
        while True:
            sort_elements = input("Enter the desired element order (separate by space): ").split()
            if not sort_elements:
                print("WARNING! Empty input — using default unique element order.")
                break
            if sorted(sort_elements) == sorted(unique_elements):
                break
            print("ERROR! The species do not match the unique elements. Try again.")

    elements = sort_elements or unique_elements
    order = [i for e in elements for i, s in enumerate(poscar["species"]) if s == e]
    species = [poscar["species"][i] for i in order]
    return {**poscar,
            "elements":            elements,
            "atom_counts":         [species.count(e) for e in elements],
            "positions_cartesian": poscar["positions_cartesian"][order],
            "positions_direct":    poscar["positions_direct"][order],
            "species":             species,
            "flags":               poscar["flags"][order] if poscar["selective_dynamics"] else None}


def write_POSCAR(filepath, poscar, direct=True):
    """Write a VASP5 POSCAR with an atom label (e.g. Mo01) after each position."""
    digits = len(str(max(poscar["atom_counts"]))) + 1
    labels = [f"{e}{i:0{digits}d}" for e, n in zip(poscar["elements"], poscar["atom_counts"])
              for i in range(1, n + 1)]
    positions = poscar["positions_direct"] if direct else poscar["positions_cartesian"]

    with open(filepath, 'w') as o:
        o.write("Generated by vaspRotate.py\n")
        o.write(f"   {1.0:.14f}\n")
        for vector in poscar["lattice_matrix"]:
            o.write("   " + "  ".join(f"{x:20.16f}" for x in vector) + "\n")
        o.write("   " + "    ".join(poscar["elements"]) + " \n")
        o.write("     " + "    ".join(map(str, poscar["atom_counts"])) + "\n")
        if poscar["selective_dynamics"]:
            o.write("Selective dynamics\n")
        o.write("Direct\n" if direct else "Cartesian\n")
        for i, (position, label) in enumerate(zip(positions, labels)):
            o.write("".join(f"{x:20.16f}" if -10 < x < 100 else f" {x:20.16f}" for x in position))
            if poscar["selective_dynamics"]:
                o.write("".join(f"   {flag}" for flag in poscar["flags"][i]))
            o.write(f"   {label:>6s}\n")


def select_index(total_atoms, species, prompt=None, allow_all=True):
    """Ask for atoms by element symbol, index or range; return their 0-based indexes.

    The question is repeated on invalid or empty input. Duplicates are removed.
    """
    print(prompt or f"""
Input element-symbol and/or atom-indexes to choose ({1:>3} to {total_atoms:>3})
(Free-format input, e.g., 1 3 1-4 C H all)""")
    while True:
        selected_atoms, error = [], None
        for select in input().split():
            if 'all' in select:
                selected_atoms.extend(range(total_atoms))
                if not allow_all:
                    error = "ERROR! Cannot use 'all' in this session. TRY AGAIN!"
                break
            if select.isnumeric() or '-' in select:
                try:
                    start, end = sorted(int(x) for x in (select.split('-') if '-' in select else [select] * 2))
                    selected_atoms.extend(range(start - 1, end))
                except ValueError:
                    error = f"  ERROR! '{select}' is not a valid index or range. TRY AGAIN!"
                    break
            elif select in species:
                selected_atoms.extend(i for i, symbol in enumerate(species) if symbol == select)
            else:
                error = f"  ERROR! '{select}' is not a species in this structure. TRY AGAIN!"
                break

        selected_atoms = list(dict.fromkeys(selected_atoms))
        if error is None and not selected_atoms:
            error = "ERROR! No atoms selected! TRY AGAIN!"
        elif error is None and not all(0 <= i < total_atoms for i in selected_atoms):
            error = "ERROR! Wrong input atom-indexes! TRY AGAIN!"
        if error is None:
            return selected_atoms
        print(error)


def unwrap(positions_direct):
    """Return the atoms in one piece, not cut by the cell boundary (fractional).

    Along each axis the largest gap between atoms is taken as the empty space.
    The first atom keeps its coordinates.
    """
    frac = positions_direct % 1.0
    order = np.sort(frac, axis=0)
    gaps = np.diff(order, axis=0, append=order[:1] + 1.0)
    bottom = order[(np.argmax(gaps, axis=0) + 1) % len(order), range(3)]
    unwrapped = (frac - bottom) % 1.0

    return positions_direct[0] + (unwrapped - unwrapped[0])


def ask_values(prompt, count_error, kind=float, count=1,
               type_error="  ERROR! Invalid input! Please enter a number."):
    """Ask until the input holds exactly `count` finite numbers; return them as a list."""
    while True:
        try:
            values = [kind(x) for x in input(prompt).split()]
            if not all(abs(x) < np.inf for x in values):
                raise ValueError
            if len(values) == count:
                return values
            print(count_error)
        except ValueError:
            print(type_error)


def rotation_matrix():
    """Ask for the axis u and the angle θ; return the rotation matrix.

    Rodrigues formula: R = cos θ · I + sin θ · (u×) + (1 − cos θ) · u⊗u
    """
    print("""
Choices of rotation axis
1) X Axis
2) Y Axis
3) Z Axis
4) An Axis Passing Through Specified Vector""")
    while not 1 <= (axis := ask_values("Enter axis: ", "  ERROR! Invalid input! Range of input must be 1.", int)[0]) <= 4:
        print("ERROR! Choose again")

    if axis == 4:
        print("ex. 1 0 0 means the rotation axis is x axis")
        error = "ERROR! Enter 3 components of a non-zero vector"
        while np.linalg.norm(u := ask_values("Enter the vector: ", error, count=3, type_error="ERROR! Wrong input vector")) < 1e-8:
            print(error)
        u = u / np.linalg.norm(u)
    else:
        u = np.eye(3)[axis - 1]

    degree = np.radians(ask_values("Input rotation degree: ", "ERROR! Wrong input degree")[0])
    return np.cos(degree) * np.eye(3) + np.sin(degree) * np.cross(np.eye(3), u) + (1 - np.cos(degree)) * np.outer(u, u)


def select_pivot(poscar):
    """Ask what to rotate and about which point.

    Molecules: all atoms rotate. 2D/3D materials: only the selected atoms rotate.
    Returns the atom indexes, their positions in one piece, and the pivot (both fractional).
    """
    total_atoms, species = poscar["total_atoms"], poscar["species"]
    print("""
Choices of type of material:
1) molecules
2) 2D/3D materials""")
    while (material := input("Enter choice: ")) not in ('1', '2'):
        print("ERROR! Wrong input")

    selected_atoms = list(range(total_atoms)) if material == '1' else select_index(total_atoms, species)
    target = "molecule" if material == '1' else "selected atoms"
    print(f"""
Method for selecting the pivot point of {target}
1) geometric center of {target}
2) center of mass of {target}""")
    if material == '1':
        print("3) position of atom in molecule\n4) Custom")

    group = unwrap(poscar["positions_direct"][selected_atoms])
    group_species = [species[i] for i in selected_atoms]
    unknown = sorted(set(group_species) - set(_MASS))
    while True:
        method = input("Enter method: ")
        if method not in (('1', '2', '3', '4') if material == '1' else ('1', '2')):
            print("ERROR! Choose method again")
        elif method == '2' and unknown:
            print(f"ERROR! No atomic mass for {' '.join(unknown)}. Choose method again")
        else:
            break

    if method == '1':
        pivot = np.mean(group, axis=0)
    elif method == '2':
        pivot = np.average(group, axis=0, weights=[_MASS[symbol] for symbol in group_species])
    elif method == '3':
        for i, symbol in enumerate(species, start=1):
            print(f"{symbol} atom : {i:>3}")
        while not 1 <= (atom := ask_values(f"Select the atom as the pivot point (  1 to {total_atoms:>3}): ",
                                           "  ERROR! Invalid input! Range of input must be 1.", int)[0]) <= total_atoms:
            print("ERROR! WRONG No. of atom")
        pivot = group[atom - 1]
    else:
        error = "ERROR! Wrong input! Please enter a number."
        pivot = np.array([ask_values(f"Enter position in {axis} direction (direct): ", error, type_error=error)[0]
                          for axis in 'abc'])
        # Move the molecule to the periodic image nearest the custom point
        group = group - np.round(np.mean(group, axis=0) - pivot)

    return selected_atoms, group, pivot


def rotate_atoms(poscar, rotate_matrix):
    """Rotate the chosen atoms about the pivot; the other atoms stay exactly as read."""
    lattice_matrix = poscar["lattice_matrix"]
    selected_atoms, group, pivot = select_pivot(poscar)

    pivot = pivot @ lattice_matrix
    rotated = (group @ lattice_matrix - pivot) @ rotate_matrix.T + pivot
    positions_direct = poscar["positions_direct"].copy()
    positions_direct[selected_atoms] = (rotated @ np.linalg.inv(lattice_matrix)) % 1.0

    return {**poscar,
            "positions_cartesian": positions_direct @ lattice_matrix,
            "positions_direct":    positions_direct}


def main():
    """Read the input POSCAR, rotate the chosen atoms, and write the output."""
    if '-h' in argv or '--help' in argv or len(argv) != 3:
        usage()

    poscar = read_POSCAR(argv[1])
    write_POSCAR(argv[2], mapping_elements(rotate_atoms(poscar, rotation_matrix())))
    print("")


if __name__ == "__main__":
    main()
