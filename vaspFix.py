#!/usr/bin/env python

from sys import argv, exit
import os
import readline
import numpy as np


def usage():
    """Print usage information and exit."""
    print("""
Usage: vaspFix.py <input> <output>

This script support VASP5 Structure file format (i.e. POSCAR)
for fix atom in Structure file.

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
        o.write("Generated by vaspFix.py\n")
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


def minimum_image_distances(diff_cartesian, lattice_matrix):
    """Return the exact minimum-image length (Å) of each vector, for any cell shape.

    After wrapping, image k can only be shorter if |k_i| <= |d| |b_i| + 0.5, where b_i are
    the reciprocal vectors without 2 pi. For normal cells this gives the usual 27 images.
    """
    inverse = np.linalg.inv(lattice_matrix)
    diff_direct = diff_cartesian @ inverse
    diff_wrapped = (diff_direct - np.round(diff_direct)) @ lattice_matrix

    radius = np.linalg.norm(diff_wrapped, axis=1).max(initial=0.0)
    n_max = np.ceil(radius * np.linalg.norm(inverse, axis=0) + 0.5).astype(int)
    images = (np.indices(2 * n_max + 1).reshape(3, -1).T - n_max) @ lattice_matrix
    return np.linalg.norm(diff_wrapped[:, np.newaxis, :] + images, axis=2).min(axis=1)


def refix(poscar):
    """Return the starting flags, and True if the fixing menu must be skipped."""
    flags = np.full((poscar["total_atoms"], 3), 'T')
    if not poscar["selective_dynamics"]:
        return flags, False

    while True:
        print("""
Selective Dynamics already present in input
  Y) Reset all flags to T T T, then re-apply fixes
  A) Keep existing flags and add more fixes on top
  N) Keep existing flags as-is and skip to output""")
        option = input("Choice (Y/A/N): ").strip().upper()
        if option in ('Y', 'A', 'N'):
            return flags if option == 'Y' else poscar["flags"], option == 'N'
        print("ERROR! Enter Y, A, or N.")


def select_radius(poscar):
    """Return the atoms outside a cutoff radius from the centre of the chosen atoms."""
    lattice_matrix = poscar["lattice_matrix"]
    targets = select_index(poscar["total_atoms"], poscar["species"], f"""
Choose reference point
Input element-symbol and/or atom-indexes to choose ({1:>3} to {poscar["total_atoms"]:>3})
(Free-format input, e.g., 1 3 1-4 C H all)""")

    # Unwrap the chosen atoms into one piece before averaging
    reference_point = np.mean(unwrap(poscar["positions_direct"][targets]), axis=0) @ lattice_matrix
    distances = minimum_image_distances(poscar["positions_cartesian"] - reference_point, lattice_matrix)

    while True:
        try:
            radius = float(input("Input cutoff radius in Angstrom (select atoms outside cutoff radius): "))
            if radius > 0:
                break
        except ValueError:
            pass
        print("ERROR! Input cutoff radius must be a positive number.")

    # An atom exactly at the radius is not outside; 1e-5 Å covers the rounding of the positions
    return np.flatnonzero(distances > radius + 1e-5)


def select_file(total_atoms, labels):
    """Read the flags from FIXED_ATOMS_LIST (atoms in output order), or ask for its path."""
    filepath = 'FIXED_ATOMS_LIST'
    while True:
        try:
            with open(filepath, 'r') as f:
                rows = [line.split() for line in f.readlines()[3:] if line.strip()]
            if len(rows) != total_atoms:
                print("ERROR! The numbers of atom in FIXED_ATOMS_LIST and POSCAR files not match!")
            elif any(len(row) < 5 for row in rows):
                print("ERROR! Each atom in FIXED_ATOMS_LIST must have an index, a label, and 3 flags!")
            elif [row[1] for row in rows] != labels:
                print("ERROR! The atom labels in FIXED_ATOMS_LIST and POSCAR files not match!")
            else:
                return np.array([row[2:5] for row in rows])
        except FileNotFoundError:
            pass
        filepath = input("Enter your FIXED_ATOMS_LIST path: ")


def select_direction(is_direct=True):
    """Ask which flag columns (0, 1, 2) to fix.

    The names follow the input POSCAR: a, b, c for Direct and x, y, z for Cartesian.
    """
    kind, axes = ("lattice", "abc") if is_direct else ("Cartesian", "xyz")
    print(f"""
Input the {kind} direction index to fix (1 to 3):
1) {axes[0]} direction
2) {axes[1]} direction
3) {axes[2]} direction
(Free-format input, e.g., 1 3 1-3 all)""")
    while True:
        columns = []
        for item in input().split():
            if item.lower() == 'all':
                columns.extend(range(3))
            elif '-' in item:
                try:
                    low, high = sorted(map(int, item.split('-')))
                except ValueError:
                    print(f"ERROR! '{item}' is not a valid range. Try again.")
                    break
                columns.extend(range(low - 1, high))
            elif item.isdecimal():
                columns.append(int(item) - 1)
            else:
                print(f"ERROR! '{item}' is not a direction index. Try again.")
                break
        else:
            if columns and all(0 <= column < 3 for column in columns):
                return columns
            print("ERROR! Directions must be between 1 and 3. Try again.")


def fix_mode(poscar, flags, labels):
    """Ask for the fixing method and return the new flags ('F' = fixed)."""
    print("""
Choices of fixing atoms method
1) Atomic Indexes/Labels
2) Cutoff Radius From Reference Point
3) Read From FIXED_ATOMS_LIST File""")
    while (mode := input("Enter choice: ")) not in ('1', '2', '3'):
        print("ERROR! Must choose fixing atoms method")

    if mode == '3':
        # Only fixed directions (F or .FALSE.) are taken from the file, so choice A only adds fixes
        file_flags = select_file(poscar["total_atoms"], labels)
        return np.where(np.char.startswith(np.char.lstrip(np.char.upper(file_flags), '.'), 'F'), 'F', flags)
    selected_atoms = select_index(poscar["total_atoms"], poscar["species"]) if mode == '1' else select_radius(poscar)
    flags[np.ix_(selected_atoms, select_direction(poscar["is_direct"]))] = 'F'
    return flags


def write_selected(flags, labels, is_direct=True):
    """Write FIXED_ATOMS_LIST (index, label, flags), which mode 3 can read again."""
    with open("FIXED_ATOMS_LIST", 'w') as o:
        o.write("#                Fix Status\n")
        o.write(f"#Index   LABEL   {'a  b  c' if is_direct else 'x  y  z'}\n")
        o.write("#--------------------------\n")
        for i, (label, flag) in enumerate(zip(labels, flags), start=1):
            o.write(f"{i:5}   {label}    {'  '.join(flag)}\n")


def main():
    """Read the POSCAR, fix the chosen atoms, and write the POSCAR and FIXED_ATOMS_LIST."""
    if '-h' in argv or '--help' in argv or len(argv) != 3:
        usage()

    # Repeated elements are grouped first, so typed indexes and labels follow the output order
    poscar = mapping_elements(read_POSCAR(argv[1]))
    digits = len(str(max(poscar["atom_counts"]))) + 1
    labels = [f"{element}{i:0{digits}d}" for element, count in zip(poscar["elements"], poscar["atom_counts"])
              for i in range(1, count + 1)]

    flags, skip = refix(poscar)
    if not skip:
        flags = fix_mode(poscar, flags, labels)
    write_POSCAR(argv[2], {**poscar, "selective_dynamics": True, "flags": flags})
    write_selected(flags, labels, poscar["is_direct"])


if __name__ == "__main__":
    main()
