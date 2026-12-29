#!/usr/bin/env python

from sys import argv, exit
import os
import readline
import numpy as np


def usage():
    """Print usage information and exit."""
    print("""
Usage: calDistance.py <input>

This script calculate distance between atoms from POSCAR/CONTCAR files.

This script was inspired by Jiraroj T-Thienprasert
and developed by Thanasee Thanasarnsurapong.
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
        o.write("Generated by calDistance.py\n")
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


def ask_atom(total_atoms, name, pair=""):
    """Ask for one atom index; return it 0-based."""
    while not 1 <= (atom := ask_values(f"Choose the {name}{pair} (  1 to {total_atoms:>3}): ",
                                       "  ERROR! Invalid input! Range of input must be 1.", int)[0]) <= total_atoms:
        print(f"ERROR! WRONG No. of the {name}")
    return atom - 1


def ask_number(name):
    """Ask for a positive number of pairs."""
    while (number := ask_values(f"Enter number of {name}: ", f"ERROR! Range of number of {name} must be 1.", int,
                                type_error="ERROR! Please enter a number.")[0]) < 1:
        print(f"ERROR! Number of {name} must be a positive integer.")
    return number


def format_table(title, header, pairs, distances, space=""):
    """Return the distance table, with the average in the last line."""
    lines = [f"# Distance between {title}", header]
    lines += [f"  {a:>5s}  {b:>5s}  {space}{distance:>12.8f}" for (a, b), distance in zip(pairs, distances)]
    return "\n".join(lines + [f"      {space}Average   {np.mean(distances):>12.8f}"])


def one_to_all(poscar, labels):
    """Method 1: distances from one atom to all others, in POSCAR order and sorted."""
    if poscar["total_atoms"] == 1:
        print("ERROR! The structure has only 1 atom.")
        exit(1)
    positions = poscar["positions_cartesian"]
    atom = ask_atom(poscar["total_atoms"], "selected atom")
    others = [i for i in range(poscar["total_atoms"]) if i != atom]
    distances = minimum_image_distances(positions[others] - positions[atom], poscar["lattice_matrix"])

    for filepath, order in (("distance-unsorted.dat", range(len(others))),
                            ("distance-sorted.dat", np.argsort(distances, kind="stable"))):
        with open(filepath, 'w') as o:
            o.write(format_table(f"{labels[atom]} and all other atoms", "#   Atom1  Atom2     Distance",
                                 [(labels[atom], labels[others[i]]) for i in order], distances[order]) + "\n")


def atom_pairs(poscar, labels):
    """Method 2: distances between pairs of atoms."""
    positions = poscar["positions_cartesian"]
    pairs = []
    for i in range(1, ask_number("pair atoms") + 1):
        print(f"\nFor pair {i:>3}")
        pairs.append([ask_atom(poscar["total_atoms"], f"{name} selected atom", f" of pair {i:>3}")
                      for name in ("1st", "2nd")])
    first, second = np.array(pairs).T
    distances = minimum_image_distances(positions[second] - positions[first], poscar["lattice_matrix"])

    table = format_table("2 atoms", "# Atom1  Atom2    Distance", [(labels[i], labels[j]) for i, j in pairs], distances)
    print(table)
    with open("distance-atom-atom.dat", 'w') as o:
        o.write(table + "\n")


def atom_molecule(poscar, labels):
    """Method 3: distances from atoms to the geometric centres of groups of atoms.

    A group is put in one piece before averaging, so it can cross the cell boundary.
    """
    digits = len(str(poscar["total_atoms"])) + 1
    pairs, vectors = [], []
    for i in range(1, ask_number("pair atom-molecule") + 1):
        print(f"\nFor pair {i:>3}")
        atom = ask_atom(poscar["total_atoms"], "selected atom", f" of pair {i:>3}")
        molecule = select_index(poscar["total_atoms"], poscar["species"])
        centre = np.mean(unwrap(poscar["positions_direct"][molecule]), axis=0) @ poscar["lattice_matrix"]
        pairs.append((labels[atom], f"{i:0{digits}d}"))
        vectors.append(centre - poscar["positions_cartesian"][atom])
    distances = minimum_image_distances(np.array(vectors), poscar["lattice_matrix"])

    table = format_table("selected atom and molecule", "# Atom     Molecule  Distance", pairs, distances, space="  ")
    print(table)
    with open("distance-atom-molecule.dat", 'w') as o:
        o.write(table + "\n")


def z_distance(poscar):
    """Method 4: distance along z from the highest substrate atom to the lowest adsorbent atom.

    The structure is put in one piece along c first (the largest gap is the vacuum), so a
    slab that crosses the cell boundary is measured correctly.
    """
    print("Tip: this method can measure the thickness of your system.")
    substrate, adsorbent = [
        select_index(poscar["total_atoms"], poscar["species"],
                     f"\n{name} — input element-symbol and/or atom-indexes ({1:>3} to {poscar['total_atoms']:>3})\n"
                     "(Free-format input, e.g., 1 3 1-4 C H  — 'all' not allowed)", False)
        for name in ("Substrate", "Adsorbent")]

    positions = poscar["positions_direct"].copy()
    positions[:, 2] = unwrap(positions)[:, 2]
    z = (positions @ poscar["lattice_matrix"])[:, 2]
    print(f"Distance along z-axis is {abs(z[adsorbent].min() - z[substrate].max()):>12.8f} Angstrom.")


def main():
    """Read the POSCAR, ask for the method, and write the distances."""
    if '-h' in argv or '--help' in argv or len(argv) != 2:
        usage()

    poscar = read_POSCAR(argv[1])
    is_repeated = len(set(poscar["elements"])) != len(poscar["elements"])
    poscar = mapping_elements(poscar)
    digits = len(str(max(poscar["atom_counts"]))) + 1
    labels = [f"{element}{i:0{digits}d}" for element, count in zip(poscar["elements"], poscar["atom_counts"])
              for i in range(1, count + 1)]

    # Atom indexes follow the regrouped order; write it out so they can be looked up
    if is_repeated:
        write_POSCAR("MAPPED.vasp", poscar, poscar["is_direct"])
        print("\nREMIND! Repeated element blocks were regrouped by element.")
        print("        Atom indexes and labels below follow the regrouped order, not the input file.")
        print("        Regrouped structure written to: MAPPED.vasp")

    print("""
Choices of calculating distance
 1) Between selected atom and all other atoms
 2) Between 2 selected atoms
 3) Between selected atom and molecule
 4) Between highest atom in substrate and lowest atom in molecule (along z-axis only)""")
    while (method := input("Enter choice : ")) not in ('1', '2', '3', '4'):
        print("ERROR! Wrong choice")

    if method == '1':
        one_to_all(poscar, labels)
    elif method == '2':
        atom_pairs(poscar, labels)
    elif method == '3':
        atom_molecule(poscar, labels)
    else:
        z_distance(poscar)


if __name__ == "__main__":
    main()
