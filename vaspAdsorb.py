#!/usr/bin/env python

from sys import argv, exit
import os
import readline
import numpy as np


def usage():
    """Print usage information and exit."""
    print("""
Usage: vaspAdsorb.py <substrate input> <adsorbent input> <output>

This script design to prepare position file for adsorption calculation
which has 2 main functions:
  1) adsorb on specific site
  2) adsorb around target atom
This script support VASP5 position file format (i.e. POSCAR).

This script was inspired by Aroon Ananchuensook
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


VDW_RADIUS = {
    'H':  1.20, 'He': 1.43, 'Li': 2.12, 'Be': 1.98, 'B':  1.91, 'C':  1.77,
    'N':  1.66, 'O':  1.50, 'F':  1.46, 'Ne': 1.58, 'Na': 2.50, 'Mg': 2.51,
    'Al': 2.25, 'Si': 2.19, 'P':  1.90, 'S':  1.89, 'Cl': 1.82, 'Ar': 1.83,
    'K':  2.73, 'Ca': 2.62, 'Sc': 2.58, 'Ti': 2.46, 'V':  2.42, 'Cr': 2.45,
    'Mn': 2.45, 'Fe': 2.44, 'Co': 2.40, 'Ni': 2.40, 'Cu': 2.38, 'Zn': 2.39,
    'Ga': 2.32, 'Ge': 2.29, 'As': 1.88, 'Se': 1.82, 'Br': 1.86, 'Kr': 2.25,
    'Rb': 3.21, 'Sr': 2.84, 'Y':  2.75, 'Zr': 2.52, 'Nb': 2.56, 'Mo': 2.45,
    'Tc': 2.44, 'Ru': 2.46, 'Rh': 2.44, 'Pd': 2.15, 'Ag': 2.53, 'Cd': 2.49,
    'In': 2.43, 'Sn': 2.42, 'Sb': 2.47, 'Te': 1.99, 'I':  2.04, 'Xe': 2.06,
    'Cs': 3.48, 'Ba': 3.03, 'La': 2.98, 'Ce': 2.88, 'Pr': 2.92, 'Nd': 2.95,
    'Sm': 2.90, 'Eu': 2.87, 'Gd': 2.83, 'Tb': 2.79, 'Dy': 2.87, 'Ho': 2.81,
    'Er': 2.83, 'Tm': 2.79, 'Yb': 2.80, 'Lu': 2.74, 'Hf': 2.63, 'Ta': 2.53,
    'W':  2.57, 'Re': 2.49, 'Os': 2.48, 'Ir': 2.41, 'Pt': 2.29, 'Au': 2.32,
    'Hg': 2.45, 'Tl': 2.47, 'Pb': 2.60, 'Bi': 2.54, 'Ac': 2.80, 'Th': 2.93,
    'Pa': 2.88, 'U':  2.71, 'Np': 2.82, 'Pu': 2.81, 'Am': 2.83, 'Cm': 3.05,
    'Cf': 3.05,
}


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
        o.write("Generated by vaspAdsorb.py\n")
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


def ask_integer(prompt, range_error, high=np.inf):
    """Ask until the input is one integer from 1 to `high`."""
    while True:
        try:
            value = int(input(prompt))
            if 1 <= value <= high:
                return value
            print(range_error)
        except ValueError:
            print("ERROR! Invalid input! Please enter a number.")


def ask_float(prompt, type_error, finite_error=None):
    """Ask until the input is one finite number."""
    while True:
        try:
            value = float(input(prompt))
            if np.isfinite(value):
                return value
            print(finite_error or type_error)
        except ValueError:
            print(type_error)


def ask_distance(prompt):
    """Ask for a distance in Å; a negative value means the sum of the vdW radii."""
    return ask_float(prompt, "ERROR! Distance must be a number. Try again.",
                     "ERROR! Distance must be a finite number. Try again.")


def vdw_radii(species):
    """Return the Alvarez vdW radius of each atom in Å (2.00 with a REMIND if not tabulated)."""
    # The fractional H of VASP (H.25 to H1.75) has the radius of H
    species = [element.rstrip('.0123456789') for element in species]
    for element in dict.fromkeys(species):
        if element not in VDW_RADIUS:
            print(f"REMIND! No Alvarez vdW radius for {element}. Using 2.00 Angstrom.")
    return np.array([VDW_RADIUS.get(element, 2.00) for element in species])


def select_side():
    """Ask for the side of the substrate; return 1 (top, +z) or -1 (bottom, -z)."""
    print("""
Side of substrate to place adsorbent
1) Top side
2) Bottom side""")
    while (option := input("Enter choice: ")) not in ('1', '2'):
        print("ERROR! Choose again")
    return 1 if option == '1' else -1


def select_site(substrate, title):
    """Ask for a site on the substrate; return its Cartesian x, y in Å."""
    print(f"""
{title}
1) Choose atoms surround the positioning point
   If 1 atom means ontop that atom
   If 2 or more atoms mean on top of center point of these atoms
2) Custom position in Direct coordinate""")
    while (option := input("Enter choice: ")) not in ('1', '2'):
        print("ERROR! Choose again")

    if option == '1':
        selected_atoms = select_index(substrate["total_atoms"], substrate["species"])
        site = np.mean(unwrap(substrate["positions_direct"][selected_atoms]), axis=0)
        # Use c of the whole substrate in one piece (this matters only if c is tilted)
        one_piece = substrate["positions_cartesian"][selected_atoms] @ np.linalg.inv(substrate["lattice_matrix"])
        site[2] = np.mean(one_piece[:, 2])
    else:
        site = np.array([ask_float(f"Enter position in {axis} direction (direct): ",
                                   "ERROR! Wrong input! Try again") for axis in 'ab'] + [0.0])
    return (site @ substrate["lattice_matrix"])[:2]


def place_onsite(substrate, adsorbent):
    """Place each copy above or below a chosen site; return the list of positions (Å).

    The lowest (top side) or highest (bottom side) adsorbent atom is put at the
    given distance from the reference height of the substrate. The auto distance
    makes the outermost vdW spheres (height + radius) of both structures touch.
    """
    z = substrate["positions_cartesian"][:, 2]
    positions = adsorbent["positions_cartesian"]
    number = ask_integer("Enter number of adsorbent: ", "ERROR! Number of adsorbent must be positive integer")
    distance = ask_distance("Enter distance between substrate and adsorbent (Angstrom): ")
    if distance < 0:
        radii_substrate, radii_adsorbent = vdw_radii(substrate["species"]), vdw_radii(adsorbent["species"])

    copies = []
    for n in range(1, number + 1):
        side = select_side()
        outer, facing = ("highest", "lowest") if side == 1 else ("lowest", "highest")

        # Reference height of the substrate
        print(f"""
Method of reference height of substrate
1) {outer} atom in substrate
2) selected atom in substrate
3) average height from atoms in substrate""")
        while (option := input("Enter choice: ")) not in ('1', '2', '3'):
            print("ERROR! Choose again")
        if option == '2':
            atom = ask_integer(f"Select atom in substrate ({1:>3} to {len(z):>3}): ",
                               "ERROR! WRONG No. of atom in substrate!", len(z)) - 1
        else:
            atom = np.argmax(side * z)
        z_substrate = np.mean(z) if option == '3' else z[atom]
        facing_atom = np.argmin(side * positions[:, 2])
        z_adsorbent = positions[facing_atom, 2]

        gap = distance
        if distance < 0:
            if option != '2':
                atom = np.argmax(side * z + radii_substrate)
            contact = np.argmin(side * positions[:, 2] - radii_adsorbent)
            gap = radii_substrate[atom] + radii_adsorbent[contact] + side * (z_adsorbent - positions[contact, 2])
            if option == '3':
                print(f"REMIND! Auto distance uses the vdW radius of the outermost atom "
                      f"({substrate['species'][atom]}), measured from the average height.")
            else:
                gap += side * (z[atom] - z_substrate)
            print(f"Auto-defined distance for adsorbent {n:>2}: {gap:.3f} Angstrom (vdW spheres of substrate "
                  f"{substrate['species'][atom]} {atom + 1} and adsorbent {adsorbent['species'][contact]} {contact + 1})")

        # Point of the adsorbent that is put on the site
        anchor = positions[0]
        if len(positions) > 1:
            print(f"""
Choices of selecting the drop point of adsorbent
1) center of adsorbent
2) selected atom in adsorbent or {facing} atom in adsorbent""")
            while (option := input("Enter choice: ")) not in ('1', '2'):
                print("ERROR! Choose again")
            facing_atoms = np.flatnonzero(np.isclose(positions[:, 2], z_adsorbent)) + 1
            if option == '1':
                anchor = np.mean(positions, axis=0)
            elif len(facing_atoms) == 1:
                anchor = positions[facing_atom]
            else:
                print(f"The {facing} atom in adsorbent : {facing_atoms.tolist()}")
                for i, symbol in enumerate(adsorbent["species"], start=1):
                    print(f"{symbol} atom : {i:>3}")
                anchor = positions[ask_integer(f"Select atom in adsorbent (  1 to {len(positions):>3}): ",
                                               "ERROR! WRONG No. of atom in adsorbent!", len(positions)) - 1]

        site = select_site(substrate, f"Choices of positioning adsorbent for adsorbent {n:>2}")
        copies.append(positions + np.append(site - anchor[:2], z_substrate + side * gap - z_adsorbent))

    return copies


def place_around(substrate, adsorbent):
    """Place copies evenly (2π / number) around target atoms; return the list of positions (Å).

    The side is detected from the target z relative to the substrate mean z, and is
    asked for within 0.01 Å of the mean. The lowest (top) or highest (bottom)
    adsorbent atom is put at the target z.
    """
    z = substrate["positions_cartesian"][:, 2]
    positions = adsorbent["positions_cartesian"]
    inplane = substrate["lattice_matrix"][:2, :2]
    number_targets = ask_integer("Enter number of target atoms: ", "ERROR! Number of target atoms must be positive integer")
    distance = ask_distance("Enter radial distance from target atom (Angstrom): ")

    copies = []
    for t in range(1, number_targets + 1):
        print(f"\nTarget atom {t:>2}")
        atom = ask_integer(f"Select target atom in substrate ({1:>3} to {len(z):>3}): ",
                           "ERROR! WRONG No. of atom in substrate!", len(z)) - 1
        target = substrate["positions_cartesian"][atom]
        number = ask_integer(f"Enter number of adsorbents around target {t:>2}: ",
                             "ERROR! Number of adsorbents must be positive integer")

        height = target[2] - np.mean(z)
        side = np.sign(height) if abs(height) > 1e-2 else select_side()
        facing_atom = np.argmin(side * positions[:, 2])
        reference = np.append(np.mean(positions[:, :2], axis=0), positions[facing_atom, 2])

        # Direction to the nearest image of the initial site (0, 0 comes first, so it wins a tie)
        images = np.array([[i, j] for i in (0, 1, -1, 2, -2) for j in (0, 1, -1, 2, -2)])
        while True:
            site = select_site(substrate, f"Choices of define initial adsorption site of target {t:>2}")
            direct = (site - target[:2]) @ np.linalg.inv(inplane)
            vectors = (direct - np.round(direct) + images) @ inplane
            lengths = np.linalg.norm(vectors, axis=1)
            if lengths.min() > 1e-3:
                break
            print("ERROR! Initial site cannot be the same as the target atom.")
        nearest = np.argmin(np.round(lengths, 6))

        radius = distance
        if distance < 0:
            pair = [substrate["species"][atom], adsorbent["species"][facing_atom]]
            radius = np.sum(vdw_radii(pair))
            print(f"Auto-defined radial distance for target {t:>2}: {radius:.3f} Angstrom ({pair[0]}-{pair[1]} vdW radii)")
        shift = np.append(radius * vectors[nearest] / lengths[nearest], 0.0)

        for i in range(number):
            cos, sin = np.cos(2 * np.pi * i / number), np.sin(2 * np.pi * i / number)
            rotate = np.array([[cos, -sin, 0], [sin, cos, 0], [0, 0, 1]])
            copies.append((positions - reference + shift) @ rotate.T + target)

    return copies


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


def main():
    """Read the substrate and the adsorbent, place the copies, and write the output with a summary."""
    if '-h' in argv or '--help' in argv or len(argv) != 4:
        usage()

    substrate = read_POSCAR(argv[1])
    adsorbent = read_POSCAR(argv[2])

    # Rebuild each structure in one piece, so the highest and lowest atoms are correct
    for structure in (substrate, adsorbent):
        structure["positions_cartesian"] = unwrap(structure["positions_direct"]) @ structure["lattice_matrix"]

    print("""
Method of positioning adsorbent
1) On site
2) Around target atom""")
    while (option := input("Enter choice: ")) not in ('1', '2'):
        print("ERROR! Wrong choice")
    copies = place_onsite(substrate, adsorbent) if option == '1' else place_around(substrate, adsorbent)

    # Combine the structures; missing flags are T T T
    lattice_matrix = substrate["lattice_matrix"]
    species = substrate["species"] + adsorbent["species"] * len(copies)
    total_atoms = len(species)
    selective_dynamics = substrate["selective_dynamics"] or adsorbent["selective_dynamics"]
    flags = np.full((total_atoms, 3), 'T')
    if selective_dynamics:
        flags = np.vstack([structure["flags"] if structure["selective_dynamics"]
                           else np.full((structure["total_atoms"], 3), 'T')
                           for structure in [substrate] + [adsorbent] * len(copies)])
    else:
        while not (answer := input("Want to selective dynamic? (Y/N): ").strip().upper()).startswith(('Y', 'N')):
            print("ERROR! Wrong input selective dynamic mode")
        if answer.startswith('Y'):
            selective_dynamics = True
            flags[np.ix_(select_index(total_atoms, species), select_direction())] = 'F'

    positions_adsorbent = (np.vstack(copies) @ np.linalg.inv(lattice_matrix)) % 1.0
    positions_direct = np.vstack([substrate["positions_direct"], positions_adsorbent])
    combined = mapping_elements({"lattice_matrix":      lattice_matrix,
                                 "elements":            substrate["elements"] + adsorbent["elements"],
                                 "species":             species,
                                 "total_atoms":         total_atoms,
                                 "positions_cartesian": positions_direct @ lattice_matrix,
                                 "positions_direct":    positions_direct,
                                 "selective_dynamics":  selective_dynamics,
                                 "flags":               flags})
    write_POSCAR(argv[3], combined)

    print(f"\nAdsorption structure written to: {argv[3]}")
    print("-" * 49)
    print("  Element  |  Substrate  |  Adsorbent  |  Total")
    print("-" * 49)
    for element, count in zip(combined["elements"], combined["atom_counts"]):
        n_substrate = substrate["species"].count(element)
        print(f"  {element:<9}|  {n_substrate:<11}|  {count - n_substrate:<11}|  {count}")
    print("-" * 49)
    print(f"  Total    |  {substrate['total_atoms']:<11}|  {total_atoms - substrate['total_atoms']:<11}|  {total_atoms}")
    print("-" * 49 + "\n")


if __name__ == "__main__":
    main()
