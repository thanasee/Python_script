#!/usr/bin/env python

from sys import argv, exit
import os
import readline
import numpy as np


def usage():
    """Print usage information and exit."""
    print("""
Usage: vaspDefect.py <input> <output>

This script is designed to apply defects to the systems
which has 4 defect types available:
  1) vacancy
  2) substitution
  3) interstitial
  4) displacement
This script support VASP5 position file format (i.e. POSCAR).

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
        o.write("Generated by vaspDefect.py\n")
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


def ask_element(prompt):
    """Ask until a valid element symbol is entered."""
    while (element := input(prompt).strip()) not in _ELEMENT_SYMBOLS:
        print("ERROR! Element symbol is not valid.")
    return element


def apply_vacancy(poscar):
    """Remove the selected atoms (at least one atom must remain)."""
    print("\nVacancy: select atom(s) to remove")
    while len(selected_atoms := select_index(poscar["total_atoms"], poscar["species"])) == poscar["total_atoms"]:
        print("ERROR! Cannot remove all atoms. At least one atom must remain. TRY AGAIN!")

    keep = [i for i in range(poscar["total_atoms"]) if i not in selected_atoms]
    return {**poscar,
            "species":          [poscar["species"][i] for i in keep],
            "positions_direct": poscar["positions_direct"][keep],
            "flags":            poscar["flags"][keep] if poscar["selective_dynamics"] else None}


def apply_substitution(poscar):
    """Change the element of the selected atoms.

    A new element is placed right after the element it replaces (the last one if several).
    """
    print("\nSubstitution: select atom(s) to replace")
    selected_atoms = select_index(poscar["total_atoms"], poscar["species"])
    new_element = ask_element("Enter the new element symbol for substitution: ")
    elements = poscar["elements"].copy()
    if new_element not in elements:
        elements.insert(max(elements.index(poscar["species"][i]) for i in selected_atoms) + 1, new_element)
    return {**poscar,
            "elements": elements,
            "species":  [new_element if i in selected_atoms else e for i, e in enumerate(poscar["species"])]}


def apply_interstitial(poscar):
    """Add one free (T T T) atom at the centre of selected atoms or at a fractional site."""
    print("""
Interstitial: define insertion site

Interstitial site definition:
1) Average position of selected atoms (select >= 2 atoms)
2) Custom position in Direct coordinate""")
    while True:
        mode = input("Enter the site definition mode: ").strip()
        if mode == '1' and poscar["total_atoms"] == 1:
            print("ERROR! Mode 1 needs at least 2 atoms in the structure. Choose again.")
        elif mode in ('1', '2'):
            break
        else:
            print("ERROR! Choose again.")

    if mode == '1':
        while len(selected_atoms := select_index(poscar["total_atoms"], poscar["species"])) < 2:
            print("ERROR! Select at least 2 atoms to define the interstitial site.")
        site = np.mean(unwrap(poscar["positions_direct"][selected_atoms]), axis=0)
    else:
        print("Enter the fractional coordinates of the interstitial site:")
        site = np.array(ask_values("  a b c: ", "ERROR! Enter exactly 3 values.", count=3,
                                   type_error="ERROR! Non-numeric input. Try again."))

    new_element = ask_element("Enter the element symbol for the interstitial atom: ")
    return {**poscar,
            "species":          poscar["species"] + [new_element],
            "positions_direct": np.vstack([poscar["positions_direct"], site % 1.0]),
            "flags":            np.vstack([poscar["flags"], ['T'] * 3]) if poscar["selective_dynamics"] else None}


def apply_displacement(poscar):
    """Move atoms above the largest z gap (e.g. an adsorbate) rigidly to a new xy site.

    The site is the centre of the chosen atoms (1 atom = on top) or a fractional a, b
    position. The Cartesian z is kept.
    """
    print("\nDisplacement: select atom(s) to move")
    lattice_matrix, species = poscar["lattice_matrix"], poscar["species"]

    # One piece along c, so the vacuum lies outside the z range and the largest
    # gap left is between the substrate and the adsorbate
    positions = poscar["positions_direct"].copy()
    positions[:, 2] = unwrap(positions)[:, 2]
    z = (positions @ lattice_matrix)[:, 2]
    z_sorted = np.sort(z)
    gaps = np.diff(z_sorted)
    k = np.argmax(gaps)
    threshold = (z_sorted[k] + z_sorted[k + 1]) / 2.0
    print(f"\nAuto threshold: Z = {threshold:.5f} Å  "
          f"(largest gap {gaps[k]:.5f} Å between {z_sorted[k]:.5f} and {z_sorted[k + 1]:.5f} Å)")

    detected = [i for i in range(len(species)) if z[i] > threshold]
    if not detected:
        print(f"No atoms detected above Z = {threshold:.5f} Å.")
        print("Returning unchanged structure.")
        return poscar

    print(f"\nDetected {len(detected)} atom(s) above Z = {threshold:.5f} Å:")
    print(f"  {'Index':>6}  {'Species':>8}")
    for i in detected:
        print(f"  {i + 1:>6}  {species[i]:>8}")

    print("\nSelect atom(s) to displace from the detected list")
    while not set(selected_atoms := select_index(len(species), species)) <= set(detected):
        print("ERROR! All selected atoms must be from the detected list above.")

    print("""
Choices of define final adsorption site
1) Choose atoms surround the positioning point
   If 1 atom means ontop that atom
   If 2 or more atoms mean on top of center point of these atoms
2) Custom position in Direct coordinate""")
    while (mode := input("Enter choice: ")) not in ('1', '2'):
        print("ERROR! Choose again.")

    def centre(atoms):
        return np.append(np.mean(unwrap(positions[atoms])[:, :2], axis=0), np.mean(positions[atoms, 2]))

    start = centre(selected_atoms)
    if mode == '1':
        site = centre(select_index(len(species), species))
    else:
        error = "ERROR! Wrong input! Try again"
        a, b = [ask_values(f"Enter position in {axis} direction (direct): ", error, type_error=error)[0] for axis in 'ab']
        site = np.array([a, b, np.floor(start[2])])

    shift = (site - start) @ lattice_matrix
    shift[2] = 0.0
    positions_direct = poscar["positions_direct"].copy()
    positions_direct[selected_atoms] = (positions_direct[selected_atoms] + shift @ np.linalg.inv(lattice_matrix)) % 1.0
    return {**poscar, "positions_direct": positions_direct}


def apply_defect(poscar):
    """Ask for the defect type, apply it, and group the atoms by element again."""
    print("""
Choices of defect types:
1) Vacancy
2) Substitution
3) Interstitial
4) Displacement""")
    defects = {'1': apply_vacancy, '2': apply_substitution, '3': apply_interstitial, '4': apply_displacement}
    while True:
        choice = input("Enter Choice: ")
        if choice in ('1', '4') and poscar["total_atoms"] == 1:
            print("ERROR! This defect type needs at least 2 atoms in the structure. Choose again.")
        elif choice in defects:
            break
        else:
            print("ERROR! Choose again.")

    result = defects[choice](poscar)
    result = {**result,
              "total_atoms":         len(result["species"]),
              "positions_cartesian": result["positions_direct"] @ poscar["lattice_matrix"]}
    # The elements keep their order; the element of an interstitial atom goes last if it is new
    elements = dict.fromkeys(result["elements"] + result["species"])
    return mapping_elements(result, sort_elements=[e for e in elements if e in result["species"]])


def main():
    """Read the input POSCAR, apply one defect type, and write the output."""
    if '-h' in argv or '--help' in argv or len(argv) != 3:
        usage()

    write_POSCAR(argv[2], apply_defect(mapping_elements(read_POSCAR(argv[1]))))


if __name__ == "__main__":
    main()
