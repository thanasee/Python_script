#!/usr/bin/env python

from sys import argv, exit
import os
import readline
import numpy as np


def usage():
    """Print usage information and exit."""
    print("""
Usage: vaspStack.py <input>

This script supports VASP5 structure file format (i.e. POSCAR)
for generated bilayer from input file and also prepared stacking images
only support monolayer file which has vacuum space in z direction.
Every flip x lattice operation x shift is built; only symmetry-distinct
bilayers are written (spglib sets the rotation centre).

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
        o.write("Generated by vaspStack.py\n")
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


def vdw_radii(species):
    """Return the Alvarez vdW radius of each atom in Å (2.00 with a REMIND if not tabulated)."""
    # The fractional H of VASP (H.25 to H1.75) has the radius of H
    species = [element.rstrip('.0123456789') for element in species]
    for element in dict.fromkeys(species):
        if element not in VDW_RADIUS:
            print(f"REMIND! No Alvarez vdW radius for {element}. Using 2.00 Angstrom.")
    return np.array([VDW_RADIUS.get(element, 2.00) for element in species])


def stack_heights(poscar, cell_height, is_janus):
    """Return the heights (Å) of the first and second layers for each z flip.

    F0 = no flip, Fz = second layer flipped, Fz1 = first layer flipped (only for a
    Janus layer, whose two faces differ, to bring its two bottom faces together).
    The outermost vdW spheres (height + radius) of the two layers just touch.
    """
    z, species = poscar["positions_cartesian"][:, 2], poscar["species"]
    radii = vdw_radii(species)
    flips = [("F0", z, z), ("Fz", z, -z)]
    if is_janus:
        print("The two faces of the monolayer differ (Janus): Fz1 (first layer flipped) is added.")
        flips.append(("Fz1", -z, z))

    heights, shortest = {}, None
    for flip, first, second in flips:
        top, bottom = np.argmax(first + radii), np.argmin(second - radii)
        second = second + (first[top] + radii[top]) - (second[bottom] - radii[bottom])
        heights[flip] = (first, second)
        gap, vacuum = second.min() - first.max(), cell_height - (second.max() - first.min())
        print(f"Interlayer gap ({flip}): {gap:.4f} Å (vdW spheres of {species[top]} {top + 1} in the first layer "
              f"and {species[bottom]} {bottom + 1} in the second layer)")
        if vacuum <= gap and (shortest is None or vacuum < shortest[0]):
            shortest = (vacuum, gap, flip)

    if shortest is not None:
        vacuum, gap, flip = shortest
        print(f"WARNING! Vacuum left in the bilayer cell is {vacuum:.4f} Å ({flip}), "
              f"not larger than the interlayer gap ({gap:.4f} Å).")
        print("         The cell is too short along c: each layer also faces its periodic image")
        print("         across a smaller gap, and the bilayer may be drawn split across the cell.")
        print("         Add vacuum to the monolayer first (e.g. vaspVacuum.py), then run again.")
    return heights


def get_pivot(poscar):
    """Return the Cartesian x, y (Å) of the centre for the in-plane operations.

    It is the origin of the spglib standard layer-group setting, a point of highest
    site symmetry of the monolayer that need not be an atom.
    """
    try:
        import spglib
    except ImportError:
        spglib = None
    kind, dataset = "layer", None
    if spglib is not None:
        numbers = [poscar["elements"].index(e) + 1 for e in poscar["species"]]
        cell = (poscar["lattice_matrix"], poscar["positions_direct"], numbers)
        if hasattr(spglib, "get_symmetry_layerdataset"):
            dataset = spglib.get_symmetry_layerdataset(cell, aperiodic_dir=2, symprec=1e-3)
        if dataset is None:
            # spglib < 2.7 finds no layer group; the space group has an equivalent origin
            kind, dataset = "space", spglib.get_symmetry_dataset(cell, symprec=1e-3)
    if dataset is None:
        print("WARNING! spglib was not found (or it found no symmetry).")
        print("         The cell origin is used as the rotation centre; put a symmetry centre of the")
        print("         monolayer (e.g. an atom on a rotation axis) at the origin.")
        return np.zeros(2)

    def get(key):
        # Older spglib returns a dictionary
        return getattr(dataset, key) if hasattr(dataset, key) else dataset[key]

    # x_std = P x + p, so the standard origin in input fractional coordinates is -P^-1 p
    origin = -np.linalg.solve(get("transformation_matrix"), get("origin_shift"))
    a, b = np.round(origin[:2], 4) % 1.0
    print(f"Monolayer {kind} group: No. {get('number')} {get('international').strip()}; "
          f"rotation centre at ({a:.4f}, {b:.4f}) in a, b")
    return (origin @ poscar["lattice_matrix"])[:2]


def reduce_2d(lattice_matrix):
    """Return the Gauss-reduced a, b (|a| <= |b|, 0 <= a.b <= |a|^2 / 2) as x, y rows."""
    a, b = lattice_matrix[0, :2], lattice_matrix[1, :2]
    while True:
        if a @ a > b @ b:
            a, b = b, a
        ratio = (a @ b) / (a @ a)
        # Rounding errors at exactly 1/2 (hexagonal cells) would repeat this loop forever
        if abs(ratio) < 0.5 + 1e-9:
            return np.array([a, b if ratio >= 0 else -b])
        b = b - np.round(ratio) * a


def get_lattice_operations(lattice_matrix):
    """Return the point operations of the 2D lattice, as (2x2 matrix, label), and its type.

    An integer matrix M that keeps |a| and |b| of the reduced cell within 1e-8 Å and gamma
    within 1e-5 degrees is an operation; its Cartesian form is R = B^T M^T B^-T.
    Labels: R<angle> = rotation, clockwise seen from +z; M<angle> = mirror, line from +x.
    """
    def lengths_angle(vectors):
        a, b = np.linalg.norm(vectors, axis=1)
        return a, b, np.degrees(np.arccos(np.clip(vectors[0] @ vectors[1] / (a * b), -1.0, 1.0)))

    basis = reduce_2d(lattice_matrix)
    shape = lengths_angle(basis)
    found = []
    for entries in np.ndindex(3, 3, 3, 3):
        M = np.array(entries).reshape(2, 2) - 1
        if abs(round(np.linalg.det(M))) != 1:
            continue
        if (np.abs(np.subtract(lengths_angle(M @ basis), shape)) >= (1e-8, 1e-8, 1e-5)).any():
            continue
        R = basis.T @ M.T @ np.linalg.inv(basis.T)
        R[np.abs(R) < 1e-12] = 0.0
        angle = np.degrees(np.arctan2(R[1, 0], R[0, 0]))
        is_mirror = np.linalg.det(R) < 0
        angle, period = (angle / 2 % 180, 180) if is_mirror else (-angle % 360, 360)
        angle = 0.0 if np.isclose(angle, period) else angle
        found.append((is_mirror, angle, R, ("M" if is_mirror else "R") + f"{angle:.1f}".rstrip('0').rstrip('.')))

    operations = [(R, label) for _, _, R, label in sorted(found, key=lambda x: x[:2])]
    rectangular = "rectangular" if abs(shape[2] - 90) < 1e-5 else "centered_rectangular"
    return operations, {12: "hexagonal", 8: "square", 4: rectangular}.get(len(operations), "oblique")


def get_shift_grid(lattice_type, lattice_matrix):
    """Return the high-symmetry stacking shifts as (shift_a, shift_b, label)."""
    if lattice_type == "hexagonal":
        if lattice_matrix[0] @ lattice_matrix[1] > 0:     # gamma = 60°
            return [(0.0, 0.0, "AA"), (1 / 3, 1 / 3, "AB"), (2 / 3, 2 / 3, "AB_prime")]
        return [(0.0, 0.0, "AA"), (1 / 3, 2 / 3, "AB"), (2 / 3, 1 / 3, "AB_prime")]
    if lattice_type == "square":
        return [(0.0, 0.0, "AA"), (0.5, 0.0, "AB"), (0.5, 0.5, "AC")]
    return [(0.0, 0.0, "AA"), (0.5, 0.0, "AB_x"), (0.0, 0.5, "AB_y"), (0.5, 0.5, "AC")]


def build_bilayers(poscar, heights, operations, pivot, shifts):
    """Build every flip x operation x shift.

    Returns the records (flip, operation, stack, shift_a, shift_b) and the Cartesian
    positions (Å), first layer first.
    """
    xy_first = poscar["positions_cartesian"][:, :2]
    records, bilayers = [], []
    for flip, (z_first, z_second) in heights.items():
        for operation, label in operations:
            xy = (xy_first - pivot) @ operation.T + pivot
            for shift_a, shift_b, stack in shifts:
                moved = xy + np.array([shift_a, shift_b]) @ poscar["lattice_matrix"][:2, :2]
                records.append((flip, label, stack, shift_a, shift_b))
                bilayers.append(np.vstack([np.column_stack([xy_first, z_first]), np.column_stack([moved, z_second])]))
    return records, bilayers


def nearest_distances(basis, start, end, n=1):
    """Return the distance (Å) of every start atom to every end atom, periodic in a, b.

    n = 1 also checks the neighbouring images; n = 0 is enough for distances near zero.
    """
    vectors = end[np.newaxis, :, :] - start[:, np.newaxis, :]
    direct = vectors[..., :2] @ np.linalg.inv(basis)
    direct = direct - np.round(direct)
    images = np.array([[i, j] for i in range(-n, n + 1) for j in range(-n, n + 1)]) @ basis
    xy = np.linalg.norm((direct @ basis)[:, :, np.newaxis, :] + images, axis=3).min(axis=2)
    return np.hypot(xy, vectors[..., 2])


def is_equivalent(basis, positions_x, positions_y, species, operations, flips=(1, -1), tol=1e-2):
    """Check whether a lattice operation and a translation map every atom of structure x
    onto an atom of the same element of structure y, within tol (Å).

    flips: 1 = keep z, -1 = z -> -z. Structures closer than tol relax to the same one.
    """
    # The rarest element comes first: it gives the fewest translations to try
    groups = sorted((np.flatnonzero(species == e) for e in dict.fromkeys(species)), key=len)
    heights = np.sort(positions_y[:, 2] - positions_y[:, 2].mean())
    for flip in flips:
        z = flip * positions_x[:, 2]
        if np.abs(np.sort(z - z.mean()) - heights).max() > tol:
            continue
        for operation, _ in operations:
            moved = np.column_stack([positions_x[:, :2] @ operation.T, z])
            for target in groups[0]:
                shifted = moved + positions_y[target] - moved[groups[0][0]]
                if all(nearest_distances(basis, shifted[atoms], positions_y[atoms], n=0).min(axis=1).max() <= tol
                       for atoms in groups):
                    return True
    return False


def group_equivalent(poscar, bilayers, operations):
    """Return lists of indexes of equivalent bilayers; the first of each list is written."""
    basis = reduce_2d(poscar["lattice_matrix"])
    n, species = poscar["total_atoms"], np.array(poscar["species"] * 2)
    groups, fingerprints = [], []
    for index, positions in enumerate(bilayers):
        # Quick test: equivalent bilayers have the same nearest interlayer distances
        distances = nearest_distances(basis, positions[:n], positions[n:])
        fingerprint = np.sort(np.append(distances.min(axis=0), distances.min(axis=1)))
        for group, other in zip(groups, fingerprints):
            if (np.abs(fingerprint - other).max() < 3e-2
                    and is_equivalent(basis, bilayers[group[0]], positions, species, operations)):
                group.append(index)
                break
        else:
            groups.append([index])
            fingerprints.append(fingerprint)
    return groups


def write_stack_list(filepath, records, groups, output_dirs):
    """Write the distinct bilayers and the combinations that each one stands for."""
    with open(filepath, 'w') as o:
        o.write(f"{'No.':<6}  {'Flip':<6}  {'Operation':<10}  {'Stack':<10}  {'shift_a':>10}  {'shift_b':>10}  Path\n")
        o.write("-" * 110 + "\n")
        for i, (group, output_dir) in enumerate(zip(groups, output_dirs), start=1):
            flip, operation, stack, shift_a, shift_b = records[group[0]]
            o.write(f"{i:<6}  {flip:<6}  {operation:<10}  {stack:<10}  {shift_a:>10.6f}  {shift_b:>10.6f}  {output_dir}\n")
            if len(group) > 1:
                o.write(f"{'':<8}same as: {', '.join('_'.join(records[k][:3]) for k in group[1:])}\n")


def main():
    """Read the monolayer, build every stacking, and write the distinct ones."""
    if '-h' in argv or '--help' in argv or len(argv) != 2:
        usage()

    monolayer = mapping_elements(read_POSCAR(argv[1]))
    lattice_matrix = monolayer["lattice_matrix"]
    if np.abs([*lattice_matrix[:2, 2], *lattice_matrix[2, :2]]).max() > 1e-3:
        print("ERROR! a and b must lie in the xy plane, and the vacuum direction c must be along z.")
        exit(1)

    # Put the monolayer in one piece in the middle of the cell along c
    c = unwrap(monolayer["positions_direct"])[:, 2]
    monolayer["positions_direct"][:, 2] = c - (c.max() + c.min()) / 2 + 0.5
    monolayer["positions_cartesian"] = monolayer["positions_direct"] @ lattice_matrix

    operations, lattice_type = get_lattice_operations(lattice_matrix)
    print(f"Detected 2D lattice type: {lattice_type} ({len(operations)} lattice operations)")
    pivot = get_pivot(monolayer)
    is_janus = not is_equivalent(reduce_2d(lattice_matrix), monolayer["positions_cartesian"],
                                 monolayer["positions_cartesian"], np.array(monolayer["species"]), operations, flips=(-1,))
    heights = stack_heights(monolayer, abs(lattice_matrix[2, 2]), is_janus)
    records, bilayers = build_bilayers(monolayer, heights, operations, pivot,
                                       get_shift_grid(lattice_type, lattice_matrix))
    groups = group_equivalent(monolayer, bilayers, operations)

    output_dirs = []
    for i, group in enumerate(groups, start=1):
        # The first atom is put at a = b = 0 and the bilayer in the middle of the cell
        positions_direct = bilayers[group[0]] @ np.linalg.inv(lattice_matrix)
        origin = np.append(positions_direct[0, :2], positions_direct[:, 2].mean() - 0.5)
        positions_direct = (positions_direct - origin) % 1.0
        bilayer = {**monolayer,
                   "total_atoms":         2 * monolayer["total_atoms"],
                   "species":             monolayer["species"] * 2,
                   "positions_cartesian": positions_direct @ lattice_matrix,
                   "positions_direct":    positions_direct,
                   "flags":               np.vstack([monolayer["flags"]] * 2) if monolayer["selective_dynamics"] else None}
        output_dirs.append(os.path.join(os.getcwd(), f"{i:0{len(str(len(groups)))}d}_{'_'.join(records[group[0]][:3])}"))
        os.makedirs(output_dirs[-1], exist_ok=True)
        write_POSCAR(os.path.join(output_dirs[-1], "POSCAR"), mapping_elements(bilayer, monolayer["elements"]))

    print(f"Written {len(groups)} distinct POSCARs from {len(bilayers)} flip x operation x shift combinations. Finished!\n")
    write_stack_list("STACK_LIST.dat", records, groups, output_dirs)
    print("Stack list written to: STACK_LIST.dat\n")


if __name__ == "__main__":
    main()
