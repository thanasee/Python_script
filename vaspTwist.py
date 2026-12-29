#!/usr/bin/env python

from sys import argv, exit
import os
import readline
import numpy as np


def usage():
    """Print usage information and exit."""
    text = """
Usage:
  vaspTwist.py <POSCAR1> [POSCAR2]

This script supports VASP5 structure file format (i.e. POSCAR) for
generating moire structures from the input file(s), and also prepares
the stacking configurations for each candidate. Only monolayer files
with vacuum space in the z direction are supported.

If TWIST_LIST.dat exists and matches the given POSCAR(s), the saved
candidates are reused instead of re-searching.

This script was developed by Thanasee Thanasarnsurapong.
"""
    print(text)
    exit(0 if '-h' in argv or '--help' in argv else 1)

MAX_ATOMS  = 500    # Maximum number of atoms in the bilayer supercell
THETA_MIN  = 0.0    # Minimum twist angle (degrees) — heterostrain search range
THETA_MAX  = 180.0  # Maximum twist angle (degrees) — heterostrain search range
MAX_STRAIN = 0.05   # Maximum allowed strain (heterostrain prefilter + final filter)
TWIST_LIST_FILE = "TWIST_LIST.dat"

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
        o.write("Generated by vaspTwist.py\n")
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


def get_shift_grid(lattice_type, lattice_matrix):
    """Return the high-symmetry stacking shifts as (shift_a, shift_b, label)."""
    if lattice_type == "hexagonal":
        if lattice_matrix[0] @ lattice_matrix[1] > 0:     # gamma = 60°
            return [(0.0, 0.0, "AA"), (1 / 3, 1 / 3, "AB"), (2 / 3, 2 / 3, "AB_prime")]
        return [(0.0, 0.0, "AA"), (1 / 3, 2 / 3, "AB"), (2 / 3, 1 / 3, "AB_prime")]
    if lattice_type == "square":
        return [(0.0, 0.0, "AA"), (0.5, 0.0, "AB"), (0.5, 0.5, "AC")]
    return [(0.0, 0.0, "AA"), (0.5, 0.0, "AB_x"), (0.0, 0.5, "AB_y"), (0.5, 0.5, "AC")]


def prepare_layer(filepath):
    """Read a monolayer, put it in one piece in the middle of the cell along c, and move
    its symmetry centre to the cell origin, which is the twist axis.

    The centre is the origin of the spglib standard layer-group setting (highest site
    symmetry), which need not be an atom. Only a and b are shifted.
    """
    layer = read_POSCAR(filepath)
    lattice_matrix = layer["lattice_matrix"]
    if np.abs([*lattice_matrix[:2, 2], *lattice_matrix[2, :2]]).max() > 1e-3:
        print(f"ERROR! {filepath}: a and b must lie in the xy plane, and the vacuum direction c must be along z.")
        exit(1)
    c = unwrap(layer["positions_direct"])[:, 2]
    layer["positions_direct"][:, 2] = c - (c.max() + c.min()) / 2 + 0.5

    try:
        import spglib
    except ImportError:
        spglib = None
    kind, dataset = "layer", None
    if spglib is not None:
        cell = (lattice_matrix, layer["positions_direct"], [layer["elements"].index(e) + 1 for e in layer["species"]])
        if hasattr(spglib, "get_symmetry_layerdataset"):
            dataset = spglib.get_symmetry_layerdataset(cell, aperiodic_dir=2, symprec=1e-3)
        if dataset is None:
            # spglib < 2.7 finds no layer group; the space group has an equivalent origin
            kind, dataset = "space", spglib.get_symmetry_dataset(cell, symprec=1e-3)
    if dataset is None:
        print(f"WARNING! spglib was not found (or it found no symmetry) for {filepath}.")
        print("         The twist rotates about the cell origin; put a symmetry centre of the")
        print("         monolayer (e.g. an atom on a rotation axis) at the origin.")
    else:
        def get(key):
            # Older spglib returns a dictionary
            return getattr(dataset, key) if hasattr(dataset, key) else dataset[key]

        # x_std = P x + p, so the standard origin in input fractional coordinates is -P^-1 p
        origin = -np.linalg.solve(get("transformation_matrix"), get("origin_shift"))[:2]
        origin = origin - np.round(origin)
        layer["positions_direct"][:, :2] = (layer["positions_direct"][:, :2] - origin) % 1.0
        a, b = np.round(-origin, 4) + 0.0
        print(f"{filepath}: {kind} group No. {get('number')} {get('international').strip()}; "
              f"shifted by ({a:.4f}, {b:.4f}) in a, b to put its symmetry centre at the origin")

    layer["positions_cartesian"] = layer["positions_direct"] @ lattice_matrix
    return layer


def stack_top_layer(bottom, top):
    """Return the heights (Å) of the top layer.

    The outermost vdW spheres (height + radius) of the two layers just touch.
    """
    z_bottom, z_top = bottom["positions_cartesian"][:, 2], top["positions_cartesian"][:, 2]
    radii_bottom, radii_top = vdw_radii(bottom["species"]), vdw_radii(top["species"])
    i, j = np.argmax(z_bottom + radii_bottom), np.argmin(z_top - radii_top)
    z_top = z_top + (z_bottom[i] + radii_bottom[i]) - (z_top[j] - radii_top[j])

    # Every bilayer uses the c vector of the bottom layer
    gap = z_top.min() - z_bottom.max()
    vacuum = abs(bottom["lattice_matrix"][2, 2]) - (z_top.max() - z_bottom.min())
    print(f"Interlayer gap: {gap:.4f} Å (vdW spheres of {bottom['species'][i]} {i + 1} in the bottom layer "
          f"and {top['species'][j]} {j + 1} in the top layer)")
    if vacuum <= gap:
        print(f"WARNING! Vacuum left in the bilayer cell is {vacuum:.4f} Å, "
              f"not larger than the interlayer gap ({gap:.4f} Å).")
        print("         The cell is too short along c: each layer also faces its periodic image")
        print("         across a smaller gap, and the bilayer may be drawn split across the cell.")
        print("         Add vacuum to the bottom POSCAR first (its c vector sets the bilayer cell),")
        print("         e.g. with vaspVacuum.py, then run again.")
    return z_top


def is_same_layer(poscar_a, poscar_b, tol):
    """Check for the same in-plane lattice vectors (within tol, Å) and composition.

    The candidate cells depend on nothing else.
    """
    return (np.allclose(poscar_a["lattice_matrix"][:2, :2], poscar_b["lattice_matrix"][:2, :2], rtol=0, atol=tol)
            and sorted(poscar_a["species"]) == sorted(poscar_b["species"]))


def get_element_order(bottom, top, homobilayer):
    """Return the element order of the bilayer; it is asked for if an element is repeated."""
    pair = bottom if homobilayer else {
        "elements":            bottom["elements"] + top["elements"],
        "species":             bottom["species"] + top["species"],
        "positions_cartesian": np.vstack([bottom["positions_cartesian"], top["positions_cartesian"]]),
        "positions_direct":    np.vstack([bottom["positions_direct"], top["positions_direct"]]),
        "selective_dynamics":  False}
    return mapping_elements(pair)["elements"]


def rotation_matrix(theta):
    """Return the in-plane rotation matrix for theta in degrees."""
    cos, sin = np.cos(np.radians(theta)), np.sin(np.radians(theta))
    return np.array([[cos, -sin], [sin, cos]])


def lagrangian_strain(bottom, top):
    """Return the Lagrangian strain between cells with rows a, b; shape (..., 2, 2).

    sqrt(sum of squared eigenvalues of E / 3), the CellMatch measure. With the metric
    tensors G, the eigenvalues of E are those of G_bottom^-1 (G_top - G_bottom) / 2.
    """
    metric_bottom, metric_top = (cell @ np.swapaxes(cell, -1, -2) for cell in (bottom, top))
    E = np.linalg.solve(metric_bottom, metric_top - metric_bottom) / 2
    return np.sqrt(np.maximum(np.einsum("...ij,...ji->...", E, E), 0.0) / 3)


def make_candidate(theta, matrix_bottom, matrix_top, bottom, top):
    """Return a candidate from the twist angle and the integer matrices (rows A1, A2).

    The common cell takes the bisector of the two layers' vectors with their mean length.
    """
    cell_bottom = matrix_bottom @ bottom["lattice_matrix"][:2, :2]
    cell_top = matrix_top @ top["lattice_matrix"][:2, :2] @ rotation_matrix(theta).T
    if np.linalg.det(cell_bottom) * bottom["lattice_matrix"][2, 2] < 0:
        # VASP needs a right-handed cell: exchange A1 and A2
        matrix_bottom, matrix_top, cell_bottom, cell_top = (
            m[::-1] for m in (matrix_bottom, matrix_top, cell_bottom, cell_top))

    lengths_bottom, lengths_top = np.linalg.norm(cell_bottom, axis=1), np.linalg.norm(cell_top, axis=1)
    bisector = cell_bottom + cell_top
    bisector = bisector / np.linalg.norm(bisector, axis=1, keepdims=True)
    lattice_matrix = np.zeros((3, 3))
    lattice_matrix[:2, :2] = bisector * ((lengths_bottom + lengths_top) / 2)[:, np.newaxis]
    lattice_matrix[2] = bottom["lattice_matrix"][2]

    replicas_bottom, replicas_top = (round(abs(np.linalg.det(m))) for m in (matrix_bottom, matrix_top))
    lattice_type = get_2d_lattice_type(lattice_matrix)
    return {"theta":           float(theta),
            "strain":          float(lagrangian_strain(cell_bottom, cell_top)),
            "total_atoms":     replicas_bottom * bottom["total_atoms"] + replicas_top * top["total_atoms"],
            "matrix_bottom":   matrix_bottom,
            "matrix_top":      matrix_top,
            "replicas_bottom": replicas_bottom,
            "replicas_top":    replicas_top,
            "lengths":         lengths_bottom,
            "lattice_matrix":  lattice_matrix,
            "lattice_type":    lattice_type,
            "shifts":          get_shift_grid(lattice_type, lattice_matrix)}


def get_2d_lattice_type(lattice_matrix):
    """Return 'hexagonal', 'square', 'rectangular' or 'oblique' from a, b and gamma."""
    a, b = np.linalg.norm(lattice_matrix[:2], axis=1)
    gamma = np.degrees(np.arccos(np.clip(lattice_matrix[0] @ lattice_matrix[1] / (a * b), -1.0, 1.0)))
    if abs(gamma - 90) < 1e-5:
        return "square" if abs(a - b) < 1e-8 else "rectangular"
    if min(abs(gamma - 60), abs(gamma - 120)) < 1e-5 and abs(a - b) < 1e-8:
        return "hexagonal"
    return "oblique"


def primitive_csl_matrix(matrix, primitive, to_top):
    """Reduce a coincidence cell (rows in bottom-lattice indexes) to its primitive cell.

    A cell with k > 1 coincidence sites (e.g. hexagonal (m - n) % 3 == 0) is replaced by
    the two shortest coincidence vectors that enclose 1/k of its area.
    """
    area = round(abs(np.linalg.det(matrix)))
    corners = np.array([[0, 0], [1, 0], [0, 1], [1, 1]]) @ matrix
    low, high = corners.min(axis=0), corners.max(axis=0)
    grid = np.indices(high - low + 1).reshape(2, -1).T + low
    fractions, indexes_top = grid @ np.linalg.inv(matrix), grid @ to_top
    inside = np.all((fractions > -1e-9) & (fractions < 1 - 1e-9), axis=1)
    sites = grid[inside & np.all(np.abs(indexes_top - np.round(indexes_top)) < 1e-6, axis=1)]
    if len(sites) == 1:
        return matrix

    images = (np.indices((5, 5)).reshape(2, -1).T - 2) @ matrix
    points = (sites[:, np.newaxis, :] + images).reshape(-1, 2)
    points = points[points.any(axis=1)]
    lengths = np.round(np.linalg.norm(points @ primitive, axis=1), 8)
    points = points[np.lexsort((points[:, 1], points[:, 0], lengths))]
    for point in points[1:]:
        determinant = points[0, 0] * point[1] - points[0, 1] * point[0]
        if abs(determinant) * len(sites) == area:
            return np.array([points[0], point] if determinant > 0 else [point, points[0]])
    print(f"WARNING! Could not reduce a CSL cell with {len(sites)} coincidence sites; kept as is.")
    return matrix


def search_csl(bottom, top):
    """Return the exact coincidence (CSL) cells of a hexagonal or square homobilayer.

    hexagonal: cos theta = (m^2 + 4mn + n^2) / 2N, N = m^2 + mn + n^2
    square   : cos theta = (m^2 - n^2) / N,        N = m^2 + n^2
    for coprime m > n > 0. The strain is zero. Other lattices use search_heterostrain().
    """
    primitive = bottom["lattice_matrix"][:2, :2]
    lattice_type = get_2d_lattice_type(bottom["lattice_matrix"])
    if lattice_type not in ("hexagonal", "square"):
        a, b = np.linalg.norm(primitive, axis=1)
        gamma = np.degrees(np.arccos(np.clip(primitive[0] @ primitive[1] / (a * b), -1.0, 1.0)))
        print(f"WARNING! CSL needs hexagonal or square lattice; detected '{lattice_type}' "
              f"(a = {a:.8f}, b = {b:.8f} Ang, gamma = {gamma:.5f} deg). "
              f"Falling back to heterostrain-CSL search.")
        return search_heterostrain(bottom, top)

    # A cell holds up to k_max coincidence sites and is reduced to 1/k of its size,
    # so a larger (m, n) can still fit within MAX_ATOMS
    k_max = 3 if lattice_type == "hexagonal" else 2
    atoms = 2 * bottom["total_atoms"]
    m_max = max(2, int(np.ceil(np.sqrt(k_max * MAX_ATOMS / atoms))))
    print(f"Searching CSL angles ({lattice_type}, m up to {m_max})...")

    candidates = []
    coprime = [(i, j) for i in range(2, m_max + 1) for j in range(1, i) if np.gcd(i, j) == 1]
    for m, n in coprime:
        if lattice_type == "hexagonal":
            N, cos, matrix = m*m + m*n + n*n, (m*m + 4*m*n + n*n) / 2, np.array([[m, -n], [n, m + n]])
            if primitive[0] @ primitive[1] > 0:
                matrix = matrix @ np.array([[1, 0], [-1, 1]])     # from the 120° to the 60° basis
        else:
            N, cos, matrix = m*m + n*n, m*m - n*n, np.array([[m, -n], [n, m]])
        if atoms * N > k_max * MAX_ATOMS:
            continue
        theta = np.degrees(np.arccos(cos / N))

        # Bottom indexes @ to_top = indexes in the rotated top lattice; the handedness of the
        # basis decides which layer the matrix belongs to
        to_top = primitive @ rotation_matrix(theta) @ np.linalg.inv(primitive)
        if not np.allclose(matrix @ to_top, np.round(matrix @ to_top), atol=1e-6):
            matrix = np.round(matrix @ np.linalg.inv(to_top)).astype(int)
        matrix = primitive_csl_matrix(matrix, primitive, to_top)
        matrix_top = np.round(matrix @ to_top).astype(int)
        candidate = make_candidate(theta, matrix, matrix_top, bottom, top)
        if candidate["total_atoms"] <= MAX_ATOMS:
            candidates.append(candidate)

    if not candidates:
        print(f"No CSL candidates found with <= {MAX_ATOMS} atoms. Try increasing m_max or MAX_ATOMS.")
        exit(1)
    return sorted(candidates, key=lambda c: c["total_atoms"])


def find_vector_pairs(lattice_bottom, lattice_top, n_max):
    """Return the vector pairs that match within MAX_STRAIN, as indexes and angles.

    For every bottom and top lattice vector with indexes up to n_max, the angle between
    them is the twist and the ratio of their lengths is the stretch.
    """
    indexes = np.indices((2 * n_max + 1, 2 * n_max + 1)).reshape(2, -1).T - n_max
    indexes = indexes[indexes.any(axis=1)]
    vectors_bottom, vectors_top = indexes @ lattice_bottom, indexes @ lattice_top
    angles_bottom, angles_top = (np.arctan2(v[:, 1], v[:, 0]) for v in (vectors_bottom, vectors_top))
    stretch = np.linalg.norm(vectors_bottom, axis=1)[:, np.newaxis] / np.linalg.norm(vectors_top, axis=1)
    theta = np.degrees(angles_bottom[:, np.newaxis] - angles_top) % 360.0
    rows, columns = np.nonzero((np.abs(stretch - 1) <= MAX_STRAIN) & (theta >= THETA_MIN) & (theta <= THETA_MAX))
    if len(rows) == 0:
        print("No commensurate heterostrain matches found with the given parameters.")
        exit(1)
    print(f"Found {len(rows)} raw vector match(es). Filtering candidates (<= {MAX_ATOMS} atoms)...\n")

    # (-v_bottom, -v_top) gives the same cells: make the first non-zero bottom index
    # positive and drop repeats, then sort by angle
    pairs, theta = np.hstack([indexes[rows], indexes[columns]]), theta[rows, columns]
    negative = (pairs[:, 0] < 0) | ((pairs[:, 0] == 0) & (pairs[:, 1] < 0))
    pairs[negative] *= -1
    first = np.sort(np.unique(pairs, axis=0, return_index=True)[1])
    first = first[np.argsort(theta[first], kind="stable")]
    return pairs[first, :2], pairs[first, 2:], theta[first]


def search_heterostrain(bottom, top):
    """Return the cells of two different lattices that match within MAX_STRAIN.

    Two vector pairs form a cell: rows V (bottom) and U (top), S = U^-1 V. The rotation in S
    is the twist that fits both vectors. For each angle (0.01 deg) the smallest cell is
    kept, plus each larger cell that lowers the strain further. Of equal cells, the one
    with the shortest vectors is used.
    """
    atoms = bottom["total_atoms"] + top["total_atoms"]
    n_max = max(1, int(np.ceil(np.sqrt(MAX_ATOMS / atoms))))
    print(f"Auto-detected N_MAX = {n_max}"
          f"  (MAX_ATOMS={MAX_ATOMS} / {atoms} primitive atoms, ceil(sqrt) → {n_max})")
    print("Searching heterostrain-CSL vector matches (closed-form, no angle grid)...")
    lattice_bottom, lattice_top = bottom["lattice_matrix"][:2, :2], top["lattice_matrix"][:2, :2]
    indexes_bottom, indexes_top, angles = find_vector_pairs(lattice_bottom, lattice_top, n_max)
    vectors_bottom, vectors_top = indexes_bottom @ lattice_bottom, indexes_top @ lattice_top

    # The angle of a pair differs from the twist of its cell by at most phi, with
    # tan(phi) = (s1 - s2) / (2 sqrt(s1 s2)) and s = sqrt(1 +- 2 sqrt(3) MAX_STRAIN)
    s1, s2 = np.sqrt(np.maximum(1 + np.array([2, -2]) * np.sqrt(3) * MAX_STRAIN, 1e-12))
    window = 2 * np.degrees(np.arctan((s1 - s2) / (2 * np.sqrt(s1 * s2)))) + 1e-6
    ends = np.searchsorted(angles, angles + window, side="right")

    found = []        # rows: angle key, atoms, strain, squared lengths, pair i, pair j, theta
    for i, end in enumerate(ends):
        j = np.arange(i + 1, end)
        V, U = (np.stack([np.broadcast_to(v[i], (len(j), 2)), v[j]], axis=1) for v in (vectors_bottom, vectors_top))
        n_bottom = np.round(np.abs(np.linalg.det(V) / np.linalg.det(lattice_bottom)))
        n_top = np.round(np.abs(np.linalg.det(U) / np.linalg.det(lattice_top)))
        total = n_bottom * bottom["total_atoms"] + n_top * top["total_atoms"]
        keep = (n_bottom >= 1) & (n_top >= 1) & (total <= MAX_ATOMS)
        j, V, U, total = j[keep], V[keep], U[keep], total[keep]

        S, strain = np.linalg.solve(U, V), lagrangian_strain(V, U)
        theta = np.degrees(np.arctan2(S[:, 0, 1] - S[:, 1, 0], S[:, 0, 0] + S[:, 1, 1])) % 360.0
        keep = (strain <= MAX_STRAIN) & (np.linalg.det(S) > 0)          # no reflection
        found.append(np.column_stack([np.round(theta * 100) % 36000, total, np.round(strain, 10),
                                      np.round((V ** 2).sum(axis=(1, 2)), 6), np.full(len(j), i), j, theta])[keep])
    found = np.vstack(found)

    candidates, previous, lowest = [], None, np.inf
    for key, _, strain, _, i, j, theta in found[np.lexsort(found[:, 5::-1].T)]:
        if key != previous:
            previous, lowest = key, np.inf
        if strain < lowest:
            lowest, pair = strain, [int(i), int(j)]
            candidates.append(make_candidate(theta, indexes_bottom[pair], indexes_top[pair], bottom, top))
    if not candidates:
        print(f"No candidates found with <= {MAX_ATOMS} atoms. Try relaxing MAX_STRAIN or MAX_ATOMS.")
        exit(1)
    return sorted(candidates, key=lambda c: (round(c["strain"], 10), c["total_atoms"], c["theta"]))


def search_settings(bottom, top, homobilayer):
    """Return all that the search depends on; saved candidates are reused if it is the same."""
    def describe(layer):
        cell = " ".join(f"{x:.6f}" for x in np.round(layer["lattice_matrix"][:2, :2], 6).ravel() + 0.0)
        return cell + "  " + " ".join(f"{e}{layer['species'].count(e)}" for e in sorted(set(layer["species"])))

    return {"type":   "homobilayer" if homobilayer else "heterobilayer",
            "cell1":  describe(bottom),
            "cell2":  describe(top),
            "limits": f"{MAX_ATOMS} atoms, {THETA_MIN}-{THETA_MAX} deg, strain {MAX_STRAIN}"}


def write_twist_list(candidates, bottom_file, top_file, settings):
    """Write all candidates to TWIST_LIST.dat (CellMatch format with an angle column)."""
    line = "-" * 106
    with open(TWIST_LIST_FILE, 'w') as o:
        o.write("# TWIST_LIST generated by vaspTwist.py\n")
        o.write(f"# bottom = {bottom_file}\n")
        o.write(f"# top    = {top_file}\n")
        for key, value in settings.items():
            o.write(f"# {key:<6} = {value}\n")
        o.write(f"# Total candidates: {len(candidates)}\n")
        o.write(f"# {'---':->49} RESULTS {'---':->49}\n")
        o.write(f"# {line}\n")
        o.write(f"# |{'index':^7}|{'Angle':^15}|{'strain':^18}|{'atoms':^9}|{'surf_ratio':^12}|"
                f"{'indices1':^23}|{'indices2':^23}|\n")
        o.write(f"# {line}\n")
        for i, c in enumerate(candidates, start=1):
            indexes = ["  " + " ".join(f"{x:>4}" for x in c[key].ravel()) + "  |" for key in ("matrix_bottom", "matrix_top")]
            o.write(f"| {i:>6}  |  {c['theta']:>15.6f}  |  {c['strain']:>14.8f}  |  {c['total_atoms']:>6}   |"
                    f"  {c['replicas_bottom']:>4}  {c['replicas_top']:>4}  |{''.join(indexes)}\n")
        o.write(f"# {line}\n")


def read_twist_list(bottom, top, settings):
    """Return the saved candidates and file names if TWIST_LIST.dat has the same settings, else None."""
    if not os.path.exists(TWIST_LIST_FILE):
        return None
    with open(TWIST_LIST_FILE, 'r') as f:
        lines = f.read().splitlines()
    header = {key.strip(): value.strip() for key, value in
              (line[1:].split("=", 1) for line in lines if line.startswith("#") and "=" in line)}
    changed = [key for key in settings if header.get(key) != settings[key]]
    if changed:
        print(f"\nWARNING! {TWIST_LIST_FILE} was made for other layers or search limits (or by an older version).")
        for key in changed:
            print(f"  {key:<6} recorded : {header.get(key, 'nothing')}")
            print(f"  {key:<6} now      : {settings[key]}")
        print("Running a new search...")
        return None

    candidates = []
    for line in lines:
        columns = line.strip("| ").split("|")
        try:
            if line.startswith("|") and len(columns) == 7:
                matrices = [np.array(columns[k].split(), dtype=int).reshape(2, 2) for k in (5, 6)]
                candidates.append(make_candidate(float(columns[1]), *matrices, bottom, top))
        except ValueError:
            continue
    if not candidates:
        print(f"\nERROR! No candidates found in {TWIST_LIST_FILE}.\n")
        exit(1)
    return candidates, (header.get("bottom"), header.get("top"))


def display_candidates(candidates):
    """Print a numbered table of the candidates."""
    print(f"\nFound {len(candidates)} candidate(s) with <= {MAX_ATOMS} atoms:\n")
    print(f"  {'No.':>4}  {'Angle':>9}  {'Atoms':>5}  {'Ratio1':>6}  {'Ratio2':>6}  {'Strain':>14}"
          f"  {'|A1| (Ang)':>10}  {'|A2| (Ang)':>10}  {'Lattice':>12}  {'Stackings':>9}  {'indices1':>20}  {'indices2':>20}")
    print("  " + "-" * 147)
    for i, c in enumerate(candidates, start=1):
        indexes = ["  " + " ".join(f"{x:>4}" for x in c[key].ravel()) for key in ("matrix_bottom", "matrix_top")]
        print(f"  {i:>4}  {c['theta']:>9.1f}  {c['total_atoms']:>5}  {c['replicas_bottom']:>6}  {c['replicas_top']:>6}"
              f"  {c['strain']:>14.8f}  {c['lengths'][0]:>10.4f}  {c['lengths'][1]:>10.4f}  {c['lattice_type']:>12}"
              f"  {len(c['shifts']):>9}{''.join(indexes)}")


def select_candidates(candidates):
    """Ask which candidates to generate; return their 0-based indexes."""
    print(f"\n  Selecting 'all' will write {sum(len(c['shifts']) for c in candidates)} POSCAR(s) total.")
    print("  Enter 'none' to finish without generating any POSCAR.\n")
    while True:
        answer = input("Enter candidate numbers to generate (e.g. 1 3 5), 'all', or 'none': ").strip().lower()
        if answer in ("all", "none"):
            return list(range(len(candidates))) if answer == "all" else []
        try:
            chosen = [int(x) - 1 for x in answer.split()]
            if all(0 <= i < len(candidates) for i in chosen):
                return chosen
            print(f"ERROR! Numbers must be between 1 and {len(candidates)}.")
        except ValueError:
            print("ERROR! Enter integers separated by spaces, 'all', or 'none'.")


def tile_layer(layer, matrix):
    """Repeat a monolayer over its supercell.

    Returns the input index and the fractional a, b (in the supercell) of each atom.
    """
    replicas = round(abs(np.linalg.det(matrix)))
    corners = np.array([[0, 0], [1, 0], [0, 1], [1, 1]]) @ matrix
    low, high = corners.min(axis=0), corners.max(axis=0)
    cells = np.indices(high - low + 1).reshape(2, -1).T + low
    inside = cells @ np.rint(np.linalg.inv(matrix) * replicas).astype(int)
    cells = cells[np.all((inside >= 0) & (inside < replicas), axis=1)]

    # A value just below 1 counts as 0, so Direct and Cartesian input give the same atom order
    positions = layer["positions_direct"][:, :2] - np.floor(layer["positions_direct"][:, :2] + 1e-5)
    positions = (positions[:, np.newaxis, :] + cells) @ np.linalg.inv(matrix)
    return np.repeat(np.arange(layer["total_atoms"]), replicas), positions.reshape(-1, 2)


def build_bilayer(candidate, bottom, top, z_top):
    """Build the bilayer of a candidate, bottom layer first, for zero stacking shift.

    The fractional a, b of each layer in its own supercell are used in the common cell;
    this includes the twist of the top layer and shares the strain between both layers.
    """
    lattice_matrix = candidate["lattice_matrix"]
    selective_dynamics = bottom["selective_dynamics"] or top["selective_dynamics"]
    species, positions, flags = [], [], []
    for layer, key, z in ((bottom, "matrix_bottom", bottom["positions_cartesian"][:, 2]), (top, "matrix_top", z_top)):
        atoms, ab = tile_layer(layer, candidate[key])
        species += [layer["species"][i] for i in atoms]
        positions.append(np.column_stack([ab, z[atoms] / lattice_matrix[2, 2]]))
        flags.append(layer["flags"][atoms] if layer["selective_dynamics"] else np.full((len(atoms), 3), 'T'))

    # The first atom is put at a = b = 0 and the bilayer in the middle of the cell
    positions = np.vstack(positions)
    positions = positions - np.append(positions[0, :2], positions[:, 2].mean() - 0.5)
    return {"lattice_matrix":     lattice_matrix,
            "species":            species,
            "total_atoms":        len(species),
            "positions_direct":   positions,
            "selective_dynamics": selective_dynamics,
            "flags":              np.vstack(flags)}


def write_bilayers(number, candidate, digits, elements, bottom, top, z_top):
    """Write one POSCAR for each stacking shift of a candidate; return how many."""
    bilayer = build_bilayer(candidate, bottom, top, z_top)
    is_top = np.arange(bilayer["total_atoms"]) >= candidate["replicas_bottom"] * bottom["total_atoms"]
    print(f"\n  [No.{number}] theta = {candidate['theta']:.1f} deg | {candidate['total_atoms']} atoms"
          f" | ratio1 = {candidate['replicas_bottom']}  ratio2 = {candidate['replicas_top']}"
          f" | strain = {candidate['strain'] * 100:.4f}% | lattice = {candidate['lattice_type']}")

    for i, (shift_a, shift_b, label) in enumerate(candidate["shifts"], start=1):
        positions_direct = bilayer["positions_direct"].copy()
        positions_direct[is_top, :2] += [shift_a, shift_b]
        positions_direct %= 1.0
        folder = os.path.join(f"{number:0{digits}d}_{candidate['theta']:.1f}_{candidate['total_atoms']}", f"{i}_{label}")
        os.makedirs(folder, exist_ok=True)
        path = os.path.join(folder, "POSCAR")
        write_POSCAR(path, mapping_elements({**bilayer,
                                             "elements":            elements,
                                             "positions_direct":    positions_direct,
                                             "positions_cartesian": positions_direct @ bilayer["lattice_matrix"]}))
        print(f"    Written: {path}  (stacking = {label}, shift = ({shift_a:.4f}, {shift_b:.4f}))")
    return len(candidate["shifts"])


def main():
    """Read the monolayer(s), search or reload the candidates, and write the selected ones."""
    if '-h' in argv or '--help' in argv or len(argv) not in (2, 3):
        usage()

    bottom_file, top_file = argv[1], argv[-1]
    bottom = prepare_layer(bottom_file)
    top = prepare_layer(top_file) if top_file != bottom_file else bottom
    z_top = stack_top_layer(bottom, top)
    homobilayer = is_same_layer(bottom, top, 1e-3)

    settings = search_settings(bottom, top, homobilayer)
    saved = read_twist_list(bottom, top, settings)
    names, source = (saved[1], f" (from {TWIST_LIST_FILE})") if saved else ((bottom_file, top_file), "")
    print(f"\nHomobilayer{source}: {names[0]}" if homobilayer else f"\nHeterobilayer{source}: {names[0]}  +  {names[1]}")
    elements = get_element_order(bottom, top, homobilayer)

    if saved:
        candidates = saved[0]
        print(f"\nRead {len(candidates)} candidate(s) from {TWIST_LIST_FILE}.")
    else:
        candidates = (search_csl if homobilayer else search_heterostrain)(bottom, top)
        write_twist_list(candidates, bottom_file, top_file, settings)
        print(f"\nFound {len(candidates)} candidate(s). Results written to {TWIST_LIST_FILE}")

    display_candidates(candidates)
    chosen = select_candidates(candidates)
    if not chosen:
        print("\nNo candidates selected. Finished without writing any POSCAR.\n")
        return
    written = sum(write_bilayers(i + 1, candidates[i], len(str(len(candidates))), elements, bottom, top, z_top) for i in chosen)
    print(f"\nFinished! Written {written} POSCAR(s).\n")


if __name__ == "__main__":
    main()
