#!/usr/bin/env python

from sys import argv, exit
import os
import readline
import numpy as np


def usage():
    """Print usage information and exit."""
    print("""
Usage: vaspNEB.py <initial> <final> <images> [-linear]

This script generates NEB image folders with POSCAR files by interpolating between two endpoint structures.
The initial and final structures must be provided as POSCAR files, and the number of intermediate images (excluding endpoints) must be specified.
By default, the script uses the IDPP method for interpolation, which produces better initial paths and reduces NEB iterations.
The -linear option can be used to switch to simple linear interpolation instead.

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


def write_POSCAR(filepath, poscar, direct=True):
    """Write a VASP5 POSCAR with an atom label (e.g. Mo01) after each position."""
    digits = len(str(max(poscar["atom_counts"]))) + 1
    labels = [f"{e}{i:0{digits}d}" for e, n in zip(poscar["elements"], poscar["atom_counts"])
              for i in range(1, n + 1)]
    positions = poscar["positions_direct"] if direct else poscar["positions_cartesian"]

    with open(filepath, 'w') as o:
        o.write("Generated by vaspNEB.py\n")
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


def validate_POSCARs(initial, final):
    """Stop if the two structures have different atoms; return True if the cells differ."""
    if initial["elements"] != final["elements"]:
        print("ERROR! Element symbols do not match between the two POSCARs.")
        print(f"  Initial : {initial['elements']}")
        print(f"  Final   : {final['elements']}")
        exit(1)
    if initial["atom_counts"] != final["atom_counts"]:
        print("ERROR! Atom counts do not match between the two POSCARs.")
        for element, n1, n2 in zip(initial["elements"], initial["atom_counts"], final["atom_counts"]):
            if n1 != n2:
                print(f"  Element {element}: initial = {n1}, final = {n2}")
        exit(1)

    if np.allclose(initial["lattice_matrix"], final["lattice_matrix"], atol=1e-6):
        return False
    print("WARNING! Lattice matrices differ between the two POSCARs.")
    print("  Dynamic cell interpolation will be applied.")
    for name, poscar in (("Initial", initial), ("Final", final)):
        print(f"  {name} lattice (Å):")
        for row in poscar["lattice_matrix"]:
            print("    " + "  ".join(f"{x:12.8f}" for x in row))
    print("  I hope you know what you are doing.")
    return True


def shortest_displacement(initial, final):
    """Return the fractional displacement of every atom to its nearest final image."""
    displacement = final["positions_direct"] - initial["positions_direct"]
    displacement = displacement - np.round(displacement)
    # In a skewed cell (e.g. hexagonal) a neighbouring image can be closer; 0 0 0 wins a tie
    steps = (0, 1, -1, 2, -2)
    images = displacement[:, np.newaxis, :] + np.array([[i, j, k] for i in steps for j in steps for k in steps])
    lengths = np.linalg.norm(images @ initial["lattice_matrix"], axis=2)
    return images[np.arange(len(images)), np.argmin(np.round(lengths, 6), axis=1)]


def interpolate_linear(initial, final, n_images, dynamic_cell):
    """Return the lattice and the fractional positions (not wrapped) of every image,
    endpoints included, on straight lines in fractional coordinates.
    """
    displacement = shortest_displacement(initial, final)
    difference = final["lattice_matrix"] - initial["lattice_matrix"] if dynamic_cell else np.zeros((3, 3))
    return [(initial["lattice_matrix"] + t * difference, initial["positions_direct"] + t * displacement)
            for t in np.arange(n_images + 2) / (n_images + 1)]


def find_pairs(lattice_matrix, positions, cutoff):
    """Return i, j and the integer shift of all pairs i < j within the cutoff (Å), with
    vector = positions[i] - positions[j] - shift. A pair can occur with several shifts.
    """
    i, j = np.triu_indices(len(positions), k=1)
    difference = positions[i] - positions[j]
    nearest = np.round(difference)
    # Image n can only be within the cutoff if |n_k| <= cutoff |b_k| + 0.5 (b = reciprocal vectors)
    n_max = (cutoff * np.linalg.norm(np.linalg.inv(lattice_matrix), axis=0) + 0.5).astype(int)
    pairs = []
    for image in np.indices(2 * n_max + 1).reshape(3, -1).T - n_max:
        shift = nearest + image
        keep = np.linalg.norm((difference - shift) @ lattice_matrix, axis=1) < cutoff
        pairs.append((i[keep], j[keep], shift[keep]))
    return [np.concatenate(x) for x in zip(*pairs)]


def interpolate_idpp(initial, images, cutoff=8.0, max_step=0.2):
    """Improve the linear images with the image dependent pair potential (IDPP).

    Every intermediate image minimises the sum over atom pairs of (d - d_target)^2 / d^4,
    where d_target is interpolated between the endpoint distances. All periodic images of a
    pair within the cutoff (Å) count, so no image is chosen or switched along the path.
    Atoms move at most max_step (Å) at a time: a long step can carry an atom out of reach,
    where this potential goes to zero. Coordinates flagged F in the initial POSCAR
    stay on the linear path.

    Reference: Smidstrup et al., J. Chem. Phys. 140, 214106 (2014),
               https://doi.org/10.1063/1.4878664
    """
    try:
        from scipy.optimize import minimize
    except ImportError:
        print("WARNING! SciPy not found. Falling back to linear interpolation.")
        return images

    free = np.ones((initial["total_atoms"], 3), dtype=bool)
    if initial["selective_dynamics"]:
        # VASP also accepts .FALSE.
        free = ~np.char.startswith(np.char.lstrip(np.char.upper(initial["flags"]), '.'), 'F')
    if not free.all():
        print(f"REMIND! {np.count_nonzero(~free)} coordinate(s) flagged F in Selective dynamics "
              "are kept on the linear path during IDPP.")
        if not free.any():
            return images

    def idpp_cost(x, positions, lattice_matrix, i, j, shift, target):
        """Return the cost and its gradient for the free fractional coordinates x."""
        positions = positions.copy()
        positions[free] = x
        vectors = (positions[i] - positions[j] - shift) @ lattice_matrix
        d = np.linalg.norm(vectors, axis=1)
        residual = d - target
        slope = 2 * residual / d ** 4 - 4 * residual ** 2 / d ** 5
        forces = (slope / d)[:, np.newaxis] * vectors
        gradient = np.zeros_like(positions)
        np.add.at(gradient, i, forces)
        np.add.at(gradient, j, -forces)
        return np.sum(residual ** 2 / d ** 4), (gradient @ lattice_matrix.T)[free]

    improved = [images[0]]
    for k, (lattice_matrix, positions) in enumerate(images[1:-1], start=1):
        i, j, shift = find_pairs(lattice_matrix, positions, cutoff)
        start, end = (np.linalg.norm((p[i] - p[j] - shift) @ lattice, axis=1) for lattice, p in (images[0], images[-1]))
        target = start + k / (len(images) - 1) * (end - start)
        step = (max_step * np.linalg.norm(np.linalg.inv(lattice_matrix), axis=0) * np.ones_like(positions))[free]
        x = positions[free]
        for _ in range(100):
            x_old = x
            x = minimize(idpp_cost, x, args=(positions, lattice_matrix, i, j, shift, target), jac=True,
                         method='L-BFGS-B', bounds=np.column_stack([x - step, x + step]),
                         options={'maxiter': 1000, 'ftol': 1e-12, 'gtol': 1e-8}).x
            if (np.abs(x - x_old) < 0.99 * step).all():
                break
        displacement = np.zeros_like(positions)
        displacement[free] = x - positions[free]
        # Remove a drift of the whole structure along the axes where every atom is free
        displacement -= np.where(free.all(axis=0), displacement.mean(axis=0), 0.0)
        improved.append((lattice_matrix, positions + displacement))
    return improved + [images[-1]]


def main():
    """Read the endpoints, interpolate, and write the image folders."""
    if '-h' in argv or '--help' in argv or len(argv) < 4:
        usage()
    unknown = [option for option in argv[4:] if option != '-linear']
    if unknown:
        print(f"ERROR! Unknown option: {' '.join(unknown)}")
        usage()

    try:
        n_images = int(argv[3])
    except ValueError:
        print("ERROR! N_images must be an integer.")
        exit(1)
    if n_images < 1:
        print("ERROR! N_images must be at least 1.")
        exit(1)
    if n_images > 98:
        print("ERROR! N_images must not exceed 98 (directories 00-99).")
        exit(1)

    print(f"\nReading {argv[1]} ...")
    initial = read_POSCAR(argv[1])
    print(f"Reading {argv[2]} ...")
    final = read_POSCAR(argv[2])

    print("\nValidating structures ...")
    dynamic_cell = validate_POSCARs(initial, final)

    method = "Linear" if '-linear' in argv else "IDPP"
    print(f"\nInterpolating {n_images} intermediate image(s) using {method} method ...")
    images = interpolate_linear(initial, final, n_images, dynamic_cell)
    if method == "IDPP":
        images = interpolate_idpp(initial, images)

    print("\nWriting image directories ...")
    for k, (lattice_matrix, positions) in enumerate(images):
        os.makedirs(f"{k:02d}", exist_ok=True)
        positions_direct = positions % 1.0
        write_POSCAR(os.path.join(f"{k:02d}", "POSCAR"), {**initial,
                                                          "lattice_matrix":      lattice_matrix,
                                                          "positions_cartesian": positions_direct @ lattice_matrix,
                                                          "positions_direct":    positions_direct})

    print("\nOK, all set up here.")
    print(f"For later analysis, put OUTCARs in folders 00 and {n_images + 1:02d}.")


if __name__ == "__main__":
    main()
