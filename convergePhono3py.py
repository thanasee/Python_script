#!/usr/bin/env python

from sys import argv, exit
import os
import re
import readline
import numpy as np
import h5py as h5


def usage():
    """Print usage information and exit."""
    print("""
Usage: convergePhono3py.py

This script collects the lattice thermal conductivity vs q-mesh at one temperature
from the phono3py kappa-m*.hdf5 files in the current directory.
If a file name has sigma (--sigma, e.g. kappa-m777-s0.1.hdf5), it is added as the last column.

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


def get_direction(prompt):
    """Ask for a lattice direction; return its index (0 = a, 1 = b, 2 = c)."""
    print(f"""
Input the direction index of {prompt} direction (1 to 3):
1) a direction
2) b direction
3) c direction""")
    while True:
        try:
            idx = int(input()) - 1
            if 0 <= idx < 3:
                return idx
            print("ERROR! Directions must be between 1 and 3. Try again.")
        except ValueError:
            print("ERROR! Must enter a number. Try again.")


def check_vacuum(poscar, vac_idx):
    """Compare the chosen vacuum direction with the largest empty gap between the atoms.

    Returns None to ask again, or a note for the output ("" if the choice agrees). The
    gaps are measured along the normal of the other two lattice vectors.
    """
    order = np.sort(poscar["positions_direct"] % 1.0, axis=0)
    heights = 1 / np.linalg.norm(np.linalg.inv(poscar["lattice_matrix"]), axis=0)
    gaps = np.diff(order, axis=0, append=order[:1] + 1.0).max(axis=0) * heights
    table = ", ".join(f"{axis} = {gap:.2f} Å" for axis, gap in zip("abc", gaps))
    if gaps.max() < 5:
        print(f"WARNING! The largest empty gap between the atoms is only {gaps.max():.2f} Å. Is this a bulk material?")
    elif np.sum(gaps >= 5) > 1:
        print(f"WARNING! More than one direction has a large empty gap ({table}). Is this a 1D or 0D material?")
    if gaps[vac_idx] > gaps.max() - 0.01:
        return ""

    chosen, detected = "abc"[vac_idx], "abc"[np.argmax(gaps)]
    print(f"WARNING! You chose {chosen}, but the largest empty gap is along {detected} ({table}).")
    while True:
        answer = input(f"Continue with {chosen}? (Y/N): ").strip().lower()
        if answer.startswith('y'):
            return f"WARNING! {chosen} was chosen as the vacuum, but the largest empty gap is along {detected} ({table})"
        if answer.startswith('n'):
            return None
        print("ERROR! Input must be Y or N!")


def compute_2d_thickness(poscar, vac_idx):
    """Return the effective thickness, the atomic span, the cell height (Å) and the edge atoms.

    The thickness is the distance between the outermost vdW sphere surfaces, along the
    normal of the layer: max(height + radius) - min(height - radius).
    """
    normal = np.cross(*np.delete(poscar["lattice_matrix"], vac_idx, axis=0))
    c_proj = abs(poscar["lattice_matrix"][vac_idx] @ normal) / np.linalg.norm(normal)
    heights = unwrap(poscar["positions_direct"])[:, vac_idx] * c_proj
    radii = vdw_radii(poscar["species"])
    top, bottom = np.argmax(heights + radii), np.argmin(heights - radii)
    t_eff = (heights[top] + radii[top]) - (heights[bottom] - radii[bottom])
    edges = f"{poscar['species'][top]} {top + 1} and {poscar['species'][bottom]} {bottom + 1}"
    return t_eff, np.ptp(heights), c_proj, edges


def ask_thickness(t_eff, z_range, c_proj):
    """Ask for the automatic or a manual thickness; return it (Å) and its source."""
    print("\nLayer thickness:")
    print(f"  [1] Auto — vdW effective thickness ({t_eff:.4f} Å)")
    print("  [2] Manual — enter thickness in Å")
    while (choice := input("Select (1 or 2): ").strip()) not in ('1', '2'):
        print("  ERROR! Please enter 1 or 2.")
    if choice == '1':
        return t_eff, "auto (vdW)"

    while True:
        try:
            thickness = float(input("Enter thickness in Angstrom: "))
        except ValueError:
            print("ERROR! Enter a numeric value.")
            continue
        if thickness > 0 and z_range <= thickness <= c_proj:
            return thickness, "manual"
        print(f"ERROR! Thickness must be positive, at least the atomic span ({z_range:.4f} Å) "
              f"and at most the cell height ({c_proj:.4f} Å).")


def ask_dimensionality():
    """Ask for 3D or 2D; return the factor for kappa (cell height / thickness) and its description.

    3D gives 1.0 and None.
    """
    print("\nMaterial dimensionality:")
    print("  [1] 3D — no renormalization")
    print("  [2] 2D — renormalize kappa by layer thickness")
    while (choice := input("Select (1 or 2): ").strip()) not in ('1', '2'):
        print("  ERROR! Please enter 1 or 2.")
    if choice == '1':
        return 1.0, None

    filepath = "POSCAR"
    if not os.path.exists(filepath):
        filepath = input("POSCAR not found in current directory. Enter path to POSCAR: ").strip()
        while not os.path.isfile(filepath):
            print(f"ERROR! POSCAR file '{filepath}' does not exist.")
            filepath = input("Enter path to POSCAR: ").strip()
    poscar = read_POSCAR(filepath)
    while (note := check_vacuum(poscar, vac_idx := get_direction("vacuum"))) is None:
        pass

    direction = "abc"[vac_idx]
    t_eff, z_range, c_proj, edges = compute_2d_thickness(poscar, vac_idx)
    print(f"\nCell height along normal : {c_proj:.4f} Å")
    print(f"Atomic span (z_range)    : {z_range:.4f} Å")
    print(f"Effective thickness      : {t_eff:.4f} Å  (between the outermost vdW spheres: {edges})")
    thickness, source = ask_thickness(t_eff, z_range, c_proj)
    factor = c_proj / thickness

    print("\n  2D renormalization summary:")
    print(f"    Vacuum direction            : {direction}")
    print(f"    Cell height along normal    : {c_proj:.4f} Å")
    print(f"    z range (atom-atom)         : {z_range:.4f} Å")
    print(f"    Thickness                   : {thickness:.4f} Å  [{source}]")
    print(f"    Renormalization factor      : {factor:.6f}")
    print(f"    kappa_2D = kappa_phono3py × {factor:.6f}")
    if note:
        print(f"    {note}")
    return factor, (f"2D renormalization: vacuum = {direction}, L_proj = {c_proj:.4f} A, t = {thickness:.4f} A "
                    f"[{source}, z_range = {z_range:.4f} A], factor = {factor:.6f}" + (f"; {note}" if note else ""))


KAPPA_KEYS = ("kappa", "kappa_RTA", "kappa_intra", "kappa_inter", "kappa_intra_exact", "kappa_intra_RTA")


def read_kappa_files():
    """Return the data of all kappa-m*.hdf5 files, sorted by sigma and the number of q-points.

    Sigma (-s0.1) and its cutoff (-sd3) are read from the file names; 0 = not in the name.
    The mesh digits are not used: kappa-m24241 (24x24x1) has more q-points than kappa-m30181 (30x18x1).
    """
    files = []
    for filename in sorted(f for f in os.listdir() if f.startswith("kappa-m") and f.endswith(".hdf5")):
        try:
            with h5.File(filename, 'r') as f:
                data = {key: f[key][()] for key in ("mesh", "temperature", *KAPPA_KEYS) if key in f}
        except OSError:
            print(f"WARNING! {filename} cannot be read. It is skipped.")
            continue
        missing = [key for key in ("kappa", "mesh", "temperature") if key not in data]
        if missing:
            print(f"WARNING! '{missing[0]}' does not exist in {filename}. It is skipped.")
            continue
        data["mesh"] = tuple(int(x) for x in np.ravel(data["mesh"])[:3])
        data["smearing"] = tuple(float(m[1]) if (m := re.search(rf'-{name}(\d+(?:\.\d+)?)', filename)) else 0.0
                                 for name in ('s', 'sd'))
        files.append({**data, "filename": filename})

    if not files:
        print("ERROR! kappa hdf5 files are not found.")
        exit(1)
    return sorted(files, key=lambda data: (data["smearing"], np.prod(data["mesh"]), data["mesh"]))


def choose_temperature(temperature, filename):
    """Ask for one temperature of the list and return its index; a single one is not asked for."""
    if len(temperature) == 1:
        return 0
    print(f"\n[{filename}] List of temperatures:")
    print("   ".join(map(str, temperature)))
    while True:
        try:
            target = float(input("Select target temperature (K): "))
        except ValueError:
            print("ERROR! Invalid input! Please enter a number.")
            continue
        if target in temperature:
            return int(np.argmax(temperature == target))
        print("ERROR! Temperature is not in the list! Please choose one from the list.")


def main():
    """Collect kappa at one temperature from every file and write it against the q-mesh."""
    if '-h' in argv or '--help' in argv or len(argv) != 1:
        usage()

    files = read_kappa_files()
    factor, renorm_info = ask_dimensionality()
    notes = [renorm_info] if renorm_info is not None else []

    # The temperature is asked for again only when the list is not the same as in the file before
    grid, index = None, None
    for data in files:
        if grid is None or not np.array_equal(data["temperature"], grid):
            grid = data["temperature"]
            index = choose_temperature(grid, data["filename"])
        data["index"] = index
    chosen = [data["temperature"][data["index"]] for data in files]
    if len(set(chosen)) > 1:
        notes.append("WARNING! The rows are not at the same temperature: " + ", ".join(f"{t} K" for t in chosen))
        print(notes[-1])

    title = "# Thermal conductivity(W/m-K) vs Q-Mesh\n"
    header = "#  Q_x   Q_y   Q_z        xx          yy          zz          yz          xz          xy"
    # Sigma and its cutoff get a column only if they are in a file name
    n_smearing = max(2 if data["smearing"][1] else 1 if data["smearing"][0] else 0 for data in files)
    if n_smearing:
        header += "    Sigma(THz)" + "      Cutoff" * (n_smearing - 1)
        notes.append("Sigma = 0: tetrahedron method" + "; Cutoff in units of sigma, 0 = no cutoff" * (n_smearing - 1))
    header += "\n"
    for key in KAPPA_KEYS:
        rows, last = "", None
        for data in files:
            if key in data:
                kappa = np.where(np.abs(data[key]) < 1e-12, 0.0, data[key])[data["index"], :6] * factor
                # A blank line starts a new curve for each sigma
                rows += "\n" * (last not in (None, data["smearing"])) + " %5d %5d %5d" % data["mesh"]
                rows += "".join(f"  {k:>10.3f}" for k in kappa)
                rows += "".join(f"  {x:>10g}" for x in data["smearing"][:n_smearing]) + "\n"
                last = data["smearing"]
        if not rows:
            continue
        filename = key.capitalize().replace("rta", "RTA") + "VsMesh.dat"
        with open(filename, 'w') as o:
            o.write(title + "".join(f"# {note}\n" for note in notes) + header + rows + "\n")
        if key == "kappa":
            print(f"{filename}\n{title}{header}{rows}")


if __name__ == "__main__":
    main()
