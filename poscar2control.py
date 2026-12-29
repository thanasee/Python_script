#!/usr/bin/env python

from sys import argv, exit
import os
import re
import readline
import warnings
import numpy as np


def usage():
    """Print usage information and exit."""
    print("""
Usage: poscar2control.py <input>

This script convert POSCAR format to CONTROL format for ShengBTE.
For the LO-TO splitting, epsilon and Z* are read from BORN or OUTCAR (LEPSILON)
in the current directory, or entered by hand.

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


def ask_yes_no(prompt):
    """Ask a yes/no question; return True for yes."""
    while not (answer := input(prompt).strip().lower()).startswith(('y', 'n')):
        print("ERROR! Input must be Y or N!")
    return answer.startswith('y')


def ask_vacuum(poscar):
    """Ask for the vacuum direction; return its index and a note if it looks wrong (None for 3D)."""
    if not ask_yes_no("2D materials or not (Y/N): "):
        return None, ""
    while True:
        while (vacuum := input("Enter vacuum direction (a/b/c): ").strip().lower()) not in ('a', 'b', 'c'):
            print("ERROR! Input must be a, b, or c!")
        note = check_vacuum(poscar, "abc".index(vacuum))
        if note is not None:
            return "abc".index(vacuum), note


def ask_cell_thickness(t_eff, z_range):
    """Ask for the automatic or a manual cell thickness; return it (Å) and its source."""
    print("\nLayer thickness:")
    print(f"  [1] Auto — vdW effective thickness ({t_eff:.4f} Å)")
    print("  [2] Manual — enter thickness in Å")
    while (choice := input("Select (1 or 2): ").strip()) not in ('1', '2'):
        print("  ERROR! Please enter 1 or 2.")
    if choice == '1':
        return t_eff, "auto (vdW)"

    # Without space left over, atoms would touch their images in the next cell
    print(f"REMIND! The cell thickness must be larger than the atomic span ({z_range:.6f} Å).")
    while True:
        try:
            thickness = float(input("Enter target cell thickness in Angstrom: "))
        except ValueError:
            print("ERROR! Invalid input. Please enter a number.")
            continue
        if z_range + 1e-4 < thickness < np.inf:
            return thickness, "manual"
        print(f"ERROR! Target thickness ({thickness:.6f} Å) must be "
              f"larger than the atomic span ({z_range:.6f} Å). Try again.")


def reduce_vacuum(poscar, vac_idx, note):
    """Return the lattice and fractional positions with the cell height set to the layer thickness.

    The middle of the layer goes to 0.5 along the vacuum, and the first atom to 0 along the
    other two directions.
    """
    t_eff, z_range, c_proj, edges = compute_2d_thickness(poscar, vac_idx)
    print(f"Effective 2D thickness: {t_eff:.6f} Angstrom (between the outermost vdW spheres: {edges})")
    print(f"Atomic span (z_range):  {z_range:.6f} Angstrom")
    thickness, source = ask_cell_thickness(t_eff, z_range)

    print("\n  2D cell summary:")
    print(f"    Vacuum direction            : {'abc'[vac_idx]}")
    print(f"    Cell height along normal    : {c_proj:.4f} Å")
    print(f"    z range (atom-atom)         : {z_range:.4f} Å")
    print(f"    New cell height             : {thickness:.4f} Å  [{source}]")
    if note:
        print(f"    {note}")
    print("")

    scale = thickness / c_proj
    lattice_matrix = poscar["lattice_matrix"].copy()
    lattice_matrix[vac_idx] *= scale
    positions = poscar["positions_direct"] - poscar["positions_direct"][0]
    layer = unwrap(poscar["positions_direct"])[:, vac_idx]
    positions[:, vac_idx] = 0.5 + (layer - (layer.max() + layer.min()) / 2) / scale
    # A tiny negative value wraps to exactly 1.0; the second % brings it back to 0
    return lattice_matrix, positions % 1.0 % 1.0


def ask_ngrid(lattice_matrix, vac_idx):
    """Ask for the q-point spacing (2π/Å) and return the mesh; it is 1 along the vacuum."""
    lengths = np.linalg.norm(np.linalg.inv(lattice_matrix), axis=0)
    while True:
        try:
            spacing = float(input("Enter q-point spacing in 2π/Å: "))
        except ValueError:
            print("ERROR! Invalid input. Please enter a number.")
            continue
        if spacing > 0:
            return [1 if i == vac_idx else max(1, int(np.round(length / spacing))) for i, length in enumerate(lengths)]
        print("ERROR! Spacing must be positive.")


def ask_supercell():
    """Ask for the supercell of the force constants, e.g. '4 4 1'."""
    while True:
        try:
            supercell = [int(x) for x in input("Enter Supercell Matrix (3 elements): ").split()]
        except ValueError:
            print("ERROR! Invalid input. Please enter integer numbers separated by spaces.")
            continue
        if len(supercell) == 3 and min(supercell) > 0:
            return supercell
        print("ERROR! Input must be 3 components and positive integers!")


def read_BORN(n_atoms):
    """Return epsilon and Z* of the symmetry-independent atoms from BORN; ValueError if it does not fit."""
    with open("BORN", 'r') as f:
        rows = [line.split() for line in f.readlines()[1:] if line.strip()]
    if not rows or any(len(row) != 9 for row in rows):
        raise ValueError("it is not in the BORN format of phonopy")
    if len(rows) != n_atoms + 1:
        raise ValueError(f"it has Z* of {len(rows) - 1} atoms, but {n_atoms} are needed")
    return np.array(rows, dtype=float).reshape(-1, 3, 3)


def read_OUTCAR(poscar):
    """Return epsilon and Z* of all atoms from OUTCAR; ValueError if it does not fit to the POSCAR."""
    with open("OUTCAR", 'r', errors='replace') as f:
        text = f.read()

    # The tables are the same as in vaspBorn.py; the numbers of the structure can touch each other
    epsilon = re.findall(r'MACROSCOPIC STATIC DIELECTRIC TENSOR.*including local field effects in DFT.*\n'
                         r'.*\n((?:.*\n){3})', text)
    charges = re.search(r'BORN EFFECTIVE CHARGES(?!.*excluding).*\n(?: *-+ *\n)*'
                        r'((?:\s*ion +\d+ *\n(?: *[123] .*\n){3})+)', text)
    if not epsilon or not charges:
        raise ValueError("it has no dielectric tensor and Born effective charges (LEPSILON = .TRUE.)")
    borns = re.findall(r'^ *[123] +(\S+) +(\S+) +(\S+)', charges[1], re.MULTILINE)
    elements = re.findall(r'VRHFIN *= *([A-Z][a-z]?)', text)
    counts = re.search(r'ions per type *=(.*)', text)
    lattice, positions = (re.search(rf'{title}.*\n((?:.*\n){{{n}}})', text) for title, n in (
        ('direct lattice vectors', 3), ('position of ions in fractional coordinates', len(borns) // 3)))
    if not (counts and lattice and positions):
        raise ValueError("its structure cannot be read")
    lattice, positions = (np.array([re.findall(r'-?\d+\.\d+', line)[:3] for line in table[1].splitlines()], dtype=float)
                          for table in (lattice, positions))
    species = [element for element, count in zip(elements, counts[1].split()) for _ in range(int(count))]
    if (species != poscar["species"] or np.abs(lattice - poscar["lattice_matrix"]).max() > 1e-3
            or np.abs((positions - poscar["positions_direct"] + 0.5) % 1.0 - 0.5).max() > 1e-3):
        raise ValueError("its structure is not the structure of the POSCAR")
    return np.array([*epsilon[-1].split(), *np.ravel(borns)], dtype=float).reshape(-1, 3, 3)


def is_dielectric(tensor):
    """Return True if epsilon is at least 1 in every direction."""
    return np.linalg.eigvalsh((tensor + tensor.T) / 2).min() >= 1


def ask_tensor(name, is_epsilon=False):
    """Ask for a tensor with 3 (diagonal) or 9 components (row by row)."""
    while True:
        try:
            values = np.asarray_chkfinite(input(f"Enter {name}: ").split(), dtype=float)
        except ValueError:
            print("ERROR! Invalid input. Please enter numbers separated by spaces.")
            continue
        if len(values) not in (3, 9):
            print("ERROR! Input must be 3 or 9 components!")
            continue
        tensor = np.diag(values) if len(values) == 3 else values.reshape(3, 3)
        if not is_epsilon or is_dielectric(tensor):
            return tensor
        print("ERROR! The dielectric tensor must be at least 1 in every direction!")


def ask_nac(poscar, lattice_matrix, vac_idx):
    """Ask for the LO-TO splitting; return epsilon and Z* of all atoms in one array, or None.

    The first source that fits is used: BORN, OUTCAR or typed values. phonopy gives Z* of the
    equivalent atoms, and applies the symmetry and the sum rule.
    """
    if not ask_yes_no("Include the non-analytical correction (LO-TO splitting)? (Y/N): "):
        return None

    try:
        from phonopy.structure.atoms import PhonopyAtoms
        from phonopy.structure.symmetry import Symmetry, symmetrize_borns_and_epsilon
        from phonopy.file_IO import parse_BORN_from_strings
        cell = PhonopyAtoms(symbols=poscar["species"], cell=poscar["lattice_matrix"],
                            scaled_positions=poscar["positions_direct"])
        atoms = Symmetry(cell).get_independent_atoms()
    except ImportError:
        print("REMIND! phonopy is not installed. Z* of every atom is needed.")
        cell, atoms = None, range(poscar["total_atoms"])

    for name, read_file in (("BORN", lambda: read_BORN(len(atoms))), ("OUTCAR", lambda: read_OUTCAR(poscar))):
        if not os.path.exists(name):
            continue
        try:
            tensors = read_file()
            if not is_dielectric(tensors[0]):
                raise ValueError("its dielectric tensor is below 1")
            print(f"epsilon and Z* are read from {name}.")
            break
        except ValueError as err:
            print(f"WARNING! {name} is not used: {err}.")
    else:
        print("Enter epsilon and Z* (from the cell of the POSCAR):")
        print("  3 components: xx yy zz")
        print("  9 components: xx xy xz yx yy yz zx zy zz (row = field direction, as in OUTCAR)")
        tensors = np.array([ask_tensor("epsilon", is_epsilon=True),
                            *(ask_tensor(f"Z* of atom {i + 1} ({poscar['species'][i]})") for i in atoms)])

    if len(tensors) <= poscar["total_atoms"]:
        lines = ["#"] + [" ".join(f"{x:.8f}" for x in tensor.ravel()) for tensor in tensors]
        nac = parse_BORN_from_strings("\n".join(lines), cell)
        tensors = np.array([nac["dielectric"], *nac["born"]])
    epsilon, borns = tensors[0], tensors[1:] - tensors[1:].mean(axis=0)
    if cell is not None:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            borns, epsilon = symmetrize_borns_and_epsilon(tensors[1:], tensors[0], cell)
    if np.abs(borns - tensors[1:]).max() > 0.1:
        print("WARNING! Z* changes by more than 0.1 e with the symmetry and the sum rule. Check the values.")

    if vac_idx is not None:
        # The correction depends on volume * epsilon, and the vacuum was reduced
        ratio = np.linalg.det(poscar["lattice_matrix"]) / np.linalg.det(lattice_matrix)
        epsilon = epsilon * ratio
        print("REMIND! epsilon and Z* must come from the cell of the POSCAR, with the same vacuum.")
        print(f"        epsilon is multiplied by {ratio:.6f} (old / new cell height) for the smaller cell.")
        print("REMIND! In a 2D layer the LO-TO splitting is zero at Gamma, but ShengBTE uses the 3D formula.")
        print("        Compare the thermal conductivity with and without the correction.")
    return np.array([epsilon, *borns])


def ask_phonon_flags():
    """Ask for 3- or 4-phonon scattering and return the last lines of the &flags namelist.

    The iterative solver of FourPhonon does not work on a GPU.
    """
    while True:
        try:
            n_phonon = int(input("Enter n phonon process: "))
        except ValueError:
            print("ERROR! Invalid input. Please enter integer numbers.")
            continue
        if n_phonon in (3, 4):
            break
        print("ERROR! Input must be 3 or 4!")
    if n_phonon == 3:
        return "        convergence=.true.\n        nthreads=-1\n&end"

    while not (device := input("Enter parallel devices (CPU/GPU): ").strip().upper()).startswith(('C', 'G')):
        print("ERROR! Input must be CPU or GPU!")
    is_cpu = device.startswith('C')
    print(f"Your parallel devices use {'CPU' if is_cpu else 'GPU'}.")
    convergence = '.true.' if is_cpu else '.false.'
    return (f"        convergence={convergence}\n        four_phonon=.true.\n"
            f"        four_phonon_iteration={convergence}\n&end")


def write_CONTROL(filepath, lattice_matrix, species, positions, ngrid, supercell, tensors, phonon_flags):
    """Write the CONTROL file of ShengBTE (lfactor 0.1 = Å to nm).

    The atoms keep the POSCAR order, because the force constant files use it.
    The first index of epsilon and born is the field direction, so every line has one column of a tensor.
    """
    elements = list(dict.fromkeys(species))
    vectors = "".join("        lattvec(:,{})= {:.16f}  {:.16f}  {:.16f},\n".format(i, *vector)
                      for i, vector in enumerate(lattice_matrix, start=1))
    atoms = ",\n".join("        positions(:,{})= {:.16f}  {:.16f}  {:.16f}".format(i, *position)
                       for i, position in enumerate(positions, start=1))
    nac = ""
    if tensors is not None:
        names = ["epsilon(:,{})"] + [f"born(:,{{}},{i})" for i in range(1, len(species) + 1)]
        nac = "".join("        {}= {:.8f}  {:.8f}  {:.8f},\n".format(name.format(i), *column)
                      for name, tensor in zip(names, tensors) for i, column in enumerate(tensor.T, start=1))
    with open(filepath, 'w') as o:
        o.write(f"""&allocations
        nelements= {len(elements)},
        natoms= {len(species)},
        ngrid(:)= {' '.join(map(str, ngrid))}
&end
&crystal
        lfactor={0.1:.16f},
{vectors}        elements= {' '.join(f'"{element}"' for element in elements)}
        types= {' '.join(str(elements.index(element) + 1) for element in species)},
{atoms}
{nac}        scell(:)= {' '.join(map(str, supercell))}
&end
&parameters
        T=300.
        scalebroad=1.0
&end
&flags
        nonanalytic={'.false.' if tensors is None else '.true.'}
        isotopes=.true.
        autoisotopes=.true.
        nanowires=.false.
        onlyharmonic=.false.
{phonon_flags}
""")


def main():
    """Read the POSCAR, ask for the settings, and write CONTROL.initial."""
    if '-h' in argv or '--help' in argv or len(argv) != 2:
        usage()

    poscar = read_POSCAR(argv[1])
    lattice_matrix, positions = poscar["lattice_matrix"], poscar["positions_direct"]
    vac_idx, note = ask_vacuum(poscar)
    if vac_idx is not None:
        lattice_matrix, positions = reduce_vacuum(poscar, vac_idx, note)

    write_CONTROL("CONTROL.initial", lattice_matrix, poscar["species"], positions,
                  ask_ngrid(lattice_matrix, vac_idx), ask_supercell(), ask_nac(poscar, lattice_matrix, vac_idx),
                  ask_phonon_flags())
    print("Written: CONTROL.initial")


if __name__ == "__main__":
    main()
