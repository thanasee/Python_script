#!/usr/bin/env python

from sys import argv, exit
import os, re
import readline
import numpy as np


def usage():
    """Print usage information and exit with the given status."""
    print("""
Usage: ElasticTensor2D.py <mode> [structure file]

This script supports VASP5 Structure file format (i.e. POSCAR)
for applying strain to a structure file.

Mode:
- pre  <structure_file> : prepare structure files for elastic tensor calculations
- post                  : get energy and calculate elastic tensor

Method:
1) energy : energy-strain method
2) stress : stress-strain method (requires converged ENCUT, ~1.3*ENMAX)

This script was developed by Thanasee Thanasarnsurapong.
""")
    exit(0)


# Strain sets: xx, yy and engineering xy strain for a strain of 1
STRAIN_SETS = {'C11':          (1, 0, 0),
               'C22':          (0, 1, 0),
               'C11_C22_2C12': (1, 1, 0),
               'C66':          (0, 0, 1),
               'C11_C66_2C16': (1, 0, 1),
               'C22_C66_2C26': (0, 1, 1)}
STRAIN_RANGE = np.linspace(-0.02, 0.02, 9)
EV_PER_A2 = 16.02176634   # 1 eV/Å^2 in N/m
METHOD_CHOICES = {'1': 'energy', 'energy': 'energy',
                  '2': 'stress', 'stress': 'stress',
                  '3': 'both', 'both': 'both'}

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
        o.write("Generated by ElasticTensor2D.py\n")
        o.write(f"   {1.0:.14f}\n")
        for vector in poscar["lattice_matrix"]:
            o.write("   " + "  ".join(f"{x:20.16f}" for x in vector) + "\n")
        o.write("   " + "    ".join(poscar["elements"]) + " \n")
        o.write("     " + "    ".join(map(str, poscar["atom_counts"])) + "\n")
        if poscar["selective_dynamics"]:
            o.write("Selective dynamics\n")
        o.write("Direct\n" if direct else "Cartesian\n")
        for i, (position, label) in enumerate(zip(positions, labels)):
            o.write("".join(f"{x:20.16f}" for x in position))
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


def get_2d_lattice_type(lattice_matrix, length_tol=1e-4, angle_tol=1e-2):
    """Return the 2D lattice type from the shape of the a and b vectors only.

    The vectors are reduced first (shortest vectors, gamma 60-90 degrees), so the
    result does not depend on the choice of cell.
    """
    a, b = lattice_matrix[:2]
    while True:
        if a @ a > b @ b:
            a, b = b, a
        ratio = (a @ b) / (a @ a)
        # Rounding errors at exactly 1/2 (hexagonal cells) would repeat this loop forever
        if abs(ratio) < 0.5 + 1e-9:
            break
        b = b - np.round(ratio) * a

    dot = abs(a @ b)
    gamma = np.degrees(np.arccos(min(dot / np.sqrt((a @ a) * (b @ b)), 1)))
    equal_length = np.isclose(np.linalg.norm(a), np.linalg.norm(b), rtol=length_tol, atol=0)
    if abs(gamma - 90) <= angle_tol:
        return 'square' if equal_length else 'rectangular'
    if equal_length and abs(gamma - 60) <= angle_tol:
        return 'hexagonal'
    if equal_length or np.isclose(2 * dot, a @ a, rtol=length_tol, atol=0):
        return 'centered_rectangular'
    return 'oblique'


def get_2d_symmetry(lattice_matrix, positions_direct, numbers, symprec=1e-3):
    """Return the 2D lattice type and a short text with the layer group (vacuum along c).

    Layer groups 1-7 are oblique, 8-48 rectangular (centered if the symbol starts with c),
    49-64 square and 65-80 hexagonal. Without spglib 2.7+, only the cell shape is used.
    """
    try:
        import spglib
        get_layer = spglib.get_symmetry_layerdataset
    except (ImportError, AttributeError):
        print("WARNING! spglib with layer-group support (get_symmetry_layerdataset) was not found.")
        print("         The lattice type is taken from the cell shape.")
        return get_2d_lattice_type(lattice_matrix), "from cell shape only"

    dataset = get_layer((lattice_matrix, positions_direct, numbers), aperiodic_dir=2, symprec=symprec)
    if dataset is None:
        print("WARNING! spglib could not find the layer group. The lattice type is taken from the cell shape.")
        return get_2d_lattice_type(lattice_matrix), "from cell shape only"

    number, symbol = dataset.number, dataset.international.strip()
    if number <= 7:
        lattice_type = 'oblique'
    elif number <= 48:
        lattice_type = 'centered_rectangular' if symbol.startswith('c') else 'rectangular'
    else:
        lattice_type = 'square' if number <= 64 else 'hexagonal'
    return lattice_type, f"layer group No. {number}, {symbol}"


def get_cell_type(poscar):
    """Print and return the 2D lattice type and its description."""
    normal = np.cross(*poscar["lattice_matrix"][:2])
    if abs(normal[2]) / np.linalg.norm(normal) < 1 - 1e-6:
        print("WARNING! The a and b vectors are not in the xy plane; the strains and stresses")
        print("         are applied and read in Cartesian x, y. Rotate the cell so c is along z.")

    numbers = [poscar["elements"].index(element) + 1 for element in poscar["species"]]
    lattice_type, group = get_2d_symmetry(poscar["lattice_matrix"], poscar["positions_direct"], numbers)
    description = f"{lattice_type} ({group})"
    print(f"\nDetected cell type: {description}")
    print(f"C16, C26 computed (oblique cells only): {'yes' if lattice_type == 'oblique' else 'no'}")
    return lattice_type, description


def get_strain_sets(methods, lattice_type):
    """Return the names of the strain sets; the energy method needs 2 more for C16 and C26."""
    if methods == ['stress']:
        return ['C11', 'C22', 'C66']
    return list(STRAIN_SETS)[:6 if lattice_type == 'oblique' else 4]


def select_method():
    """Ask for the method: energy, stress or both."""
    print("\nSelect the calculation method:\n"
          "  1) energy-strain (energy)\n"
          "  2) stress-strain (stress)\n"
          "  3) both          (both)")
    while (choice := input("Enter choice: ").strip().lower()) not in METHOD_CHOICES:
        print("ERROR! Invalid choice. Enter 1, 2, 3 or energy, stress, both.")
    return METHOD_CHOICES[choice]


def read_METHOD():
    """Return the method saved by the pre mode, or None if there is no valid METHOD file."""
    if not os.path.exists('METHOD'):
        return None

    with open('METHOD', 'r') as f:
        content = f.read().strip()
    if content.lower() not in METHOD_CHOICES:
        print(f"WARNING! Invalid METHOD file: '{content}'")
    return METHOD_CHOICES.get(content.lower())


def get_outcar_path(name, strain):
    """Return the OUTCAR path of one strain point.

    Zero strain is the same structure in every set, so it is unstrain/OUTCAR. Older runs
    have their own strain+0.000 folder.
    """
    path = os.path.join(name, f"strain{strain:+.3f}", 'OUTCAR')
    if abs(strain) < 1e-12 and not os.path.exists(path):
        return os.path.join('unstrain', 'OUTCAR')
    return path


def read_OUTCAR(filepath):
    """Return the last energy (sigma->0, eV), the last stress (kB) and the convergence.

    A relaxation must reach the required accuracy. A static run (NSW = 0 or IBRION = -1)
    never prints that line, so its last electronic loop must reach EDIFF.
    """
    outcar = {"energy": None, "stress": None, "converged": False}
    if not os.path.exists(filepath):
        print(f"WARNING! {filepath} does not exist.")
        return outcar

    with open(filepath, 'r') as f:
        text = f.read()

    nsw, ibrion = [re.search(rf'^\s*{tag}\s*=\s*(-?\d+)', text, re.MULTILINE) for tag in ('NSW', 'IBRION')]
    if (nsw and int(nsw[1]) == 0) or (ibrion and int(ibrion[1]) == -1):
        loops = re.findall('aborting loop.*', text)
        outcar["converged"] = bool(loops) and 'EDIFF is reached' in loops[-1]
        if not outcar["converged"]:
            print(f"WARNING! {filepath} (static run) has no converged electronic loop.")
    else:
        outcar["converged"] = 'reached required accuracy' in text
        if not outcar["converged"]:
            print(f"WARNING! {filepath} has not reached required accuracy.")

    energies = re.findall(r'energy  without entropy=.*energy\(sigma->0\) =\s*(-?\d+\.\d+)', text)
    if energies:
        outcar["energy"] = float(energies[-1])
    # The columns can touch each other, e.g. -1234.56789-1234.56789
    stresses = [re.findall(r'[-+]?\d+\.\d+', line) for line in re.findall('^ *in kB.*', text, re.MULTILINE)]
    stresses = [stress for stress in stresses if len(stress) == 6]
    if stresses:
        outcar["stress"] = np.array(stresses[-1], dtype=float)
    return outcar


def fit_strain_set(method, name, runs, area, height):
    """Write the data of one strain set and return its fit in N/m.

    Energy: U/A = a*strain^2, returns 2a. Stress: returns the slopes of the xx, yy and xy
    stress; the intercept takes up the residual stress.
    """
    values = np.array([run[method] for run in runs])
    if method == 'energy':
        values = (values[:, np.newaxis] - values[len(values) // 2]) / area
        header = f"# Strain vs Energy per area — {name}\n# Strain    U(eV/Å²)\n"
    else:
        # VASP order XX YY ZZ XY YZ ZX with the sign of a pressure; 1 kB*Å = 0.01 N/m
        values = -values[:, [0, 1, 3]] * 0.01 * height
        header = f"# Strain vs 2D stress — {name}\n# Strain         XX(N/m)         YY(N/m)         XY(N/m)\n"
    with open(f"StrainVs{method.capitalize()}_{name}.dat", 'w') as o:
        o.write(header)
        for strain, row in zip(STRAIN_RANGE, values):
            o.write(f"  {strain:>+6.3f}   " + "  ".join(f"{value:>14.6f}" for value in row) + "\n")

    if method == 'energy':
        squares = STRAIN_RANGE ** 2
        return 2 * EV_PER_A2 * (squares @ values[:, 0]) / (squares @ squares)
    return np.polyfit(STRAIN_RANGE, values, 1)[0]


def fit_strain_sets(method, names, outcars, area, height):
    """Fit every strain set of a method; sets with a missing or unconverged run are left out."""
    fits = {}
    for name in names:
        paths = [get_outcar_path(name, strain) for strain in STRAIN_RANGE]
        runs = [outcars[path] for path in paths]
        for path, run in zip(paths, runs):
            if run["converged"] and run[method] is None:
                print(f"WARNING! Could not extract {method} from {path}.")
        if all(run["converged"] and run[method] is not None for run in runs):
            fits[name] = fit_strain_set(method, name, runs, area, height)
        else:
            print(f"WARNING! Skipping '{name}' for {method}-strain — incomplete or unconverged calculations.")

    for name in names:
        if name not in fits:
            print(f"WARNING! {name} is not calculated.")
    return fits


def format_tensor(tensor):
    """Return the 3 rows of a tensor as text, with 0.0000 in place of -0.0000."""
    tensor = np.where(np.abs(tensor) < 5e-5, 0, tensor)
    return "\n".join("   " + " ".join(f"{value:>11.4f}" for value in row) for row in tensor)


def build_elastic_tensor(method, fits, lattice_type, description):
    """Return the elastic tensor (N/m) from the fits; C16 = C26 = 0 unless the cell is oblique."""
    C11, C22, C66 = fits['C11'], fits['C22'], fits['C66']
    if method == 'energy':
        C12 = (fits['C11_C22_2C12'] - C11 - C22) / 2
        C16 = C26 = 0
        if lattice_type == 'oblique':
            C16 = (fits['C11_C66_2C16'] - C11 - C66) / 2
            C26 = (fits['C22_C66_2C26'] - C22 - C66) / 2
        tensor = np.array([[C11, C12, C16], [C12, C22, C26], [C16, C26, C66]])
    else:
        # Each stress set gives one column
        columns = np.column_stack([C11, C22, C66])
        tensor = (columns + columns.T) / 2
        dC12, dC16, dC26 = np.abs(columns - columns.T)[[0, 0, 1], [1, 2, 2]]
        print("\n# Elastic tensor from stress-strain (N/m, (C + C^T)/2)\n"
              f"# Cell type: {description}\n{format_tensor(tensor)}\n"
              f"# Asymmetry before symmetrization: |dC12| = {dC12:.4f}, |dC16| = {dC16:.4f}, |dC26| = {dC26:.4f}")
        if abs(tensor[2, 2]) < 1:
            print("WARNING! C66 ≈ 0 — check that the C66 set is sheared.")

    if lattice_type != 'oblique':
        tensor[2, :2] = tensor[:2, 2] = 0
        print(f"REMIND! C16, C26 set to 0 for the {lattice_type} cell.")
    return tensor


def compute_directional_properties(elastic_tensor):
    """Return the angles (degrees), Young's modulus, Poisson's ratio and shear modulus.

    They come from the compliance tensor S = C^-1 rotated in the plane.
    """
    degrees = np.arange(0.0, 360.0, 0.1)
    sin, cos = np.sin(np.radians(degrees)), np.cos(np.radians(degrees))
    (S11, S12, S16), (_, S22, S26), (_, _, S66) = np.linalg.inv(elastic_tensor)

    A = (S11 * cos**4 + S22 * sin**4 + (2 * S12 + S66) * cos**2 * sin**2
         + 2 * S16 * cos**3 * sin + 2 * S26 * cos * sin**3)
    B = ((S11 + S22 - S66) * cos**2 * sin**2 + S12 * (cos**4 + sin**4)
         + (S26 - S16) * (cos**3 * sin - cos * sin**3))
    C = (4 * (S11 + S22 - 2 * S12) * cos**2 * sin**2 + S66 * (cos**2 - sin**2)**2
         + 4 * (S26 - S16) * (cos**3 * sin - cos * sin**3))
    return degrees, 1 / A, -B / A, 1 / C


def write_directional_properties(elastic_tensor, suffix):
    """Write Young, Poisson and Shear .dat; |v| is added if v is negative anywhere."""
    degrees, young, poisson, shear = compute_directional_properties(elastic_tensor)

    with open(f"Young{suffix}.dat", 'w') as o:
        o.write("# Young's Modulus\n#  Degree(°)  Y(N/m)\n")
        o.writelines(f" {angle:>6.2f}     {value:>12.8f}\n" for angle, value in zip(degrees, young))
    with open(f"Poisson{suffix}.dat", 'w') as o:
        is_negative = (poisson < 0).any()
        o.write("# Poisson's Ratio\n#  Degree(°) v" + ("             |v|\n" if is_negative else "\n"))
        for angle, value in zip(degrees, poisson):
            o.write(f" {angle:>6.2f}   {value:>12.8f}" + (f"   {abs(value):>12.8f}\n" if is_negative else "\n"))
    with open(f"Shear{suffix}.dat", 'w') as o:
        o.write("# Shear Modulus\n#  Degree(°)  G(N/m)\n")
        o.writelines(f" {angle:>6.2f}     {value:>12.8f}\n" for angle, value in zip(degrees, shear))


def write_comparison(energy, stress, lattice_type, description):
    """Print the constants of both methods side by side and write them to Elastic_compare.dat."""
    components = [('C11', 0, 0), ('C22', 1, 1), ('C12', 0, 1), ('C66', 2, 2)]
    if lattice_type == 'oblique':
        components += [('C16', 0, 2), ('C26', 1, 2)]

    text = ("# Comparison of elastic constants (N/m)\n"
            f"# Cell type: {description}\n"
            "#  Cij      energy-strain   stress-strain    diff(%)\n")
    for name, i, j in components:
        diff = f"{(stress[i, j] - energy[i, j]) / energy[i, j] * 100:.2f}" if abs(energy[i, j]) > 1e-8 else "—"
        text += f"   {name}   {energy[i, j]:>14.4f}  {stress[i, j]:>14.4f}  {diff:>10s}\n"
    with open("Elastic_compare.dat", 'w') as o:
        o.write(text)
    print("\n" + text)


def mode_pre(filepath):
    """Write unstrain/POSCAR and <set>/strain<value>/POSCAR, and save the method to METHOD.

    The lattice is multiplied by (I + strain); the fractional coordinates stay the same.
    """
    poscar = read_POSCAR(filepath)
    lattice_type, _ = get_cell_type(poscar)
    method = select_method()
    with open('METHOD', 'w') as o:
        o.write(method + "\n")

    names = get_strain_sets([method], lattice_type)
    print(f"\nStrain types to compute: {names}\n")
    poscar = mapping_elements(poscar)

    os.makedirs('unstrain', exist_ok=True)
    write_POSCAR(os.path.join('unstrain', 'POSCAR'), poscar)
    strains = STRAIN_RANGE[np.abs(STRAIN_RANGE) > 1e-12]
    for name in names:
        for strain in strains:
            xx, yy, xy = strain * np.array(STRAIN_SETS[name])
            deformation = np.eye(3) + [[xx, xy / 2, 0], [xy / 2, yy, 0], [0, 0, 0]]
            path = os.path.join(name, f"strain{strain:+.3f}")
            os.makedirs(path, exist_ok=True)
            write_POSCAR(os.path.join(path, 'POSCAR'),
                         {**poscar, "lattice_matrix": poscar["lattice_matrix"] @ deformation})

    print(f"Done. Strained POSCARs written for {len(names)} strain types "
          f"× {len(strains)} non-zero strain values.")
    print("REMIND! unstrain/ is the zero-strain point of every set; run VASP there with the same settings.\n")


def mode_post():
    """Read the OUTCAR files, then fit and write the elastic tensor for each method.

    A method that fails or gives an unstable tensor does not stop the other one.
    """
    poscar = read_POSCAR(os.path.join('unstrain', 'POSCAR'))
    lattice_type, description = get_cell_type(poscar)

    method = read_METHOD()
    if method is None:
        method = select_method()
    else:
        print(f"Method (from METHOD): {method}")
    methods = ['energy', 'stress'] if method == 'both' else [method]

    normal = np.cross(*poscar["lattice_matrix"][:2])
    area = np.linalg.norm(normal)
    height = abs(poscar["lattice_matrix"][2] @ normal) / area

    paths = [get_outcar_path(name, strain) for name in get_strain_sets(methods, lattice_type) for strain in STRAIN_RANGE]
    outcars = {path: read_OUTCAR(path) for path in dict.fromkeys(paths)}

    tensors = {}
    for method in methods:
        suffix = f"_{method}" if len(methods) == 2 else ""
        print(f"\n========== {method}-strain method ==========")
        names = get_strain_sets([method], lattice_type)
        fits = fit_strain_sets(method, names, outcars, area, height)
        if len(fits) < len(names):
            print(f"WARNING! Elastic tensor could not be assembled for {method}-strain.")
            continue

        tensor = tensors[method] = build_elastic_tensor(method, fits, lattice_type, description)
        text = (f"# Elastic tensor (N/m) — {method}-strain\n"
                f"# Cell type: {description}\n"
                "#     C11         C12         C16\n"
                "#     C12         C22         C26\n"
                f"#     C16         C26         C66\n\n{format_tensor(tensor)}\n")
        with open(f"Elastic{suffix}.dat", 'w') as o:
            o.write(text)
        print("\n" + text)

        # Stable if every eigenvalue is positive
        if np.linalg.eigvalsh(tensor).min() > 1e-6 * height:
            print("This material is mechanically stable.\n")
            write_directional_properties(tensor, suffix)
            print(f"Mechanical properties written to Young{suffix}.dat, Poisson{suffix}.dat, Shear{suffix}.dat.\n")
        else:
            print("This material is mechanically unstable!!\n")

    if len(tensors) == 2:
        write_comparison(tensors['energy'], tensors['stress'], lattice_type, description)


def main():
    """Run the pre or post mode."""
    if '-h' in argv or '--help' in argv or len(argv) < 2:
        usage()

    if argv[1] == 'pre' and len(argv) < 3:
        print("ERROR! 'pre' mode requires a structure file as argument.")
        usage()
    elif argv[1] == 'pre':
        mode_pre(argv[2])
    elif argv[1] == 'post':
        mode_post()
    else:
        print(f"ERROR! Unknown mode: '{argv[1]}'. Use 'pre' or 'post'.")
        usage()


if __name__ == "__main__":
    main()
