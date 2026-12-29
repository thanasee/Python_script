#!/usr/bin/env python

from sys import argv, exit
import os
import re
import readline
import numpy as np


def usage():
    """Print usage information and exit."""
    print("""
Usage: vaspCharge.py <CHGCAR or LOCPOT>

Reads a CHGCAR file (CHG/PARCHG share the same layout) and prompts for one
of the following:

   1) Slice of Charge Density        -> SLICE_X.grd, SLICE_Y.grd, CHGSLICE.grd
   2) Charge Density                 -> CHGTOT.vasp
   3) Spin Density                   -> CHGMAG.vasp (ISPIN = 2 only)
   4) Spin-Up & Spin-Down Density    -> CHGUP.vasp, CHGDW.vasp (ISPIN = 2 only)
   5) Linear-Average Charge Density  -> LAVG_X.grd, LAVG_Y.grd, CHGLAVG.grd
   6) Planar-Average Charge Density  -> PLANAR_AVERAGE.dat
   7) Macroscopic-Average Charge Density -> MACROSCOPIC_AVERAGE.dat
   8) Charge Density Along a Specified Path -> CHG_LINE.dat
   9) Build Supercell of Charge Density -> CHGCAR_SUPERCELL.vasp
  10) STM Simulation                 -> STM_X/Y.grd + STM_DENSITY.grd or STM_TOPOGRAPHY.grd

A file with LOCPOT in its name is read as a potential (eV). Its tasks are:

   1) Slice                          -> SLICE_X.grd, SLICE_Y.grd, POTSLICE.grd
   5) Linear Average                 -> LAVG_X.grd, LAVG_Y.grd, POTLAVG.grd
   6) Planar Average                 -> POT_PLANAR_AVERAGE.dat
   7) Macroscopic Average            -> POT_MACROSCOPIC_AVERAGE.dat
   8) Along a Specified Path         -> POT_LINE.dat
  11) Work Function                  -> WORK_FUNCTION.dat

If the two spins have different potentials (ISPIN = 2, LVTOT), tasks 1 to 8 write three files:
_UP, _DW and _AVG (average).

Non-collinear files are not supported, but will be supported in a future version.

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


def read_CHGCAR(filepath):
    """Return the header of a CHGCAR, CHG, PARCHG or LOCPOT as read_POSCAR does, plus its grids.

    grids holds the total density, and the magnetization if ISPIN = 2, as written by VASP
    (density x cell volume). A LOCPOT holds the potential of each spin in eV.
    fields is what the tasks analyse, by the ending of the file name: the total density in e/Å^3,
    or the potential in eV (_UP, _DW and _AVG if the two spins are different).
    """
    chgcar = read_POSCAR(filepath)
    with open(filepath, 'r') as f:
        text = f.read()

    # A blank line and the grid size open the first grid; the same size opens the next ones
    size = re.search(r'\n\s*\n *(\d+ +\d+ +\d+) *\n', text)
    if not size:
        print(f"ERROR!\nNo density grid found in {filepath}.")
        exit(1)
    ngrid = tuple(int(n) for n in size[1].split())
    n_values = np.prod(ngrid)
    blocks = re.split(rf'\n *{size[1]} *\n', text[size.start():])[1:]
    if len(blocks) > 2:
        print("ERROR! This file appears to carry more than 2 grid "
              "blocks, suggesting a non-collinear "
              "(LSORBIT/LNONCOLLINEAR) calculation, which is not "
              "currently supported.")
        exit(1)

    grids = []
    for block in blocks:
        # PAW occupancies follow the grid in a CHGCAR; without them, only magnetic moments can follow
        try:
            values = np.fromstring(block.split('augmentation')[0], sep=' ')
        except ValueError as err:
            print(f"ERROR!\n{filepath} cannot be read ({err}).")
            exit(1)
        if not 0 <= len(values) - n_values <= 3 * chgcar["total_atoms"]:
            print(f"ERROR! Grid block declared {n_values} values "
                  f"(NGXF*NGYF*NGZF = {ngrid}) but {len(values)} were read.")
            exit(1)
        grids.append(values[:n_values].reshape(ngrid, order='F'))

    is_potential = 'LOCPOT' in os.path.basename(filepath).upper()
    fields = {"": grids[0] if is_potential else grids[0] / np.abs(np.linalg.det(chgcar["lattice_matrix"]))}
    if is_potential and len(grids) == 2:
        if np.abs(grids[0] - grids[1]).max() < 1e-6:
            print("REMIND! Both spins have the same potential (LVHAR = .TRUE.), so one file is written.")
        else:
            fields = {"_UP": grids[0], "_DW": grids[1], "_AVG": (grids[0] + grids[1]) / 2}
    return {**chgcar, "ngrid": ngrid, "grids": grids, "fields": fields, "is_potential": is_potential}


def write_CHGCAR(filepath, chgcar, *grids):
    """Write the structure and one or two grids, without PAW occupancies: for VESTA, not for restarting VASP."""
    with open(filepath, 'w') as o:
        o.write("Generated by vaspCharge.py\n")
        o.write(f"   {1.0:.8f}\n")
        for row in chgcar["lattice_matrix"]:
            o.write("    " + "".join(f"{x:>13.8f}" for x in row) + "\n")
        o.write("   " + "  ".join(chgcar["elements"]) + "\n")
        o.write("   " + "  ".join(str(count) for count in chgcar["atom_counts"]) + "\n")
        o.write("Direct\n")
        for position in chgcar["positions_direct"]:
            o.write("  " + "".join(f"{x:>10.6f}" for x in position) + "\n")
        for grid in grids:
            o.write("\n" + "".join(f"{n:>5}" for n in grid.shape) + "\n")
            values = grid.ravel(order='F').tolist()
            for start in range(0, len(values), 500000):
                part = values[start:start + 500000]
                lines, rest = divmod(len(part), 5)
                o.write(("%19.11E" * 5 + "\n") * lines % tuple(part[:5 * lines]))
                if rest:
                    o.write("%19.11E" * rest % tuple(part[-rest:]) + "\n")


def ask_axis(prompt):
    """Ask for a lattice axis; return its index (0 = A, 1 = B, 2 = C)."""
    while (axis := input(prompt).strip().upper()) not in ('A', 'B', 'C'):
        print("ERROR! Invalid entry, must be A, B, or C.")
    return 'ABC'.index(axis)


def ask_numbers(prompt, error="ERROR! Invalid entry, enter a number.", kind=float, count=1, low=-1e300, high=1e300,
                default=None):
    """Ask until the input holds `count` numbers from low to high; return them as an array.

    An empty input gives the default, if there is one.
    """
    while True:
        try:
            values = [kind(x) for x in input(prompt).split()]
            if not values and default is not None:
                return np.array([default])
            if len(values) == count and all(low <= x <= high for x in values):
                return np.array(values)
        except ValueError:
            pass
        print(error)


def name_files(chgcar, density_file, potential_file):
    """Return the output names: one for a density, and one for each potential."""
    if not chgcar["is_potential"]:
        return [density_file]
    stem, extension = os.path.splitext(potential_file)
    return [stem + ending + extension for ending in chgcar["fields"]]


def write_map(filenames, chgcar, axis, *maps):
    """Write the X and Y coordinates (Å) of the plane normal to an axis, and the maps, for plotGrid.py.

    X is along the first in-plane lattice vector and Y perpendicular to it.
    Rows follow the second in-plane vector and columns the first, as in VASPKIT.
    """
    vector1, vector2 = np.delete(chgcar["lattice_matrix"], axis, axis=0)
    n1, n2 = maps[0].shape
    length = np.linalg.norm(vector1)
    along1, along2 = np.meshgrid(np.arange(n1) / n1, np.arange(n2) / n2)
    X = along1 * length + along2 * (vector1 @ vector2) / length
    Y = along2 * np.linalg.norm(np.cross(vector1, vector2)) / length
    for filename, array in zip(filenames, (X, Y, *(values.T for values in maps))):
        # %.8e keeps small densities (vacuum, PARCHG)
        np.savetxt(filename, array, fmt='%.8e')
    return ", ".join(filenames)


def write_table(filename, header, *columns):
    """Write a position column and the values, in scientific format to keep small densities (vacuum, PARCHG)."""
    np.savetxt(filename, np.column_stack(columns), fmt="%12.6f" + "%16.8E" * (len(columns) - 1),
               header=header, comments='#')
    return filename


def get_height(lattice_matrix, axis):
    """Return the height of the cell along an axis: the distance between its two faces, not the vector length."""
    return 1 / np.linalg.norm(np.linalg.inv(lattice_matrix)[:, axis])


def interpolate_plane(density, axis, fraction):
    """Return the plane at a fractional coordinate, from the two nearest grid planes."""
    position = fraction % 1.0 * density.shape[axis]
    lower = int(position)
    weight = position - lower
    return ((1 - weight) * np.take(density, lower, axis, mode='wrap')
            + weight * np.take(density, lower + 1, axis, mode='wrap'))


def slice_density(chgcar):
    """1) Density or potential of a plane normal to an axis."""
    axis = ask_axis("Enter the lattice axis normal to the slice plane (A/B/C): ")
    fraction = ask_numbers("Enter the fractional coordinate along that axis (0-1): ")[0]
    return write_map(["SLICE_X.grd", "SLICE_Y.grd", *name_files(chgcar, "CHGSLICE.grd", "POTSLICE.grd")], chgcar, axis,
                     *(interpolate_plane(field, axis, fraction) for field in chgcar["fields"].values()))


def write_total(chgcar):
    """2) Total density."""
    write_CHGCAR("CHGTOT.vasp", chgcar, chgcar["grids"][0])
    return "CHGTOT.vasp"


def write_spin(chgcar):
    """3) Magnetization density, up - down."""
    write_CHGCAR("CHGMAG.vasp", chgcar, chgcar["grids"][1])
    return "CHGMAG.vasp"


def write_spin_channels(chgcar):
    """4) Spin-up and spin-down densities, (total +- magnetization) / 2."""
    total, magnetization = chgcar["grids"]
    write_CHGCAR("CHGUP.vasp", chgcar, (total + magnetization) / 2)
    write_CHGCAR("CHGDW.vasp", chgcar, (total - magnetization) / 2)
    return "CHGUP.vasp, CHGDW.vasp"


def average_linear(chgcar):
    """5) Density or potential averaged along an axis, as a 2D map."""
    axis = ask_axis("Enter the lattice axis to average over (A/B/C): ")
    return write_map(["LAVG_X.grd", "LAVG_Y.grd", *name_files(chgcar, "CHGLAVG.grd", "POTLAVG.grd")], chgcar, axis,
                     *(field.mean(axis=axis) for field in chgcar["fields"].values())) + " -- ready for plotGrid.py"


def get_profiles(chgcar, axis):
    """Return the heights of the grid planes normal to an axis (Å) and the plane averages of each field."""
    n = chgcar["ngrid"][axis]
    return (np.arange(n) / n * get_height(chgcar["lattice_matrix"], axis),
            [np.moveaxis(field, axis, 0).mean(axis=(1, 2)) for field in chgcar["fields"].values()])


def average_planar(chgcar):
    """6) Density or potential averaged over the planes normal to an axis."""
    heights, profiles = get_profiles(chgcar, ask_axis("Enter the lattice axis to profile along (A/B/C): "))
    label = "Planar-Averaged-Potential(eV)" if chgcar["is_potential"] else "Planar-Averaged-Density(e/A^3)"
    names = name_files(chgcar, "PLANAR_AVERAGE.dat", "POT_PLANAR_AVERAGE.dat")
    return ", ".join(write_table(name, f"Position(Angstrom) {label}", heights, profile)
                     for name, profile in zip(names, profiles))


def average_macroscopic(chgcar):
    """7) Planar average, smoothed with a periodic moving window."""
    heights, profiles = get_profiles(chgcar, ask_axis("Enter the lattice axis to profile along (A/B/C): "))
    window = ask_numbers("Enter the macroscopic-averaging window length in Angstrom (e.g. one interplanar spacing): ",
                         "ERROR! Invalid entry, enter a positive number.", low=np.nextafter(0, 1))[0]
    n = len(heights)
    steps = min(max(round(window / heights[1]), 1), n)
    # An even window ends on grid points, which count half
    half = steps // 2
    weights = np.ones(2 * half + 1)
    if steps % 2 == 0:
        weights[[0, -1]] = 0.5
    unit = "eV" if chgcar["is_potential"] else "e/A^3"
    names = name_files(chgcar, "MACROSCOPIC_AVERAGE.dat", "POT_MACROSCOPIC_AVERAGE.dat")
    return ", ".join(write_table(name, f"Position(Angstrom) Planar-Average({unit}) Macroscopic-Average({unit})", heights,
                                 profile, np.convolve(np.pad(profile, half, mode='wrap'), weights / steps, mode='valid'))
                     for name, profile in zip(names, profiles))


def profile_line(chgcar):
    """8) Density or potential along a line between two points, interpolated from the 8 grid points around each position."""
    error = "ERROR! Invalid entry, enter three numbers separated by spaces (fractional a b c coordinates)."
    start = ask_numbers("Enter the starting point (fractional a b c): ", error, count=3)
    end = ask_numbers("Enter the ending point (fractional a b c): ", error, count=3)
    n_points = ask_numbers("Enter the number of sampling points along the path: ",
                           "ERROR! Invalid entry, enter an integer of at least 2.", kind=int, low=2)[0]
    steps = np.linspace(0, 1, n_points)[:, np.newaxis]
    position = ((1 - steps) * start + steps * end) % 1.0 * chgcar["ngrid"]
    corner = np.floor(position).astype(int)
    lines = [0] * len(chgcar["fields"])
    for shift in np.ndindex(2, 2, 2):
        weight = np.where(shift, position - corner, 1 - position + corner).prod(axis=1)
        points = tuple(((corner + shift) % chgcar["ngrid"]).T)
        lines = [line + weight * field[points] for line, field in zip(lines, chgcar["fields"].values())]
    distance = np.linspace(0, np.linalg.norm((end - start) @ chgcar["lattice_matrix"]), n_points)
    label = "Potential(eV)" if chgcar["is_potential"] else "Density(e/A^3)"
    return ", ".join(write_table(name, f"Distance(Angstrom) {label}", distance, line)
                     for name, line in zip(name_files(chgcar, "CHG_LINE.dat", "POT_LINE.dat"), lines))


def build_supercell(chgcar):
    """9) Repeat the cell n1 x n2 x n3 times; the grids grow with the volume, because they hold density x volume."""
    print("\nBuild Supercell of Charge Density: diagonal transformation only "
          "(n1 x n2 x n3 integer multiples).")
    multiples = np.array([ask_numbers(f"Enter the multiple along axis {axis}: ",
                                      "ERROR! Invalid entry, enter a positive integer.", kind=int, low=1)[0]
                          for axis in 'ABC'])
    # Repeat the atoms element by element, so that the elements stay grouped
    cells = np.array(list(np.ndindex(*multiples)))[:, np.newaxis]
    blocks = np.split(chgcar["positions_direct"], np.cumsum(chgcar["atom_counts"])[:-1])
    supercell = {**chgcar,
                 "lattice_matrix":   chgcar["lattice_matrix"] * multiples[:, np.newaxis],
                 "atom_counts":      [count * len(cells) for count in chgcar["atom_counts"]],
                 "positions_direct": np.vstack([((block + cells) / multiples).reshape(-1, 3) for block in blocks])}
    grids = [np.tile(grid, multiples) * len(cells) for grid in chgcar["grids"]]
    write_CHGCAR("CHGCAR_SUPERCELL.vasp", supercell, *grids)
    return f"CHGCAR_SUPERCELL.vasp ({'x'.join(map(str, multiples))} supercell, grid {grids[0].shape})"


def simulate_STM(chgcar):
    """10) Tersoff-Hamann STM image, seen from +C: density at a height, or height of a density."""
    print("""
STM Simulation modes:
1) Constant-height
2) Constant-current""")
    while (mode := input("Enter Choice: ").strip()) not in ('1', '2'):
        print("ERROR! Choose again.")

    names = ("STM_X.grd", "STM_Y.grd", "STM_DENSITY.grd" if mode == '1' else "STM_TOPOGRAPHY.grd")
    density = chgcar["fields"][""]
    if mode == '1':
        fraction = ask_numbers("Enter the fractional height along axis C (0-1): ")[0]
        return write_map(names, chgcar, 2, interpolate_plane(density, 2, fraction))

    # Scan down from the emptiest plane (the vacuum), so that the layer can be anywhere in the cell
    n = density.shape[2]
    start = density.mean(axis=(0, 1)).argmin() + 1
    density = np.roll(density, -start, axis=2)
    low, high = max(density[:, :, -1].max(), 0), density.max()
    threshold = ask_numbers("Enter the target density threshold (e/A^3): ",
                            f"ERROR! Invalid entry, enter a positive number between {low:.3e} (vacuum) "
                            f"and {high:.3e} (highest density).", low=np.nextafter(low, np.inf), high=high)[0]
    reached = density >= threshold
    plane = n - 1 - reached[:, :, ::-1].argmax(axis=2)[..., np.newaxis]
    below, above = (np.take_along_axis(density, index, axis=2)[..., 0] for index in (plane, (plane + 1) % n))
    # Density decays exponentially into the vacuum: its logarithm gives the point between the two planes
    with np.errstate(divide='ignore', invalid='ignore'):
        step = np.log(below / threshold) / np.log(below / np.maximum(above, 1e-99))
    height = np.where(reached.any(axis=2), plane[..., 0] + step + start, np.nan)
    height -= n * (np.nanmin(height) >= n)
    if np.isnan(height).any():
        print("WARNING! The density threshold was not reached (scanning "
              "in from the vacuum side, +C) for some (x, y) points; "
              "those entries are written as NaN.")
    return write_map(names, chgcar, 2, height / n * get_height(chgcar["lattice_matrix"], 2))


def read_OUTCAR(filepath, ngrid):
    """Return the last Fermi energy, the last vacuum levels (upper, lower) and LVHAR; None if missing."""
    if not os.path.exists(filepath):
        return None, None, None
    with open(filepath, 'r', errors='replace') as f:
        text = f.read()

    size = re.search(r'support grid +NGXF= *(\d+) +NGYF= *(\d+) +NGZF= *(\d+)', text)
    if size and tuple(map(int, size.groups())) != ngrid:
        print(f"WARNING! {filepath} has another grid than the LOCPOT ({' '.join(size.groups())}). It is not used.")
        return None, None, None
    fermi = re.findall(r'(?:E-fermi|Fermi energy) *: *(-?\d+\.\d+)', text)
    levels = re.findall(r'vacuum level on the upper side and lower side of the slab +(-?\d+\.\d+) +(-?\d+\.\d+)', text)
    hartree = re.search(r'LVHAR *= *([TF])', text)
    return (float(fermi[-1]) if fermi else None, [float(x) for x in levels[-1]] if levels else None,
            hartree[1] == 'T' if hartree else None)


def compute_work_function(chgcar):
    """11) Work function: the vacuum level on both sides of a slab, minus the Fermi energy.

    The levels are averages over 30-45 % and 55-70 % of the empty gap: far from the atoms, on both
    sides of its middle, where the step of a dipole correction is. The two spins have the same
    vacuum level, so their average potential is used.
    """
    axis = ask_axis("Enter the lattice axis normal to the slab (A/B/C): ")
    atoms = np.sort(chgcar["positions_direct"] % 1.0, axis=0)
    gaps = np.diff(atoms, axis=0, append=atoms[:1] + 1.0)
    cell_heights = np.array([get_height(chgcar["lattice_matrix"], i) for i in range(3)])
    empty = gaps.max(axis=0) * cell_heights
    if empty[axis] < 5:
        print(f"ERROR! The largest empty gap along {'ABC'[axis]} is only {empty[axis]:.2f} Å. A slab with vacuum is needed.")
        exit(1)
    if empty[axis] < empty.max() - 0.01:
        print(f"WARNING! The largest empty gap is along {'ABC'[empty.argmax()]} ({empty.max():.2f} Å), "
              f"not along {'ABC'[axis]} ({empty[axis]:.2f} Å).")

    # Depth in the vacuum: 0 = highest atom of the slab, 1 = lowest atom of the next slab
    heights, profiles = get_profiles(chgcar, axis)
    profile, top = profiles[-1], atoms[gaps[:, axis].argmax(), axis]
    depth = (heights / cell_heights[axis] - top) % 1.0 / gaps[:, axis].max()
    parts = [profile[(depth >= low) & (depth <= low + 0.15)] for low in (0.30, 0.55)]
    levels, change = [part.mean() for part in parts], max(np.ptp(part) for part in parts)

    outcar = os.path.join(os.path.dirname(argv[1]), 'OUTCAR')
    fermi, vasp_levels, is_hartree = read_OUTCAR(outcar, chgcar["ngrid"])
    fermi = ask_numbers("Enter the Fermi energy in eV, or the VBM energy for the ionization energy"
                        + (f" (Enter = {fermi} from OUTCAR): " if fermi is not None else ": "), default=fermi)[0]

    if len(profiles) == 3 or is_hartree is False:
        print("WARNING! This potential has the exchange-correlation part (LVTOT = .TRUE.), which goes to zero\n"
              "         slowly outside the slab. Use LVHAR = .TRUE. for the work function.")
    # A straight slope through the vacuum changes by 0.6 times the difference of the two levels
    difference = abs(levels[0] - levels[1])
    if change > 0.02 or (difference > 0.01 and change > 0.3 * difference):
        print(f"WARNING! The potential is not flat in the vacuum (it changes by {change:.3f} eV on one side).\n"
              "         Use LDIPOL = .TRUE. and IDIPOL (3 for a slab normal to C), or more vacuum.")
    sides = ("upper side", "lower side")
    if difference <= 0.01:
        sides, levels = ("both sides",), [np.mean(levels)]
    lines = [f"Reference energy (Fermi or VBM) : {fermi:10.4f} eV"]
    for side, level in zip(sides, levels):
        lines += [f"Vacuum level, {side}        : {level:10.4f} eV", f"Work function, {side}       : {level - fermi:10.4f} eV"]
    if vasp_levels:
        lines.append(f"Vacuum levels written by VASP   : {vasp_levels[0]:10.4f} eV (upper), {vasp_levels[1]:.4f} eV (lower)")
    print("\n" + "\n".join(lines))
    return write_table("WORK_FUNCTION.dat", "\n".join(" " + line for line in lines)
                       + "\nPosition(Angstrom) Planar-Averaged-Potential(eV) Potential-Reference(eV)",
                       heights, profile, profile - fermi)


def main():
    """Read the file, ask for a task and run it."""
    if '-h' in argv or '--help' in argv or len(argv) != 2:
        usage()

    chgcar = read_CHGCAR(argv[1])
    ispin = len(chgcar["grids"])
    print(f"Read {argv[1]}: grid {chgcar['ngrid']}, {chgcar['total_atoms']} atoms, ISPIN = {ispin}")

    if chgcar["is_potential"]:
        print("""
Choices of potential analysis:
 1) Slice of Potential
 5) Linear-Average Potential
 6) Planar-Average Potential
 7) Macroscopic-Average Potential
 8) Potential Along a Specified Path
11) Work Function""")
        tasks = {'1': slice_density, '5': average_linear, '6': average_planar, '7': average_macroscopic,
                 '8': profile_line, '11': compute_work_function}
    else:
        print("""
Choices of charge-density analysis:
 1) Slice of Charge Density
 2) Charge Density
 3) Spin Density
 4) Spin-Up & Spin-Down Density
 5) Linear-Average Charge Density
 6) Planar-Average Charge Density
 7) Macroscopic-Average Charge Density
 8) Charge Density Along a Specified Path
 9) Build Supercell of Charge Density
10) STM Simulation""")
        tasks = {'1': slice_density, '2': write_total, '3': write_spin, '4': write_spin_channels, '5': average_linear,
                 '6': average_planar, '7': average_macroscopic, '8': profile_line, '9': build_supercell, '10': simulate_STM}
    while (task := input("Enter Choice: ").strip()) not in tasks:
        print("ERROR! Choose again.")
    if task in ('3', '4') and ispin != 2:
        print(f"ERROR! Task {task} ({'Spin Density' if task == '3' else 'Spin-Up & Spin-Down Density'}) requires a "
              "spin-polarized CHGCAR (ISPIN = 2); this file has no magnetization block.")
        exit(1)
    print(f"Wrote {tasks[task](chgcar)}")


if __name__ == '__main__':
    main()
