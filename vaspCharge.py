#!/usr/bin/env python

from sys import argv, exit
import os
import re
import readline
import numpy as np


def usage():
    """Print usage information and exit."""
    print("""
Usage: vaspCharge.py <CHGCAR>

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

Non-collinear CHGCAR files are not supported, but will be supported in a future version.

This script was developed by Thanasee Thanasarnsurapong.
""")
    exit(0)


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
    """Return the header of a CHGCAR, CHG or PARCHG as read_POSCAR does, plus its density grids.

    grids holds the total density, and the magnetization if ISPIN = 2, as written by VASP
    (density x cell volume); density is the total density in e/Å^3.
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
        print("ERROR! This CHGCAR appears to carry more than 2 density "
              "blocks (mx/my/mz), suggesting a non-collinear "
              "(LSORBIT/LNONCOLLINEAR) calculation, which is not "
              "currently supported.")
        exit(1)

    grids = []
    for block in blocks:
        # PAW occupancies follow the grid in a CHGCAR; without them, only magnetic moments can follow
        values = block.split('augmentation')[0].split()
        if not 0 <= len(values) - n_values <= 3 * chgcar["total_atoms"]:
            print(f"ERROR! Grid block declared {n_values} values "
                  f"(NGXF*NGYF*NGZF = {ngrid}) but {len(values)} were read.")
            exit(1)
        try:
            grids.append(np.array(values[:n_values], dtype=float).reshape(ngrid, order='F'))
        except ValueError as err:
            print(f"ERROR!\n{filepath} cannot be read ({err}).")
            exit(1)
    return {**chgcar, "ngrid": ngrid, "grids": grids,
            "density": grids[0] / np.abs(np.linalg.det(chgcar["lattice_matrix"]))}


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


def ask_numbers(prompt, error="ERROR! Invalid entry, enter a number.", kind=float, count=1, low=-1e300, high=1e300):
    """Ask until the input holds `count` numbers from low to high; return them as an array."""
    while True:
        try:
            values = [kind(x) for x in input(prompt).split()]
            if len(values) == count and all(low <= x <= high for x in values):
                return np.array(values)
        except ValueError:
            pass
        print(error)


def write_map(filenames, chgcar, axis, values):
    """Write the X and Y coordinates (Å) of the plane normal to an axis, and the values, for plotGrid.py.

    X is along the first in-plane lattice vector and Y perpendicular to it.
    Rows follow the second in-plane vector and columns the first, as in VASPKIT.
    """
    vector1, vector2 = np.delete(chgcar["lattice_matrix"], axis, axis=0)
    n1, n2 = values.shape
    length = np.linalg.norm(vector1)
    along1, along2 = np.meshgrid(np.arange(n1) / n1, np.arange(n2) / n2)
    X = along1 * length + along2 * (vector1 @ vector2) / length
    Y = along2 * np.linalg.norm(np.cross(vector1, vector2)) / length
    for filename, array in zip(filenames, (X, Y, values.T)):
        # %.8e keeps small densities (vacuum, PARCHG)
        np.savetxt(filename, array, fmt='%.8e')
    return ", ".join(filenames)


def write_table(filename, header, *columns):
    """Write a position column and the densities, in scientific format to keep small ones (vacuum, PARCHG)."""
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
    """1) Density of a plane normal to an axis."""
    axis = ask_axis("Enter the lattice axis normal to the slice plane (A/B/C): ")
    fraction = ask_numbers("Enter the fractional coordinate along that axis (0-1): ")[0]
    return write_map(("SLICE_X.grd", "SLICE_Y.grd", "CHGSLICE.grd"), chgcar, axis,
                     interpolate_plane(chgcar["density"], axis, fraction))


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
    """5) Density averaged along an axis, as a 2D map."""
    axis = ask_axis("Enter the lattice axis to average over (A/B/C): ")
    return write_map(("LAVG_X.grd", "LAVG_Y.grd", "CHGLAVG.grd"), chgcar, axis,
                     chgcar["density"].mean(axis=axis)) + " -- ready for plotGrid.py"


def ask_profile(chgcar):
    """Ask for an axis; return the heights of its grid planes (Å) and their average densities."""
    axis = ask_axis("Enter the lattice axis to profile along (A/B/C): ")
    profile = np.moveaxis(chgcar["density"], axis, 0).mean(axis=(1, 2))
    return np.arange(len(profile)) / len(profile) * get_height(chgcar["lattice_matrix"], axis), profile


def average_planar(chgcar):
    """6) Density averaged over the planes normal to an axis."""
    return write_table("PLANAR_AVERAGE.dat", "Position(Angstrom) Planar-Averaged-Density(e/A^3)", *ask_profile(chgcar))


def average_macroscopic(chgcar):
    """7) Planar average, smoothed with a periodic moving window."""
    heights, profile = ask_profile(chgcar)
    window = ask_numbers("Enter the macroscopic-averaging window length in Angstrom (e.g. one interplanar spacing): ",
                         "ERROR! Invalid entry, enter a positive number.", low=np.nextafter(0, 1))[0]
    n = len(profile)
    steps = min(max(round(window / heights[1]), 1), n)
    # An even window ends on grid points, which count half
    half = steps // 2
    weights = np.ones(2 * half + 1)
    if steps % 2 == 0:
        weights[[0, -1]] = 0.5
    smooth = np.convolve(np.pad(profile, half, mode='wrap'), weights / steps, mode='valid')
    return write_table("MACROSCOPIC_AVERAGE.dat",
                       "Position(Angstrom) Planar-Average(e/A^3) Macroscopic-Average(e/A^3)", heights, profile, smooth)


def profile_line(chgcar):
    """8) Density along a line between two points, interpolated from the 8 grid points around each position."""
    error = "ERROR! Invalid entry, enter three numbers separated by spaces (fractional a b c coordinates)."
    start = ask_numbers("Enter the starting point (fractional a b c): ", error, count=3)
    end = ask_numbers("Enter the ending point (fractional a b c): ", error, count=3)
    n_points = ask_numbers("Enter the number of sampling points along the path: ",
                           "ERROR! Invalid entry, enter an integer of at least 2.", kind=int, low=2)[0]
    steps = np.linspace(0, 1, n_points)[:, np.newaxis]
    position = ((1 - steps) * start + steps * end) % 1.0 * chgcar["ngrid"]
    corner = np.floor(position).astype(int)
    density = 0
    for shift in np.ndindex(2, 2, 2):
        weight = np.where(shift, position - corner, 1 - position + corner).prod(axis=1)
        density = density + weight * chgcar["density"][tuple(((corner + shift) % chgcar["ngrid"]).T)]
    distance = np.linspace(0, np.linalg.norm((end - start) @ chgcar["lattice_matrix"]), n_points)
    return write_table("CHG_LINE.dat", "Distance(Angstrom) Density(e/A^3)", distance, density)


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
    density = chgcar["density"]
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


def main():
    """Read the file, ask for a task and run it."""
    if '-h' in argv or '--help' in argv or len(argv) != 2:
        usage()

    chgcar = read_CHGCAR(argv[1])
    ispin = len(chgcar["grids"])
    print(f"Read {argv[1]}: grid {chgcar['ngrid']}, {chgcar['total_atoms']} atoms, ISPIN = {ispin}")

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
