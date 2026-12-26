#!/usr/bin/env python

from sys import argv, exit
import os
import re
import readline
import numpy as np


def usage():
    """Print usage information and exit."""
    print("""
Usage: analyzeNEB.py [nj]

Analyze VASP NEB outputs and generate summary files.

Arguments:
    nj   (optional)  Number of spline interpolation sub-steps per interval (default: 20)

Outputs:
    neb.dat        Cumulative distance, energy, tangent force per image
    nebss.dat      SSNEB-normalised neb.dat (SSNEB mode only)
    spline.dat     Dense cubic spline along the MEP
    spliness.dat   Dense cubic spline, SSNEB-normalised (SSNEB mode only)
    exts.dat       Extrema (transition states / minima) along the MEP
    extsss.dat     Extrema, SSNEB-normalised (SSNEB mode only)
    nebef.dat      Image-by-image force and energy table
    movie          Concatenated POSCAR-format movie (from CONTCARs)
    movie.xyz      Concatenated XYZ movie
    <img>/fe.dat   Per-image force/energy convergence history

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


def write_POSCAR(filepath, poscar, direct=True):
    """Write a VASP5 POSCAR with an atom label (e.g. Mo01) after each position."""
    digits = len(str(max(poscar["atom_counts"]))) + 1
    labels = [f"{e}{i:0{digits}d}" for e, n in zip(poscar["elements"], poscar["atom_counts"])
              for i in range(1, n + 1)]
    positions = poscar["positions_direct"] if direct else poscar["positions_cartesian"]

    with open(filepath, 'w') as o:
        o.write("Generated by analyzeNEB.py\n")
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


def read_OUTCAR(filepath, total_atoms):
    """Read what the tables need from an OUTCAR of VASP with the VTST code.

    Every value is the last one in the file, except the energies (sigma->0, eV) and the
    maximum forces (eV/Å), which are given for every ionic step. Missing values are None.
    """
    with open(filepath, 'r') as f:
        text = f.read()

    def last(pattern, column=-1):
        found = re.findall(pattern + '.*', text)
        try:
            return float(found[-1].split()[column])
        except (IndexError, ValueError):
            return None

    energies = re.findall(r'energy  without entropy.*energy\(sigma->0\) =\s*(-?\d+\.\d+)', text)
    if not energies:
        print(f"ERROR! Could not parse energy from {filepath}")
        exit(1)

    # Forces on the atoms: columns 4-6 of the last table
    try:
        rows = text.split('TOTAL-FORCE (eV/Angst)')[1:][-1].splitlines()[2:total_atoms + 2]
        forces = np.array([row.split()[3:6] for row in rows], dtype=float).reshape(total_atoms, 3)
    except (IndexError, ValueError):
        forces = None

    is_ssneb = re.findall('LNEBCELL.*', text)[-1:]
    prefix = 'NEBCELL: ' if is_ssneb and is_ssneb[0].split()[-1].upper() == 'T' else 'NEB: '
    return {"energies":      [float(energy) for energy in energies],
            "max_forces":    [float(x) for x in re.findall(r'FORCES: max atom, RMS\s*(-?\d+\.\d+)', text)],
            "forces":        forces,
            "is_ssneb":      prefix == 'NEBCELL: ',
            "projection":    last(prefix + 'projections'),
            "distance_prev": last(prefix + 'distance', -3),
            "distance_next": last(prefix + 'distance', -2),
            "stress":        last('Stress total and') or 0.0,
            "volume":        last('volume of cell') or 0.0,
            "magmom":        last('number of electron') or 0.0}


def read_images(directories):
    """Return the structure (CONTCAR, or POSCAR if there is none) and OUTCAR data of each image."""
    images = []
    for directory in directories:
        outcar = os.path.join(directory, 'OUTCAR')
        if not os.path.isfile(outcar):
            print(f"ERROR! No OUTCAR in {directory}")
            exit(1)
        contcar = os.path.join(directory, 'CONTCAR')
        # VASP makes an empty CONTCAR when a run starts
        has_contcar = os.path.isfile(contcar) and os.path.getsize(contcar) > 0
        poscar = read_POSCAR(contcar if has_contcar else os.path.join(directory, 'POSCAR'))
        if images and poscar["species"] != images[0]["species"]:
            print(f"ERROR! The atoms in {directory} are not the same as in {directories[0]}.")
            exit(1)
        images.append({**poscar, **read_OUTCAR(outcar, poscar["total_atoms"]), "directory": directory})
        images[-1]["energy"] = images[-1]["energies"][-1]
        images[-1]["relative"] = images[-1]["energy"] - images[0]["energy"]
        images[-1]["max_force"] = images[-1]["max_forces"][-1] if images[-1]["max_forces"] else 0.0
    return images


def compute_barrier(images, is_ssneb):
    """Write neb.dat (and nebss.dat): distance along the path (Å), energy and tangent force.

    The tangent force is the VTST projection. For the two end images of a normal NEB it is
    the DFT force along the path, so that dE/dR = -F holds there too.
    """
    total_atoms, last = images[0]["total_atoms"], len(images) - 1
    # Vectors from each image to the next one, with periodic boundaries
    steps = [second["positions_direct"] - first["positions_direct"] for first, second in zip(images, images[1:])]
    steps = [(step - np.round(step)) @ image["lattice_matrix"] for step, image in zip(steps, images[1:])]
    if is_ssneb:
        # The distance also includes the change of the cell; the last one is read from the image before
        distances = [image["distance_prev"] for image in images[1:-1]] + [images[-2]["distance_next"]]
        if None in distances:
            directory = images[min(distances.index(None) + 1, last - 1)]["directory"]
            print(f"ERROR! No readable 'NEBCELL: distance' line in {os.path.join(directory, 'OUTCAR')} "
                  "(SSNEB run not finished or OUTCAR cut off).")
            exit(1)
    else:
        distances = [np.linalg.norm(step) for step in steps]

    rows = []
    for i, (image, distance) in enumerate(zip(images, np.cumsum([0.0] + distances))):
        force = image["projection"]
        if i in (0, last) and not is_ssneb:
            tangent = steps[0] if i == 0 else steps[-1]
            length = np.linalg.norm(tangent)
            force = image["forces"] if image["forces"] is None else np.sum(image["forces"] * tangent) / max(length, 1e-10)
        if force is None:
            force = 0.0
            if i not in (0, last) or not is_ssneb:
                print(f"WARNING! No tangent force in {os.path.join(image['directory'], 'OUTCAR')} (VASP without VTST, "
                      "or the file is cut off).\n         It is set to 0, so the spline and the extrema are not reliable.")
        rows.append((i, distance, image["relative"], force, int(image["directory"])))

    with open("neb.dat", 'w') as o:
        for i, distance, energy, force, directory in rows:
            o.write(f"{i:3d} {distance:12.6f} {energy:12.6f} {force:12.6f} {directory:3d}\n")
    if is_ssneb:
        root = np.sqrt(total_atoms)
        with open("nebss.dat", 'w') as o:
            for i, distance, energy, force, directory in rows:
                o.write(f"{i:3d} {distance / root:12.6f} {energy / total_atoms:12.6f} {force / root:12.6f} {directory:3d}\n")


def compute_spline(input_file, spline_file, extrema_file, label, nj):
    """Write the cubic spline through the energies and forces, and its extrema.

    On each interval E(f) = d*f^3 + c*f^2 + b*f + a, with f from 0 to 1.
    """
    _, R, E, F, _ = np.loadtxt(input_file, unpack=True)
    dR, dE = np.diff(R), np.diff(E)
    F1, F2 = F[:-1] * dR, F[1:] * dR
    coefficients = np.column_stack([-2 * dE - (F1 + F2), 3 * dE + F1 + (F1 + F2), -F1, E[:-1]])

    extrema = {}
    with open(spline_file, 'w') as o:
        for i, (d, c, b, a) in enumerate(coefficients):
            o.write(f"{i}\t{R[i]:.8f}\t{E[i]:.8f}\t{F[i]:.8f}\n")
            for f in np.arange(1, nj) / nj:
                o.write(f"{i + f:.4f}\t{R[i] + f * dR[i]:.8f}\t{d * f**3 + c * f**2 + b * f + a:.8f}\t"
                        f"{-(3 * d * f**2 + 2 * c * f + b) / dR[i]:.8f}\n")

            # Roots of dE/df = 3*d*f^2 + 2*c*f + b, in the form that stays exact when d is almost 0
            discriminant = c**2 - 3 * b * d
            if discriminant < 0:
                continue
            q = -(c + np.copysign(np.sqrt(discriminant), c))
            for top, bottom in ((q, 3 * d), (b, q)):
                if bottom != 0 and 0 <= top / bottom <= 1:
                    f = top / bottom
                    extrema[i + f] = d * f**3 + c * f**2 + b * f + a
        o.write(f"{len(R) - 1}\t{R[-1]:.8f}\t{E[-1]:.8f}\t{F[-1]:.8f}\n")

    with open(extrema_file, 'w') as o:
        for k, (position, energy) in enumerate(sorted(extrema.items()), start=1):
            o.write(f"{label} {k} found at image {position:9.6f} with energy: {energy:9.6f}\n")


def write_table(filepath, rows, header=None):
    """Print the rows and write them to a file; the header is only printed."""
    if header:
        print(header)
    print("\n".join(rows))
    with open(filepath, 'w') as o:
        o.write("\n".join(rows) + "\n")


def make_movie(images):
    """Write all structures to movie (POSCAR format) and movie.xyz."""
    blocks = []
    with open("movie.xyz", 'w') as o:
        for image in images:
            write_POSCAR("movie", image)
            with open("movie", 'r') as f:
                blocks.append(f.read())
            o.write(f"{image['total_atoms']}\nF: {image['max_force']:.6f}  E: {image['relative']:.6f}\n")
            for element, (x, y, z) in zip(image["species"], image["positions_cartesian"]):
                o.write(f"{element}  {x:12.8f}  {y:12.8f}  {z:12.8f}\n")
    with open("movie", 'w') as o:
        o.write("".join(blocks))
    print("movie and movie.xyz written.")


def report_convergence(images):
    """Write fe.dat (step, maximum force, energy, energy from the first step) of the inner images."""
    for image in images[1:-1]:
        directory, energies = image["directory"], image["energies"]
        print(f"In {directory} ...")
        n = min(len(energies), len(image["max_forces"]))
        if n == 0:
            print(f"  WARNING! no data in {os.path.join(directory, 'OUTCAR')}")
            continue
        with open(os.path.join(directory, "fe.dat"), 'w') as o:
            for step, (force, energy) in enumerate(zip(image["max_forces"], energies)):
                o.write(f"{step:5d} {force:20.8f} {energy:20.6f} {energy - energies[0]:20.6g}\n")
        print(f"  {n} steps written to {directory}/fe.dat")


def main():
    """Read the image folders and write the barrier, spline, tables and movies."""
    if '-h' in argv or '--help' in argv or len(argv) > 2:
        usage()

    nj = 20
    if len(argv) == 2:
        if not argv[1].isdecimal() or int(argv[1]) < 1:
            print("ERROR! nj must be a positive integer.")
            exit(1)
        nj = int(argv[1])

    directories = sorted(d for d in os.listdir('.') if os.path.isdir(d) and re.fullmatch('[0-9]{2}', d))
    if len(directories) < 2:
        print("ERROR! At least two NEB image directories (00, 01, ...) are needed; "
              f"found {len(directories)}.")
        exit(1)
    print(f"\nImage directories: {' '.join(directories)}\n")

    images = read_images(directories)
    is_ssneb = images[1]["is_ssneb"]
    if is_ssneb:
        print("SSNEB mode detected (LNEBCELL = T)\n")

    print("Do compute_barrier ; compute_spline")
    compute_barrier(images, is_ssneb)
    compute_spline("neb.dat", "spline.dat", "exts.dat", "Extremum", nj)
    if is_ssneb:
        compute_spline("nebss.dat", "spliness.dat", "extsss.dat", "Extrema", nj)

    print("Do report_ef")
    write_table("nebef.dat", [f"{i:4d} {image['max_force']:16.6f} {image['energy']:16.6f} {image['relative']:16.6f}"
                              for i, image in enumerate(images)])
    if is_ssneb:
        print("Do report_efs")
        write_table("nebefs.dat", [f"{i:4d} {image['max_force']:12.8f} {image['stress']:12.8f} {image['volume']:6.2f} "
                                   f"{image['magmom']:11.8f} {image['relative']:12.8f}" for i, image in enumerate(images)],
                    f" {'Image':>4}  {'Force':>12}  {'Stress':>12}  {'Volume':>6}  {'Magnet':>11}  {'Rel Energy':>12}")

    print("Do make_movie")
    make_movie(images)
    print("Do report_convergence")
    report_convergence(images)

    print("\nForces and Energy:")
    for filepath in ("nebef.dat", "exts.dat"):
        with open(filepath, 'r') as f:
            print(f.read())


if __name__ == '__main__':
    main()
