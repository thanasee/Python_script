#!/usr/bin/env python

from sys import argv, exit
from itertools import islice, takewhile
import os
import re
import readline
import numpy as np
import xml.etree.ElementTree as ET


def usage():
    """Print usage and exit."""
    print("""
Usage: xml2mlab.py <vasprun1.xml> [vasprun2.xml ...]

Converts AIMD vasprun.xml trajectories to VASP ML_AB training data format.
Multiple files are concatenated into a single ML_AB output file.

This script was developed by Thanasee Thanasarnsurapong.
""")
    exit(0 if '-h' in argv or '--help' in argv else 1)


def scan_vasprun(xml_path):
    """Read the atom types, the SYSTEM tag and the number of complete ionic steps of vasprun.xml.

    The file is read line by line, so files of several GB need little memory.
    """
    steps, complete = 0, False
    with open(xml_path, encoding="ISO-8859-1") as f:
        header = "".join(takewhile(lambda line: "</atominfo>" not in line, f))
        for line in f:
            steps += "</calculation>" in line
            complete |= "</modeling>" in line
    atominfo = header.partition("<atominfo>")[2]
    try:
        rows = ET.fromstring(f"<atominfo>{atominfo}</atominfo>").findall('array[@name="atomtypes"]/set/rc')
    except ET.ParseError:
        rows = []
    if not rows:
        print(f"ERROR!\nFile: {xml_path} has no complete atominfo/atomtypes block.")
        exit(1)
    if not complete:
        print(f"WARNING! {xml_path} is incomplete (job still running or stopped?). Using its {steps} complete ionic steps.")

    types = [[c.text.strip() for c in row.findall('c')] for row in rows]
    species = [element for count, element, *_ in types for _ in range(int(count))]
    elements = list(dict.fromkeys(species))
    system = re.search(r'name="SYSTEM">([^<]*)<', header)
    return {
        "path": xml_path,
        "steps": steps,
        "system": system[1].strip()[:40] if system else "",
        "counts": {element: species.count(element) for element in elements},
        "masses": {element: float(mass) for _, element, mass, *_ in types},
        # Atoms of one element are written together, also for a POSCAR such as S Mo S
        "order": [i for element in elements for i, name in enumerate(species) if name == element],
    }


def merge_elements(files):
    """Return {element: mass} of all files; the first file that has the element gives the mass."""
    elements = list(dict.fromkeys(element for file in files for element in file["masses"]))
    if any(len(file["masses"]) != len(elements) for file in files):
        print("WARNING! Element mismatch across files")
        for file in files:
            print(f"  {file['path']}   ->  {'  '.join(file['masses'])}")
        print(f"  Global atom types (union, first-seen order): {'  '.join(elements)}")
        print("Continuing...")
    masses = {}
    for file in files:
        for element, mass in file["masses"].items():
            if abs(masses.setdefault(element, mass) - mass) > 1e-6:
                print(f"WARNING! Mass of {element} in {file['path']} ({mass}) differs from {masses[element]}; "
                      f"using {masses[element]}.")
    return masses


def ask_integer(prompt, default, message):
    """Ask for an integer that is not smaller than the default; Enter gives the default."""
    while True:
        answer = input(prompt).strip() or str(default)
        if answer.isdecimal() and int(answer) >= default:
            return int(answer)
        print(f"  ERROR! {message}")


def ask_steps(files):
    """Ask for the steps to skip and the stride, show the selection and ask for confirmation."""
    print(f"\nFound {len(files)} vasprun.xml file{'s' if len(files) > 1 else ''}:")
    for i, file in enumerate(files, start=1):
        print(f"  [{i}] {file['path']}   ->  {file['steps']} ionic steps")

    total = 0
    while total == 0:
        print("\n--- Step selection ---")
        skip = ask_integer("Skip first N steps (equilibration)? [default 0]: ", 0, "Enter a non-negative integer.")
        stride = ask_integer("Use every Nth step (stride)?        [default 1]: ", 1, "Enter a positive integer.")
        print("\n--- Summary ---")
        for i, file in enumerate(files, start=1):
            selected = len(range(skip, file["steps"], stride))
            print(f"  [{i}] {file['path']}   ->  {selected} configs selected   "
                  f"(steps {skip}–{file['steps'] - 1}, stride {stride})")
            total += selected
        print(f"  Total: {total} configurations -> ML_AB")
        if total == 0:
            print("ERROR! No configurations selected (skip must be smaller than the number "
                  "of ionic steps in at least one file). Try again.")

    while True:
        answer = input("\nProceed? [y/n]: ").strip().lower()
        if answer == 'y':
            return skip, stride, total
        if answer == 'n':
            print("Aborted.")
            exit(1)


def iter_calculations(xml_path):
    """Give the text of every complete <calculation> block (ionic step), one at a time."""
    block = []
    with open(xml_path, encoding="ISO-8859-1") as f:
        for line in f:
            if "<calculation>" in line:
                block = []
            block.append(line)
            if "</calculation>" in line:
                yield "".join(block)


def format_sections(sections):
    """Format (separator, title, data) sections of ML_AB; the separator line is above the title."""
    return "".join(f"{mark * 50}\n     {title}\n{'-' * 50}\n{data}\n" for mark, title, data in sections)


def format_values(values, fmt):
    """Format the values with three on a line."""
    return "\n".join("".join(f"  {value:{fmt}}" for value in values[i:i + 3]) for i in range(0, len(values), 3))


def format_header(files, masses, n_configurations):
    """Format the header of ML_AB, with zero reference energies and dummy basis sets (for ML_MODE = select)."""
    elements = list(masses)
    names = "\n".join("     " + "  ".join(f"{element:<2}" for element in elements[i:i + 3])
                      for i in range(0, len(elements), 3))
    return " 1.0 Version\n" + format_sections([
        ("*", "The number of configurations", f"{n_configurations:>8}"),
        ("*", "The maximum number of atom type", f"{len(elements):>7}"),
        ("*", "The atom types in the data file", names),
        ("*", "The maximum number of atoms per system", f"{max(len(file['order']) for file in files):>14}"),
        ("*", "The maximum number of atoms per atom type", f"{max(max(file['counts'].values()) for file in files):>14}"),
        ("*", "Reference atomic energy (eV)", format_values([0.0] * len(elements), ">22.13f")),
        ("*", "Atomic mass", format_values(list(masses.values()), ">22.13f")),
        ("*", "The numbers of basis sets per atom type", format_values([1] * len(elements), ">4")),
        *[("*", f"Basis set for {element}", "          1      1") for element in elements]])


def format_configuration(text, file, number):
    """Format one ionic step as a configuration of ML_AB.

    The energy is the free energy TOTEN, and the stress has the sign of VASP, as in VASP's own ML_AB.
    """
    calculation = ET.fromstring(text)

    def read_array(path, n_rows):
        rows = [v.text.split() for v in calculation.findall(f"{path}/v")]
        return np.array(rows, dtype=float).reshape(n_rows, 3)

    order, counts = file["order"], file["counts"]
    lattice = read_array('structure/crystal/varray[@name="basis"]', 3)
    positions = read_array('structure/varray[@name="positions"]', len(order))[order] @ lattice
    forces = read_array('varray[@name="forces"]', len(order))[order]
    (xx, xy, _), (_, yy, yz), (zx, _, zz) = read_array('varray[@name="stress"]', 3).tolist()
    energy = float(calculation.findtext('energy/i[@name="e_fr_energy"]', default="missing"))

    row = "  %22.16f" * 3
    lattice, positions, forces = ("\n".join(row % tuple(x) for x in array.tolist())
                                  for array in (lattice, positions, forces))
    return f"{'*' * 50}\n     Configuration num.    {number:>6}\n" + format_sections([
        ("=", "System name", f"     {file['system']}"),
        ("=", "The number of atom types", f"{len(counts):>7}"),
        ("=", "The number of atoms", f"{len(order):>9}"),
        ("*", "Atom types and atom numbers", "\n".join(f"     {name:<2}  {count:>5}" for name, count in counts.items())),
        ("=", "Primitive lattice vectors (ang.)", lattice),
        ("=", "Atomic positions (ang.)", positions),
        ("=", "Total energy (eV)", f"  {energy:>22.14f}"),
        ("=", "Forces (eV ang.^-1)", forces),
        ("=", "Stress (kbar)", f"     XX YY ZZ\n{'-' * 50}\n{row % (xx, yy, zz)}\n{'-' * 50}\n"
                               f"     XY YZ ZX\n{'-' * 50}\n{row % (xy, yz, zx)}")])


def main():
    """Convert the selected ionic steps of all vasprun.xml files to one ML_AB."""
    if '-h' in argv or '--help' in argv or len(argv) < 2:
        usage()

    for path in argv[1:]:
        if not os.path.isfile(path):
            print(f"ERROR!\nFile: {path} does not exist.")
            exit(1)
    files = [scan_vasprun(path) for path in argv[1:]]
    masses = merge_elements(files)
    skip, stride, total = ask_steps(files)

    # Write to a temporary file first, so an old ML_AB is not lost if a step cannot be read
    print("Writing ML_AB ...", end=' ', flush=True)
    number = 0
    with open("ML_AB.tmp", 'w') as o:
        o.write(format_header(files, masses, total))
        for file in files:
            for i, text in enumerate(islice(iter_calculations(file["path"]), skip, file["steps"], stride)):
                number += 1
                try:
                    o.write(format_configuration(text, file, number))
                except (ValueError, ET.ParseError):
                    os.remove("ML_AB.tmp")
                    print(f"\nERROR! Ionic step {skip + i * stride} of {file['path']} cannot be read: the energy, forces or "
                          "stress are missing\n(the stress needs ISIF = 2) or printed as ****. ML_AB is not written.")
                    exit(1)
    os.replace("ML_AB.tmp", "ML_AB")
    print("done.")


if __name__ == '__main__':
    main()
