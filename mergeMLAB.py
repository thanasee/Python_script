#!/usr/bin/env python

from sys import argv, exit
import os
import re


def usage():
    """Print usage information and exit."""
    print("""
Usage: mergeMLAB.py <input1> <input2> [input3 ...] <output>

This script merges ML_AB-format data files into one file.
It combines the header information, unifies basis sets for each atom type,
and rewrites configuration numbering in the merged output.

This script was developed by Thanasee Thanasarnsurapong.
""")
    exit(0 if '-h' in argv or '--help' in argv else 1)


def read_sections(text):
    """Return the sections of a part of ML_AB as {title: data}.

    A title is followed by a line of dashes, and the data end at a line of '=' or '*'.
    """
    parts = re.split(r'\n *-{20,} *\n', text)
    return {title.split('\n')[-1].strip(): re.split(r'\n *[=*]{20,}', data)[0] for title, data in zip(parts, parts[1:])}


def read_configuration(text, path, number):
    """Return one configuration: {title: data lines} and the atoms as (element, count) pairs."""
    sections = {title: [line.rstrip() for line in data.rstrip().splitlines()]
                for title, data in read_sections(text).items()}
    try:
        atoms = [(element, int(count)) for element, count, *_ in map(str.split, sections["Atom types and atom numbers"])]
        n_atoms = sum(count for _, count in atoms)
        for title, n_lines in (("Primitive lattice vectors (ang.)", 3), ("Atomic positions (ang.)", n_atoms),
                               ("Total energy (eV)", 1), ("Forces (eV ang.^-1)", n_atoms),
                               ("XX YY ZZ", 1), ("XY YZ ZX", 1)):
            if len(sections[title]) != n_lines or any("*" in line for line in sections[title]):
                raise ValueError
    except (KeyError, ValueError):
        print(f"ERROR! Cannot read configuration {number} of {path} (file cut off, or numbers printed as ****).")
        exit(1)
    return {**sections, "atoms": atoms}


def read_mlab(path):
    """Read the header and all configurations of ML_AB."""
    if not os.path.exists(path):
        print(f"ERROR!\nFile: {path} does not exist.")
        exit(1)
    with open(path, 'r', errors='replace') as f:
        header, *configurations = f.read().split("Configuration num.")
    if not configurations:
        print(f"ERROR! No configuration blocks found in {path}.")
        exit(1)

    sections = read_sections(header)
    try:
        elements = sections["The atom types in the data file"].split()
        energies, masses = ([float(x) for x in sections[title].split()]
                            for title in ("Reference atomic energy (eV)", "Atomic mass"))
        if not len(elements) == len(energies) == len(masses):
            raise ValueError
    except (KeyError, ValueError):
        print(f"ERROR! The atom types, reference energies or masses in the header of {path} cannot be read.")
        exit(1)
    return {
        "version": header.partition("\n")[0].strip(),
        "Reference energy": dict(zip(elements, energies)),
        "Atomic mass": dict(zip(elements, masses)),
        # Each line of a basis set is a configuration number and an atom number
        "basis": {element: [(int(i), int(j)) for i, j in re.findall(r'^ *(\d+) +(\d+)', sections.get(
            f"Basis set for {element}", ""), re.MULTILINE)] for element in elements},
        "configurations": [read_configuration(text, path, number) for number, text in enumerate(configurations, start=1)],
    }


def format_sections(sections):
    """Format (separator, title, data) sections of ML_AB; the separator line is above the title."""
    return "".join(f"{mark * 50}\n     {title}\n{'-' * 50}\n{data}\n" for mark, title, data in sections)


def format_list(values, indent, gap):
    """Format the values with three on a line."""
    return "\n".join(" " * indent + (" " * gap).join(values[i:i + 3]) for i in range(0, len(values), 3))


def format_header(version, energies, masses, basis, species):
    """Format the header of ML_AB; species has the element of every atom of every configuration."""
    return f" {version}\n" + format_sections([
        ("*", "The number of configurations", f"        {len(species)}"),
        ("*", "The maximum number of atom type", f"       {len(basis)}"),
        ("*", "The atom types in the data file", format_list([f"{element:<2}" for element in basis], 5, 1)),
        ("*", "The maximum number of atoms per system", f"            {max(map(len, species))}"),
        ("*", "The maximum number of atoms per atom type",
         f"            {max(names.count(element) for names in species for element in set(names))}"),
        ("*", "Reference atomic energy (eV)", format_list([f"{energies[element]:.16f}" for element in basis], 3, 2)),
        ("*", "Atomic mass", format_list([f"{masses[element]:.16f}" for element in basis], 3, 2)),
        ("*", "The numbers of basis sets per atom type", format_list([str(len(rows)) for rows in basis.values()], 7, 3)),
        *[("*", f"Basis set for {element}", "\n".join(f"{i:>11d}{j:>7d}" for i, j in rows))
          for element, rows in basis.items()]])


def format_configuration(config, number):
    """Format one configuration of ML_AB; the numbers are copied as text."""
    atoms = config["atoms"]
    ctifor = [("=", "CTIFOR", f"   {config['CTIFOR'][0].strip()}")] if config.get("CTIFOR") else []
    lattice, positions, forces = ("\n".join(config[title]) for title in (
        "Primitive lattice vectors (ang.)", "Atomic positions (ang.)", "Forces (eV ang.^-1)"))
    normal, shear = (config[title][0].strip() for title in ("XX YY ZZ", "XY YZ ZX"))
    return f"{'*' * 50}\n     Configuration num.    {number}\n" + format_sections([
        ("=", "System name", f"     {''.join(config.get('System name', '')).strip()}"),
        ("=", "The number of atom types", f"       {len(atoms)}"),
        ("=", "The number of atoms", f"         {sum(count for _, count in atoms)}"),
        ("*", "Atom types and atom numbers", "\n".join(f"     {element:<2}{count:>7d}" for element, count in atoms)),
        *ctifor,
        ("=", "Primitive lattice vectors (ang.)", lattice),
        ("=", "Atomic positions (ang.)", positions),
        ("=", "Total energy (eV)", f"  {config['Total energy (eV)'][0].strip()}"),
        ("=", "Forces (eV ang.^-1)", forces),
        ("=", "Stress (kbar)", f"     XX YY ZZ\n{'-' * 50}\n {normal}\n{'-' * 50}\n     XY YZ ZX\n{'-' * 50}\n {shear}")])


def main():
    """Merge the headers, basis sets and configurations of all input files."""
    if '-h' in argv or '--help' in argv or len(argv) < 4:
        usage()

    if os.path.exists(argv[-1]):
        print(f"ERROR! Output file {argv[-1]} already exists; rename or remove it first "
              "(the last name is always the output).")
        exit(1)
    files = [read_mlab(path) for path in argv[1:-1]]
    version = files[0]["version"]
    if any(file["version"] != version for file in files):
        print("WARNING! Input versions are different. The first file version will be used.")

    basis = {element: [] for file in files for element in file["basis"]}
    merged = {"Reference energy": {}, "Atomic mass": {}}
    for element in basis:
        for file in files:
            for name, values in merged.items():
                if element in file[name] and values.setdefault(element, file[name][element]) != file[name][element]:
                    print(f"WARNING! {name} mismatch for '{element}'. First-file value will be used.")

    configs = []
    for file in files:
        for element, rows in file["basis"].items():
            basis[element] += [(i + len(configs), j) for i, j in rows]
        configs += file["configurations"]

    # VASP needs CTIFOR in all configurations or in none
    if len({bool(config.get("CTIFOR")) for config in configs}) == 2:
        print("WARNING! CTIFOR is missing in some configurations. CTIFOR is omitted from all configurations.")
        for config in configs:
            config["CTIFOR"] = []

    species = [[element for element, count in config["atoms"] for _ in range(count)] for config in configs]
    if not all(0 < i <= len(species) and 0 < j <= len(species[i - 1]) and species[i - 1][j - 1] == element
               for element, rows in basis.items() for i, j in rows):
        print("WARNING! Basis sets do not match the merged configurations. Use ML_MODE = select.")

    with open(argv[-1], 'w') as o:
        o.write(format_header(version, merged["Reference energy"], merged["Atomic mass"], basis, species))
        o.writelines(format_configuration(config, number) for number, config in enumerate(configs, start=1))
    print(f"\nMerged {len(files)} files into {argv[-1]}")
    print(f"Total configurations: {len(configs)}")
    print(f"Atom types in merged file: {' '.join(basis)}\n")


if __name__ == "__main__":
    main()
