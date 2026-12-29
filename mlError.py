#!/usr/bin/env python

from sys import argv, exit
import os


def usage():
    """Print usage information and exit."""
    print("""
Usage: mlError.py <ML_LOGFILE input>

This script extract the Bayesian error estimation and the Root mean square error from ML_LOGFILE file.
Output files can plot by xmgrace.

This script was developed by Thanasee Thanasarnsurapong.
""")
    exit(0 if '-h' in argv or '--help' in argv else 1)


# Keyword in ML_LOGFILE: title of the output file, and the name and unit of each column
TABLES = {
    "BEEF": ("The Bayesian error estimations", (("bee_energy", "eV atom^-1"), ("bee_max_force", "eV Angst^-1"),
                                                ("bee_ave_force", "eV Angst^-1"), ("threshold", "eV Angst^-1"),
                                                ("bee_max_stress", "kB"), ("bee_ave_stress", "kB"))),
    "ERR":  ("The Root mean square errors", (("rmse_energy", "eV atom^-1"), ("rmse_force", "eV Angst^-1"),
                                             ("rmse_stress", "kB"))),
}


def read_LOGFILE(filepath):
    """Return the rows (step, then the values) of each keyword, and the number of broken lines."""
    if not os.path.exists(filepath):
        print(f"ERROR!\nFile: {filepath} does not exist.")
        exit(1)

    rows, broken = {keyword: [] for keyword in TABLES}, 0
    with open(filepath, 'r') as f:
        for line in f:
            keyword, *words = line.split() or [""]
            if keyword not in TABLES:
                continue
            n = len(TABLES[keyword][1])
            try:
                row = (int(words[0]), *map(float, words[1:n + 1]))
            except (IndexError, ValueError):
                row = ()
            if len(row) == n + 1:
                rows[keyword].append(row)
            else:
                broken += 1
    return rows, broken


def main():
    """Write the BEEF and ERR lines of ML_LOGFILE to BEEF.dat and ERR.dat."""
    if '-h' in argv or '--help' in argv or len(argv) != 2:
        usage()

    rows, broken = read_LOGFILE(argv[1])
    if not any(rows.values()):
        print("ERROR! No BEEF or ERR data found. Is this a valid ML_LOGFILE?")
        exit(1)
    if broken:
        print(f"WARNING! {broken} incomplete line(s) skipped (job still running, or the file is cut off).")

    written = []
    for keyword, (title, columns) in TABLES.items():
        if not rows[keyword]:
            print(f"WARNING! No {keyword} data found. {keyword}.dat is not written.")
            continue
        written.append(f"{keyword}.dat")
        with open(written[-1], 'w') as o:
            o.write(f"# {title}\n")
            o.writelines(f"# {name} ({unit})\n" for name, unit in columns)
            o.write("\n# nstep   " + "".join(f"{name:<17}" for name, _ in columns).rstrip() + "\n")
            for step, *values in rows[keyword]:
                o.write(f"  {step:>5d}   " + "   ".join(f"{value:>14.8E}" for value in values) + "\n")
    print(f"Done! Output written to {' and '.join(written)}")


if __name__ == '__main__':
    main()
