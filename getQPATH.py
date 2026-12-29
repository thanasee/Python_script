#!/usr/bin/env python

from sys import argv, exit
import math
import os


def usage():
    """Print usage information and exit."""
    print("""
Usage: getQPATH.py <input band.dat>

This script read second line in band.dat file
which generated from phonopy-bandplot --gnuplot command
and write QLINES.dat in same format with KLINES.dat from VASPKIT

This script was developed by Thanasee Thanasarnsurapong.
""")
    exit(0 if '-h' in argv or '--help' in argv else 1)


def stop(message):
    """Print an error and exit."""
    print(f"ERROR!\n{message}")
    exit(1)


def read_band(filepath):
    """Return the distances of the high-symmetry points (1/Å) and all frequencies (THz)."""
    if not os.path.exists(filepath):
        stop(f"File: {filepath} does not exist.")
    with open(filepath, 'r') as f:
        lines = f.readlines()

    if len(lines) < 2:
        stop(f"{filepath}: file has {len(lines)} line(s), expected a header and a q-point line.")
    if not lines[1].lstrip().startswith('#'):
        stop("Line 2 does not start with '#' — not a phonopy --gnuplot band.dat file.")
    try:
        q_points = [float(x) for x in lines[1].replace('#', ' ').split()]
    except ValueError:
        q_points = []
    if len(q_points) < 2:
        stop("Line 2 must hold the distances of at least 2 high-symmetry points.")

    frequencies = []
    for num, line in enumerate(lines[2:], start=3):
        words = line.split()
        if not words:
            continue
        if len(words) != 2:
            stop(f"Line {num}: expected 2 columns (distance, frequency), got {len(words)}: {line.strip()!r}")
        try:
            frequencies.append(float(words[1]))
        except ValueError:
            stop(f"Line {num}: could not parse frequency from {words[1]!r}")
    if not frequencies:
        stop("No frequency data found in input file (2nd column).")
    if not all(map(math.isfinite, frequencies)):
        stop("The frequencies contain nan or inf.")
    return q_points, frequencies


def main():
    """Read band.dat and write the ticks, the box and the zero line to QLINES.dat."""
    if '-h' in argv or '--help' in argv or len(argv) != 2:
        usage()

    (first, *inner, last), frequencies = read_band(argv[1])
    # Rounded outward to multiples of 5 THz, with 5 THz more at the top
    fmin = min(5 * math.floor(min(frequencies) / 5), -5)
    fmax = 5 * math.ceil(max(frequencies) / 5) + 5

    # One line: up and down at each inner point, around the box, and along zero
    points = [(first, fmin)]
    for x in inner:
        points += [(x, fmin), (x, fmax), (x, fmin)]
    points += [(last, fmin), (last, fmax), (first, fmax), (first, fmin), (first, 0), (last, 0)]
    with open("QLINES.dat", 'w') as o:
        o.write("#Q-Path(1/A) Frequency-Window(THz)\n")
        o.writelines(f"{x:12.8f}{y:13.6f}\n" for x, y in points)


if __name__ == '__main__':
    main()
