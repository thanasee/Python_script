#!/usr/bin/env python

from sys import argv, exit
import os
import re
import numpy as np


def usage():
    """Print usage instructions and exit."""
    print("""
Usage: reorderPhonopy.py <input band.yaml> <output band.yaml>

Reconnect phonon branches between path segments in a Phonopy band.yaml file.

This script was developed by Thanasee Thanasarnsurapong.
""")
    exit(0 if '-h' in argv or '--help' in argv else 1)


def stop(message):
    """Print an error and exit."""
    print(f"ERROR!\n{message}")
    exit(1)


def read_band(filepath):
    """Split a phonopy band.yaml into text blocks, so that no number has to be written again.

    Returns the header, the number of q-points of each path segment, and (text before the
    bands, list of bands, blank lines) for every q-point.
    """
    if not os.path.exists(filepath):
        stop(f"File: {filepath} does not exist.")
    with open(filepath, 'r') as f:
        header, *blocks = re.split(r'^(?=- q-position:)', f.read(), flags=re.MULTILINE)

    segments = re.search(r'^segment_nqpoint:\n((?:- *\d+ *\n)+)', header, re.MULTILINE)
    if segments is None:
        stop("band.yaml does not contain segment information.")
    segments = [int(x) for x in re.findall(r'\d+', segments[1])]

    qpoints = []
    for block in blocks:
        text = block.rstrip('\n')
        start, *bands = re.split(r'^(?=  - #)', text + '\n', flags=re.MULTILINE)
        qpoints.append((start, bands, block[len(text) + 1:]))
    # Every q-point has the same number of bands, and every band the same number of lines
    shapes = {(len(bands), band.count('\n')) for _, bands, _ in qpoints for band in bands or [""]}
    if sum(segments) != len(qpoints) or len(shapes) != 1 or not qpoints[0][1]:
        stop("band.yaml is cut off or not in the format of phonopy.")
    if "eigenvector:" not in qpoints[0][1][0]:
        stop("band.yaml does not contain eigenvectors.\nRun phonopy with --eigenvectors.")
    return header, segments, qpoints


def read_eigenvectors(bands):
    """Return the complex eigenvectors of one q-point, one column per band."""
    parts = [re.findall(r'^ +- \[ *(\S+?), *(\S+) *\]$', band, re.MULTILINE) for band in bands]
    values = np.array(parts, dtype=float)
    return (values[:, :, 0] + 1j * values[:, :, 1]).T


def connect_bands(previous, current):
    """Return the band of the current q-point that continues each band of the previous one.

    As in phonopy, each band in turn takes the largest eigenvector overlap that is left.
    """
    overlaps = np.abs(np.dot(previous.conj().T, current))
    order = []
    for row in overlaps:
        row[order] = -1
        order.append(len(row) - 1 - int(np.argmax(row[::-1])))
    return order


def main():
    """Reconnect the bands at every segment boundary and write the new band.yaml."""
    if '-h' in argv or '--help' in argv or len(argv) != 3:
        usage()

    header, segments, qpoints = read_band(argv[1])
    order = list(range(len(qpoints[0][1])))
    with open(argv[2], 'w') as o:
        o.write(header)
        first = 0
        for n in segments:
            # Phonopy has already connected the bands inside a segment
            if first > 0:
                connection = connect_bands(read_eigenvectors(qpoints[first - 1][1]), read_eigenvectors(qpoints[first][1]))
                order = [connection[i] for i in order]
            for start, bands, blank in qpoints[first:first + n]:
                o.write(start)
                for number, i in enumerate(order, start=1):
                    o.write(re.sub(r'\d+', str(number), bands[i], count=1))
                o.write(blank)
            first += n


if __name__ == "__main__":
    main()
