#!/usr/bin/env python

from sys import argv, exit
import os
import numpy as np
import h5py as h5


def usage():
    """Print usage instructions and exit."""
    print("""
Usage: compareIFCs.py <DFT input> <MLFF input>

This script extract interatomic force constant from HDF5 files, which calculated from Phono3py package.
Autodetect the order of IFCs (2nd or 3rd).
Symmetry gives many equal values, so every pair of values is written once, with the number of times it occurs.

This script was developed by Thanasee Thanasarnsurapong.
""")
    exit(0 if '-h' in argv or '--help' in argv else 1)


# Dataset in the HDF5 file: short name, label, unit and output file
ORDERS = {"force_constants": ("fc2", "2nd IFCs", "eV/Ang**2", "2ndIFCs.dat"),
          "fc3":             ("fc3", "3rd IFCs", "eV/Ang**3", "3rdIFCs.dat")}


def find_orders(filepath):
    """Return the IFC datasets in a phono3py HDF5 file."""
    if not os.path.exists(filepath):
        print(f"ERROR!\nFile: {filepath} does not exist.")
        exit(1)
    if not h5.is_hdf5(filepath):
        print(f"ERROR!\nFile: {filepath} is not an HDF5 file.")
        exit(1)
    with h5.File(filepath, 'r') as f:
        return [key for key in ORDERS if key in f]


def read_parts(dft, mlff):
    """Yield the DFT values and MLFF - DFT atom by atom (first index), so that a full fc3 does not fill the memory."""
    step = dft.chunks[0] if dft.chunks else 1
    for start in range(0, len(dft), step):
        part = dft[start:start + step]
        yield from zip(part, mlff[start:start + step] - part)


def compare(dft, mlff):
    """Return the different pairs of values and their counts, the RMSE and the largest |residual|.

    A pair is DFT + 1j * residual, rounded to the 8 decimals of the output file.
    """
    pairs, counts, square, largest = np.empty(0, dtype=complex), np.empty(0), 0.0, []
    for x, residual in read_parts(dft, mlff):
        square += np.sum(residual ** 2)
        largest.append(np.abs(residual).max())
        # + 0.0 turns -0.0 into 0.0
        new, n_new = np.unique(np.round(x.ravel(), 8) + 0.0 + 1j * (np.round(residual.ravel(), 8) + 0.0), return_counts=True)
        pairs, index = np.unique(np.concatenate([pairs, new]), return_inverse=True)
        counts = np.bincount(index, weights=np.concatenate([counts, n_new]))
    return pairs, counts, np.sqrt(square / dft.size), np.max(largest)


def main():
    """Compare the IFCs of DFT and MLFF; the 2nd order is used if both files have it."""
    if '-h' in argv or '--help' in argv or len(argv) != 3:
        usage()

    dft_orders, mlff_orders = find_orders(argv[1]), find_orders(argv[2])
    if not dft_orders or not mlff_orders:
        print("ERROR! No recognisable IFC data found in one or both input files.")
        exit(1)
    common = [key for key in dft_orders if key in mlff_orders]
    if not common:
        print(f"ERROR! Order mismatch: DFT has {ORDERS[dft_orders[0]][0]}, MLFF has {ORDERS[mlff_orders[0]][0]}.")
        exit(1)

    name, label, unit, output_file = ORDERS[common[0]]
    with h5.File(argv[1], 'r') as dft_file, h5.File(argv[2], 'r') as mlff_file:
        dft, mlff = dft_file[common[0]], mlff_file[common[0]]
        if dft.shape != mlff.shape:
            print(f"ERROR! Shape mismatch for {name}: DFT {dft.shape} vs MLFF {mlff.shape}.")
            exit(1)

        pairs, counts, rmse, largest = compare(dft, mlff)
        n_values = dft.size

    print(f"[{label}] RMSE: {rmse:.6f} {unit} | Max |residual|: {largest:.6f} {unit}")
    with open(output_file, 'w') as o:
        o.write(f"# {label} comparison ({unit}): {len(pairs)} different pairs of {n_values} values\n")
        o.write(f"#{'DFT':>18}{'MLFF - DFT':>18}{'Count':>12}\n")
        np.savetxt(o, np.column_stack([pairs.real, pairs.imag, counts]), fmt="%18.8f%18.8f%12d")


if __name__ == '__main__':
    main()
