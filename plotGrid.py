#!/usr/bin/env python

from sys import argv, exit
import os
import readline
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

# Set Times New Roman (with fallback)
matplotlib.rcParams['font.family'] = 'serif'
matplotlib.rcParams['font.serif'] = ['Times New Roman', 'Times', 'DejaVu Serif']
matplotlib.rcParams['mathtext.fontset'] = 'stix'   # for math consistency

# Color bar label: a file name with TOPOGRAPHY (STM_TOPOGRAPHY.grd) has heights, all others a density
CHGLAVG_LABEL = r"$\rho$ (e/$\mathrm{\AA}^3$)"
HEIGHT_LABEL  = r"Height ($\mathrm{\AA}$)"
COLORMAP      = "viridis"
N_LEVELS      = 100


def usage():
    """Print usage information and exit."""
    print("""
Usage: plotGrid.py <X.grd> <Y.grd> <CHGLAVG.grd> [output prefix]

This script reads a VASPKIT-style 2D grid (X.grd, Y.grd and a value grid,
e.g. CHGLAVG.grd) and:
  1) plots a filled-contour heatmap as <prefix>.png
  2) writes <prefix>.dat, a plain X Y CHGLAVG column file for Origin's
     Data > Convert to Matrix > XYZ Gridding (or any generic plotting
     program)

If [output prefix] is omitted, the CHGLAVG.grd filename (without extension)
is used.

This script was developed by Thanasee Thanasarnsurapong.
""")
    exit(0)


def read_grd(filepath):
    """Read a 2D grid of numbers (VASPKIT .grd format)."""
    if not os.path.isfile(filepath):
        print(f"ERROR!\nFile: {filepath} does not exist.")
        exit(1)
    try:
        grid = np.loadtxt(filepath)
    except ValueError as err:
        print(f"ERROR! {filepath} could not be read as a grid of numbers ({err}).")
        exit(1)
    if grid.ndim != 2:
        print(f"ERROR! {filepath} did not parse as a 2D grid (got shape {grid.shape}).")
        exit(1)
    return grid


def check_spacing(X, Y, atol=2e-4):
    """Print a WARNING if the points are not evenly spaced, or a REMIND for a sheared grid.

    An evenly spaced grid is grid[0, 0] + i * step_row + j * step_col, for any cell.
    The tolerance is twice the last digit of the .grd files of VASPKIT (4 decimal places).
    """
    steps = [(np.diff(grid, axis=0).mean(), np.diff(grid, axis=1).mean()) for grid in (X, Y)]
    even = True
    for name, grid, (step_row, step_col) in zip(("X.grd", "Y.grd"), (X, Y), steps):
        i, j = np.indices(grid.shape)
        deviation = np.abs(grid - (grid[0, 0] + i * step_row + j * step_col)).max()
        if deviation > atol:
            even = False
            print(f"WARNING! {name} is not an evenly spaced grid (max deviation "
                  f"{deviation:.6f} > atol={atol}); the files may be mismatched. Continuing anyway.")
    # In a rectangular cell, X does not change between rows and Y does not change between columns
    if even and (abs(steps[0][0]) > atol or abs(steps[1][1]) > atol):
        print("REMIND! The grid is sheared (non-orthogonal cell); the plot is drawn on the true parallelogram.")


def ask_axis(name):
    """Ask which axis of the structure (X, Y or Z) is shown; return the label with the unit."""
    while True:
        axis = input(f"Enter axis identifier for the plot's {name}-axis (X/Y/Z): ").strip().upper()
        if axis in ('X', 'Y', 'Z'):
            return rf"{axis} ($\mathrm{{\AA}}$)"
        print("ERROR! Invalid entry, must be X, Y, or Z.")


def main():
    """Plot the grid as a filled-contour map and write it as three columns."""
    if '-h' in argv or '--help' in argv or len(argv) not in (4, 5):
        usage()

    X, Y, CHGLAVG = (read_grd(filepath) for filepath in argv[1:4])
    prefix = argv[4] if len(argv) == 5 else os.path.splitext(os.path.basename(argv[3]))[0]
    if not X.shape == Y.shape == CHGLAVG.shape:
        print(f"ERROR! Shape mismatch: X{X.shape}, Y{Y.shape}, CHGLAVG{CHGLAVG.shape} must all be identical.")
        exit(1)
    check_spacing(X, Y)
    x_label, y_label = ask_axis("X"), ask_axis("Y")

    fig, ax = plt.subplots(figsize=(6, 6 * np.ptp(Y) / max(np.ptp(X), np.ptp(Y)) or 6), dpi=300)
    contour = ax.contourf(X, Y, CHGLAVG, levels=N_LEVELS, cmap=COLORMAP)
    ax.set_xlabel(x_label, fontsize=14)
    ax.set_ylabel(y_label, fontsize=14)
    ax.set_aspect('equal')
    ax.tick_params(labelsize=11)
    colorbar = fig.colorbar(contour, ax=ax, fraction=0.046, pad=0.04)
    is_height = "TOPOGRAPHY" in os.path.basename(argv[3]).upper()
    colorbar.set_label(HEIGHT_LABEL if is_height else CHGLAVG_LABEL, fontsize=13)
    colorbar.ax.tick_params(labelsize=10)
    plt.savefig(f"{prefix}.png", dpi=300, bbox_inches='tight', format='png')
    plt.close(fig)

    # Scientific format keeps small values (vacuum, PARCHG)
    np.savetxt(f"{prefix}.dat", np.column_stack([X.ravel(), Y.ravel(), CHGLAVG.ravel()]),
               fmt="%.6f        %.6f        %.8e", header="X               Y               CHGLAVG", comments="")
    print(f"Grid shape: {CHGLAVG.shape[0]} x {CHGLAVG.shape[1]}")
    print(f"CHGLAVG range: {np.nanmin(CHGLAVG):.4e} to {np.nanmax(CHGLAVG):.4e}")
    print(f"Wrote {prefix}.png, {prefix}.dat")


if __name__ == '__main__':
    main()
