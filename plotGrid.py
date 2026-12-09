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

# Edit this to match the quantity actually stored in the CHGLAVG.grd file
CHGLAVG_LABEL = r"$\rho$ (e/$\mathrm{\AA}^3$)"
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
    """
    Read a whitespace-delimited 2D grid file (VASPKIT .grd format).

    Parameters
    ----------
    filepath : str
        Path to the .grd file.

    Returns
    -------
    grid : numpy.ndarray, shape (n_rows, n_cols)
        The parsed 2D array.
    """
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


def _affine_residual(grid):
    """Largest deviation of a coordinate grid from an evenly spaced (affine) grid.

    An evenly spaced grid from any cell, orthogonal or not, satisfies
    grid[i, j] = grid[0, 0] + i * step_row + j * step_col exactly.

    Parameters
    ----------
    grid : numpy.ndarray, shape (n_rows, n_cols)
        X or Y coordinate grid.

    Returns
    -------
    residual : float
        Maximum |grid - affine fit|.
    step_row : float
        Mean change from one row to the next.
    step_col : float
        Mean change from one column to the next.
    """
    n_rows, n_cols = grid.shape
    step_row = np.mean(np.diff(grid, axis=0)) if n_rows > 1 else 0.0
    step_col = np.mean(np.diff(grid, axis=1)) if n_cols > 1 else 0.0
    i, j = np.indices(grid.shape)
    fit = grid[0, 0] + i * step_row + j * step_col
    return np.max(np.abs(grid - fit)), step_row, step_col


def validate_grids(X, Y, CHGLAVG, atol=2e-4):
    """
    Check that X, Y, CHGLAVG grids share the same shape, and that X, Y form
    an evenly spaced grid.

    The shape check is a hard requirement: write_origin_column zips the
    three flattened arrays together, so a shape mismatch would silently
    truncate to the shortest array rather than error.

    The spacing check is informational. A grid from a non-orthogonal cell
    (e.g. hexagonal) is sheared, so X also changes down a column; it is still
    evenly spaced, contourf and the XYZ column writer handle it, and only a
    REMIND is printed. A WARNING is printed only if X or Y is not evenly
    spaced, which points to mismatched or damaged files. The tolerance
    defaults to 2e-4, twice the last-digit resolution of VASPKIT's
    4-decimal-place .grd output, so rounding noise is ignored.

    Parameters
    ----------
    X, Y, CHGLAVG : numpy.ndarray, shape (n_rows, n_cols)
        Coordinate and value grids read from X.grd, Y.grd, CHGLAVG.grd.
    atol : float, optional
        Absolute tolerance for the spacing check (default 2e-4).
    """
    if not (X.shape == Y.shape == CHGLAVG.shape):
        print(f"ERROR! Shape mismatch: X{X.shape}, Y{Y.shape}, CHGLAVG{CHGLAVG.shape} "
              f"must all be identical.")
        exit(1)

    x_res, x_step_row, _ = _affine_residual(X)
    y_res, _, y_step_col = _affine_residual(Y)

    for name, res in (("X.grd", x_res), ("Y.grd", y_res)):
        if res > atol:
            print(f"WARNING! {name} is not an evenly spaced grid (max deviation "
                  f"{res:.6f} > atol={atol}); the files may be mismatched. Continuing anyway.")

    if x_res <= atol and y_res <= atol and (abs(x_step_row) > atol or abs(y_step_col) > atol):
        print("REMIND! The grid is sheared (non-orthogonal cell); the plot is drawn "
              "on the true parallelogram.")


def prompt_axis_labels():
    """
    Interactively prompt for which axis identifier (X, Y, or Z) each
    plot axis represents. The unit is always appended as (Å); only the
    identifier letter is asked for. Input is required and restricted
    to X, Y, or Z; invalid entries re-prompt.

    Returns
    -------
    x_label, y_label : str
        Axis label strings, e.g. "X ($\\mathrm{\\AA}$)".
    """
    valid = ('X', 'Y', 'Z')

    x_axis = input("Enter axis identifier for the plot's X-axis (X/Y/Z): ").strip().upper()
    while x_axis not in valid:
        print("ERROR! Invalid entry, must be X, Y, or Z.")
        x_axis = input("Enter axis identifier for the plot's X-axis (X/Y/Z): ").strip().upper()

    y_axis = input("Enter axis identifier for the plot's Y-axis (X/Y/Z): ").strip().upper()
    while y_axis not in valid:
        print("ERROR! Invalid entry, must be X, Y, or Z.")
        y_axis = input("Enter axis identifier for the plot's Y-axis (X/Y/Z): ").strip().upper()

    x_label = rf"{x_axis} ($\mathrm{{\AA}}$)"
    y_label = rf"{y_axis} ($\mathrm{{\AA}}$)"

    return x_label, y_label


def plot_grid(X, Y, CHGLAVG, output_png):
    """
    Plot a filled-contour heatmap of CHGLAVG(X, Y) and save as PNG.

    Always interactively prompts for the X- and Y-axis labels via
    prompt_axis_labels() before plotting.

    Parameters
    ----------
    X, Y, CHGLAVG : numpy.ndarray, shape (n_rows, n_cols)
        Coordinate and value grids.
    output_png : str
        Destination PNG path.
    """
    x_label, y_label = prompt_axis_labels()

    fig, ax = plt.subplots(figsize=(6, 6 * np.ptp(Y) / max(np.ptp(X), np.ptp(Y)) or 6),
                            dpi=300)

    cf = ax.contourf(X, Y, CHGLAVG, levels=N_LEVELS, cmap=COLORMAP)
    ax.set_xlabel(x_label, fontsize=14)
    ax.set_ylabel(y_label, fontsize=14)
    ax.set_aspect('equal')
    ax.tick_params(labelsize=11)

    cbar = fig.colorbar(cf, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label(CHGLAVG_LABEL, fontsize=13)
    cbar.ax.tick_params(labelsize=10)

    plt.savefig(output_png, dpi=300, bbox_inches='tight', format='png')
    plt.close(fig)


# def write_origin_matrix(X, Y, CHGLAVG, output_path):
#     """
#     Write an Origin-ready matrix ASCII file.

#     Layout: row 1 holds the unique X values (with a leading blank
#     cell), column 1 holds the unique Y values, and the interior holds
#     CHGLAVG. In Origin: File > Import > Matrix > Simple ASCII (or drag the
#     file onto a Matrix book).

#     Parameters
#     ----------
#     X, Y, CHGLAVG : numpy.ndarray, shape (n_rows, n_cols)
#         Coordinate and value grids (X constant along rows, Y constant
#         along columns, as validated by ``validate_grids``).
#     output_path : str
#         Destination file path.
#     """
#     x_vals = X[0, :]
#     y_vals = Y[:, 0]

#     header = "\t".join([""] + [f"{x:.6f}" for x in x_vals])
#     rows = [header]
#     for i, y in enumerate(y_vals):
#         row = "\t".join([f"{y:.6f}"] + [f"{v:.6f}" for v in CHGLAVG[i, :]])
#         rows.append(row)

#     with open(output_path, 'w') as f:
#         f.write("\n".join(rows) + "\n")


def write_origin_column(X, Y, CHGLAVG, output_path):
    """
    Write a plain three-column X Y CHGLAVG ASCII file.

    Suitable for Origin's Data > Convert to Matrix > XYZ Gridding, or
    for import into any generic contour/3D plotting tool.

    Parameters
    ----------
    X, Y, CHGLAVG : numpy.ndarray, shape (n_rows, n_cols)
        Coordinate and value grids.
    output_path : str
        Destination file path.
    """
    with open(output_path, 'w') as f:
        f.write("X               Y               CHGLAVG\n")
        for x, y, chglavg in zip(X.ravel(), Y.ravel(), CHGLAVG.ravel()):
            # Scientific format keeps small values (vacuum, PARCHG) that %.6f would round to 0
            f.write(f"{x:.6f}        {y:.6f}        {chglavg:.8e}\n")


def main():
    """
    Parse arguments, read X/Y/CHGLAVG grids, plot a contour heatmap, and
    write a three-column XYZ ASCII file.
    """
    if '-h' in argv or '--help' in argv or len(argv) not in (4, 5):
        usage()

    x_file, y_file, chglavg_file = argv[1], argv[2], argv[3]
    prefix = argv[4] if len(argv) == 5 else os.path.splitext(os.path.basename(chglavg_file))[0]

    X = read_grd(x_file)
    Y = read_grd(y_file)
    CHGLAVG = read_grd(chglavg_file)

    validate_grids(X, Y, CHGLAVG)

    png_path    = f"{prefix}.png"
    # matrix_path = f"{prefix}_matrix.dat"
    xy_CHGLAVG_path    = f"{prefix}.dat"

    plot_grid(X, Y, CHGLAVG, png_path)
    # write_origin_matrix(X, Y, CHGLAVG, matrix_path)
    write_origin_column(X, Y, CHGLAVG, xy_CHGLAVG_path)

    print(f"Grid shape: {CHGLAVG.shape[0]} x {CHGLAVG.shape[1]}")
    print(f"CHGLAVG range: {np.nanmin(CHGLAVG):.4e} to {np.nanmax(CHGLAVG):.4e}")
    # print(f"Wrote {png_path}, {matrix_path}, {xy_CHGLAVG_path}")
    print(f"Wrote {png_path}, {xy_CHGLAVG_path}")


if __name__ == '__main__':
    main()
