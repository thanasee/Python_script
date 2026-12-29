#!/usr/bin/env python

from sys import argv, exit
import os
import re
import numpy as np

# Channel in the file names of ShengBTE and FourPhonon, and its name in the output files
CHANNELS_3PH = {"": "", "_plus": "_Absorption", "_minus": "_Emission"}
CHANNELS_4PH = {"": "", "_plusplus": "_Recombination", "_plusminus": "_Redistribution", "_minusminus": "_Splitting"}

TENSOR_NAMES = "xx          xy          xz          yx          yy          yz          zx          zy          zz"
TENSOR_ROW = "   %10.3f" + "  %10.3f" * 8


def usage():
    """Print usage information and exit."""
    print("""
Usage: analyzeShengBTE.py <3ph/4ph>

This script extracts thermal transport data from ShengBTE (and FourPhonon) output files.
Run from the ShengBTE output directory.

This script was developed by Thanasee Thanasarnsurapong.
""")
    exit(0 if '-h' in argv or '--help' in argv else 1)


def read_table(filepath):
    """Return the numbers of a file as a 2D array, or None (with a WARNING) if it cannot be read."""
    if not os.path.exists(filepath):
        print(f"WARNING! {filepath} not found. Skipped.")
        return None
    with open(filepath, 'r', errors='replace') as f:
        # Fortran writes 1.2E-100 as 1.2-100
        text = re.sub(r'(?<=\d)([-+]\d{3})(?![\d.])', r'E\1', f.read())
    try:
        if not text.strip():
            raise ValueError
        return np.loadtxt(text.splitlines(), ndmin=2)
    except ValueError:
        print(f"WARNING! {filepath} is not a complete table of numbers. Skipped.")
        return None


def read_modes(filepath, output, shape, n_columns=0):
    """Return the values of every mode as (q-point, band) or (q-point, band, column), or None.

    A file with columns has all q-points of band 1 first, then all q-points of band 2, ...
    """
    table = read_table(filepath)
    if table is None:
        return None
    n_qpoints, n_bands = shape
    if n_columns and table.shape == (n_qpoints * n_bands, n_columns):
        return table.reshape(n_bands, n_qpoints, n_columns).transpose(1, 0, 2)
    if not n_columns and table.shape == shape:
        return table
    names = ("modes", "columns") if n_columns else ("q-points", "bands")
    print(f"WARNING! {filepath} has {table.shape[0]} {names[0]} and {table.shape[1]} {names[1]}, "
          f"but BTE.omega has {n_qpoints} q-points and {n_bands} bands.")
    print(f"         {output} is skipped.")
    return None


def reorder_tensors(columns):
    """Return 3x3 tensors as xx xy xz yx yy yz zx zy zz; Fortran writes xx yx zx xy yy zy xz yz zz."""
    return columns.reshape(-1, 3, 3).transpose(0, 2, 1).reshape(-1, 9)


def format_rows(row, x, y):
    """Return the lines of a table: x and the columns of y, with the printf format of a line."""
    table = np.column_stack([x, y])
    return (row + "\n") * len(table) % tuple(table.ravel().tolist())


def write_table(filepath, title, header, row, x, y):
    """Write one table."""
    with open(filepath, 'w') as o:
        o.write(f"{title}\n{header}\n{format_rows(row, x, y)}\n")


def write_bands(filepath, title, header, row, x, y):
    """Write one block per band; the second axis of x and y is the band."""
    with open(filepath, 'w') as o:
        o.write(f"{title}\n")
        for band in range(y.shape[1]):
            o.write(f"\n# Band-Index: {band + 1}\n{header}\n{format_rows(row, x[:, band], y[:, band])}")
        o.write("\n")


def convert_temperature_file(filepath, output, temperatures, title, header, row, is_tensor=True):
    """Convert a file with the temperature in the first column."""
    table = read_table(filepath)
    if table is None:
        return
    if not np.array_equal(temperatures, table[:, 0]):
        print(f"WARNING! The temperature points from {filepath} do not match the temperature points "
              "from the T<temp>K directories.")
        print(f"         Using temperature points from {filepath}.")
    write_table(output, title, header, row, table[:, 0], reorder_tensors(table[:, 1:10]) if is_tensor else table[:, 1])


def convert_cumulative_kappa(filepath, output, title, header, row, unit=1):
    """Convert the cumulative thermal conductivity; the first column is divided by the unit."""
    table = read_table(filepath)
    if table is not None:
        write_table(output, title, header, row, table[:, 0] / unit, reorder_tensors(table[:, 1:10]))


def convert_phase_space(filepath, total_file, output, frequency):
    """Convert the phase space (P3, P4) of every mode; the total is written in the title."""
    values = read_modes(filepath, output, frequency.shape)
    total = None if values is None else read_table(total_file)
    if total is not None:
        write_bands(output, f"# Phase space vs Frequency\n# Total phase space is {total[0, 0]:>14.4e}",
                    "#  Frequency(THz) Phase space", " %10.5f   %14.4e", frequency, values)


def convert_weighted_phase_space(filepath, output, shape):
    """Convert the weighted phase space (WP3, WP4) of every mode."""
    data = read_modes(filepath, output, shape, 2)
    if data is not None:
        write_bands(output, "# Weighted phase space vs Frequency", "#  Frequency(THz) Phase space",
                    " %10.5f   %14.4e", data[..., 0] / (2 * np.pi), data[..., 1])


def convert_rates(filepath, name, shape):
    """Write the scattering rate (1/ps) and the lifetime = 1 / rate (ps, 0 if the rate is not positive)."""
    folder = os.path.dirname(filepath)
    rate_file, lifetime_file = (os.path.join(folder, f"{quantity}{name}VsFrequency.dat")
                                for quantity in ("ScatteringRate", "Lifetime"))
    data = read_modes(filepath, f"{rate_file} (with the lifetime)", shape, 2)
    if data is None:
        return
    frequency, rate = data[..., 0] / (2 * np.pi), data[..., 1]
    lifetime = np.divide(1, rate, out=np.zeros_like(rate), where=rate > 0)
    write_bands(rate_file, "# Scattering rate vs Frequency", "#  Frequency(THz) Gamma(ps-1)",
                " %10.5f   %14.4e", frequency, rate)
    write_bands(lifetime_file, "# Lifetime vs Frequency", "#  Frequency(THz)    Tau(ps)",
                " %10.5f   %14.4f", frequency, lifetime)


def convert_band_kappa(folders, temperatures, n_bands):
    """Write the converged thermal conductivity of bands 1-3 and the sum of all optical bands.

    The last line of BTE.kappa is the converged one: iteration, then kappa(band, 3, 3) in Fortran order.
    """
    tables = []
    for folder in folders:
        table = read_table(os.path.join(folder, "BTE.kappa"))
        if table is None:
            return
        if table.shape[1] != 9 * n_bands + 1:
            print(f"WARNING! {folder}/BTE.kappa does not have {n_bands} bands. Kappa_bandVsT.dat is skipped.")
            return
        kappa = reorder_tensors(table[-1, 1:].reshape(9, n_bands).T)
        tables.append(np.vstack([kappa[:3], kappa[3:].sum(axis=0)]))
    write_bands("Kappa_bandVsT.dat", "# Thermal conductivity(W/m-K) vs Temperature\n# Sum all optical branch to one",
                f"#  T(K)        {TENSOR_NAMES}", "%7.1f" + TENSOR_ROW,
                np.tile(temperatures[:, np.newaxis], 4), np.array(tables))


def main():
    """Convert all ShengBTE files; only BTE.omega and the T<temp>K folders are required."""
    if '-h' in argv or '--help' in argv or len(argv) != 2:
        usage()

    is_4ph = argv[1].strip().startswith('4')
    print(f"Mode: {'4ph' if is_4ph else '3ph'}")
    folders = [name for name in os.listdir() if re.fullmatch(r'T\d+K', name) and os.path.isdir(name)]
    folders.sort(key=lambda name: int(name[1:-1]))
    temperatures = np.array([int(name[1:-1]) for name in folders])
    if not folders:
        print(f"ERROR!\nNo T<temp>K subdirectories found in '{os.getcwd()}'.\n"
              "Check that this is a valid ShengBTE output directory.")
        exit(1)
    print(f"Found {len(folders)} temperature point(s): {temperatures.tolist()} K")

    if not os.path.exists("BTE.omega"):
        print(f"ERROR!\nFile: {os.path.abspath('BTE.omega')} does not exist.")
        exit(1)
    omega = read_table("BTE.omega")
    if omega is None:
        print("ERROR! BTE.omega is required.")
        exit(1)
    # rad/ps to THz
    frequency = omega / (2 * np.pi)
    shape = n_qpoints, n_bands = frequency.shape
    qpoints = read_table("BTE.qpoints")
    if qpoints is not None and len(qpoints) != n_qpoints:
        print(f"WARNING! The number of q-points from BTE.omega ({n_qpoints}) does not match "
              f"the number of q-points from BTE.qpoints ({len(qpoints)}).")
        print(f"         Using {n_qpoints} from BTE.omega.")
    print(f"  BTE.omega  →  {n_qpoints} q-points, {n_bands} branches")

    velocity = read_modes("BTE.v", "GroupVelocity*.dat", shape, 3)
    if velocity is not None:
        write_bands("GroupVelocityVsFrequency.dat", "# Group Velocity(km/s) vs Frequency",
                    "#  Frequency(THz)    x               y               z", " %10.5f" + "  %14.4f" * 3,
                    frequency, velocity)
        write_bands("GroupVelocityAmplitudeVsFrequency.dat", "# Group Velocity amplitude(km/s) vs Frequency",
                    "#  Frequency(THz)    |v|", " %10.5f  %14.4f", frequency, np.linalg.norm(velocity, axis=-1))
    gruneisen = read_modes("BTE.gruneisen", "GruneisenVsFrequency.dat", shape)
    if gruneisen is not None:
        write_bands("GruneisenVsFrequency.dat", "# Gruneisen parameter vs Frequency",
                    "#  Frequency(THz) Gruneisen", " %10.5f   %14.8f", frequency, gruneisen)

    convert_temperature_file("BTE.cvVsT", "HeatCapacityVsT.dat", temperatures, "# Heat capacity vs Temperature",
                             "#  T(K)    Cv(J m-3 K-1)", "  %7.1f   %14.4e", is_tensor=False)
    for method in ("RTA", "CONV"):
        convert_temperature_file(f"BTE.KappaTensorVsT_{method}", f"Kappa_{method}VsT.dat", temperatures,
                                 "# Thermal conductivity(W/m-K) vs Temperature", f"#  T(K)        {TENSOR_NAMES}",
                                 "%7.1f" + TENSOR_ROW)

    orders = [(3, CHANNELS_3PH)] + ([(4, CHANNELS_4PH)] if is_4ph else [])
    for order, channels in orders:
        for channel, name in channels.items():
            filepath = f"BTE.P{order}{channel}"
            # FourPhonon writes BTE.P4_plusmius (sic), but BTE.P4_plusminus_total
            source = filepath if os.path.exists(filepath) or channel != "_plusminus" else "BTE.P4_plusmius"
            convert_phase_space(source, f"{filepath}_total", f"P{order}{name}VsFrequency.dat", frequency)
    convert_rates("BTE.w_isotopic", "_Isotopic", shape)
    convert_band_kappa(folders, temperatures, n_bands)

    for folder in folders:
        convert_cumulative_kappa(f"{folder}/BTE.cumulative_kappa_tensor", f"{folder}/CumulativeKappaVsMFP.dat",
                                 "# Cumulative kappa vs MFP", f"#       MFP(nm)       {TENSOR_NAMES}", "%14.4f" + TENSOR_ROW)
        convert_cumulative_kappa(f"{folder}/BTE.cumulative_kappaVsOmega_tensor",
                                 f"{folder}/CumulativeKappaVsFrequency.dat",
                                 "# Cumulative kappa vs Frequency", f"#  Frequency(THz) {TENSOR_NAMES}",
                                 "%10.5f" + TENSOR_ROW, 2 * np.pi)
        for order, channels in orders:
            source = "w_anharmonic" if order == 3 and not is_4ph else f"w_{order}ph"
            for channel, name in channels.items():
                convert_rates(f"{folder}/BTE.{source}{channel}", f"_{order}ph{name}", shape)
        convert_rates(f"{folder}/BTE.w", "", shape)
        convert_rates(f"{folder}/BTE.w_final", "Final", shape)
        for order, channels in orders:
            for channel, name in channels.items():
                convert_weighted_phase_space(f"{folder}/BTE.WP{order}{channel}",
                                             f"{folder}/WeightedPhaseSpace_{order}ph{name}VsFrequency.dat", shape)
    print("Data extraction and organization complete.")


if __name__ == "__main__":
    main()
