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

# One color per file, so this is also the maximum number of files
COLORS = ['red', 'green', 'blue', 'cyan', 'magenta', 'orange',
          'black', 'purple', 'saddlebrown', 'dodgerblue', 'limegreen', 'gray']

# Choice: data type, unit, decimal places and output file
PROPERTIES = {
    "1": ("Young's Modulus", "N/m", 0, "Young.png"),
    "2": ("Poisson's Ratio", "", 2, "Poisson.png"),
    "3": ("Shear Modulus", "N/m", 0, "Shear.png"),
}


def usage():
    """Print usage information and exit."""
    print("""
Usage: plotMechanics.py <input file> [input file2 ... input file12]

This script plot Young's modulus and Poisson's Ratio as functions of crystal orientation.
Title can choose by:
1 - Young's Modulus
2 - Poisson's Ratio
3 - Shear Modulus

This script was inspired by Klichchupong Dabsamut
and developed by Thanasee Thanasarnsurapong.
""")
    exit(0 if '-h' in argv or '--help' in argv else 1)


def read_data(filepath):
    """Return the angles (degrees) and the values from the first two columns."""
    if not os.path.exists(filepath):
        print(f"ERROR!\nFile: {filepath} does not exist.")
        exit(1)
    try:
        degrees, values = np.loadtxt(filepath, usecols=(0, 1), unpack=True, ndmin=2)
        if degrees.size == 0:
            raise ValueError
    except ValueError:
        print(f"ERROR! {filepath} is not a table of angle and value.")
        exit(1)
    return degrees, values


def ask_number(prompt, message, upper=np.inf):
    """Ask for a positive number below the upper limit; the message is shown if it is outside."""
    while True:
        try:
            value = float(input(prompt))
        except ValueError:
            print("ERROR! Invalid input. Enter a valid number.")
            continue
        if 0 < value < upper:
            return value
        print(message)


def suggest_steps(ymax):
    """Return the round steps (1, 2, 2.5 or 5 times a power of ten) that divide ymax into 2 to 20 equal parts."""
    top = int(np.floor(np.log10(ymax)))
    steps = {float(f"{mantissa * 10.0 ** power:.12g}") for power in range(top - 2, top + 1) for mantissa in (1, 2, 2.5, 5)}
    return sorted((step for step in steps if 2 <= round(ymax / step) <= 20
                   and np.isclose(ymax / step, round(ymax / step), rtol=0, atol=1e-9)), reverse=True)


def main():
    """Plot the data of all files in one polar plot."""
    if '-h' in argv or '--help' in argv or not 1 <= len(argv) - 1 <= len(COLORS):
        usage()

    data = [read_data(filepath) for filepath in argv[1:]]
    print("Enter type of your data")
    for choice, (data_type, *_) in PROPERTIES.items():
        print(f"{choice}) {data_type}")
    while (choice := input().strip()) not in PROPERTIES:
        print("ERROR! Choose again!")
    data_type, unit, decimal, save_file = PROPERTIES[choice]

    # The Cartesian axis has the scale on the left side, and the polar axis on top of it has the data
    fig = plt.figure(dpi=300)
    ax = fig.add_subplot(111)
    axp = fig.add_subplot(111, polar=True)
    envelope_label = "|value| envelope"
    for i, (degrees, values) in enumerate(data):
        while not (label := input(f"Enter name of {i + 1} material: ").strip()):
            pass
        largest = np.argmax(np.abs(values))
        print(f"Your largest {data_type} is {values[largest]:>6.{decimal + 2}f} {unit} at {degrees[largest]:>5.1f}°")
        # A polar plot does not show negative values, so |value| is added as a dashed line
        if (values < 0).any():
            axp.plot(np.radians(degrees), np.abs(values), linestyle='dashed', linewidth=1.5, color=COLORS[i],
                     label=envelope_label)
            envelope_label = "_nolegend_"
        axp.plot(np.radians(degrees), values, linestyle='solid', linewidth=2, color=COLORS[i], label=label)

    ymax = ask_number("Enter your maximum size: ", "ERROR! Must be a positive number.")
    steps = suggest_steps(ymax)
    if steps:
        print(f"Suggested step sizes for maximum {ymax:g}: " + ", ".join(f"{step:g}" for step in steps))
    else:
        print(f"REMIND! No round step divides {ymax:g} evenly; the last tick will be below the maximum.")
    step = ask_number("Enter your step size: ", f"ERROR! Step must be positive and less than {ymax}.", ymax)

    # A step such as 2.5 N/m needs more decimal places than the default
    decimal = max(decimal, len(f"{step:.10f}".rstrip('0').partition('.')[2]))
    # 1e-9: 0.3 / 0.1 is 2.9999999999999996
    ticks = np.round(np.arange(1, int(ymax / step + 1e-9) + 1) * step, decimal)
    scale = np.concatenate((-ticks[::-1], [0], ticks))
    ax.set_ylim(-ymax, ymax)
    ax.set_yticks(scale)
    ax.set_yticklabels([f"{abs(y):.{decimal}f}" for y in scale], fontsize=12)
    ax.spines[['right', 'top', 'bottom']].set_visible(False)
    ax.tick_params(bottom=False)
    ax.set_xticklabels([])
    ax.set_ylabel(f"{data_type} ({unit})" if unit else data_type, fontsize=18)

    angles = np.arange(0, 360, 30)
    axp.set_xticks(np.radians(angles))
    axp.set_xticklabels([f"{angle}°" for angle in angles], fontsize=12, color='black')
    axp.patch.set_alpha(0)
    axp.set_rlim(0, ymax)
    axp.set_rticks(ticks)
    axp.set_yticklabels([])
    frame = axp.legend(loc='upper left', bbox_to_anchor=(1.05, 1), fontsize=12).get_frame()
    frame.set_edgecolor('black')
    frame.set_linewidth(1.5)
    plt.savefig(save_file, dpi=300, bbox_inches='tight', format='png')


if __name__ == '__main__':
    main()
