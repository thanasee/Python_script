#!/usr/bin/env python

import os
import subprocess
from sys import argv, exit
from glob import glob
from ase.io import read
from hiphive import ClusterSpace, ForceConstantPotential, enforce_rotational_sum_rules
from hiphive.force_constants import ForceConstants
from hiphive.cutoffs import estimate_maximum_cutoff
from hiphive.utilities import extract_parameters
from hiphive.input_output.phonopy import read_phonopy_fc2 as read_fc2_array
from hiphive.input_output.phonopy import write_phonopy_fc2 as write_fc2_array


def usage():
    """Print usage information and exit."""
    print("""
Usage: enforceIFC.py <input FORCE_CONSTANTS> <output FORCE_CONSTANTS>

This script enforces the rotational sum rules on the second-order interatomic force constants (IFC2) of a supercell structure.
It reads the primitive and supercell structures, extracts the IFC2 from a specified file, applies the rotational sum rules, and writes the modified IFC2 back to a file.

This script was developed by Thanasee Thanasarnsurapong.
""")
    exit(0)


def read_structure(filename):
    """
    Read an atomic structure from a file.

    Parameters
    ----------
    filename : str
        Path to the structure file (e.g., POSCAR, SPOSCAR).

    Returns
    -------
    ase.Atoms
        Atomic structure read from the file.
    """
    return read(filename)


def build_cluster_space(primitive, supercell, cutoff_margin=1e-3):
    """
    Build a cluster space for the given primitive and supercell structures.

    Parameters
    ----------
    primitive : ase.Atoms
        Primitive unit cell structure.
    supercell : ase.Atoms
        Supercell structure used to estimate the maximum cutoff radius.
    cutoff_margin : float, optional
        Margin subtracted from the maximum cutoff, in Angstrom. Must be clearly
        larger than hiPhive's symprec (1e-5): for even supercell dimensions a
        neighbor shell lies exactly at the maximum cutoff. Default is 1e-3.

    Returns
    -------
    hiphive.ClusterSpace
        Cluster space constructed with a single 2-body cutoff.
    """
    max_cutoff = estimate_maximum_cutoff(supercell) - cutoff_margin
    cutoffs = [max_cutoff]
    cluster_space = ClusterSpace(primitive, cutoffs)
    return cluster_space

def read_phonopy_fc2(fc_file="FORCE_CONSTANTS", fc_format="text"):
    """
    Read phonopy FC2 force constants from a file (full format only).

    Parameters
    ----------
    fc_file : str, optional
        Path to the force constants file. Default is 'FORCE_CONSTANTS'.
    fc_format : str, optional
        File format, either 'text' or 'hdf5'. Default is 'text'.

    Returns
    -------
    numpy.ndarray
        Full force constants array of shape (N, N, 3, 3).
    """
    fc2 = read_fc2_array(fc_file, format=fc_format)
    if fc2.shape[0] != fc2.shape[1]:
        print(f"ERROR! '{fc_file}' is in compact format; write full force constants (--full-fc) first.")
        exit(1)
    return fc2

def project_fc2_to_parameters(force_constants, cluster_space):
    """
    Project FC2 force constants onto the cluster space parameters.

    Parameters
    ----------
    force_constants : hiphive.force_constants.ForceConstants
        Force constants to project.
    cluster_space : hiphive.ClusterSpace
        Cluster space defining the basis for projection.

    Returns
    -------
    numpy.ndarray
        Parameter vector representing the force constants in the cluster space.
    """
    return extract_parameters(force_constants, cluster_space)


def apply_rotational_sum_rules(cluster_space, parameters, sum_rules=("Huang", "Born-Huang")):
    """
    Enforce rotational sum rules on the force constant parameters.

    Parameters
    ----------
    cluster_space : hiphive.ClusterSpace
        Cluster space corresponding to the parameters.
    parameters : numpy.ndarray
        Parameter vector to enforce sum rules on.
    sum_rules : tuple of str, optional
        Sum rules to enforce. Default is ('Huang', 'Born-Huang').

    Returns
    -------
    numpy.ndarray
        Parameter vector with rotational sum rules enforced.
    """
    return enforce_rotational_sum_rules(cluster_space, parameters, list(sum_rules))


def parameters_to_force_constants(cluster_space, parameters, supercell):
    """
    Reconstruct force constants from cluster space parameters.

    Parameters
    ----------
    cluster_space : hiphive.ClusterSpace
        Cluster space defining the force constant basis.
    parameters : numpy.ndarray
        Parameter vector to reconstruct force constants from.
    supercell : ase.Atoms
        Supercell structure to evaluate the force constants on.

    Returns
    -------
    numpy.ndarray
        Full force constants array of shape (N, N, 3, 3).
    """
    fcp = ForceConstantPotential(cluster_space, parameters)
    return fcp.get_force_constants(supercell).get_fc_array(order=2)


def write_phonopy_fc2(fc2, fc_file, fc_format="text"):
    """
    Write FC2 force constants to a phonopy-compatible file.

    Parameters
    ----------
    fc2 : numpy.ndarray
        Full force constants array of shape (N, N, 3, 3).
    fc_file : str
        Path to the output file.
    fc_format : str, optional
        File format, either 'text' or 'hdf5'. Default is 'text'.
    """
    write_fc2_array(fc_file, fc2, format=fc_format)


def run_command(command):
    """
    Run an external command (phonopy-init / phonopy).

    Prints an ERROR! message and exits if the program is not found or fails.

    Parameters
    ----------
    command : list of str
        Command and its arguments.
    """
    try:
        subprocess.run(command, check=True)
    except FileNotFoundError:
        print(f"ERROR! '{command[0]}' was not found. Check that phonopy is installed.")
        exit(1)
    except subprocess.CalledProcessError as err:
        print(f"ERROR! '{' '.join(command)}' failed (exit code {err.returncode}).")
        exit(1)


def main():
    """Parse arguments, read structures and force constants, apply sum rules, and write modified force constants."""
    if '-h' in argv or '--help' in argv or len(argv) > 3:
        usage()

    primitive_file = "POSCAR"
    if not os.path.isfile(primitive_file):
        print(f"ERROR! Primitive structure file '{primitive_file}' not found.")
        exit(1)

    supercell_file = "SPOSCAR"
    if not os.path.isfile(supercell_file):
        print(f"ERROR! Supercell structure file '{supercell_file}' not found.")
        exit(1)

    if len(argv) > 1:
        input_fc_file = argv[1]
        if not os.path.isfile(input_fc_file):
            print(f"ERROR! Input force constants file '{input_fc_file}' not found.")
            exit(1)
    else:
        input_fc_file = "FORCE_CONSTANTS"
        if not os.path.isfile(input_fc_file):
            if not os.path.isfile("phonopy_params.yaml"):
                if not os.path.isfile("phonopy_disp.yaml"):
                    print("ERROR! 'phonopy_disp.yaml' not found; cannot generate 'phonopy_params.yaml'.")
                    exit(1)
                if not os.path.isfile("vaspout-sposcar.h5"):
                    print("ERROR! 'vaspout-sposcar.h5' not found; cannot generate 'phonopy_params.yaml'.")
                    exit(1)
                vaspout_files = sorted(f for f in glob("vaspout-*.h5") if f != "vaspout-sposcar.h5")
                if not vaspout_files:
                    print("ERROR! No displacement 'vaspout-*.h5' files found; cannot generate 'phonopy_params.yaml'.")
                    exit(1)
                run_command(["phonopy-init", "--fz", "vaspout-sposcar.h5", *vaspout_files, "--sp"])

            run_command(["phonopy", "phonopy_params.yaml", "--writefc", "--full-fc"])
            if not os.path.isfile(input_fc_file):
                print(f"ERROR! Phonopy did not write '{input_fc_file}'.")
                exit(1)
    input_format = "hdf5" if input_fc_file.endswith(".hdf5") else "text"

    output_fc_file = argv[2] if len(argv) > 2 else (
    os.path.splitext(input_fc_file)[0] + "_rot" +
    (".hdf5" if input_format == "hdf5" else "")
    )
    output_format = "hdf5" if output_fc_file.endswith(".hdf5") else "text"

    cutoff_margin = 1e-3
    sum_rules = ("Huang", "Born-Huang")
    # ---------------------

    primitive = read_structure(primitive_file)
    supercell = read_structure(supercell_file)

    fc2 = read_phonopy_fc2(input_fc_file, input_format)
    cluster_space = build_cluster_space(primitive, supercell, cutoff_margin)
    force_constants = ForceConstants.from_arrays(supercell, fc2)
    parameters = project_fc2_to_parameters(force_constants, cluster_space)
    parameters_rot = apply_rotational_sum_rules(cluster_space, parameters, sum_rules)
    # Add only the rotational correction, so pairs beyond the cutoff are kept
    fc2_rot = fc2 + (parameters_to_force_constants(cluster_space, parameters_rot, supercell)
                     - parameters_to_force_constants(cluster_space, parameters, supercell))
    write_phonopy_fc2(fc2_rot, output_fc_file, output_format)


if __name__ == "__main__":
    main()
