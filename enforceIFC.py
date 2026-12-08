#!/usr/bin/env python

import os
import readline
import subprocess
from sys import argv, exit
from glob import glob
import h5py
import numpy as np
import yaml
from ase.io import read
from hiphive import ClusterSpace, ForceConstantPotential, enforce_rotational_sum_rules
from hiphive.force_constants import ForceConstants
from hiphive.cutoffs import estimate_maximum_cutoff
from hiphive.utilities import extract_parameters
from phonopy import Phonopy
from phonopy.structure.atoms import PhonopyAtoms
from phonopy.harmonic.force_constants import compact_fc_to_full_fc
from phonopy.file_IO import (parse_FORCE_CONSTANTS, read_force_constants_hdf5,
                             write_FORCE_CONSTANTS, write_force_constants_to_hdf5)


def usage():
    """Print usage information and exit."""
    print("""
Usage: enforceIFC.py <input FORCE_CONSTANTS>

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


def get_fc2_shape(fc_file, fc_format="text"):
    """
    Read the first two dimensions of an FC2 file without loading it.

    Parameters
    ----------
    fc_file : str
        Path to the force constants file.
    fc_format : str, optional
        File format, either 'text' or 'hdf5'. Default is 'text'.

    Returns
    -------
    tuple of int
        (rows, columns): (N, N) for full, (n_prim, N) for compact.
    """
    if fc_format == "hdf5":
        with h5py.File(fc_file, "r") as f:
            key = "fc2" if "fc2" in f else "force_constants"
            if key not in f:
                print(f"ERROR! No force constants found in '{fc_file}'.")
                exit(1)
            return tuple(f[key].shape[:2])
    with open(fc_file) as f:
        idx = [int(x) for x in f.readline().split()]
    return (idx[0], idx[0]) if len(idx) == 1 else tuple(idx[:2])


def get_phonopy_primitive(primitive, supercell):
    """
    Build the phonopy primitive cell that indexes compact force constants.

    The primitive matrix is read from a phonopy/phono3py yaml file in the
    working directory; if none is found, phonopy's 'auto' is assumed.

    Parameters
    ----------
    primitive : ase.Atoms
        Unit cell structure (POSCAR).
    supercell : ase.Atoms
        Supercell structure (SPOSCAR).

    Returns
    -------
    phonopy.structure.cells.Primitive
        Primitive cell with p2s_map referring to SPOSCAR atom indices.
    """
    primitive_matrix = None
    for yaml_file in ("phonopy_params.yaml", "phonopy_disp.yaml",
                      "phono3py_params.yaml", "phono3py_disp.yaml"):
        if os.path.isfile(yaml_file):
            with open(yaml_file) as f:
                primitive_matrix = yaml.safe_load(f).get("primitive_matrix")
            if primitive_matrix is not None:
                break
    if primitive_matrix is None:
        primitive_matrix = "auto"
        print("REMIND! No phonopy/phono3py yaml with 'primitive_matrix' found; phonopy 'auto' primitive is assumed.")

    unitcell = PhonopyAtoms(symbols=primitive.get_chemical_symbols(), cell=primitive.cell[:],
                            scaled_positions=primitive.get_scaled_positions())
    supercell_matrix = np.rint(np.linalg.solve(primitive.cell[:].T, supercell.cell[:].T)).astype(int)
    phonon = Phonopy(unitcell, supercell_matrix=supercell_matrix,
                     primitive_matrix=primitive_matrix, log_level=0)
    diff = phonon.supercell.scaled_positions - supercell.get_scaled_positions()
    if len(phonon.supercell) != len(supercell) or not np.allclose(diff - np.rint(diff), 0, atol=1e-5):
        print("ERROR! SPOSCAR does not match the supercell built from POSCAR.")
        exit(1)
    return phonon.primitive


def read_phonopy_fc2(fc_file, fc_format="text", p2s_map=None):
    """
    Read phonopy FC2 force constants from a file.

    Parameters
    ----------
    fc_file : str
        Path to the force constants file.
    fc_format : str, optional
        File format, either 'text' or 'hdf5'. Default is 'text'.
    p2s_map : numpy.ndarray, optional
        Primitive-to-supercell map, checked against compact files.

    Returns
    -------
    numpy.ndarray
        Force constants array, (N, N, 3, 3) or compact (n_prim, N, 3, 3).
    """
    try:
        if fc_format == "hdf5":
            return read_force_constants_hdf5(fc_file, p2s_map=p2s_map)
        return parse_FORCE_CONSTANTS(fc_file, p2s_map=p2s_map)
    except RuntimeError:
        print(f"ERROR! Compact force constants in '{fc_file}' do not match the phonopy primitive cell.")
        exit(1)


def ask_output_layout():
    """
    Prompt for the output force constants layout.

    Returns
    -------
    bool
        True for compact, False for full.
    """
    while True:
        choice = input("Output layout (1 = full, 2 = compact): ").strip()
        if choice in ("1", "2"):
            return choice == "2"
        print("ERROR! Enter 1 or 2.")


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


def write_phonopy_fc2(fc2, fc_file, fc_format="text", p2s_map=None):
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
    p2s_map : numpy.ndarray, optional
        Primitive-to-supercell map; if given, the compact layout is written.
    """
    if p2s_map is not None:
        fc2 = fc2[p2s_map]
    if fc_format == "hdf5":
        write_force_constants_to_hdf5(fc2, fc_file, p2s_map=p2s_map,
                                      physical_unit="eV/angstrom^2", compression="gzip")
    else:
        write_FORCE_CONSTANTS(fc2, fc_file, p2s_map=p2s_map)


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
    if '-h' in argv or '--help' in argv or len(argv) > 2:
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
    fc_format = "hdf5" if input_fc_file.endswith(".hdf5") else "text"

    # Output replaces the input file; the original is kept as <name>_old<ext>
    root, ext = os.path.splitext(input_fc_file)
    old_fc_file = root + "_old" + ext
    if os.path.exists(old_fc_file):
        print(f"ERROR! '{old_fc_file}' already exists; rename or remove it first.")
        exit(1)

    cutoff_margin = 1e-3
    sum_rules = ("Huang", "Born-Huang")
    # ---------------------

    primitive = read_structure(primitive_file)
    supercell = read_structure(supercell_file)

    n_rows, n_cols = get_fc2_shape(input_fc_file, fc_format)
    if n_cols != len(supercell):
        print(f"ERROR! '{input_fc_file}' has {n_cols} supercell atoms but SPOSCAR has {len(supercell)}.")
        exit(1)
    input_compact = n_rows != n_cols
    print(f"Input force constants: {'compact' if input_compact else 'full'} ({n_rows} x {n_cols})")
    output_compact = ask_output_layout()

    p2s_map = None
    if input_compact or output_compact:
        phonopy_primitive = get_phonopy_primitive(primitive, supercell)
        p2s_map = phonopy_primitive.p2s_map
    fc2 = read_phonopy_fc2(input_fc_file, fc_format, p2s_map)
    if input_compact:
        fc2 = compact_fc_to_full_fc(phonopy_primitive, fc2)

    cluster_space = build_cluster_space(primitive, supercell, cutoff_margin)
    force_constants = ForceConstants.from_arrays(supercell, fc2)
    parameters = project_fc2_to_parameters(force_constants, cluster_space)
    parameters_rot = apply_rotational_sum_rules(cluster_space, parameters, sum_rules)
    # Add only the rotational correction, so pairs beyond the cutoff are kept
    fc2_rot = fc2 + (parameters_to_force_constants(cluster_space, parameters_rot, supercell)
                     - parameters_to_force_constants(cluster_space, parameters, supercell))

    # Write to a temporary file first, so the original is never lost on failure
    tmp_fc_file = input_fc_file + ".tmp"
    write_phonopy_fc2(fc2_rot, tmp_fc_file, fc_format, p2s_map if output_compact else None)
    os.rename(input_fc_file, old_fc_file)
    os.rename(tmp_fc_file, input_fc_file)
    print(f"REMIND! Original force constants renamed to '{old_fc_file}'; "
          f"corrected {'compact' if output_compact else 'full'} force constants written to '{input_fc_file}'.")


if __name__ == "__main__":
    main()
