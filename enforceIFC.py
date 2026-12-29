#!/usr/bin/env python

import os
import subprocess
from sys import argv, exit
from glob import glob
import h5py
import numpy as np
from ase.io import read
from hiphive import ClusterSpace, ForceConstantPotential, enforce_rotational_sum_rules
from hiphive.force_constants import ForceConstants
from hiphive.cutoffs import estimate_maximum_cutoff
from hiphive.utilities import extract_parameters
from phonopy import Phonopy
from phonopy.structure.atoms import PhonopyAtoms
from phonopy.harmonic.force_constants import compact_fc_to_full_fc
from phonopy.interface.symfc import symmetrize_by_projector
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
    exit(0 if '-h' in argv or '--help' in argv else 1)


def run_command(command):
    """Run a phonopy command; stop if it is not installed or fails."""
    try:
        subprocess.run(command, check=True)
    except FileNotFoundError:
        print(f"ERROR! '{command[0]}' was not found. Check that phonopy is installed.")
        exit(1)
    except subprocess.CalledProcessError as err:
        print(f"ERROR! '{' '.join(command)}' failed (exit code {err.returncode}).")
        exit(1)


def generate_force_constants():
    """Write FORCE_CONSTANTS with phonopy; phonopy_params.yaml is made first if it is missing."""
    if not os.path.isfile("phonopy_params.yaml"):
        for needed in ("phonopy_disp.yaml", "vaspout-sposcar.h5"):
            if not os.path.isfile(needed):
                print(f"ERROR! '{needed}' not found; cannot generate 'phonopy_params.yaml'.")
                exit(1)
        # Shorter names first, so that 10 comes after 9
        vaspout_files = sorted(set(glob("vaspout-*.h5")) - {"vaspout-sposcar.h5"}, key=lambda f: (len(f), f))
        if not vaspout_files:
            print("ERROR! No displacement 'vaspout-*.h5' files found; cannot generate 'phonopy_params.yaml'.")
            exit(1)
        run_command(["phonopy-init", "--fz", "vaspout-sposcar.h5", *vaspout_files, "--sp"])
    run_command(["phonopy", "phonopy_params.yaml", "--writefc", "--full-fc"])
    if not os.path.isfile("FORCE_CONSTANTS"):
        print("ERROR! Phonopy did not write 'FORCE_CONSTANTS'.")
        exit(1)


def read_primitive_matrix():
    """Read primitive_matrix from the first phonopy/phono3py yaml file that has it, or return 'auto'."""
    for yaml_file in ("phonopy_params.yaml", "phonopy_disp.yaml", "phono3py_params.yaml", "phono3py_disp.yaml"):
        if os.path.isfile(yaml_file):
            with open(yaml_file) as f:
                for line in f:
                    if line.startswith("primitive_matrix:"):
                        return [[float(x) for x in next(f).split("[")[1].split("]")[0].split(",")] for _ in range(3)]
    print("REMIND! No phonopy/phono3py yaml with 'primitive_matrix' found; phonopy 'auto' primitive is assumed.")
    return "auto"


def to_phonopy(atoms):
    """Convert ase.Atoms to PhonopyAtoms."""
    return PhonopyAtoms(symbols=atoms.get_chemical_symbols(), cell=atoms.cell[:],
                        scaled_positions=atoms.get_scaled_positions())


def get_phonopy_primitive(unitcell, supercell):
    """Return the phonopy primitive cell; its p2s_map gives the SPOSCAR atom of each compact row."""
    supercell_matrix = np.rint(np.linalg.solve(unitcell.cell[:].T, supercell.cell[:].T)).astype(int)
    phonon = Phonopy(to_phonopy(unitcell), supercell_matrix=supercell_matrix,
                     primitive_matrix=read_primitive_matrix(), log_level=0)
    diff = phonon.supercell.scaled_positions - supercell.get_scaled_positions()
    if len(phonon.supercell) != len(supercell) or not np.allclose(diff - np.rint(diff), 0, atol=1e-5):
        print("ERROR! SPOSCAR does not match the supercell built from POSCAR.")
        exit(1)
    return phonon.primitive


def main():
    """Correct IFC2 with the rotational sum rules; format and layout (full or compact) of the input are kept."""
    if '-h' in argv or '--help' in argv or len(argv) > 2:
        usage()

    for name, filename in (("Primitive", "POSCAR"), ("Supercell", "SPOSCAR")):
        if not os.path.isfile(filename):
            print(f"ERROR! {name} structure file '{filename}' not found.")
            exit(1)
    fc_file = argv[1] if len(argv) > 1 else "FORCE_CONSTANTS"
    if len(argv) > 1 and not os.path.isfile(fc_file):
        print(f"ERROR! Input force constants file '{fc_file}' not found.")
        exit(1)
    # The output replaces the input file; the original is kept as <name>_old<ext>
    old_file = "_old".join(os.path.splitext(fc_file))
    if os.path.exists(old_file):
        print(f"ERROR! '{old_file}' already exists; rename or remove it first.")
        exit(1)
    if not os.path.isfile(fc_file):
        generate_force_constants()

    unitcell, supercell = read("POSCAR"), read("SPOSCAR")
    is_hdf5 = h5py.is_hdf5(fc_file)
    read_fc2 = read_force_constants_hdf5 if is_hdf5 else parse_FORCE_CONSTANTS
    try:
        fc2 = np.asarray_chkfinite(read_fc2(fc_file))
    except (OSError, RuntimeError, ValueError, IndexError):
        print(f"ERROR! No force constants found in '{fc_file}', or the file is broken.")
        exit(1)
    if fc2.shape[1] != len(supercell):
        print(f"ERROR! '{fc_file}' has {fc2.shape[1]} supercell atoms but SPOSCAR has {len(supercell)}.")
        exit(1)
    p2s_map = None
    if len(fc2) != len(supercell):
        try:
            primitive = get_phonopy_primitive(unitcell, supercell)
            p2s_map = primitive.p2s_map
            read_fc2(fc_file, p2s_map=p2s_map)
            fc2 = compact_fc_to_full_fc(primitive, fc2.reshape(len(p2s_map), len(supercell), 3, 3))
        except (RuntimeError, ValueError):
            print(f"ERROR! Compact force constants in '{fc_file}' do not match the phonopy primitive cell.")
            exit(1)

    # IFC2 in the atom order of SPOSCAR follow its symmetry (deviation below 1 %)
    deviation = np.linalg.norm(fc2 - symmetrize_by_projector(to_phonopy(supercell), fc2, 2)) / np.linalg.norm(fc2)

    try:
        # The margin must be larger than symprec of hiPhive (1e-5): a shell can lie exactly at the maximum cutoff
        cluster_space = ClusterSpace(unitcell, [estimate_maximum_cutoff(supercell) - 1e-3])
        parameters = extract_parameters(ForceConstants.from_arrays(supercell, fc2), cluster_space)
    except Exception as err:
        print(f"ERROR! hiPhive cannot use this POSCAR and SPOSCAR: {err}")
        exit(1)
    correction = enforce_rotational_sum_rules(cluster_space, parameters, ["Huang", "Born-Huang"]) - parameters
    # Only the correction is added, so pairs beyond the cutoff are kept
    fc2 = fc2 + ForceConstantPotential(cluster_space, correction).get_force_constants(supercell).get_fc_array(order=2)

    # Write to a temporary file first, so the original is never lost
    tmp_file = fc_file + ".tmp"
    if p2s_map is not None:
        fc2 = fc2[p2s_map]
    if is_hdf5:
        write_force_constants_to_hdf5(fc2, tmp_file, p2s_map=p2s_map, physical_unit="eV/angstrom^2", compression="gzip")
    else:
        write_FORCE_CONSTANTS(fc2, tmp_file, p2s_map=p2s_map)
    os.rename(fc_file, old_file)
    os.rename(tmp_file, fc_file)
    print(f"REMIND! Original force constants renamed to '{old_file}'; "
          f"corrected force constants written to '{fc_file}'.")
    if deviation > 0.05:
        print(f"WARNING! '{old_file}' does not follow the symmetry of SPOSCAR (deviation {100 * deviation:.1f} %), so the "
              "result may be wrong.\nThe atom order must be the same; use the SPOSCAR written by phonopy/phono3py.")


if __name__ == "__main__":
    main()
