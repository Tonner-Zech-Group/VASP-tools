#!/usr/bin/env python3
import argparse

from ase.calculators.vasp import Vasp

# needs os.environ["VASP_PP_PATH"] to point to potcar files


def main():
    """Write JMol-compatible xyz files for each vibrational mode."""
    parser = argparse.ArgumentParser(
        description="Write JMol-compatible xyz files for visualisation of VASP vibrational "
                    "modes. Requires the VASP_PP_PATH environment variable to point to your "
                    "POTCAR files.",
        epilog="Example: freq2jmol --directory ./freq_calc")
    parser.add_argument("--directory", type=str, default="./",
                        help="VASP calculation directory (default: ./)")
    args = parser.parse_args()

    calc = Vasp(restart=True, directory=args.directory)
    vibs = calc.get_vibrations()
    vibs.write_jmol()

    # get_energies() is in eV; get_frequencies() is the same in cm-1. An
    # imaginary mode comes back as a purely imaginary number.
    frequencies = vibs.get_frequencies()
    nVibs = len(frequencies)
    for i in range(nVibs):
        with open(f"vib-{i + 1:03d}.xyz", "w") as f:
            for frame in vibs.iter_animated_mode(i):
                frame.write(f, format="extxyz")
        freq = complex(frequencies[i])
        value = (f"{freq.imag:10.2f}i" if abs(freq.imag) > abs(freq.real)
                 else f"{freq.real:10.2f} ")
        print(f"Frequency #{i + 1:03d}: {value} cm-1")


if __name__ == "__main__":
    main()
