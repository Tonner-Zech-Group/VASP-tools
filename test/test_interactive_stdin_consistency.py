"""write_interactive_stdin must refuse a series VASP would misread.

In interactive mode VASP takes species and lattice from the POSCAR and reads
only fractional positions from stdin.
"""
import pytest
from ase import Atoms

from tools4vasp.vaspsetup import VaspSetupError, write_interactive_stdin


def _atoms(symbols, cell=10.0, shift=0.0):
    return Atoms(symbols, positions=[[shift, 0, 0], [1.5 + shift, 0, 0]],
                 cell=[cell, cell, cell], pbc=True)


def test_different_species_order_is_refused(tmp_path):
    out = tmp_path / "stdin"
    with pytest.raises(VaspSetupError, match="species order"):
        write_interactive_stdin([_atoms("SiH"), _atoms("HSi")], out)
    assert not out.exists()


def test_different_cell_is_refused(tmp_path):
    out = tmp_path / "stdin"
    with pytest.raises(VaspSetupError, match="different cell"):
        write_interactive_stdin([_atoms("SiH"), _atoms("SiH", cell=12.0)], out)
    assert not out.exists()


def test_same_species_and_cell_with_moved_atoms_is_written(tmp_path):
    out = tmp_path / "stdin"
    assert write_interactive_stdin([_atoms("SiH"), _atoms("SiH", shift=0.3)], out) == 1
