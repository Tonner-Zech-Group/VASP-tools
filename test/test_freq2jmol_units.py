"""freq2jmol must print wavenumbers in cm-1, not energies in eV."""
from unittest.mock import MagicMock, patch

import numpy as np


def _run(tmp_path, monkeypatch, frequencies_cm):
    from tools4vasp import freq2jmol
    monkeypatch.chdir(tmp_path)
    vibs = MagicMock()
    freqs = np.asarray(frequencies_cm, dtype=complex)
    vibs.get_frequencies.return_value = freqs
    vibs.get_energies.return_value = freqs * 1.239841984e-4   # eV per cm-1
    vibs.iter_animated_mode.return_value = []
    calc = MagicMock()
    calc.get_vibrations.return_value = vibs
    with patch("tools4vasp.freq2jmol.Vasp", return_value=calc), \
         patch("sys.argv", ["freq2jmol"]), \
         patch("builtins.print") as mock_print:
        freq2jmol.main()
    return [str(c.args[0]) for c in mock_print.call_args_list]


def test_real_mode_printed_in_wavenumbers(tmp_path, monkeypatch):
    lines = _run(tmp_path, monkeypatch, [4407.2])
    assert lines == ["Frequency #001:    4407.20  cm-1"]


def test_imaginary_mode_marked_with_i(tmp_path, monkeypatch):
    lines = _run(tmp_path, monkeypatch, [512.3j, 1000.0])
    assert lines[0] == "Frequency #001:     512.30i cm-1"
    assert lines[1] == "Frequency #002:    1000.00  cm-1"
