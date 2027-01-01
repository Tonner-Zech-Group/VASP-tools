"""vaspcheck must check SCF convergence of every ionic step and ionic convergence.

Before the fix vaspcheck.run() used ASE's Vasp.read_convergence(), which stops
at the first "aborting loop" line and never checks the ionic convergence when
the calculator was built with Vasp(directory=...) (IBRION/NSW stay None).
"""
from unittest.mock import MagicMock, patch

import pytest

# Parameter lines in the format VASP 5.4.4 writes them to OUTCAR.
_PARAMS_RELAX = (
    "   NSW    =     50    number of steps for IOM\n"
    "   IBRION =      2    ionic relax: 0-MD 1-quasi-New 2-CG\n"
)
_PARAMS_SINGLE_POINT = (
    "   NSW    =      0    number of steps for IOM\n"
    "   IBRION =     -1    ionic relax: 0-MD 1-quasi-New 2-CG\n"
)
_DASH = "-" * 39
_STEP_OK = (
    f"{_DASH} Iteration      {{n}}(   1)  {_DASH}\n"
    " DAV:   1    -0.100000E+03   some data\n"
    f"{'-' * 24} aborting loop because EDIFF is reached {'-' * 40}\n"
)
_STEP_FAILED = (
    f"{_DASH} Iteration      {{n}}(   1)  {_DASH}\n"
    " DAV:   1    -0.100000E+03   some data\n"
)
_IONIC_DONE = ("       reached required accuracy - stopping structural "
               "energy minimisation\n")


def _write(tmp_path, text):
    (tmp_path / "OUTCAR").write_text(text)
    return str(tmp_path)


def _run(path):
    from tools4vasp import vaspcheck
    with patch("tools4vasp.vaspcheck.Vasp", return_value=MagicMock()), \
         patch("tools4vasp.vaspcheck.check_vasp_electronic_entropy", return_value=None), \
         patch("builtins.print") as mock_print:
        vaspcheck.run(path)
    return " ".join(str(c) for c in mock_print.call_args_list)


def test_scf_failure_after_first_step_is_reported(tmp_path):
    text = (_PARAMS_RELAX + _STEP_OK.format(n=1) + _STEP_FAILED.format(n=2)
            + _STEP_OK.format(n=3) + _IONIC_DONE)
    printed = _run(_write(tmp_path, text))
    assert "No convergence issues" not in printed
    assert "SCF did not converge in ionic step(s) [2]" in printed


def test_unconverged_relaxation_is_reported(tmp_path):
    text = _PARAMS_RELAX + _STEP_OK.format(n=1) + _STEP_OK.format(n=2)
    printed = _run(_write(tmp_path, text))
    assert "No convergence issues" not in printed
    assert "Ionic relaxation did not converge" in printed


def test_converged_relaxation_passes(tmp_path):
    text = _PARAMS_RELAX + _STEP_OK.format(n=1) + _STEP_OK.format(n=2) + _IONIC_DONE
    assert "No convergence issues" in _run(_write(tmp_path, text))


def test_single_point_needs_no_ionic_message(tmp_path):
    text = _PARAMS_SINGLE_POINT + _STEP_OK.format(n=1)
    assert "No convergence issues" in _run(_write(tmp_path, text))


def test_check_vasp_convergence_missing_outcar(tmp_path):
    from tools4vasp.vaspcheck import check_vasp_convergence
    with pytest.raises(FileNotFoundError):
        check_vasp_convergence(str(tmp_path))
