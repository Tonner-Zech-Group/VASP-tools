"""get_nfree_delta must read NFREE/POTIM from INCARs rendered by vaspsetup."""
import pytest

from tools4vasp.split_vasp_freq import get_nfree_delta
from tools4vasp.vaspsetup import render_incar

TEMPLATE = "ENCUT = 400\nIBRION = 5\nNSW = 1\nNFREE = 2\nPOTIM = 0.015\n"


def test_rendered_overrides_are_read(tmp_path):
    (tmp_path / "INCAR.template").write_text(TEMPLATE)
    render_incar(tmp_path / "INCAR.template", tmp_path / "INCAR",
                 overrides={"NFREE": ("4", "four displacements"),
                            "POTIM": ("0.01", "smaller step")})
    assert get_nfree_delta(str(tmp_path / "INCAR"), verbose=False) == (4, pytest.approx(0.01))


def test_comments_and_inline_comments_are_ignored(tmp_path):
    incar = tmp_path / "INCAR"
    incar.write_text("# NFREE: 2 or 4 displacements, POTIM: step in A\n"
                     "NFREE = 2 # central differences\nPOTIM = 0.02 ! step\n")
    assert get_nfree_delta(str(incar), verbose=False) == (2, pytest.approx(0.02))


def test_missing_nfree_still_raises(tmp_path):
    incar = tmp_path / "INCAR"
    incar.write_text("POTIM = 0.02\n")
    with pytest.raises(RuntimeError, match="NFREE"):
        get_nfree_delta(str(incar), verbose=False)
