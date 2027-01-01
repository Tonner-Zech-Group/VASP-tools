"""continuation_dir must not leave an empty destination after a refused render."""
import pytest

from tools4vasp.vaspsetup import VaspSetupError, continuation_dir

CONTCAR = "Si\n1.0\n5 0 0\n0 5 0\n0 0 5\nSi\n1\nDirect\n0 0 0\n"
OUTCAR = (" reached required accuracy - stopping structural energy minimisation\n"
          " General timing and accounting informations for this job:\n")


def _source(tmp_path):
    src = tmp_path / "relax1"
    src.mkdir()
    (src / "INCAR").write_text("ENCUT = 400\nIBRION = 2\nNSW = 100\n")
    (src / "CONTCAR").write_text(CONTCAR)
    (src / "OUTCAR").write_text(OUTCAR)
    return src


def test_override_without_reason_leaves_nothing(tmp_path):
    src = _source(tmp_path)
    dest = tmp_path / "new" / "relax2"
    with pytest.raises(VaspSetupError, match="reason"):
        continuation_dir(src, dest, incar_overrides={"NSW": "200"})
    assert not (tmp_path / "new").exists()


def test_wrong_run_type_leaves_nothing(tmp_path):
    src = _source(tmp_path)
    dest = tmp_path / "relax2"
    with pytest.raises(VaspSetupError, match="does not fit run type"):
        continuation_dir(src, dest, run_type="single_point")
    assert not dest.exists()


def test_existing_empty_destination_is_kept(tmp_path):
    src = _source(tmp_path)
    dest = tmp_path / "relax2"
    dest.mkdir()
    with pytest.raises(VaspSetupError):
        continuation_dir(src, dest, run_type="single_point")
    assert dest.is_dir()
