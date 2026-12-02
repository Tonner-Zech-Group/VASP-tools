"""Tests for strip_potcar_h5 on a synthetic vaspout.h5 (fake POTCAR text, no licensed data)."""
import os
import stat
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

h5py = pytest.importorskip("h5py")
from tools4vasp import strip_potcar_h5 as sp

# Fake POTCAR text: it carries the structure and markers VASP writes, but no real data.
FAKE_BLOCK = (b"  PAW_PBE {el} 01Jan2000\n   4.0\n parameters from PSCTR are:\n"
              b"   VRHFIN ={el}: s2p2\n   TITEL  = PAW_PBE {el} 01Jan2000\n"
              b"   1.0 2.0 3.0\n local part\n   0.1 0.2\n End of Dataset\n")
FAKE_POTCAR = b"".join(FAKE_BLOCK.replace(b"{el}", e) for e in (b"Si", b"H"))


def make_vaspout(path: Path) -> Path:
    with h5py.File(path, "w") as f:
        f.attrs["note"] = "root attribute"
        pot = f.create_group("input/potcar")
        pot["content"] = np.bytes_(FAKE_POTCAR)
        pot["potentialtyp"] = np.bytes_(b"PBE")
        f["input/poscar/ion_types"] = np.array([b"Si", b"H"])
        f["input/poscar/ion_sha256"] = np.array([b"ab" * 32, b"cd" * 32])
        f["original/incar/content"] = np.bytes_(b"ENCUT = 400\n")
        dyn = f.create_group("intermediate/ion_dynamics")
        dyn.create_dataset("forces", data=np.random.default_rng(0).normal(size=(7, 5, 3)),
                           chunks=(2, 5, 3), compression="gzip")
        dyn["forces"].attrs["unit"] = "eV/A"
        dyn["energies"] = np.array([[-1.0, np.nan, -3.0]])
        f["results/alias"] = h5py.SoftLink("/intermediate/ion_dynamics/energies")
    return path


@pytest.fixture
def vaspout(tmp_path):
    return make_vaspout(tmp_path / "vaspout.h5")


def test_strip_writes_clean_sibling(vaspout):
    rep = sp.strip_file(str(vaspout))
    assert rep.error is None
    assert rep.licensed == ["input/potcar/content"]
    assert rep.titles == ["PAW_PBE Si 01Jan2000", "PAW_PBE H 01Jan2000"]
    out = vaspout.with_name("vaspout.stripped.h5")
    assert rep.output == str(out)
    assert sp.scan_raw_bytes(str(vaspout))  # original untouched
    assert sp.scan_raw_bytes(str(out)) == []
    with h5py.File(out) as f, h5py.File(vaspout) as g:
        text = f["input/potcar/content"][()]
        assert text.startswith(sp.PLACEHOLDER_HEAD)
        assert b" POTCAR:    PAW_PBE H 01Jan2000" in text
        assert f["input/potcar/potentialtyp"][()] == b"PBE"
        assert np.array_equal(f["input/poscar/ion_sha256"][()], g["input/poscar/ion_sha256"][()])
        forces = f["intermediate/ion_dynamics/forces"]
        assert forces.chunks == (2, 5, 3) and forces.compression == "gzip"
        assert np.array_equal(forces[()], g["intermediate/ion_dynamics/forces"][()])
        assert forces.attrs["unit"] == "eV/A"
        assert f.attrs["note"] == "root attribute"
        link = f.get("results/alias", getlink=True)
        assert isinstance(link, h5py.SoftLink)
        assert link.path == "/intermediate/ion_dynamics/energies"


def test_plain_delete_leaves_bytes_and_is_detected(vaspout):
    """Why the tool rewrites: h5py `del` leaves the POTCAR bytes in the file."""
    with h5py.File(vaspout, "a") as f:
        del f["input/potcar/content"]
    assert sp.scan_raw_bytes(str(vaspout))
    assert sp.strip_file(str(vaspout), check=True).licensed == ["<unlinked file space>"]
    rep = sp.strip_file(str(vaspout))
    assert rep.error and "h5repack" in rep.error


def test_in_place_replaces_and_keeps_mode(vaspout):
    os.chmod(vaspout, 0o640)
    rep = sp.strip_file(str(vaspout), in_place=True)
    assert rep.error is None and rep.output == str(vaspout)
    assert sp.scan_raw_bytes(str(vaspout)) == []
    assert stat.S_IMODE(os.stat(vaspout).st_mode) == 0o640
    assert not list(vaspout.parent.glob(".strip_potcar_*"))
    assert sp.strip_file(str(vaspout)).licensed == []  # second run: clean, no output
    assert not vaspout.with_name("vaspout.stripped.h5").exists()


def test_in_place_refuses_hard_link_and_symlink(vaspout, tmp_path):
    os.link(vaspout, tmp_path / "other.h5")
    rep = sp.strip_file(str(vaspout), in_place=True)
    assert rep.error and "hard links" in rep.error
    link = tmp_path / "link.h5"
    link.symlink_to("other.h5")
    os.unlink(vaspout)
    rep = sp.strip_file(str(link), in_place=True)
    assert rep.error and "symlink" in rep.error
    assert sp.scan_raw_bytes(str(tmp_path / "other.h5"))  # nothing changed


def test_main_exit_codes(vaspout, tmp_path, capsys):
    assert sp.main(["--check", str(vaspout)]) == 1
    assert not vaspout.with_name("vaspout.stripped.h5").exists()
    assert sp.main([str(vaspout)]) == 0
    assert sp.main(["--check", str(vaspout.with_name("vaspout.stripped.h5"))]) == 0
    assert sp.main([str(tmp_path / "missing.h5")]) == 2
    out = capsys.readouterr()
    assert "POTCAR  " in out.out and "FAILED" in out.err


def test_main_reads_sys_argv(vaspout):
    with patch("sys.argv", ["strip-potcar-h5", "--check", str(vaspout)]):
        assert sp.main() == 1


def test_run_without_h5py(vaspout, capsys):
    with patch.object(sp, "h5py", None):
        assert sp.run([str(vaspout)]) == 2
    assert "tools4vasp[h5]" in capsys.readouterr().err
