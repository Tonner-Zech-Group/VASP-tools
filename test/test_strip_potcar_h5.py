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
        dyn["energies"].attrs["missing"] = np.nan  # NaN must compare equal to itself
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
        assert np.isnan(f["intermediate/ion_dynamics/energies"].attrs["missing"])
        link = f.get("results/alias", getlink=True)
        assert isinstance(link, h5py.SoftLink)
        assert link.path == "/intermediate/ion_dynamics/energies"


def test_plain_delete_leaves_bytes_and_rewrite_removes_them(vaspout):
    """Why the tool rewrites: h5py `del` leaves the POTCAR bytes in the file."""
    with h5py.File(vaspout, "a") as f:
        del f["input/potcar/content"]
    assert sp.scan_raw_bytes(str(vaspout))
    assert sp.strip_file(str(vaspout), check=True).licensed == ["<unlinked file space>"]
    rep = sp.strip_file(str(vaspout))
    assert rep.error is None
    assert sp.scan_raw_bytes(rep.output) == []


def test_unlinked_compressed_data_removed(tmp_path):
    """Compressed leftovers carry no plain-text markers; the rewrite still drops them."""
    path = tmp_path / "vaspout.h5"
    lines = np.array(FAKE_POTCAR.split(b"\n") * 50)
    with h5py.File(path, "w") as f:  # as VASP: POTCAR first, results after it
        ds = f.create_dataset("old", data=lines, chunks=(len(lines),), compression="gzip")
        _, chunk = ds.id.read_direct_chunk((0,))
        f["kept"] = np.arange(4)
    with h5py.File(path, "a") as f:  # deleted later, in a new session
        del f["old"]
    assert chunk in path.read_bytes()
    assert sp.scan_raw_bytes(str(path)) == []  # a byte scan cannot see it
    assert sp.strip_file(str(path), check=True).licensed == []
    rep = sp.strip_file(str(path))
    assert rep.error is None and rep.licensed == []
    assert chunk not in Path(rep.output).read_bytes()


def test_default_mode_never_overwrites(vaspout):
    other = vaspout.with_name("vaspout.stripped.h5")
    other.write_bytes(b"another calculation")
    rep = sp.strip_file(str(vaspout))
    assert rep.error and "already exists" in rep.error
    assert other.read_bytes() == b"another calculation"
    assert not list(vaspout.parent.glob(".strip_potcar_*"))


def test_hard_link_aliases_preserved(vaspout):
    with h5py.File(vaspout, "a") as f:
        f["results/forces_alias"] = f["intermediate/ion_dynamics/forces"]
        f["input/potcar/content_alias"] = f["input/potcar/content"]
        f["input/myself"] = f["input"]  # group linked into itself
    rep = sp.strip_file(str(vaspout))
    assert rep.error is None
    assert sp.scan_raw_bytes(rep.output) == []
    with h5py.File(rep.output) as f:
        assert f["results/forces_alias"].id == f["intermediate/ion_dynamics/forces"].id
        assert f["input/potcar/content_alias"].id == f["input/potcar/content"].id
        assert f["input/potcar/content"][()].startswith(sp.PLACEHOLDER_HEAD)
        assert f["input/myself"].id == f["input"].id


def test_dataset_compared_in_slices(vaspout, monkeypatch):
    monkeypatch.setattr(sp, "COMPARE_BYTES", 8)  # one 5x3 float row per slice
    copy = vaspout.with_name("copy.h5")
    copy.write_bytes(vaspout.read_bytes())
    name = "intermediate/ion_dynamics/forces"
    with h5py.File(vaspout) as a, h5py.File(copy, "a") as b:
        assert sp._same_dataset(a[name], b[name])
        b[name][6, 4, 2] += 1.0  # last slice only
        assert not sp._same_dataset(a[name], b[name])


def test_attribute_with_potcar_data(vaspout):
    with h5py.File(vaspout, "a") as f:
        f["original"].attrs["potcar"] = np.bytes_(FAKE_POTCAR)
    assert sp.main(["--check", str(vaspout)]) == 1
    rep = sp.strip_file(str(vaspout))
    assert rep.error and "attributes" in rep.error


def test_in_place_replaces_and_keeps_mode(vaspout):
    os.chmod(vaspout, 0o640)
    rep = sp.strip_file(str(vaspout), in_place=True)
    assert rep.error is None and rep.output == str(vaspout)
    assert sp.scan_raw_bytes(str(vaspout)) == []
    assert stat.S_IMODE(os.stat(vaspout).st_mode) == 0o640
    assert not list(vaspout.parent.glob(".strip_potcar_*"))
    rep = sp.strip_file(str(vaspout), in_place=True)  # second run: rewritten, still clean
    assert rep.error is None and rep.licensed == []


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


# --- cold-review findings ---------------------------------------------------

LONG = FAKE_POTCAR * 20


def _layouts():
    chars = np.frombuffer(LONG, dtype="S1")
    pad = (-len(LONG)) % 7
    blocks = np.frombuffer(LONG + b" " * pad, dtype="S7")
    rec = np.dtype([("txt", "S16"), ("n", "<i4")])
    recs = np.array([(LONG[i:i + 16], i) for i in range(0, len(LONG), 16)], dtype=rec)
    return {
        "S1_chars": {"data": chars, "compression": "gzip"},
        "uint8": {"data": np.frombuffer(LONG, dtype=np.uint8), "compression": "gzip"},
        "S7_blocks": {"data": blocks, "compression": "gzip"},
        "compound_field": {"data": recs, "compression": "gzip"},
    }


@pytest.mark.parametrize("layout", sorted(_layouts()))
def test_potcar_found_in_any_layout(tmp_path, layout):
    path = tmp_path / "vaspout.h5"
    with h5py.File(path, "w") as f:
        f.create_dataset("x", **_layouts()[layout])
        f["kept"] = np.arange(3)
    assert sp.scan_raw_bytes(str(path)) == []  # compressed: a byte scan sees nothing
    assert sp.main(["--check", str(path)]) == 1
    rep = sp.strip_file(str(path))
    assert rep.error is None and rep.licensed == ["x"]
    assert rep.titles == ["PAW_PBE Si 01Jan2000", "PAW_PBE H 01Jan2000"]
    with h5py.File(rep.output) as f:
        assert f["x"][()].startswith(sp.PLACEHOLDER_HEAD)
        assert np.array_equal(f["kept"][()], np.arange(3))


def test_vlen_uint8_found(tmp_path):
    path = tmp_path / "vaspout.h5"
    with h5py.File(path, "w") as f:
        ds = f.create_dataset("v", (2,), dtype=h5py.vlen_dtype(np.uint8))
        half = len(LONG) // 2
        ds[0] = np.frombuffer(LONG[:half], dtype=np.uint8)
        ds[1] = np.frombuffer(LONG[half:], dtype=np.uint8)
    assert sp.strip_file(str(path), check=True).licensed == ["v"]


def test_marker_split_between_scan_slices(tmp_path, monkeypatch):
    path = tmp_path / "vaspout.h5"
    with h5py.File(path, "w") as f:
        f.create_dataset("x", data=np.frombuffer(LONG, dtype=np.uint8), compression="gzip")
    monkeypatch.setattr(sp, "COMPARE_BYTES", 5)  # every marker crosses a slice
    assert sp.strip_file(str(path), check=True).licensed == ["x"]


def test_single_marker_is_not_potcar(vaspout):
    note = b"see the line 'End of Dataset' in the POTCAR format notes"
    with h5py.File(vaspout, "a") as f:
        f["original/note"] = np.bytes_(note)
    rep = sp.strip_file(str(vaspout), in_place=True)
    assert rep.error is None and rep.licensed == ["input/potcar/content"]
    with h5py.File(vaspout) as f:
        assert f["original/note"][()] == note


def test_titles_per_dataset(tmp_path):
    path = tmp_path / "vaspout.h5"
    si, h = (FAKE_BLOCK.replace(b"{el}", e) for e in (b"Si", b"H"))
    with h5py.File(path, "w") as f:
        f["a"] = np.bytes_(si)
        f["b"] = np.bytes_(h)
    rep = sp.strip_file(str(path))
    assert rep.titles == ["PAW_PBE Si 01Jan2000", "PAW_PBE H 01Jan2000"]
    with h5py.File(rep.output) as f:
        assert b"Si" in f["a"][()] and b"PAW_PBE H" not in f["a"][()]
        assert b"PAW_PBE H" in f["b"][()] and b"Si" not in f["b"][()]


@pytest.mark.parametrize("in_place", [False, True])
def test_user_block_kept(tmp_path, in_place):
    path = tmp_path / "vaspout.h5"
    with h5py.File(path, "w", userblock_size=512) as f:
        f["input/potcar/content"] = np.bytes_(FAKE_POTCAR)
    with open(path, "r+b") as fh:
        fh.write(b"user block text")
    rep = sp.strip_file(str(path), in_place=in_place)
    assert rep.error is None
    with h5py.File(rep.output) as f:
        assert f.userblock_size == 512
    assert Path(rep.output).read_bytes()[:15] == b"user block text"


def test_references_refused_cleanly(vaspout):
    with h5py.File(vaspout, "a") as f:
        f.attrs["ref"] = f["original"].ref
    before = vaspout.read_bytes()
    rep = sp.strip_file(str(vaspout), in_place=True)
    assert rep.error and "references" in rep.error and "/@ref" in rep.error
    assert vaspout.read_bytes() == before
    assert sp.strip_file(str(vaspout), check=True).licensed == ["input/potcar/content"]


def test_vlen_numeric_and_large_attribute(tmp_path):
    path = tmp_path / "vaspout.h5"
    with h5py.File(path, "w", libver="latest") as f:
        ds = f.create_dataset("v", (2,), dtype=h5py.vlen_dtype(np.int32))
        ds[0], ds[1] = np.arange(3), np.arange(5)
        f.create_group("g").attrs["big"] = np.arange(20000.0)  # dense attribute storage
    rep = sp.strip_file(str(path))
    assert rep.error is None
    with h5py.File(rep.output) as f:
        assert np.array_equal(f["v"][1], np.arange(5))
        assert np.array_equal(f["g"].attrs["big"], np.arange(20000.0))


def test_link_order_and_string_padding_kept(tmp_path):
    path = tmp_path / "vaspout.h5"
    with h5py.File(path, "w") as f:
        g = f.create_group("g", track_order=True)
        g["z"], g["a"] = 1, 2
        tid = h5py.h5t.C_S1.copy()
        tid.set_size(8)
        tid.set_strpad(h5py.h5t.STR_NULLTERM)
        g.attrs.create("nt", np.bytes_(b"abc"), dtype=h5py.Datatype(tid))
    rep = sp.strip_file(str(path))
    assert rep.error is None
    with h5py.File(rep.output) as f:
        assert list(f["g"]) == ["z", "a"]
        assert f["g"].attrs.get_id("nt").get_type().get_strpad() == h5py.h5t.STR_NULLTERM


def test_publish_never_overwrites(tmp_path, monkeypatch):
    tmp, target = tmp_path / "tmp.h5", tmp_path / "out.h5"
    tmp.write_bytes(b"new")
    target.write_bytes(b"old")
    with pytest.raises(RuntimeError, match="already exists"):
        sp._publish(str(tmp), str(target), replace=False)

    def no_links(*args):
        raise PermissionError("no hard links here")

    monkeypatch.setattr(sp.os, "link", no_links)
    with pytest.raises(RuntimeError, match="already exists"):
        sp._publish(str(tmp), str(target), replace=False)
    assert target.read_bytes() == b"old"
    target.unlink()
    sp._publish(str(tmp), str(target), replace=False)  # fallback without hard links
    assert target.read_bytes() == b"new" and not tmp.exists()


def test_placeholder_text_is_stable():
    """The licensed-content checker (work_in_progress#79) recognises stripped
    files by this text. Changing it needs a matching change there."""
    assert sp.PLACEHOLDER_HEAD == b"POTCAR data removed: VASP license, not redistributable."


@pytest.mark.parametrize("damage", ["truncated", "bad_signature"])
def test_unreadable_file_says_whether_potcar_is_visible(tmp_path, damage):
    path = make_vaspout(tmp_path / "vaspout.h5")
    raw = path.read_bytes()
    if damage == "truncated":
        path.write_bytes(raw[: len(raw) // 2])
        assert FAKE_POTCAR[:40] in path.read_bytes()  # POTCAR text sits in the kept half
    else:
        path.write_bytes(b"\0" * 8 + raw[8:])
    for check in (True, False):
        rep = sp.strip_file(str(path), check=check)
        assert "not readable as HDF5" in rep.error
        assert "its raw bytes hold POTCAR text" in rep.error
    assert not (tmp_path / "vaspout.stripped.h5").exists()

    clean = tmp_path / "clean.h5"
    clean.write_bytes(b"\0" * 64)
    rep = sp.strip_file(str(clean))
    assert "no POTCAR text visible" in rep.error and "unchecked" in rep.error
    rep = sp.strip_file(str(tmp_path / "missing.h5"))
    assert "not readable" not in rep.error  # a missing file keeps the plain error
