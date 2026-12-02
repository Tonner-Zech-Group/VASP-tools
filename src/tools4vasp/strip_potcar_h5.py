#!/usr/bin/env python3
"""Remove the licensed POTCAR data from VASP HDF5 output (vaspout.h5).

VASP 6 writes the complete POTCAR text of every species into vaspout.h5
(``/input/potcar/content``). POTCAR data falls under the VASP license and
must not be published. This tool rewrites each file without it and keeps
everything else unchanged.

What is removed
    Every string dataset whose content contains POTCAR data markers. In
    the VASP 6 layout this is ``/input/potcar/content``. The dataset stays
    in place, with a short placeholder text that lists the potentials in
    the form OUTCAR uses (``POTCAR:    PAW_PBE Si 05Jan2001``), so readers
    that expect the dataset still find it.
What is kept
    All other datasets, groups, attributes and links, bit for bit, with
    their dtype, chunking and compression. Also ``potentialtyp``,
    ``ion_types`` and the ``ion_sha256`` POTCAR hashes: they identify the
    potentials but contain none of the data.

Why every file is rewritten
    Deleting an HDF5 object only unlinks it: its bytes stay in the file,
    possibly compressed and so invisible to a byte scan. The tool therefore
    always copies the reachable objects into a new file, also when it finds
    no linked POTCAR data, compares the copy with the source object by
    object, and scans its raw bytes for POTCAR markers before it uses it.

Usage
    strip-potcar-h5 FILE [FILE ...]               # writes FILE stem + .stripped.h5
    strip-potcar-h5 --in-place FILE [FILE ...]    # replaces FILE
    strip-potcar-h5 --check FILE [FILE ...]       # report only, write nothing

The default mode never replaces an existing file. ``--check`` sees linked
POTCAR data and uncompressed leftovers, not compressed unlinked data: only
the rewrite guarantees a clean file.

Needs h5py: ``pip install tools4vasp[h5]``.

Exit codes: 0 success (or --check: all clean), 1 --check found POTCAR
data, 2 usage error or at least one file failed.
"""
from __future__ import annotations

import argparse
import os
import re
import shutil
import sys
import tempfile
from dataclasses import dataclass, field

import numpy as np

try:
    import h5py
except ImportError:  # optional dependency: pip install tools4vasp[h5]
    h5py = None

# Markers of POTCAR *data*, the same as in the group's licensed-content
# checker (work_in_progress: reviewer_container/scripts/check_licensed_content.py).
# An OUTCAR only echoes the title lines and contains none of them.
POTCAR_MARKERS = (b"parameters from PSCTR are:", b"End of Dataset", b"\n local part")
TITEL_RE = re.compile(rb"TITEL\s*=\s*([^\n]*)")
PLACEHOLDER_HEAD = b"POTCAR data removed: VASP license, not redistributable."
OUTPUT_SUFFIX = ".stripped.h5"
SCAN_CHUNK = 16 * 1024 * 1024
#: Bytes per slice when the copy is compared with the source.
COMPARE_BYTES = 64 * 1024 * 1024


@dataclass
class Report:
    path: str
    licensed: list[str] = field(default_factory=list)  # where POTCAR data was found
    titles: list[str] = field(default_factory=list)
    output: str | None = None
    error: str | None = None


# --- detection ------------------------------------------------------------

def _as_bytes(value) -> bytes:
    """Concatenate all string content of a dataset or attribute value."""
    if isinstance(value, bytes):
        return value
    if isinstance(value, str):
        return value.encode("utf-8", "surrogateescape")
    if isinstance(value, np.ndarray) and value.dtype.kind in "SUO":
        return b"\n".join(_as_bytes(v) for v in value.flat)
    return b""


def _has_potcar(blob: bytes) -> bool:
    return any(m in blob for m in POTCAR_MARKERS)


def _is_string(dtype) -> bool:
    return dtype.kind in "SU" or h5py.check_string_dtype(dtype) is not None


def find_licensed(f: h5py.File) -> tuple[list[str], list[str], list[str]]:
    """Return (datasets with POTCAR data, attributes with POTCAR data, TITELs)."""
    datasets, attributes, titles = [], [], []

    def check_attrs(name, obj):
        for key, val in obj.attrs.items():
            if _has_potcar(_as_bytes(val)):
                attributes.append(f"{name}@{key}")

    def visit(name, obj):
        check_attrs(name, obj)
        if isinstance(obj, h5py.Dataset) and _is_string(obj.dtype):
            blob = _as_bytes(obj[()])
            if _has_potcar(blob):
                datasets.append(name)
                titles.extend(t.strip().decode("ascii", "replace")
                              for t in TITEL_RE.findall(blob))

    check_attrs("/", f)
    f.visititems(visit)
    return datasets, attributes, titles


def scan_raw_bytes(path: str) -> list[bytes]:
    """Return the POTCAR markers present anywhere in the raw file bytes."""
    found, overlap = set(), max(len(m) for m in POTCAR_MARKERS) - 1
    tail = b""
    with open(path, "rb") as fh:
        while chunk := fh.read(SCAN_CHUNK):
            window = tail + chunk
            found.update(m for m in POTCAR_MARKERS if m in window)
            tail = window[-overlap:]
    return sorted(found)


# --- rewriting ------------------------------------------------------------

def placeholder(titles: list[str]) -> bytes:
    lines = [PLACEHOLDER_HEAD, b"Potentials used (as listed in OUTCAR):"]
    lines += [f" POTCAR:    {t}".encode("ascii", "replace") for t in titles]
    return b"\n".join(lines) + b"\n"


def _copy_attrs(src, dst) -> None:
    for key in src.attrs:
        dst.attrs.create(key, src.attrs[key], dtype=src.attrs.get_id(key).dtype)


def _copy_group(src: h5py.Group, dst: h5py.Group, licensed: set, text: bytes,
                copied: dict) -> None:
    """Copy src into dst member by member, replacing licensed datasets.

    ``licensed`` holds the object IDs of the datasets to replace; ``copied``
    maps each source object ID already copied to its path in dst, so a second
    hard link to an object (or a group linked into itself) becomes a link to
    the copy instead of a second copy.
    """
    for name in src:
        link = src.get(name, getlink=True)
        if isinstance(link, h5py.SoftLink):
            dst[name] = h5py.SoftLink(link.path)
            continue
        if isinstance(link, h5py.ExternalLink):
            dst[name] = h5py.ExternalLink(link.filename, link.path)
            continue
        obj = src[name]
        if obj.id in copied:
            dst[name] = dst.file[copied[obj.id]]
            continue
        if isinstance(obj, h5py.Group):
            sub = dst.create_group(name)
            copied[obj.id] = sub.name
            _copy_attrs(obj, sub)
            _copy_group(obj, sub, licensed, text, copied)
        elif obj.id in licensed:
            new = dst.create_dataset(name, data=np.bytes_(text))
            _copy_attrs(obj, new)
            copied[obj.id] = new.name
        else:
            # H5Ocopy: keeps dtype, layout, chunking, filters and attributes.
            src.copy(obj, dst, name=name)
            copied[obj.id] = dst[name].name


def _same(a, b) -> bool:
    """Bit-exact comparison of two values read from HDF5 (NaN equals NaN)."""
    if isinstance(a, h5py.Empty) or isinstance(b, h5py.Empty):
        return isinstance(a, h5py.Empty) and isinstance(b, h5py.Empty) and a.dtype == b.dtype
    a, b = np.asarray(a), np.asarray(b)
    if a.dtype != b.dtype or a.shape != b.shape:
        return False
    if a.dtype.hasobject:  # variable-length strings: no NaN, compare by value
        return bool(np.array_equal(a, b))
    return a.tobytes() == b.tobytes()


def _same_dataset(a: h5py.Dataset, b: h5py.Dataset) -> bool:
    """Compare two datasets in slices of at most about COMPARE_BYTES."""
    if a.shape is None or a.ndim == 0 or a.size == 0:
        return _same(a[()], b[()])
    row = max(1, a.dtype.itemsize * (a.size // a.shape[0]))
    step = max(1, COMPARE_BYTES // row)
    return all(_same(a[i:i + step], b[i:i + step]) for i in range(0, a.shape[0], step))


def _verify(src_path: str, out_path: str, licensed: set[str]) -> None:
    """Raise if the output differs from the source anywhere but the licensed datasets."""
    with h5py.File(src_path, "r") as a, h5py.File(out_path, "r") as b:
        names_a, names_b = [], []
        a.visit(names_a.append)
        b.visit(names_b.append)
        if names_a != names_b:
            raise RuntimeError("object list changed during the copy")
        for name in ["/"] + names_a:
            oa, ob = a[name], b[name]
            if type(oa) is not type(ob):
                raise RuntimeError(f"{name}: object type changed")
            if sorted(oa.attrs) != sorted(ob.attrs) or not all(
                    _same(oa.attrs[k], ob.attrs[k]) for k in oa.attrs):
                raise RuntimeError(f"{name}: attributes changed")
            if isinstance(oa, h5py.Dataset) and name not in licensed:
                if (oa.dtype != ob.dtype or oa.shape != ob.shape
                        or oa.chunks != ob.chunks or oa.compression != ob.compression):
                    raise RuntimeError(f"{name}: dtype or layout changed")
                if not _same_dataset(oa, ob):
                    raise RuntimeError(f"{name}: data changed")
    left = scan_raw_bytes(out_path)
    if left:
        raise RuntimeError(f"POTCAR markers still in the raw bytes: {left}")


def _publish(tmp: str, target: str, replace: bool) -> None:
    """Move tmp to target; without ``replace`` never overwrite an existing path."""
    if replace:
        os.replace(tmp, target)
        return
    try:
        os.link(tmp, target)  # atomic, fails if target exists
    except FileExistsError:
        raise RuntimeError(f"{target} already exists; remove it first") from None
    except OSError:  # file system without hard links
        if os.path.lexists(target):
            raise RuntimeError(f"{target} already exists; remove it first") from None
        os.replace(tmp, target)
        return
    os.unlink(tmp)


def strip_file(path: str, in_place: bool = False, check: bool = False) -> Report:
    rep = Report(path)
    try:
        with h5py.File(path, "r") as f:
            datasets, attributes, rep.titles = find_licensed(f)
        rep.licensed = datasets + attributes
        if not rep.licensed and scan_raw_bytes(path):
            # Data from an earlier, unlinked object: h5py cannot see it.
            rep.licensed = ["<unlinked file space>"]
        if check:
            return rep
        if attributes:
            raise RuntimeError(f"POTCAR data in attributes, not handled: {attributes}")
        if in_place:
            if os.path.islink(path):
                raise RuntimeError("is a symlink; run on the target file instead")
            if os.stat(path).st_nlink > 1:
                raise RuntimeError(
                    f"has {os.stat(path).st_nlink} hard links: the other names would "
                    "keep the POTCAR data. Run without --in-place, or copy the file first")
            target = path
        else:
            target = (path[:-3] if path.endswith(".h5") else path) + OUTPUT_SUFFIX
            if os.path.lexists(target):
                raise RuntimeError(f"{target} already exists; remove it first")
        fd, tmp = tempfile.mkstemp(prefix=".strip_potcar_", suffix=".h5",
                                   dir=os.path.dirname(os.path.abspath(target)))
        os.close(fd)
        try:
            with h5py.File(path, "r") as src, h5py.File(tmp, "w") as dst:
                _copy_attrs(src, dst)
                licensed_ids = {src[d].id for d in datasets}
                _copy_group(src, dst, licensed_ids, placeholder(rep.titles), {src.id: "/"})
            _verify(path, tmp, set(datasets))
            shutil.copymode(path, tmp)
            _publish(tmp, target, replace=in_place)
        except BaseException:
            if os.path.exists(tmp):
                os.unlink(tmp)
            raise
        rep.output = target
    except Exception as exc:  # noqa: BLE001 - report per file, go on with the rest
        rep.error = str(exc)
    return rep


def run(files: list[str], in_place: bool = False, check: bool = False) -> int:
    """Strip (or with ``check`` only report) each file; return the exit code."""
    if h5py is None:
        print("strip-potcar-h5 needs h5py: pip install tools4vasp[h5]", file=sys.stderr)
        return 2
    failed = found = 0
    for path in files:
        rep = strip_file(path, in_place=in_place, check=check)
        what = ", ".join(rep.licensed) or "no POTCAR data"
        if rep.error:
            failed += 1
            print(f"FAILED  {path}: {rep.error}", file=sys.stderr)
        elif check and not rep.licensed:
            print(f"clean   {path}")
        elif check:
            found += 1
            print(f"POTCAR  {path}: {what} ({', '.join(rep.titles)})")
        elif not rep.licensed:
            print(f"copied  {path} -> {rep.output}: no POTCAR data found, rewritten anyway")
        else:
            print(f"cleaned {path} -> {rep.output}: removed {what}")
    if failed:
        return 2
    return 1 if found else 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="Remove licensed POTCAR data from VASP HDF5 output (vaspout.h5).",
        epilog="Example: strip-potcar-h5 --check */vaspout.h5")
    ap.add_argument("files", nargs="+", metavar="FILE", help="vaspout.h5 file(s)")
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--in-place", action="store_true",
                      help="replace each FILE (refuses symlinks and hard-linked files)")
    mode.add_argument("--check", action="store_true",
                      help="only report, write nothing; exit 1 if POTCAR data is found "
                           "(cannot see compressed unlinked data; the rewrite removes it)")
    args = ap.parse_args(argv)
    return run(args.files, in_place=args.in_place, check=args.check)


if __name__ == "__main__":
    sys.exit(main())
