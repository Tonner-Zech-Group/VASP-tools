#!/usr/bin/env python3
"""Remove the licensed POTCAR data from VASP HDF5 output (vaspout.h5).

VASP 6 writes the complete POTCAR text of every species into vaspout.h5
(``/input/potcar/content``). POTCAR data falls under the VASP license and
must not be published. This tool rewrites each file without it and keeps
everything else unchanged.

What is removed
    Every dataset whose content holds POTCAR data: at least two of the
    POTCAR data markers, or one marker and a ``TITEL`` line. Every dataset
    is read in full (decompressed) and scanned whatever its type: strings,
    bytes, opaque data, compound fields, variable-length data. In the VASP 6
    layout only ``/input/potcar/content`` matches. The dataset stays in
    place, with a short placeholder text that lists its own potentials in
    the form OUTCAR uses (``POTCAR:    PAW_PBE Si 05Jan2001``), so readers
    that expect the dataset still find it.
What is kept
    All other datasets, groups, attributes and links with byte-identical
    values, the same datatypes (string padding included), chunking,
    compression, link creation order and user block. Also ``potentialtyp``,
    ``ion_types`` and the ``ion_sha256`` POTCAR hashes: they identify the
    potentials but contain none of the data. Not kept: attribute creation
    order and the internal file layout.

Why every file is rewritten
    Deleting an HDF5 object only unlinks it: its bytes stay in the file,
    possibly compressed and so invisible to a byte scan. The tool therefore
    always copies the reachable objects into a new file, also when it finds
    no linked POTCAR data, compares the copy with the source object by
    object, and scans its raw bytes for POTCAR markers before it uses it.

Not supported (the file is refused, nothing is written)
    POTCAR data in attributes, and object or region references (these
    include dimension scales). VASP writes neither. Files h5py cannot read
    (truncated or corrupted): the error says whether their raw bytes show
    POTCAR text. Such a file cannot be cleaned; regenerate it or leave it out.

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
TITEL = b"TITEL"
#: A title is single-space separated words ("PAW_PBE Si 05Jan2001"); the next
#: POTCAR line starts with several spaces, so the match also ends there when
#: the newlines are missing.
TITEL_RE = re.compile(rb"TITEL\s*=\s*([^\s\x00]+(?: [^\s\x00]+)*)")
PLACEHOLDER_HEAD = b"POTCAR data removed: VASP license, not redistributable."
OUTPUT_SUFFIX = ".stripped.h5"
SCAN_CHUNK = 16 * 1024 * 1024
#: Bytes per slice when a dataset is scanned or compared with its copy.
COMPARE_BYTES = 64 * 1024 * 1024
_OVERLAP = max(len(t) for t in POTCAR_MARKERS + (TITEL,)) - 1
#: HDF5 superblock version -> lowest library version that writes it.
_SUPERBLOCK_LIBVER = {0: "earliest", 1: "earliest", 2: "v108", 3: "v110"}


@dataclass
class Report:
    path: str
    licensed: list[str] = field(default_factory=list)  # where POTCAR data was found
    titles: list[str] = field(default_factory=list)
    output: str | None = None
    error: str | None = None


@dataclass
class Findings:
    datasets: dict = field(default_factory=dict)  # path -> list of TITELs
    attributes: list = field(default_factory=list)  # "path@name"
    references: list = field(default_factory=list)  # objects holding references

    @property
    def titles(self) -> list[str]:
        return list(dict.fromkeys(t for ts in self.datasets.values() for t in ts))


# --- detection ------------------------------------------------------------

def is_potcar(tokens) -> bool:
    """POTCAR data: two data markers, or one marker and a TITEL line."""
    markers = set(tokens) & set(POTCAR_MARKERS)
    return len(markers) >= 2 or (bool(markers) and TITEL in tokens)


def _tokens(blob: bytes) -> set:
    return {t for t in POTCAR_MARKERS + (TITEL,) if t in blob}


def _element_bytes(x) -> bytes:
    """Bytes of one element of an object array (variable-length data)."""
    if x is None:
        return b""
    if isinstance(x, bytes):
        return x
    if isinstance(x, str):
        return x.encode("utf-8", "surrogateescape")
    if isinstance(x, (np.ndarray, np.generic)):
        return b"".join(_blobs(x))
    if isinstance(x, (h5py.Reference, h5py.RegionReference)):
        return b""  # an address, no content
    raise TypeError(f"cannot scan an element of type {type(x).__name__}")


def _blobs(value) -> list[bytes]:
    """Byte strings that together hold all content of a value read from HDF5.

    Several views of the same data, so that text split over elements is
    found both when it is stored contiguously (a character or byte array)
    and when every element is one line without its newline.
    """
    if value is None or isinstance(value, h5py.Empty):
        return []
    if isinstance(value, (bytes, str)):
        return [_element_bytes(value)]
    arr = np.asarray(value)
    if arr.dtype.names:
        out = []
        for name in arr.dtype.names:
            out += _blobs(arr[name])
        return out
    if arr.dtype.hasobject:
        parts = [_element_bytes(x) for x in arr.flat]
        return [b"".join(parts), b"\n".join(parts)]
    if arr.dtype.kind == "U":
        parts = [s.encode("utf-8", "surrogateescape") for s in arr.ravel().tolist()]
        return [b"".join(parts), b"\n".join(parts)]
    out = [np.ascontiguousarray(arr).tobytes()]
    if arr.dtype.kind == "S" and arr.size > 1:
        out.append(b"\n".join(arr.ravel().tolist()))
    return out


def _clean_titles(titles: list[str]) -> list[str]:
    """Unique titles, without fragments cut short by an element boundary."""
    unique = list(dict.fromkeys(titles))
    return [t for t in unique if not any(u != t and u.startswith(t) for u in unique)]


def _scan_value(value, tokens: set, titles: list) -> None:
    for blob in _blobs(value):
        tokens |= _tokens(blob)
        titles += [t.strip().decode("ascii", "replace") for t in TITEL_RE.findall(blob)]


def _slices(ds):
    """Read a dataset whole if small, else in slices along the first axis."""
    if ds.shape is None or ds.ndim == 0 or ds.size == 0:
        yield ds[()]
        return
    row = max(1, ds.dtype.itemsize * (ds.size // ds.shape[0]))
    step = max(1, COMPARE_BYTES // row)
    for i in range(0, ds.shape[0], step):
        yield ds[i:i + step]


def _scan_dataset(ds) -> tuple[set, list]:
    tokens, titles, tails = set(), [], []
    for part in _slices(ds):
        blobs = _blobs(part)
        tails += [b""] * (len(blobs) - len(tails))
        for i, blob in enumerate(blobs):
            window = tails[i] + blob  # markers split between two slices
            tokens |= _tokens(window)
            titles += [t.strip().decode("ascii", "replace") for t in TITEL_RE.findall(blob)]
            tails[i] = window[-_OVERLAP:]
    return tokens, _clean_titles(titles)


def _has_refs(dtype) -> bool:
    if h5py.check_ref_dtype(dtype) is not None:
        return True
    if dtype.names:
        return any(_has_refs(dtype.fields[n][0]) for n in dtype.names)
    if dtype.subdtype is not None:
        return _has_refs(dtype.subdtype[0])
    base = h5py.check_vlen_dtype(dtype)
    return base is not None and base is not str and base is not bytes and _has_refs(base)


def find_licensed(f) -> Findings:
    """Scan every attribute and dataset of an open file for POTCAR data."""
    res = Findings()

    def check_attrs(name, obj):
        for key in obj.attrs:
            if _has_refs(obj.attrs.get_id(key).dtype):
                res.references.append(f"{name}@{key}")
            tokens = set()
            _scan_value(obj.attrs[key], tokens, [])
            if is_potcar(tokens):
                res.attributes.append(f"{name}@{key}")

    def visit(name, obj):
        check_attrs(name, obj)
        if isinstance(obj, h5py.Dataset):
            if _has_refs(obj.dtype):
                res.references.append(name)
            tokens, titles = _scan_dataset(obj)
            if is_potcar(tokens):
                res.datasets[name] = titles

    check_attrs("/", f)
    f.visititems(visit)
    return res


def scan_raw_bytes(path: str) -> list[bytes]:
    """Return the POTCAR markers and TITEL found anywhere in the raw file bytes."""
    found, tail = set(), b""
    with open(path, "rb") as fh:
        while chunk := fh.read(SCAN_CHUNK):
            window = tail + chunk
            found |= _tokens(window)
            tail = window[-_OVERLAP:]
    return sorted(found)


def _unreadable(path: str, exc: OSError) -> str:
    """Error text for a file h5py cannot read: say whether POTCAR text is visible."""
    msg = f"not readable as HDF5 ({exc}); "
    if is_potcar(scan_raw_bytes(path)):
        return msg + ("its raw bytes hold POTCAR text: do not publish it, "
                      "regenerate the file or leave it out")
    return msg + ("no POTCAR text visible in its raw bytes, but compressed data "
                  "cannot be checked: do not publish it unchecked")


# --- rewriting ------------------------------------------------------------

def placeholder(titles: list[str]) -> bytes:
    lines = [PLACEHOLDER_HEAD, b"Potentials used (as listed in OUTCAR):"]
    lines += [f" POTCAR:    {t}".encode("ascii", "replace") for t in titles]
    return b"\n".join(lines) + b"\n"


def _tracks_order(group) -> bool:
    plist = group.id.get_create_plist()
    return bool(plist.get_link_creation_order() & h5py.h5p.CRT_ORDER_TRACKED)


def _libver_low(path: str, userblock: int) -> str:
    """Lowest library version that writes the source's superblock version."""
    with open(path, "rb") as fh:
        fh.seek(userblock + 8)
        version = fh.read(1)
    return _SUPERBLOCK_LIBVER.get(version[0] if version else 0, "latest")


def _copy_attrs(src, dst) -> None:
    for key in src.attrs:
        ftype = src.attrs.get_id(key).get_type()  # keeps string padding etc.
        dst.attrs.create(key, src.attrs[key], dtype=h5py.Datatype(ftype))


def _copy_group(src, dst, licensed: dict, copied: dict) -> None:
    """Copy src into dst member by member, replacing licensed datasets.

    ``licensed`` maps the object IDs of the datasets to replace to their
    placeholder text; ``copied`` maps each source object ID already copied
    to its path in dst, so a second hard link to an object (or a group
    linked into itself) becomes a link to the copy instead of a second copy.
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
            sub = dst.create_group(name, track_order=_tracks_order(obj))
            copied[obj.id] = sub.name
            _copy_attrs(obj, sub)
            _copy_group(obj, sub, licensed, copied)
        elif obj.id in licensed:
            new = dst.create_dataset(name, data=np.bytes_(licensed[obj.id]))
            _copy_attrs(obj, new)
            copied[obj.id] = new.name
        else:
            # H5Ocopy: keeps dtype, layout, chunking, filters and attributes.
            src.copy(obj, dst, name=name)
            copied[obj.id] = dst[name].name


def _same_element(x, y) -> bool:
    if isinstance(x, (np.ndarray, np.generic)) or isinstance(y, (np.ndarray, np.generic)):
        return _same(x, y)
    return type(x) is type(y) and x == y


def _same(a, b) -> bool:
    """Byte-identical comparison of two values read from HDF5 (NaN equals NaN)."""
    if isinstance(a, h5py.Empty) or isinstance(b, h5py.Empty):
        return isinstance(a, h5py.Empty) and isinstance(b, h5py.Empty) and a.dtype == b.dtype
    a, b = np.asarray(a), np.asarray(b)
    if a.dtype != b.dtype or a.shape != b.shape:
        return False
    if a.dtype.names and a.dtype.hasobject:
        return all(_same(a[n], b[n]) for n in a.dtype.names)
    if a.dtype.hasobject:  # variable-length data: compare element by element
        return all(_same_element(x, y) for x, y in zip(a.flat, b.flat))
    return a.tobytes() == b.tobytes()


def _same_dataset(a, b) -> bool:
    """Compare two datasets in slices of at most about COMPARE_BYTES."""
    return all(_same(x, y) for x, y in zip(_slices(a), _slices(b)))


def _verify(src_path: str, out_path: str, licensed: set[str]) -> None:
    """Raise if the output differs from the source anywhere but the licensed datasets."""
    with h5py.File(src_path, "r") as a, h5py.File(out_path, "r") as b:
        if a.userblock_size != b.userblock_size:
            raise RuntimeError("user block size changed")
        names_a, names_b = [], []
        a.visit(names_a.append)
        b.visit(names_b.append)
        if names_a != names_b:
            raise RuntimeError("object list changed during the copy")
        for name in ["/"] + names_a:
            oa, ob = a[name], b[name]
            if type(oa) is not type(ob):
                raise RuntimeError(f"{name}: object type changed")
            if isinstance(oa, h5py.Group) and _tracks_order(oa) != _tracks_order(ob):
                raise RuntimeError(f"{name}: link creation order changed")
            if sorted(oa.attrs) != sorted(ob.attrs) or not all(
                    oa.attrs.get_id(k).get_type() == ob.attrs.get_id(k).get_type()
                    and _same(oa.attrs[k], ob.attrs[k]) for k in oa.attrs):
                raise RuntimeError(f"{name}: attributes changed")
            if isinstance(oa, h5py.Dataset) and name not in licensed:
                if (oa.id.get_type() != ob.id.get_type() or oa.shape != ob.shape
                        or oa.chunks != ob.chunks or oa.compression != ob.compression):
                    raise RuntimeError(f"{name}: datatype or layout changed")
                if not _same_dataset(oa, ob):
                    raise RuntimeError(f"{name}: data changed")
        userblock = a.userblock_size
    if userblock:
        with open(src_path, "rb") as fa, open(out_path, "rb") as fb:
            if fa.read(userblock) != fb.read(userblock):
                raise RuntimeError("user block changed")
    left = scan_raw_bytes(out_path)
    if is_potcar(left):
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


def _rewrite(path: str, tmp: str, found: Findings) -> None:
    with h5py.File(path, "r") as src:
        userblock = src.userblock_size
        low = _libver_low(path, userblock)
        with h5py.File(tmp, "w", userblock_size=userblock, libver=(low, "latest"),
                       track_order=_tracks_order(src["/"])) as dst:
            _copy_attrs(src, dst)
            licensed = {src[d].id: placeholder(t) for d, t in found.datasets.items()}
            _copy_group(src, dst, licensed, {src.id: "/"})
    if userblock:
        with open(path, "rb") as fs, open(tmp, "r+b") as ft:
            ft.write(fs.read(userblock))


def strip_file(path: str, in_place: bool = False, check: bool = False) -> Report:
    rep = Report(path)
    try:
        try:
            with h5py.File(path, "r") as f:
                found = find_licensed(f)
        except OSError as exc:  # corrupted or truncated file
            if not os.path.isfile(path):
                raise
            raise RuntimeError(_unreadable(path, exc)) from exc
        rep.titles = found.titles
        rep.licensed = list(found.datasets) + found.attributes
        if not rep.licensed and is_potcar(scan_raw_bytes(path)):
            # Data from an earlier, unlinked object: h5py cannot see it.
            rep.licensed = ["<unlinked file space>"]
        if check:
            return rep
        if found.attributes:
            raise RuntimeError(f"POTCAR data in attributes, not handled: {found.attributes}")
        if found.references:
            raise RuntimeError("object or region references (or dimension scales) "
                               f"are not supported: {found.references}")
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
            _rewrite(path, tmp, found)
            _verify(path, tmp, set(found.datasets))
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
