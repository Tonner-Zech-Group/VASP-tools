"""getPOTCAR.sh must run on bash 3.2 (macOS) and keep its -r table.

bash 3.2 has no associative arrays (declare -A) and no case-modifying
expansions (${var,,}); both arrived in bash 4.0. No bash 3.2 runs in CI, so
the first test checks the constructs and the second pins the -r choice for
every element.
"""
import re
import shutil
import subprocess
from pathlib import Path

import pytest

SCRIPT = (Path(__file__).resolve().parents[1]
          / "src" / "tools4vasp" / "bash_scripts" / "getPOTCAR.sh")

RECOMMENDED = {
    "": "H He Be B C N O F Ne Mg Al Si P S Cl Ar Fe Co Ni Cu Zn As Se Br Kr Pd Ag "
        "Cd Sb Te I Xe La Ce Re Os Ir Pt Au Hg At Rn Ac Th Pa U Np Pu Am Cm Cf",
    "_sv": "Li K Ca Sc Ti V Rb Sr Y Zr Nb Mo Cs Ba W Fr Ra",
    "_pv": "Na Cr Mn Tc Ru Rh Hf Ta",
    "_d": "Ga Ge In Sn Tl Pb Bi Po",
    "_2": "Eu Yb",
    "_3": "Pr Nd Pm Sm Gd Tb Dy Ho Er Tm Lu",
}


def test_no_bash4_only_constructs():
    code = "\n".join(line.split("#")[0] for line in SCRIPT.read_text().splitlines())
    assert "declare -A" not in code
    assert not re.search(r"\$\{[A-Za-z_][A-Za-z0-9_]*(,,|\^\^)", code)


@pytest.mark.skipif(shutil.which("bash") is None, reason="needs bash")
def test_recommended_extensions_for_every_element(tmp_path):
    pp = tmp_path / "potpaw_PBE.64"
    for ext, elements in RECOMMENDED.items():
        for el in elements.split():
            for flavour in ("", ext):
                d = pp / f"{el}{flavour}"
                d.mkdir(parents=True, exist_ok=True)
                (d / "POTCAR").write_text(f"{el}{flavour}\n")
    expected = [f"{el}{ext}" for ext, elements in RECOMMENDED.items()
                for el in elements.split()]
    symbols = [e.split("_")[0] for e in expected]
    run = tmp_path / "run"
    run.mkdir()
    (run / "POSCAR").write_text(
        "test\n1.0\n10 0 0\n0 10 0\n0 0 10\n" + " ".join(symbols) + "\n"
        + " ".join("1" for _ in symbols) + "\nDirect\n")
    proc = subprocess.run(["bash", str(SCRIPT), "-r"], cwd=run, capture_output=True,
                          text=True, env={"VASP_PP_PATH": str(pp), "PATH": "/usr/bin:/bin"},
                          check=False)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert (run / "POTCAR").read_text().split() == expected
