"""vasplint gaps found in review: each test breaks a clean directory in one way.

The fixtures are self-contained (no POTCAR content: the stand-in datasets carry
only the section lines the checks look at).
"""
from tools4vasp.vasplint import lint

POSCAR = """\
Si H
 1.0
    10.0 0.0 0.0
    0.0 10.0 0.0
    0.0 0.0 10.0
 Si  H
  1   1
Direct
  0.0 0.0 0.0
  0.1 0.0 0.0
"""
INCAR = "System = test\nENCUT = 400\nIBRION = -1\nNSW = 0\n"
KPOINTS = "auto\n0\nGamma\n2 2 1\n0 0 0\n"
JOB = """\
#!/bin/bash
#SBATCH --job-name=test-run
#SBATCH --output=slurm-test-run-%j.out
#SBATCH --mail-user={mail}
#SBATCH --licenses=horse
srun vasp_std
"""
DATASET = """\
 PAW_PBE {el} 01Jan2000
   TITEL  = PAW_PBE {el} 01Jan2000
   ENMAX  =  250.000
{data}End of Dataset
"""
GOOD_JOB = JOB.format(mail="someone@uni-leipzig.de")


def _run_dir(tmp_path, incar=INCAR, job=GOOD_JOB, data=" local part\n"):
    d = tmp_path / "run"
    d.mkdir()
    (d / "INCAR").write_text(incar)
    (d / "POSCAR").write_text(POSCAR)
    (d / "POTCAR").write_text("".join(DATASET.format(el=el, data=data)
                                      for el in ("Si", "H")))
    (d / "KPOINTS").write_text(KPOINTS)
    if job is not None:
        (d / "vasp.run").write_text(job)
    return d


def _errors(result, check):
    return [f for f in result["findings"]
            if f["level"] == "error" and f["check"] == check]


def test_baseline_is_clean(tmp_path):
    result = lint(_run_dir(tmp_path))
    assert result["findings"] == [], result["findings"]


# -- POTCAR without pseudopotential data ------------------------------------

def test_placeholder_potcar_is_an_error(tmp_path):
    result = lint(_run_dir(tmp_path, data=""))
    errors = _errors(result, "potcar")
    assert len(errors) == 1, result["findings"]
    assert "PAW_PBE Si 01Jan2000" in errors[0]["message"]
    assert "PAW_PBE H 01Jan2000" in errors[0]["message"]


def test_one_empty_dataset_is_named(tmp_path):
    d = _run_dir(tmp_path)
    (d / "POTCAR").write_text(DATASET.format(el="Si", data=" local part\n")
                              + DATASET.format(el="H", data=""))
    errors = _errors(lint(d), "potcar")
    assert len(errors) == 1
    assert "H 01Jan2000" in errors[0]["message"]
    assert "Si 01Jan2000" not in errors[0]["message"]


# -- template placeholder left in the job script ----------------------------

def test_change_me_mail_address_is_an_error(tmp_path):
    result = lint(_run_dir(tmp_path, job=JOB.format(mail="CHANGE-ME@example.org")))
    errors = _errors(result, "job_script")
    assert len(errors) == 1, result["findings"]
    assert "CHANGE-ME@example.org" in errors[0]["message"]


def test_commented_out_change_me_is_ignored(tmp_path):
    job = GOOD_JOB.replace("srun", "##SBATCH -A CHANGE-ME #project\nsrun")
    assert _errors(lint(_run_dir(tmp_path, job=job)), "job_script") == []


# -- no job script although site directives were required -------------------

def test_missing_job_script_with_site_rules_is_an_error(tmp_path):
    result = lint(_run_dir(tmp_path, job=None), require=("--licenses=",))
    errors = _errors(result, "job_script")
    assert len(errors) == 1, result["findings"]
    assert "--licenses=" in errors[0]["message"]


def test_missing_job_script_without_site_rules_stays_a_skip(tmp_path):
    result = lint(_run_dir(tmp_path, job=None))
    assert result["findings"] == [], result["findings"]
    assert any(note.startswith("job_script:") for note in result["skipped"])


# -- transition-state tags in a single-point INCAR --------------------------

def test_images_in_a_single_point_incar_is_refused(tmp_path):
    result = lint(_run_dir(tmp_path, incar=INCAR + "IMAGES = 5\n"))
    assert result["run_type"] == "single_point"
    errors = _errors(result, "run_type")
    assert len(errors) == 1, result["findings"]
    assert "IMAGES = 5" in errors[0]["message"]
    assert _errors(result, "neb") == []


def test_images_refused_even_with_image_directories(tmp_path):
    d = _run_dir(tmp_path, incar=INCAR + "IMAGES = 1\n")
    for name in ("00", "01", "02"):
        (d / name).mkdir()
        (d / name / "POSCAR").write_text(POSCAR)
    result = lint(d)
    assert result["errors"] == 1
    assert "IMAGES = 1" in _errors(result, "run_type")[0]["message"]


def test_ichain_dimer_in_a_single_point_incar_is_refused(tmp_path):
    result = lint(_run_dir(tmp_path, incar=INCAR + "ICHAIN = 2\n"))
    assert result["run_type"] == "single_point"
    assert "ICHAIN = 2" in _errors(result, "run_type")[0]["message"]


def test_a_real_band_is_still_a_band():
    from tools4vasp.vasplint import infer_run_type
    assert infer_run_type({"IMAGES": "5", "IBRION": "3", "NSW": "200"}) == "neb"
    assert infer_run_type({"IMAGES": "5"}) == "neb"
    assert infer_run_type({"ICHAIN": "2", "IBRION": "3", "NSW": "100"}) == "dimer"
