"""patch_runscript(require=...) must judge the patched script, not the template."""
import pytest

from tools4vasp.vaspsetup import (
    REQUIRED_SBATCH,
    SITE_SBATCH,
    VaspSetupError,
    patch_runscript,
)

TEMPLATE = """\
#!/bin/bash
#SBATCH --job-name=vasp-run
#SBATCH --output=slurm-vasp-run-%j.out
#SBATCH --mail-user=someone@uni-leipzig.de
##SBATCH --licenses=horse #ZIH block, commented out
srun vasp_std
"""


def test_replacement_that_activates_a_required_directive_passes(tmp_path):
    template = tmp_path / "vasp.run.template"
    template.write_text(TEMPLATE)
    dest = patch_runscript(
        template, tmp_path / "vasp.run",
        {"##SBATCH --licenses=": "#SBATCH --licenses=horse"},
        require=REQUIRED_SBATCH + SITE_SBATCH["zih"])
    assert "#SBATCH --licenses=horse" in dest.read_text().splitlines()


def test_replacement_that_removes_a_required_directive_fails(tmp_path):
    template = tmp_path / "vasp.run.template"
    template.write_text(TEMPLATE)
    with pytest.raises(VaspSetupError, match=r"--mail-user="):
        patch_runscript(template, tmp_path / "vasp.run",
                        {"#SBATCH --mail-user=": "##SBATCH --mail-user=off"},
                        require=REQUIRED_SBATCH)
    assert not (tmp_path / "vasp.run").exists()
