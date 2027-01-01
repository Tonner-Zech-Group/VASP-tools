"""plot_fe plots the absolute energy, so its axis must not say Delta E."""
from unittest.mock import patch

import matplotlib.pyplot as plt


def test_energy_axis_label_matches_plotted_values(tmp_path):
    from tools4vasp.vaspGetEF import plot_fe
    combined = {"energy": [-812.41, -812.93, -813.02], "force": [0.9, 0.2, 0.01]}
    with patch.object(plt, "close"):
        plot_fe(combined, str(tmp_path / "fe.png"))
    ax = plt.gcf().axes[0]
    plt.close("all")
    assert list(ax.lines[0].get_ydata()) == combined["energy"]
    assert "Delta" not in ax.get_ylabel()
    assert ax.get_ylabel() == "$E$ [eV]"
