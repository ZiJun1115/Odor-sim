"""M5 测试：参数扫描（流量 × 管长）与 Streamlit 界面冒烟测试。"""

from pathlib import Path

import numpy as np
import pytest

from odor_sim.simulate import TrialSetup
from odor_sim.sweep import feasible, sweep_flow_length

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def grid():
    setup = TrialSetup.from_default_config()
    return sweep_flow_length(setup, flows_lpm=[2.0, 4.0], lengths_m=[0.5, 1.0], n_mc=60, seed=0)


def test_sweep_shape_and_columns(grid):
    assert len(grid) == 4
    for col in ("flow_lpm", "length_m", "onset_mean", "onset_std", "rise_mean", "t50_mean", "re"):
        assert col in grid.columns


def test_sweep_physical_trends(grid):
    """管越长起始越晚，流量越大起始越早。"""
    g = grid.set_index(["flow_lpm", "length_m"])
    for q in (2.0, 4.0):
        assert g.loc[(q, 1.0), "onset_mean"] > g.loc[(q, 0.5), "onset_mean"]
    for L in (0.5, 1.0):
        assert g.loc[(4.0, L), "onset_mean"] < g.loc[(2.0, L), "onset_mean"]


def test_feasible_respects_threshold(grid):
    thr = float(np.median(grid["onset_std"]))
    ok = feasible(grid, jitter_max=thr)
    assert (ok["onset_std"] <= thr).all()
    assert len(ok) == int((grid["onset_std"] <= thr).sum())


def test_streamlit_app_runs_without_exception():
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=300)
    at.run()
    assert not at.exception, [e.value for e in at.exception]
