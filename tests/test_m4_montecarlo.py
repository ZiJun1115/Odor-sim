"""M4 测试：气味预设（蒸气压、温度依赖）、蒙特卡洛与指标统计。

M2 遗漏的"气味预设与 Clarke–Glew 蒸气压"在本里程碑补上。
"""

import math

import numpy as np
import pytest

from odor_sim.breathing import BreathParams
from odor_sim.odorants import load_odorants, saturation_ppm, temperature_amplitude_sd, vapor_pressure
from odor_sim.simulate import TrialSetup, monte_carlo
from odor_sim.trigger import TriggerParams

OD = load_odorants()


# ---------------------------------------------------------------------------
# 气味预设
# ---------------------------------------------------------------------------

def test_menthol_crystal_vapor_pressure_matches_measurements():
    """[1] Table 7 实测（α 晶体与少量液相共存）：298.15 K 5.04 Pa，293.14 K 2.83 Pa。
    Clarke–Glew 拟合对应纯 α 晶体，与共存态实测略有差别，容差取 5%。"""
    m = OD["menthol_crystal"]
    assert vapor_pressure(m, 298.15) == pytest.approx(5.04, rel=0.05)
    assert vapor_pressure(m, 293.14) == pytest.approx(2.83, rel=0.05)


def test_clarke_glew_reduces_to_dG_at_reference_temperature():
    m = OD["menthol_crystal"]
    expected = 1e5 * math.exp(-24590.5 / (8.314462618 * 298.15))
    assert vapor_pressure(m, 298.15) == pytest.approx(expected, rel=1e-9)


def test_pea_two_point_interpolation():
    p = OD["pea"]
    assert vapor_pressure(p, 293.15, pure=True) == pytest.approx(8.0, rel=1e-9)
    assert vapor_pressure(p, 298.15, pure=True) == pytest.approx(11.6, rel=1e-9)


def test_solution_uses_mole_fraction():
    s = OD["menthol_solution"]
    w, M, Ms = 0.01, 156.27, 350.0
    x = (w / M) / (w / M + (1 - w) / Ms)
    assert vapor_pressure(s, 298.15) == pytest.approx(x * vapor_pressure(s, 298.15, pure=True), rel=1e-9)


def test_peppermint_oil_needs_calibration():
    assert vapor_pressure(OD["peppermint_oil"], 298.15) is None
    assert saturation_ppm(OD["peppermint_oil"], 298.15) is None


def test_saturation_ppm():
    m = OD["menthol_crystal"]
    assert saturation_ppm(m, 298.15) == pytest.approx(vapor_pressure(m, 298.15) / 101325 * 1e6, rel=1e-9)


# ---------------------------------------------------------------------------
# 蒙特卡洛
# ---------------------------------------------------------------------------

QUIET = BreathParams(period=4.0, cv=0.0, noise=0.0)


@pytest.fixture(scope="module")
def setup():
    return TrialSetup.from_default_config()


def no_jitter(setup):
    return setup.with_breath(QUIET).with_jitter(valve_sd=0.0, flow_rel=0.0, temp_sd_K=0.0)


def test_reproducible_with_seed(setup):
    a = monte_carlo(setup, TriggerParams(strategy=2), n=20, seed=1)
    b = monte_carlo(setup, TriggerParams(strategy=2), n=20, seed=1)
    assert len(a.trials) == 20
    np.testing.assert_array_equal(a.trials["onset"].to_numpy(), b.trials["onset"].to_numpy())


def test_no_randomness_gives_zero_jitter(setup):
    mc = monte_carlo(no_jitter(setup), TriggerParams(strategy=1), n=30, seed=0)
    assert mc.summary.loc["onset", "std"] < 1e-9
    assert mc.trials["marker_error"].abs().max() < 1e-3


def test_valve_jitter_propagates_to_onset(setup):
    s = no_jitter(setup).with_jitter(valve_sd=0.001)
    mc = monte_carlo(s, TriggerParams(strategy=1), n=400, seed=0)
    assert mc.summary.loc["onset", "std"] == pytest.approx(0.001, rel=0.15)


def test_flow_jitter_scales_transport_time(setup):
    """流量 ±2%（均匀分布）：阀门之后的时间按 Q0/Q 伸缩，onset 标准差 ≈ (onset − t_v)·0.02/√3。"""
    s = no_jitter(setup).with_jitter(flow_rel=0.02)
    mc = monte_carlo(s, TriggerParams(strategy=1), n=400, seed=0)
    nominal = s.nominal.t10 - s.delivery.valve_delay
    assert mc.summary.loc["onset", "std"] == pytest.approx(nominal * 0.02 / math.sqrt(3), rel=0.2)


def test_temperature_jitter_changes_amplitude(setup):
    """室温 σ = 0.5 K：幅值相对标准差 ≈ (d ln p / dT)·0.5，薄荷醇晶体约 5.7%。"""
    s = no_jitter(setup).with_odorant("menthol_crystal").with_jitter(temp_sd_K=0.5)
    mc = monte_carlo(s, TriggerParams(strategy=1), n=400, seed=0)
    expected = temperature_amplitude_sd(OD["menthol_crystal"], 298.15, 0.5)
    assert 0.05 < expected < 0.065
    assert mc.trials["amp"].std() == pytest.approx(expected, rel=0.15)


def test_summary_and_invalid_trials_excluded(setup):
    mc = monte_carlo(setup, TriggerParams(strategy=3), n=50, seed=3)
    for key in ("onset", "rise", "t50", "hit_rate", "marker_error"):
        row = mc.summary.loc[key]
        assert row["min"] <= row["mean"] <= row["max"]
    assert mc.n_valid + mc.n_invalid == 50
    assert (mc.summary["n"] <= mc.n_valid).all()
    assert 0.0 <= mc.late_fraction <= 1.0
    # 叠加曲线：对齐开阀与对齐 marker 两种
    assert mc.curves_cmd.shape == mc.curves_marker.shape
    assert mc.curves_cmd.shape[0] == mc.n_valid
