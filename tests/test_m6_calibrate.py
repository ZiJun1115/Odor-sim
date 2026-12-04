"""M6 测试：PID 实测 CSV 导入与参数拟合（计划第 4 节第 7 项）。

用模型生成的"假实测数据"检验：拟合能找回已知参数，并给出拟合优度。
"""

import numpy as np
import pandas as pd
import pytest

from odor_sim.calibrate import fit_delivery, fit_model_a, fit_model_b, read_pid_csv
from odor_sim.components import simulate_delivery
from odor_sim.simulate import TrialSetup
from odor_sim.transport import model_a_step, model_b_step


def test_read_pid_csv_ms_and_normalizes(tmp_path):
    f = tmp_path / "pid.csv"
    pd.DataFrame({"time_ms": [0, 1, 2, 3], "conc": [0.0, 2.0, 4.0, 4.0]}).to_csv(f, index=False)
    t, c = read_pid_csv(f)
    np.testing.assert_allclose(t, [0, 0.001, 0.002, 0.003])
    np.testing.assert_allclose(c, [0, 0.5, 1, 1])


def test_fit_model_a_recovers_parameters():
    t = np.arange(0, 0.6, 5e-4)
    y = model_a_step(t, 0.12, 0.04)
    fit = fit_model_a(t, y)
    assert fit.params["t_delay"] == pytest.approx(0.12, rel=0.02)
    assert fit.params["tau"] == pytest.approx(0.04, rel=0.02)
    assert fit.r2 > 0.999


def test_fit_model_b_recovers_parameters():
    t = np.arange(0, 0.8, 5e-4)
    y = model_b_step(t, 0.18, 12.0)
    fit = fit_model_b(t, y)
    assert fit.params["mean"] == pytest.approx(0.18, rel=0.02)
    assert fit.params["n"] == pytest.approx(12.0, rel=0.05)
    assert fit.r2 > 0.999


@pytest.fixture(scope="module")
def setup():
    s = TrialSetup.from_default_config()
    return s.delivery.replace(topology=2)


def synthetic(p, noise=0.0, seed=0):
    res = simulate_delivery(p, t_end=0.8)
    y = res.c_out / res.c_out.max()
    y = y + noise * np.random.default_rng(seed).standard_normal(len(y))
    return res.t, y


def test_fit_delivery_recovers_dead_volume(setup):
    truth = setup.replace(v_dead=1.5e-6)
    t, y = synthetic(truth)
    fit = fit_delivery(setup, t, y, names=("v_dead",))
    assert fit.params["v_dead"] == pytest.approx(1.5e-6, rel=0.05)
    assert fit.r2 > 0.999


def test_fit_delivery_two_params_with_noise(setup):
    truth = setup.replace(v_dead=1.0e-6, tau_flow=0.035)
    t, y = synthetic(truth, noise=0.01)
    fit = fit_delivery(setup, t, y, names=("v_dead", "tau_flow"))
    assert fit.r2 > 0.99
    assert fit.rmse < 0.02
