"""PID 数据标定管路系数 κ（用户自己的装置）。

两种数据格式：
- 到达时刻：每行一根管（长度、内径、流量）+ 实测到达时刻；拟合 t = κ·t_模型D + t0（t0 吸收阀门延迟、管前死体积、PID 响应）。
- 时间差（SOA）：每行两根管（短、长）+ 实测时间差；管前部分相减抵消，只拟合 κ（Wu 2024 的做法）。
交叉检验：留一法（每次留出一行，用其余行标定，再预测留出的那行）。
"""

import numpy as np
import pandas as pd
import pytest

from odor_sim import kappa_calib as kc
from odor_sim import wu2024

D = 6.8e-6


def synthetic_arrival(kappa, t0_ms, noise_ms=0.0, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for L in (0.2, 0.5, 1.0):
        for q in (0.5, 1.0, 2.0):
            t = kappa * kc.model_time_ms(L, 1.6, q, D, 0.2) + t0_ms + rng.normal(0, noise_ms)
            rows.append({"length_m": L, "diameter_mm": 1.6, "flow_lpm": q, "t_meas_ms": t})
    return pd.DataFrame(rows)


def test_arrival_fit_recovers_kappa_and_offset():
    fit = kc.fit_arrival(synthetic_arrival(1.7, 12.0), D_m=D, level=0.2)
    assert fit["kappa"] == pytest.approx(1.7, rel=1e-3)
    assert fit["t0_ms"] == pytest.approx(12.0, abs=0.05)
    assert fit["mae_ms"] < 0.05
    assert fit["cv_mae_ms"] < 0.05


def test_arrival_fit_with_noise_cv_reports_error():
    fit = kc.fit_arrival(synthetic_arrival(1.7, 12.0, noise_ms=5.0, seed=3), D_m=D, level=0.2)
    assert fit["kappa"] == pytest.approx(1.7, rel=0.1)
    assert fit["cv_mae_ms"] >= fit["mae_ms"]        # 交叉检验误差不会比拟合误差小
    assert len(fit["table"]) == 9 and "t_cv_ms" in fit["table"]


def test_soa_fit_reproduces_wu_pump_calibration():
    """用通用 SOA 格式标定 Wu 泵驱动表，结果与 wu2024 模块一致（κ = 2.01）。"""
    pump = wu2024.load_table("pump")
    df = pd.DataFrame({"short_m": 0.10, "long_m": 0.10 + pump["dL_cm"] / 100, "diameter_mm": 4.5,
                       "flow_lpm": pump["q_mls"] / 2 * 0.06, "soa_meas_ms": pump["soa_ms"], "n": pump["n"]})
    fit = kc.fit_soa(df, D_m=D, level=0.2)
    assert fit["kappa"] == pytest.approx(wu2024.calibrate_on_pump()["kappa"], rel=1e-3)


def test_missing_columns_clear_error():
    with pytest.raises(ValueError, match="缺少列"):
        kc.fit_arrival(pd.DataFrame({"length_m": [0.1]}), D_m=D, level=0.2)


def test_too_few_rows():
    with pytest.raises(ValueError, match="至少"):
        kc.fit_arrival(synthetic_arrival(1.0, 0.0).iloc[:2], D_m=D, level=0.2)
