"""场景验证：Wu et al. 2024 的 PID 实测（data/wu2024，CC0 公开数据）。

验收标准用论文自己报告的装置精度：预测 SOA 与实测 SOA 的平均绝对偏差 ≤ 18.3 ms。
标定和检验用不同的数据：管路系数 κ 只用"泵驱动"表标定，再去预测独立的"吸气驱动"表。
"""

import numpy as np
import pytest

from odor_sim import wu2024
from odor_sim.builder import layout_to_device
from odor_sim.schedule import simulate_schedule
from odor_sim.transport import arrival_time

PRECISION_MS = 18.3   # 论文：公式预测与实测 SOA 的平均绝对偏差


def test_tables_load():
    pump = wu2024.load_table("pump")
    sniff = wu2024.load_table("sniffing")
    assert len(pump) == 16 and len(sniff) == 15
    assert set(pump["dL_cm"]) == {0, 5, 10, 20, 30, 40}


def test_tube_factor_stretches_tube_response():
    """管路系数 κ = 2：恒定流量下管子出口的 t50 变为原来的 2 倍；κ 默认 1 时结果不变。"""
    def t50(**extra):
        lay = {"nodes": [{"id": "S", "type": "source", "x": 0, "y": 0, "params": {"flow_lpm": 1.0}},
                         {"id": "V", "type": "valve", "x": 0, "y": 0, "params": {"normally": "closed"}},
                         {"id": "J", "type": "junction", "x": 0, "y": 0, "params": {}},
                         {"id": "E", "type": "outlet", "x": 0, "y": 0, "params": {"kind": "exhaust"}},
                         {"id": "W", "type": "valve", "x": 0, "y": 0, "params": {"normally": "open"}},
                         {"id": "B", "type": "bottle", "x": 0, "y": 0, "params": {"head_ml": 1.0, "k_evap": 1e6, "c_init": 1.0}},
                         {"id": "N", "type": "outlet", "x": 0, "y": 0, "params": {"kind": "nose"}}],
               "tubes": [{"id": "a", "from": "S", "to": "J", "length_m": 0.0},
                         {"id": "b", "from": "J", "to": "W", "length_m": 0.0},
                         {"id": "c", "from": "W", "to": "E", "length_m": 0.0},
                         {"id": "d", "from": "J", "to": "B", "length_m": 0.0},
                         {"id": "e", "from": "B", "to": "V", "length_m": 0.0},
                         {"id": "T", "from": "V", "to": "N", "length_m": 0.5, "diameter_mm": 1.6, **extra}]}
        res = simulate_schedule(layout_to_device(lay), t_end=0.8, valve_delay=0.0, D_m=7e-6)
        c = res.node("T", "B")
        return arrival_time(res.t, c / c[-1], 0.5)
    base = t50()
    assert t50(delay_factor=1.0) == pytest.approx(base, rel=1e-9)
    assert t50(delay_factor=2.0) == pytest.approx(2 * base, rel=0.02)


@pytest.fixture(scope="module")
def calib():
    return wu2024.calibrate_on_pump()


def test_pump_calibration_fits_within_paper_precision(calib):
    assert calib["kappa"] > 1.0                       # 实测比纯层流模型 D 慢（见进度报告）
    assert calib["mae_ms"] <= PRECISION_MS


def test_sniff_prediction_with_pump_kappa(calib):
    """独立检验：用泵驱动表标定的 κ 和实测吸气流量曲线形状，预测吸气驱动表的 SOA。"""
    pred = wu2024.predict_sniff(calib["kappa"])
    mae = np.mean(np.abs(pred["soa_pred_ms"] - pred["soa_meas_ms"]))
    assert mae <= PRECISION_MS


def test_pure_physics_model_fails_criterion():
    """记录已知差异：不标定（κ = 1，纯层流模型 D）时达不到论文精度。"""
    pred = wu2024.predict_pump(1.0)
    assert np.mean(np.abs(pred["soa_pred_ms"] - pred["soa_meas_ms"])) > PRECISION_MS
