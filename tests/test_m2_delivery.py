"""M2 测试：完整气路（阀门、支路启动、气味瓶两种拓扑、瓶后管段、恒定支路、汇合混合、分段流量）
以及经验模型 A、B 和 Taylor–Aris 模型 C。

对应计划第 4 节第 2、4、5 项及第 2 节的建模要求。
已与用户确认的设计：
- 支路流量爬升：按"已流过的体积"换算时间（对流精确，扩散按额定流量近似）；
- 拓扑 2（阀在瓶下游）：关阀时瓶子持续被吹扫（气流经旁路排走），瓶内保持稳态；
- 默认参数：顶空 20 mL、k_evap 0.5 /s、瓶后管 0.2 m × 3.2 mm、死体积 0.5 mL、τ_flow 20 ms；
- 模型 B 的 N 自动匹配模型 D 的均值与方差。
"""

import math
from pathlib import Path

import numpy as np
import pytest
import yaml

from odor_sim.components import DeliveryParams, simulate_delivery
from odor_sim.transport import (
    TubeSegment,
    arrival_time,
    lpm_to_m3s,
    match_model_b,
    mm_to_m,
    model_a_step,
    model_b_step,
    model_c_step,
    response_moments,
    segment_step_response,
    taylor_aris_step,
)

ROOT = Path(__file__).resolve().parents[1]


def rel_err(a, b):
    return abs(a - b) / abs(b)


def base_params(**kw) -> DeliveryParams:
    cfg = yaml.safe_load((ROOT / "config" / "default.yaml").read_text(encoding="utf-8"))
    p = DeliveryParams.from_config(cfg)
    return p.replace(**kw)


# ---------------------------------------------------------------------------
# 配置与单位
# ---------------------------------------------------------------------------

def test_config_units_converted_to_si():
    p = base_params()
    assert math.isclose(p.q_total, lpm_to_m3s(3.0), rel_tol=1e-9)
    assert math.isclose(p.q_const, lpm_to_m3s(0.5), rel_tol=1e-9)
    assert math.isclose(p.pre_diameter, mm_to_m(3.2), rel_tol=1e-9)
    assert math.isclose(p.v_head, 20e-6, rel_tol=1e-9)  # 20 mL
    assert math.isclose(p.v_dead, 0.5e-6, rel_tol=1e-9)  # 0.5 mL
    assert math.isclose(p.tau_flow, 0.020, rel_tol=1e-9)  # 20 ms
    assert math.isclose(p.valve_delay, 0.003, rel_tol=1e-9)  # 3 ms


def test_each_segment_uses_its_own_flow():
    """汇合点之前用气味支路流量 Q_total − Q_const，之后用总流量。"""
    p = base_params()
    res = simulate_delivery(p, t_end=0.5)
    segs = res.info["segments"]
    assert math.isclose(segs["pre"].flow, lpm_to_m3s(2.5), rel_tol=1e-9)
    assert math.isclose(segs["down"].flow, lpm_to_m3s(3.0), rel_tol=1e-9)


# ---------------------------------------------------------------------------
# 经验模型 A、B 与模型 C
# ---------------------------------------------------------------------------

def test_model_a_pure_delay_equals_volume_over_flow():
    """计划 4（原第 1 项）：模型 A 的纯时延等于 V/Q，误差 < 1%。"""
    seg = TubeSegment(1.0, mm_to_m(3.2), lpm_to_m3s(3.0))
    t = np.arange(0, 0.4, 1e-4)
    s = model_a_step(t, t_delay=seg.mean_residence_time, tau=0.0)
    assert rel_err(arrival_time(t, s, 0.5), seg.mean_residence_time) < 0.01


def test_model_b_auto_matches_model_d_moments():
    seg = TubeSegment(1.0, mm_to_m(3.2), lpm_to_m3s(3.0))
    t = np.arange(0, 2.5, 5e-4)
    s_d, _ = segment_step_response(seg, 7e-6, "D", t)
    mean_d, var_d = response_moments(t, s_d)
    n = match_model_b(mean_d, var_d)
    s_b = model_b_step(t, mean_d, n)
    mean_b, var_b = response_moments(t, s_b)
    assert rel_err(mean_b, mean_d) < 0.01
    assert rel_err(var_b, var_d) < 0.01


def test_model_c_is_full_taylor_aris_and_warns_outside_long_tube():
    seg = TubeSegment(1.0, mm_to_m(3.2), lpm_to_m3s(3.0))
    t = np.arange(0, 0.5, 5e-4)
    np.testing.assert_allclose(
        model_c_step(t, seg, 7e-6), taylor_aris_step(t, seg, 7e-6, include_molecular=True)
    )
    _, warnings = segment_step_response(seg, 7e-6, "C", t)
    assert any("仅供参考" in w for w in warnings)


def test_model_d_matches_model_c_in_physical_long_tube():
    """计划 4.2：真实的长管（D_m 取默认值，加长管子使 t_m/t_D = 50），模型 D 与模型 C 一致。"""
    D_m = 7e-6
    q, d = lpm_to_m3s(3.0), mm_to_m(3.2)
    t_D = (d / 2) ** 2 / D_m
    U = q / (math.pi * (d / 2) ** 2)
    seg = TubeSegment(50 * t_D * U, d, q)
    t_m = seg.mean_residence_time
    t = np.linspace(0, 1.5 * t_m, 6001)
    s_d, _ = segment_step_response(seg, D_m, "D", t, numerics={"nx": 1600})
    s_c, warnings = segment_step_response(seg, D_m, "C", t)
    assert not any("仅供参考" in w for w in warnings)
    for level in (0.1, 0.5, 0.9):
        assert rel_err(arrival_time(t, s_d, level), arrival_time(t, s_c, level)) < 0.03


# ---------------------------------------------------------------------------
# 气路：分段流量、质量守恒、气味瓶、拓扑、支路启动
# ---------------------------------------------------------------------------

def test_mean_delay_is_sum_of_segment_volume_over_flow():
    """计划 4.5：串联多段时，平均停留时间 = 阀门延迟 + Σ V_seg / Q_seg（误差 < 1%）。"""
    p = base_params(topology=2, tau_flow=1e-6, open_duration=10.0)
    res = simulate_delivery(p, t_end=4.0)
    y = res.c_out / res.c_out[-1]
    mean = float(np.sum(1.0 - y) * (res.t[1] - res.t[0]))
    segs = res.info["segments"]
    expected = (
        p.valve_delay
        + segs["pre"].volume / segs["pre"].flow
        + p.v_dead / p.q_total
        + segs["down"].volume / segs["down"].flow
    )
    assert rel_err(mean, expected) < 0.01, (mean, expected)


@pytest.mark.parametrize("topology", [1, 2])
def test_mass_conservation_square_wave(topology):
    """计划 4.4：方波输入，长时间后出口收敛到理论稀释值；关阀后回到 0。"""
    p = base_params(topology=topology, open_duration=6.0)
    res = simulate_delivery(p, t_end=9.0)
    q_odor = p.q_total - p.q_const
    c_ss = p.k_evap / (p.k_evap + q_odor / p.v_head)  # 吹扫下的瓶内稳态
    expected = c_ss * q_odor / p.q_total
    i_open_end = np.searchsorted(res.t, p.valve_delay + p.open_duration) - 1
    assert rel_err(res.c_out[i_open_end], expected) < 1e-3
    assert res.c_out[-1] < 1e-3 * expected


def test_bottle_starts_saturated_and_depletes_topology1():
    p = base_params(topology=1)
    res = simulate_delivery(p, t_end=1.5)
    assert res.c_bottle[0] == pytest.approx(1.0)
    assert res.c_bottle.min() < 0.9  # 开阀期间被稀释
    # 关阀后只有蒸发补充，浓度回升
    i_close = np.searchsorted(res.t, p.valve_delay + p.open_duration + 0.1)
    assert res.c_bottle[-1] > res.c_bottle[i_close]


def test_topology1_prefilled_odor_arrives_first():
    """拓扑 1：瓶后管段关阀时充满气味，开阀后最先到达，所以起始时间短于拓扑 2。"""
    on = {}
    for topo in (1, 2):
        res = simulate_delivery(base_params(topology=topo), t_end=1.5)
        on[topo] = arrival_time(res.t, res.c_out / res.info["c_ref"], 0.1)
    assert on[1] < on[2]


def test_flow_ramp_delays_onset():
    res_fast = simulate_delivery(base_params(tau_flow=1e-6), t_end=1.0)
    res_slow = simulate_delivery(base_params(tau_flow=0.020), t_end=1.0)
    t_fast = arrival_time(res_fast.t, res_fast.c_out / res_fast.info["c_ref"], 0.1)
    t_slow = arrival_time(res_slow.t, res_slow.c_out / res_slow.info["c_ref"], 0.1)
    assert t_slow > t_fast


def test_output_bounded_by_dilution_limit():
    """出口浓度不可能超过"饱和顶空 × 汇合稀释"。"""
    for topo in (1, 2):
        res = simulate_delivery(base_params(topology=topo), t_end=2.0)
        assert res.c_out.min() >= -1e-9
        assert res.c_out.max() <= res.info["c_ref"] * (1 + 1e-9)


def test_reynolds_warning_above_2300():
    res = simulate_delivery(base_params(q_total=lpm_to_m3s(10.0)), t_end=0.3)
    assert any("雷诺数" in w for w in res.info["warnings"])
