"""M1 测试：单段管路的模型 D（二维轴对称对流—扩散）+ 阶跃输入。

对应计划第 4 节第 1–3 项，以及质量守恒、物理合理性、单位与公式的检查。
判据（容差）已与用户确认，不得为了通过测试而放宽。

约定：
- 入口在 t=0 时截面浓度从 0 均匀跳到 1，管内初始全为 0。
- 出口浓度为流量加权（截面平均）浓度。
- 模型 D 不含轴向分子扩散（计划 2.2：轴向 Péclet 数极大，可忽略），
  所以 Taylor–Aris 对照解只用 Taylor 项 D_T = U²a²/(48 D_m)，与模型 D 的方程一致。
"""

import math

import numpy as np
import pytest

from odor_sim.transport import (
    TubeSegment,
    arrival_time,
    diffusion_regime,
    laminar_convection_step,
    lpm_to_m3s,
    mm_to_m,
    model_d_step_response,
    radial_diffusion_time,
    radial_diffusion_operator,
    reynolds_number,
    taylor_aris_step,
)

# 计划里的默认工况：Q = 3 L/min，d = 3.2 mm，L = 1 m，D_m = 7e-6 m²/s
Q_DEFAULT = lpm_to_m3s(3.0)
D_DEFAULT = mm_to_m(3.2)
L_DEFAULT = 1.0
DM_DEFAULT = 7e-6


def default_segment() -> TubeSegment:
    return TubeSegment(length=L_DEFAULT, diameter=D_DEFAULT, flow=Q_DEFAULT)


def rel_err(a: float, b: float) -> float:
    return abs(a - b) / abs(b)


# ---------------------------------------------------------------------------
# 单位与公式
# ---------------------------------------------------------------------------

def test_unit_conversion():
    assert math.isclose(lpm_to_m3s(3.0), 5.0e-5, rel_tol=1e-6)
    assert math.isclose(mm_to_m(3.2), 3.2e-3, rel_tol=1e-6)


def test_mean_residence_time_is_volume_over_flow():
    seg = default_segment()
    volume = math.pi * (D_DEFAULT / 2) ** 2 * L_DEFAULT
    assert math.isclose(seg.volume, volume, rel_tol=1e-6)
    assert math.isclose(seg.mean_residence_time, volume / Q_DEFAULT, rel_tol=1e-6)


def test_reynolds_number_example_from_plan():
    # Re = 4ρQ/(πμd)，ρ = 1.2 kg/m³，μ = 1.8e-5 Pa·s
    expected = 4 * 1.2 * Q_DEFAULT / (math.pi * 1.8e-5 * D_DEFAULT)
    re = reynolds_number(Q_DEFAULT, D_DEFAULT)
    assert math.isclose(re, expected, rel_tol=1e-6)
    assert 1320 < re < 1330  # ≈ 1326，层流


def test_diffusion_regime_default_is_transition():
    seg = default_segment()
    t_d = radial_diffusion_time(D_DEFAULT, DM_DEFAULT)
    assert math.isclose(t_d, (D_DEFAULT / 2) ** 2 / DM_DEFAULT, rel_tol=1e-6)
    assert diffusion_regime(seg, DM_DEFAULT) == "transition"


# ---------------------------------------------------------------------------
# 计划 4.1：纯对流极限（D_m = 0）
# ---------------------------------------------------------------------------

def test_analytic_laminar_convection_reference():
    """解析解本身：10%、50%、90% 分别在 0.527、0.707、1.581 t_m。"""
    t_m = 1.0
    for level, factor in [(0.1, 0.527), (0.5, 0.707), (0.9, 1.581)]:
        t = t_m / (2 * math.sqrt(1 - level))
        assert math.isclose(t, factor * t_m, rel_tol=1e-3)
        assert math.isclose(laminar_convection_step(np.array([t]), t_m)[0], level, rel_tol=1e-9)


def test_pure_convection_limit_matches_analytic():
    seg = default_segment()
    t_m = seg.mean_residence_time
    res = model_d_step_response(seg, D_m=0.0, t_end=2.5 * t_m)
    for level, factor in [(0.1, 0.527), (0.5, 0.707), (0.9, 1.581)]:
        t_num = arrival_time(res.t, res.c, level)
        t_exact = t_m / (2 * math.sqrt(1 - level))
        assert rel_err(t_num, t_exact) < 0.02, (level, t_num / t_m, factor)


def test_pure_convection_no_early_arrival():
    """数值扩散不能让气味早于最快流线（t_m/2）到达。"""
    seg = default_segment()
    t_m = seg.mean_residence_time
    res = model_d_step_response(seg, D_m=0.0, t_end=2.5 * t_m)
    early = res.t < 0.48 * t_m
    assert early.any()
    assert np.max(res.c[early]) < 1e-3


# ---------------------------------------------------------------------------
# 计划 4.2：Taylor–Aris 长管极限
# ---------------------------------------------------------------------------

def _taylor_case(ratio: float):
    """在默认管路上调大 D_m，使 t_m / t_D = ratio（无量纲上等价于管子很长）。"""
    seg = default_segment()
    t_m = seg.mean_residence_time
    a = seg.radius
    D_m = ratio * a**2 / t_m
    res = model_d_step_response(seg, D_m=D_m, t_end=2.0 * t_m)
    errs = []
    for level in (0.1, 0.5, 0.9):
        t_num = arrival_time(res.t, res.c, level)
        t_ref = arrival_time(res.t, taylor_aris_step(res.t, seg, D_m), level)
        errs.append(rel_err(t_num, t_ref))
    return max(errs)


def test_taylor_aris_long_tube_limit():
    assert _taylor_case(50.0) < 0.03


def test_taylor_aris_error_decreases_with_ratio():
    e_low, e_mid, e_high = (_taylor_case(r) for r in (12.5, 50.0, 100.0))
    assert e_high < e_mid < e_low, (e_low, e_mid, e_high)


# ---------------------------------------------------------------------------
# 计划 4.3：网格收敛
# ---------------------------------------------------------------------------

def test_grid_convergence_default_case():
    seg = default_segment()
    t_m = seg.mean_residence_time
    base = model_d_step_response(seg, D_m=DM_DEFAULT, t_end=2.5 * t_m)
    fine = model_d_step_response(
        seg, D_m=DM_DEFAULT, t_end=2.5 * t_m,
        nr=2 * base.info["nr"], nx=2 * base.info["nx"], dt=base.info["dt"] / 2,
    )

    def onset_rise(r):
        t10 = arrival_time(r.t, r.c, 0.1)
        t90 = arrival_time(r.t, r.c, 0.9)
        return t10, t90 - t10

    (on_b, rise_b), (on_f, rise_f) = onset_rise(base), onset_rise(fine)
    assert rel_err(on_b, on_f) < 0.02
    assert rel_err(rise_b, rise_f) < 0.02


# ---------------------------------------------------------------------------
# 质量守恒与物理合理性
# ---------------------------------------------------------------------------

def test_step_response_converges_to_one():
    seg = default_segment()
    t_m = seg.mean_residence_time
    res = model_d_step_response(seg, D_m=DM_DEFAULT, t_end=12 * t_m)
    assert abs(res.c[-1] - 1.0) < 1e-3


def test_output_bounded_and_monotone():
    seg = default_segment()
    t_m = seg.mean_residence_time
    res = model_d_step_response(seg, D_m=DM_DEFAULT, t_end=3 * t_m)
    assert res.c.min() >= -1e-12
    assert res.c.max() <= 1 + 1e-12
    assert np.all(np.diff(res.c) >= -1e-12)


def test_radial_diffusion_keeps_uniform_profile_and_mass():
    """r=0 对称边界与管壁零通量：均匀剖面不变，面积加权总量守恒。"""
    nr = 40
    a = D_DEFAULT / 2
    op, areas = radial_diffusion_operator(a, nr, DM_DEFAULT)
    uniform = np.ones(nr)
    assert np.max(np.abs(op @ uniform)) < 1e-12 * np.max(np.abs(op))
    rng = np.random.default_rng(0)
    c = rng.random(nr)
    # 质量变化率 Σ A_i dC_i/dt 应为 0
    assert abs(areas @ (op @ c)) < 1e-12 * np.max(np.abs(op)) * areas.sum()
