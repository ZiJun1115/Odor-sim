"""M3 测试：呼吸波形、吸气/呼气检测、三种触发策略、单次 trial 时间轴。

采用的推荐方案：阈值 = 峰值 10%，去抖 20 ms，噪声 2%，传感器延迟 20 ms；
策略 2/3 以 t50 对准吸气起点；来不及时立刻开阀并标记 late；策略 3 取最近 3 个周期。
策略 2/3 用检测到的时刻预测时，扣除已知的"传感器延迟 + 去抖"；
阈值穿越本身的滞后（取决于波形）不扣除，会作为系统偏差留在结果里。
"""

import math

import numpy as np
import pytest

from odor_sim.breathing import BreathParams, detect_events, generate_breathing
from odor_sim.simulate import TrialSetup, run_trial
from odor_sim.trigger import TriggerParams


def quiet(**kw) -> BreathParams:
    """无变异、无噪声的呼吸，用于精确检查。"""
    base = dict(period=4.0, cv=0.0, inhale_frac=0.4, noise=0.0)
    base.update(kw)
    return BreathParams(**base)


def crossing_offset(bp: BreathParams) -> float:
    """半正弦吸气波形从 0 升到阈值所需时间。"""
    return bp.inhale_frac * bp.period / math.pi * math.asin(bp.threshold)


# ---------------------------------------------------------------------------
# 呼吸波形
# ---------------------------------------------------------------------------

def test_waveform_inhale_fraction_and_zero_net_volume():
    bp = quiet()
    br = generate_breathing(bp, n_cycles=5, dt=1e-3, rng=np.random.default_rng(0))
    one = br.t < bp.period * 5
    assert np.mean(br.flow[one] > 0) == pytest.approx(0.4, abs=0.005)
    net = np.sum(br.flow[one]) * 1e-3
    assert abs(net) < 1e-3 * np.sum(np.abs(br.flow[one])) * 1e-3


def test_period_variability_matches_cv():
    bp = BreathParams(period=4.0, cv=0.10)
    br = generate_breathing(bp, n_cycles=3000, dt=0.01, rng=np.random.default_rng(1))
    periods = np.diff(br.inhale_onsets)
    assert np.mean(periods) == pytest.approx(4.0, rel=0.01)
    assert np.std(periods) / np.mean(periods) == pytest.approx(0.10, rel=0.1)


# ---------------------------------------------------------------------------
# 检测
# ---------------------------------------------------------------------------

def test_detection_lag_without_noise():
    """检测时刻 = 真实起点 + 阈值穿越滞后 + 去抖 + 传感器延迟。"""
    bp = quiet()
    br = generate_breathing(bp, n_cycles=6, dt=1e-3, rng=np.random.default_rng(0))
    ev = detect_events(br, bp, rng=np.random.default_rng(0))
    expected = crossing_offset(bp) + bp.debounce + bp.sensor_delay
    lags = ev.inhale - br.inhale_onsets[: len(ev.inhale)]
    assert np.all(np.abs(lags - expected) < 2e-3), lags


def test_detection_one_event_per_cycle_with_noise():
    bp = BreathParams(period=4.0, cv=0.1, noise=0.02)
    br = generate_breathing(bp, n_cycles=60, dt=1e-3, rng=np.random.default_rng(2))
    ev = detect_events(br, bp, rng=np.random.default_rng(3))
    assert abs(len(ev.inhale) - 60) <= 1
    assert abs(len(ev.exhale) - 60) <= 1
    # 吸气、呼气事件交替出现
    merged = sorted([(t, "i") for t in ev.inhale] + [(t, "e") for t in ev.exhale])
    kinds = [k for _, k in merged]
    assert all(a != b for a, b in zip(kinds, kinds[1:]))


# ---------------------------------------------------------------------------
# 触发策略与单次 trial
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def setup():
    # M3 检查触发逻辑本身：关闭阀门抖动与流量波动（这些随机因素在 M4 测试）
    return TrialSetup.from_default_config().with_jitter(valve_sd=0.0, flow_rel=0.0)


def test_strategy1_opens_after_detected_inhale(setup):
    bp = quiet()
    tr = run_trial(setup.with_breath(bp), TriggerParams(strategy=1), rng=np.random.default_rng(0))
    lag = crossing_offset(bp) + bp.debounce + bp.sensor_delay
    assert tr.t_cmd - tr.target_inhale == pytest.approx(lag, abs=2e-3)
    # 策略 1 必然让气味晚于吸气起点到达
    assert tr.t50 > tr.target_inhale + lag


@pytest.mark.parametrize("strategy", [2, 3])
def test_predictive_strategies_align_t50_with_inhale(setup, strategy):
    """无变异时，策略 2/3 让 t50 落在吸气起点 + 阈值穿越滞后（未补偿的系统偏差）。"""
    bp = quiet()
    tr = run_trial(setup.with_breath(bp), TriggerParams(strategy=strategy), rng=np.random.default_rng(0))
    assert not tr.late
    assert tr.t50 - tr.target_inhale == pytest.approx(crossing_offset(bp), abs=5e-3)


def test_late_flag_when_lead_exceeds_available_time(setup):
    """呼气很短、开阀提前量又大时来不及：立刻开阀并标记 late。"""
    bp = quiet(period=0.3, inhale_frac=0.5)
    tr = run_trial(setup.with_breath(bp), TriggerParams(strategy=2), rng=np.random.default_rng(0))
    assert tr.late


def test_missed_detection_marks_trial_invalid():
    """漏检时不能静默产生 nan 指标：标记为无效。"""
    from odor_sim.trigger import command_time
    bp = quiet()
    det_in = np.array([0.1, 4.1, 8.1, 12.1, 16.1, np.nan])
    det_ex = det_in + 1.6
    for s in (1, 2, 3):
        k = 5 if s == 1 else 5
        di = det_in.copy()
        if s != 1:
            di[4] = np.nan
        cmd = command_time(TriggerParams(strategy=s), bp, di, det_ex, k, lead=0.2)
        assert not cmd.valid


def test_hit_rate_in_unit_interval_and_predictive_not_worse(setup):
    bp = quiet()
    hits = {}
    for s in (1, 2):
        tr = run_trial(setup.with_breath(bp), TriggerParams(strategy=s), rng=np.random.default_rng(0))
        assert 0.0 <= tr.hit_rate <= 1.0
        hits[s] = tr.hit_rate
    assert hits[2] >= hits[1] - 1e-9
