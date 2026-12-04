"""呼吸波形与吸气/呼气检测（M3）。

波形：每个周期 = 吸气半正弦（占比 inhale_frac，峰值 1）+ 呼气半正弦（负值），
呼气幅值取 f/(1−f) 使每个周期净体积为 0。inhale_frac = 0.5 时即普通正弦。
周期逐次随机：T_k = period·(1 + cv·N(0,1))，下限 0.3·period。

检测：传感器信号 = 气流（延迟 sensor_delay）+ 白噪声；阈值法 + 去抖：
信号连续 debounce 时长超过阈值才确认，确认时刻即检测时刻。
吸气阈值 = threshold × 吸气峰值，呼气阈值 = threshold × 呼气峰值。
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class BreathParams:
    period: float = 4.0         # 平均呼吸周期 s
    cv: float = 0.10            # 周期变异系数
    inhale_frac: float = 0.40   # 吸气占比
    noise: float = 0.02         # 传感器噪声标准差（相对吸气峰值）
    threshold: float = 0.10     # 检测阈值（相对各自峰值）
    debounce: float = 0.020     # 去抖时间 s
    sensor_delay: float = 0.020  # 传感器延迟 s

    @property
    def exhale_amp(self) -> float:
        return self.inhale_frac / (1.0 - self.inhale_frac)

    @classmethod
    def from_config(cls, cfg: dict) -> "BreathParams":
        b = cfg["breathing"]
        return cls(
            period=b["period_ms"] * 1e-3, cv=b["cv"], inhale_frac=b["inhale_frac"],
            noise=b["noise"], threshold=b["threshold"],
            debounce=b["debounce_ms"] * 1e-3, sensor_delay=b["sensor_delay_ms"] * 1e-3,
        )


@dataclass
class Breath:
    t: np.ndarray               # s
    flow: np.ndarray            # 鼻腔气流（吸气为正，相对吸气峰值）
    inhale_onsets: np.ndarray   # 真实吸气起点 s
    exhale_onsets: np.ndarray   # 真实呼气起点 s


@dataclass
class Events:
    inhale: np.ndarray          # 检测到吸气起点的时刻 s
    exhale: np.ndarray          # 检测到呼气起点的时刻 s


def generate_breathing(bp: BreathParams, n_cycles: int, dt: float, rng: np.random.Generator) -> Breath:
    periods = bp.period * np.maximum(1.0 + bp.cv * rng.standard_normal(n_cycles), 0.3)
    starts = np.concatenate([[0.0], np.cumsum(periods)])
    t = np.arange(0.0, starts[-1], dt)
    k = np.clip(np.searchsorted(starts, t, side="right") - 1, 0, n_cycles - 1)
    tau = t - starts[k]
    T = periods[k]
    ti = bp.inhale_frac * T
    flow = np.where(
        tau < ti,
        np.sin(math.pi * tau / ti),
        -bp.exhale_amp * np.sin(math.pi * (tau - ti) / (T - ti)),
    )
    return Breath(t=t, flow=flow, inhale_onsets=starts[:-1],
                  exhale_onsets=starts[:-1] + bp.inhale_frac * periods)


def _confirm_edges(above: np.ndarray, n: int) -> np.ndarray:
    """返回"连续 n+1 个采样都为真"首次成立的下标（即超过阈值后再持续 debounce）。"""
    c = np.concatenate([[0], np.cumsum(above.astype(int))])
    win = c[n + 1:] - c[:-(n + 1)]  # 下标 i 对应 above[i..i+n]
    full = win == n + 1
    rising = np.flatnonzero(full & ~np.concatenate([[False], full[:-1]]))
    return rising + n


def detect_events(br: Breath, bp: BreathParams, rng: np.random.Generator) -> Events:
    dt = br.t[1] - br.t[0]
    sensor = np.interp(br.t - bp.sensor_delay, br.t, br.flow, left=0.0)
    if bp.noise > 0:
        sensor = sensor + bp.noise * rng.standard_normal(len(sensor))
    n = max(int(round(bp.debounce / dt)), 0)
    ins = _confirm_edges(sensor > bp.threshold, n)
    exs = _confirm_edges(sensor < -bp.threshold * bp.exhale_amp, n)
    # 状态机：吸气、呼气事件必须交替
    merged = sorted([(i, 1) for i in ins] + [(i, -1) for i in exs])
    inh, exh, state = [], [], 0
    for i, kind in merged:
        if kind != state:
            (inh if kind == 1 else exh).append(br.t[i])
            state = kind
    return Events(inhale=np.array(inh), exhale=np.array(exh))
