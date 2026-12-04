"""三种触发策略（M3）。

策略 1：检测到吸气起点就开阀。
策略 2：检测到呼气起点时，用上一个呼吸周期预测下次吸气起点，提前 lead 开阀。
策略 3：用最近 n_avg 个周期的平均值预测下次吸气起点，提前 lead 开阀（上次吸气被检测到后即可决定）。

lead = 名义气路响应从开阀命令到 t50 的时间（以 t50 对准吸气起点，用户确认的方案）。
预测时扣除已知的"传感器延迟 + 去抖"；阈值穿越的滞后取决于波形，不扣除。
算出的开阀时刻早于可用信息的时刻（来不及）时：立刻开阀并标记 late。
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .breathing import BreathParams


@dataclass(frozen=True)
class TriggerParams:
    strategy: int = 1
    n_avg: int = 3


@dataclass
class Command:
    t_cmd: float
    late: bool
    predicted_inhale: float | None
    valid: bool = True  # 所需的检测事件缺失（漏检）时为 False，该 trial 不计入统计


def command_time(trig: TriggerParams, bp: BreathParams, det_in: np.ndarray, det_ex: np.ndarray,
                 k: int, lead: float) -> Command:
    """为第 k 个呼吸周期的吸气计算开阀命令时刻。

    det_in[i] / det_ex[i]：第 i 个周期检测到的吸气 / 呼气起点（缺失为 nan）。
    """
    if trig.strategy == 1:
        if np.isnan(det_in[k]):
            return Command(float("nan"), False, None, valid=False)
        return Command(float(det_in[k]), False, None)

    known_lag = bp.sensor_delay + bp.debounce
    if trig.strategy == 2:
        period_est = det_in[k - 1] - det_in[k - 2]
        t_info = det_ex[k - 1]
    elif trig.strategy == 3:
        hist = det_in[k - 1 - trig.n_avg: k]
        period_est = float(np.nanmean(np.diff(hist)))
        t_info = det_in[k - 1]
    else:
        raise ValueError(f"未知触发策略：{trig.strategy}")
    if not (np.isfinite(period_est) and np.isfinite(t_info) and np.isfinite(det_in[k - 1])):
        return Command(float("nan"), False, None, valid=False)
    pred = det_in[k - 1] + period_est - known_lag
    t_cmd = pred - lead
    late = bool(t_cmd < t_info)
    if late:
        t_cmd = t_info
    return Command(float(t_cmd), late, float(pred))
