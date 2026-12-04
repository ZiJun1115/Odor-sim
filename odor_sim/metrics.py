"""单次 trial 指标（计划第 3 节）。

归一化方式（自动推进期间采用的推荐方案）：出口浓度除以"名义气路响应（无抖动）在开阀期间的峰值"。
所有 trial 用同一个参照值，所以幅值的变化也能反映出来；10%/50%/90% 都相对这个参照。
"""

from __future__ import annotations

import numpy as np

from .transport import arrival_time


def first_crossing_after(t: np.ndarray, c: np.ndarray, level: float, t_from: float) -> float:
    m = t >= t_from
    return arrival_time(t[m], c[m], level)


def hit_rate(c_norm: np.ndarray, inhaling: np.ndarray, level: float = 0.5) -> float:
    """浓度超过 level 的时段中，落在吸气相内的比例。"""
    above = c_norm > level
    n = int(above.sum())
    return float((above & inhaling).sum() / n) if n else 0.0
