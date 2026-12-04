"""参数扫描（M5）：总流量 × 主管路长度 的二维网格。

每个格点：重新计算名义气路响应，再做 n_mc 次蒙特卡洛，记录起始时间均值、抖动（标准差）、
上升时间、t50 和雷诺数。恒定支路流量保持不变，因此总流量必须大于恒定支路。
"""

from __future__ import annotations

import dataclasses

import pandas as pd

from .simulate import Nominal, TrialSetup, monte_carlo
from .transport import lpm_to_m3s, reynolds_number
from .trigger import TriggerParams


def sweep_flow_length(setup: TrialSetup, flows_lpm, lengths_m, n_mc: int = 100,
                      strategy: int = 1, seed: int = 0, progress=None) -> pd.DataFrame:
    rows = []
    total = len(flows_lpm) * len(lengths_m)
    for i, q in enumerate(flows_lpm):
        for j, L in enumerate(lengths_m):
            p = setup.delivery.replace(q_total=lpm_to_m3s(q), down_length=L)
            s = dataclasses.replace(setup, delivery=p, nominal=Nominal.compute(p))
            mc = monte_carlo(s, TriggerParams(strategy=strategy), n=n_mc, seed=seed)
            sm = mc.summary
            rows.append({
                "flow_lpm": q, "length_m": L,
                "onset_mean": sm.loc["onset", "mean"], "onset_std": sm.loc["onset", "std"],
                "rise_mean": sm.loc["rise", "mean"], "t50_mean": sm.loc["t50", "mean"],
                "hit_rate": sm.loc["hit_rate", "mean"],
                "re": reynolds_number(p.q_total, p.down_diameter),
            })
            if progress:
                progress((i * len(lengths_m) + j + 1) / total)
    return pd.DataFrame(rows)


def feasible(df: pd.DataFrame, jitter_max: float) -> pd.DataFrame:
    """满足"起始时间抖动 ≤ jitter_max（s）"的参数组合，按起始时间排序。"""
    return df[df["onset_std"] <= jitter_max].sort_values("onset_mean")
