"""用 PID 实测数据标定管路系数 κ（任意装置）。

模型 D 在恒定流量下给出管子出口到达某一水平（默认 20%）的时刻 t_D；真实装置用 κ 拉伸：
- 到达时刻格式：t_实测 = κ·t_D + t0（t0 吸收阀门延迟、管前死体积、PID 响应时间等两路共有的部分）；
  对 κ、t0 是线性的，用（加权）最小二乘一次求出。
- 时间差格式：SOA_实测 = κ·(t_D(长管) − t_D(短管))；管前部分相减抵消，只拟合 κ。
交叉检验用留一法：每次留出一行，用其余行标定，再预测留出的那行；报告平均绝对误差。
单位：长度 m、内径 mm、流量 L/min（每根管自己的流量）、时间 ms。
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np
import pandas as pd

from .transport import TubeSegment, arrival_time, lpm_to_m3s, segment_step_response

ARRIVAL_COLS = ["length_m", "diameter_mm", "flow_lpm", "t_meas_ms"]
SOA_COLS = ["short_m", "long_m", "diameter_mm", "flow_lpm", "soa_meas_ms"]


@lru_cache(maxsize=None)
def model_time_ms(length_m: float, diameter_mm: float, flow_lpm: float, D_m: float, level: float) -> float:
    """模型 D（κ = 1）：恒定流量下管子出口到达 level（相对最终值）的时刻，ms。"""
    q = lpm_to_m3s(flow_lpm)
    d = diameter_mm * 1e-3
    t_m = length_m * np.pi * (d / 2) ** 2 / q
    t = np.linspace(0.0, 4 * t_m + 0.05, 4001)
    s, _ = segment_step_response(TubeSegment(length_m, d, q), D_m, "D", t)
    return arrival_time(t, s / s[-1], level) * 1e3


def _check(df: pd.DataFrame, cols: list, min_rows: int) -> pd.DataFrame:
    miss = [c for c in cols if c not in df.columns]
    if miss:
        raise ValueError(f"缺少列：{'、'.join(miss)}（需要：{'、'.join(cols)}）")
    df = df.dropna(subset=cols).reset_index(drop=True)
    if len(df) < min_rows:
        raise ValueError(f"有效数据至少 {min_rows} 行，现在只有 {len(df)} 行")
    return df


def _weights(df):
    return df["n"].to_numpy(float) if "n" in df.columns else np.ones(len(df))


def _lstsq(X, y, w):
    sw = np.sqrt(w)
    return np.linalg.lstsq(X * sw[:, None], y * sw, rcond=None)[0]


def _cv(X, y, w):
    pred = np.empty(len(y))
    for i in range(len(y)):
        m = np.arange(len(y)) != i
        pred[i] = X[i] @ _lstsq(X[m], y[m], w[m])
    return pred


def fit_arrival(df: pd.DataFrame, D_m: float, level: float = 0.2) -> dict:
    df = _check(df, ARRIVAL_COLS, 3)
    x = np.array([model_time_ms(r.length_m, r.diameter_mm, r.flow_lpm, D_m, level) for r in df.itertuples()])
    y, w = df["t_meas_ms"].to_numpy(float), _weights(df)
    X = np.column_stack([x, np.ones_like(x)])
    kappa, t0 = _lstsq(X, y, w)
    cv = _cv(X, y, w)
    out = df.copy()
    out["t_model_ms"] = x
    out["t_fit_ms"] = kappa * x + t0
    out["t_cv_ms"] = cv
    return {"kappa": float(kappa), "t0_ms": float(t0),
            "mae_ms": float(np.mean(np.abs(out["t_fit_ms"] - y))),
            "cv_mae_ms": float(np.mean(np.abs(cv - y))), "table": out}


def fit_soa(df: pd.DataFrame, D_m: float, level: float = 0.2) -> dict:
    df = _check(df, SOA_COLS, 2)
    x = np.array([(model_time_ms(r.long_m, r.diameter_mm, r.flow_lpm, D_m, level)
                   - model_time_ms(r.short_m, r.diameter_mm, r.flow_lpm, D_m, level)) if r.long_m > r.short_m else 0.0
                  for r in df.itertuples()])
    y, w = df["soa_meas_ms"].to_numpy(float), _weights(df)
    X = x[:, None]
    (kappa,) = _lstsq(X, y, w)
    cv = _cv(X, y, w)
    out = df.copy()
    out["soa_model_ms"] = x
    out["soa_fit_ms"] = kappa * x
    out["soa_cv_ms"] = cv
    return {"kappa": float(kappa), "mae_ms": float(np.mean(np.abs(out["soa_fit_ms"] - y))),
            "cv_mae_ms": float(np.mean(np.abs(cv - y))), "table": out}


def wu_pump_example() -> pd.DataFrame:
    """示例数据：Wu 2024 泵驱动表，转成通用的时间差格式。"""
    from .wu2024 import load_table
    p = load_table("pump")
    return pd.DataFrame({"short_m": 0.10, "long_m": 0.10 + p["dL_cm"] / 100, "diameter_mm": 4.5,
                         "flow_lpm": p["q_mls"] / 2 * 0.06, "soa_meas_ms": p["soa_ms"], "n": p["n"]})
