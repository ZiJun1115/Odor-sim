"""PID 实测标定（M6，计划第 4 节第 7 项）。

CSV 格式：两列，第一列时间（ms，0 = 开阀命令），第二列浓度（任意单位，会除以最大值归一化）。
拟合：
- fit_model_a：经验模型 A（t_delay、tau）；
- fit_model_b：经验模型 B（mean、n）；
- fit_delivery：整条气路（主模型 D）的未知参数，如死体积 v_dead、支路启动时间常数 tau_flow、
  扩散系数 D_m（D_m 每次都要重算模型 D，较慢）。模型输出同样按最大值归一化后比较。
拟合优度：R² 与 RMSE（在归一化浓度上计算）。
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.optimize import least_squares

from .components import DeliveryParams, first_order_lag, simulate_delivery
from .transport import model_a_step, model_b_step


@dataclass
class FitResult:
    params: dict
    r2: float
    rmse: float
    t: np.ndarray
    y_data: np.ndarray
    y_fit: np.ndarray


def read_pid_csv(path) -> tuple[np.ndarray, np.ndarray]:
    df = pd.read_csv(path)
    t = df.iloc[:, 0].to_numpy(float) * 1e-3
    c = df.iloc[:, 1].to_numpy(float)
    return t, c / np.max(c)


def _scaled(yf: np.ndarray, y: np.ndarray) -> np.ndarray:
    """幅值系数用线性最小二乘解出：数据按最大值归一化时会被噪声尖峰压低几个百分点，
    若强行要求平台 = 1，优化器会扭曲时间参数来补偿（M6 发现的问题）。"""
    den = float(yf @ yf)
    return yf * (float(yf @ y) / den if den > 0 else 1.0)


def _result(params, t, y, yf) -> FitResult:
    ss_res = float(np.sum((y - yf) ** 2))
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    return FitResult(params, 1.0 - ss_res / ss_tot, float(np.sqrt(ss_res / len(y))), t, y, yf)


def _initial_moments(t, y):
    """由阶跃响应估计均值与方差，作为拟合初值。"""
    yy = np.clip(y / max(y[-1], 1e-9), 0, 1)
    ds = np.diff(yy)
    tm = 0.5 * (t[1:] + t[:-1])
    w = max(ds.sum(), 1e-12)
    mean = float((tm * ds).sum() / w)
    var = float((((tm - mean) ** 2) * ds).sum() / w)
    return mean, max(var, 1e-8)


def fit_model_a(t, y) -> FitResult:
    mean, var = _initial_moments(t, y)
    x0 = [max(mean - np.sqrt(var), 0.0), np.sqrt(var)]
    sol = least_squares(lambda x: _scaled(model_a_step(t, x[0], x[1]), y) - y, x0,
                        bounds=([0, 1e-5], [t[-1], t[-1]]), x_scale=[0.05, 0.05])
    yf = _scaled(model_a_step(t, *sol.x), y)
    return _result({"t_delay": sol.x[0], "tau": sol.x[1]}, t, y, yf)


def fit_model_b(t, y) -> FitResult:
    mean, var = _initial_moments(t, y)
    x0 = [mean, mean**2 / var]
    sol = least_squares(lambda x: _scaled(model_b_step(t, x[0], x[1]), y) - y, x0,
                        bounds=([1e-4, 1.0], [t[-1], 1e4]), x_scale=[0.05, 5.0])
    yf = _scaled(model_b_step(t, *sol.x), y)
    return _result({"mean": sol.x[0], "n": sol.x[1]}, t, y, yf)


# 可拟合的气路参数：名称 → (下界, 上界, 尺度)
DELIVERY_BOUNDS = {
    "v_dead": (0.0, 20e-6, 1e-6),        # m³
    "tau_flow": (1e-4, 0.3, 0.01),       # s
    "valve_delay": (0.0, 0.05, 0.005),   # s
    "D_m": (1e-6, 3e-5, 1e-6),           # m²/s
}


def model_delivery_curve(p: DeliveryParams, t: np.ndarray, tau_pid: float = 0.0) -> np.ndarray:
    res = simulate_delivery(p, t_end=float(t[-1]) + 1e-3, dt=float(t[1] - t[0]))
    c = first_order_lag(res.t, res.c_out, tau_pid) if tau_pid > 0 else res.c_out
    c = np.interp(t, res.t, c)
    return c / max(c.max(), 1e-12)


def fit_delivery(p0: DeliveryParams, t, y, names=("v_dead", "tau_flow"), tau_pid: float = 0.0) -> FitResult:
    """拟合整条气路（主模型 D）中的未知参数。PID 传感器时间常数 tau_pid 视为已知。"""
    lo = [DELIVERY_BOUNDS[n][0] for n in names]
    hi = [DELIVERY_BOUNDS[n][1] for n in names]
    sc = [DELIVERY_BOUNDS[n][2] for n in names]
    x0 = [min(max(getattr(p0, n), l), h) for n, l, h in zip(names, lo, hi)]

    def resid(x):
        p = p0.replace(**dict(zip(names, x)))
        return _scaled(model_delivery_curve(p, t, tau_pid), y) - y

    sol = least_squares(resid, x0, bounds=(lo, hi), x_scale=sc, diff_step=1e-3, max_nfev=60)
    params = dict(zip(names, sol.x))
    yf = _scaled(model_delivery_curve(p0.replace(**params), t, tau_pid), y)
    return _result(params, t, y, yf)
