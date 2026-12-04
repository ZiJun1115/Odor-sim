"""气味预设：蒸气压（含温度依赖）、饱和浓度、扩散系数（计划 2.5 节）。

蒸气压模型：
- clarke_glew：Štejfa 2019 Table 12 的 Clarke–Glew 方程（参考温度 θ，p⁰ = 100 kPa）；
- two_point：两点 Clausius–Clapeyron（ln p 对 1/T 线性）；
- none：无可靠数据，需 PID 标定（返回 None）。
溶液：p = γ · x · p_纯，x 由质量分数和溶剂摩尔质量换算（拉乌尔定律，γ 默认 1）。
"""

from __future__ import annotations

import math
from pathlib import Path

import yaml

R_GAS = 8.314462618  # J/(mol·K)
P0 = 1e5             # Clarke–Glew 参考压力 Pa
P_ATM = 101325.0     # Pa
ROOT = Path(__file__).resolve().parents[1]
DEFAULT_D_M = 7e-6


def load_odorants(path: Path | None = None) -> dict:
    path = path or ROOT / "config" / "odorants.yaml"
    data = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    for key, od in data.items():
        od["key"] = key
    return data


def _clarke_glew(vp: dict, T: float) -> float:
    th = vp["theta"]
    rhs = (
        -vp["dG"] / th
        + vp["dH"] * (1.0 / th - 1.0 / T)
        + vp["dCp"] * (th / T - 1.0 + math.log(T / th))
        + 0.5 * th * vp["dCp_dT"] * (T / th - th / T - 2.0 * math.log(T / th))
    )
    return P0 * math.exp(rhs / R_GAS)


def _two_point(vp: dict, T: float) -> float:
    (T1, p1), (T2, p2) = vp["points_K_Pa"]
    slope = (math.log(p2) - math.log(p1)) / (1.0 / T2 - 1.0 / T1)
    return p1 * math.exp(slope * (1.0 / T - 1.0 / T1))


def vapor_pressure(od: dict, T: float, pure: bool = False) -> float | None:
    """气相分压（Pa）。pure=True 时返回纯物质蒸气压，不计溶液稀释。"""
    vp = od["vapor_pressure"]
    model = vp.get("model", "none")
    if model == "clarke_glew":
        p = _clarke_glew(vp, T)
    elif model == "two_point":
        p = _two_point(vp, T)
    else:
        return None
    if pure or "mass_fraction" not in od:
        return p
    w = od["mass_fraction"]
    M, Ms = od["molar_mass"], od["solvent"]["molar_mass"]
    x = (w / M) / (w / M + (1.0 - w) / Ms)
    gamma = od.get("activity_coefficient", {}).get("value", 1.0)
    return gamma * x * p


def saturation_ppm(od: dict, T: float) -> float | None:
    p = vapor_pressure(od, T)
    return None if p is None else p / P_ATM * 1e6


def temperature_amplitude_sd(od: dict, T: float, sd_K: float) -> float:
    """室温波动 sd_K 引起的饱和浓度相对标准差（线性化）：(d ln p / dT)·sd_K。"""
    p1, p2 = vapor_pressure(od, T - 0.01), vapor_pressure(od, T + 0.01)
    if p1 is None:
        return 0.0
    return (math.log(p2) - math.log(p1)) / 0.02 * sd_K


def resolve_D_m(cfg: dict, odorants: dict | None = None) -> float:
    """配置中 odorant.D_m 为 null 时用预设值。"""
    oc = cfg.get("odorant", {})
    if oc.get("D_m") is not None:
        return float(oc["D_m"])
    preset = oc.get("preset")
    if preset:
        odorants = odorants or load_odorants()
        return float(odorants[preset]["D_m"]["value"])
    return DEFAULT_D_M
