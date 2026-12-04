"""管路传输模型。

M1 只包含：
- 单位换算、雷诺数、平均停留时间、径向扩散时间与扩散区间判断；
- 模型 D：二维轴对称（r, x）对流—扩散，阶跃输入的出口响应；
- 两个解析参照解：纯层流对流解、Taylor–Aris 一维弥散解（用于测试）。

代码内部一律使用国际单位制（m、s、m³/s、m²/s），只在输入输出处换算。
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from functools import lru_cache

import numpy as np
from scipy.linalg import expm
from scipy.special import erfc, erfcx, gammainc

# 空气物性（计划 2.2）
AIR_DENSITY = 1.2  # kg/m³
AIR_VISCOSITY = 1.8e-5  # Pa·s
RE_LAMINAR_LIMIT = 2300.0

# 扩散区间判据：t_D / t_m 大于此值视为纯对流区，小于其倒数视为 Taylor–Aris 区
REGIME_RATIO = 10.0


# ---------------------------------------------------------------------------
# 单位换算
# ---------------------------------------------------------------------------

def lpm_to_m3s(q_lpm: float) -> float:
    """L/min → m³/s"""
    return q_lpm * 1e-3 / 60.0


def mm_to_m(d_mm: float) -> float:
    """mm → m"""
    return d_mm * 1e-3


def ms_to_s(t_ms: float) -> float:
    """ms → s"""
    return t_ms * 1e-3


# ---------------------------------------------------------------------------
# 管段与基本量
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class TubeSegment:
    """一段圆管。length：m；diameter：内径 m；flow：该段自己的体积流量 m³/s。"""

    length: float
    diameter: float
    flow: float

    @property
    def radius(self) -> float:
        return self.diameter / 2.0

    @property
    def area(self) -> float:
        return math.pi * self.radius**2

    @property
    def volume(self) -> float:
        return self.area * self.length

    @property
    def mean_velocity(self) -> float:
        """截面平均流速 U = Q / A"""
        return self.flow / self.area

    @property
    def mean_residence_time(self) -> float:
        """平均停留时间 t_m = V / Q（注意：不是起始时间）"""
        return self.volume / self.flow


def reynolds_number(flow: float, diameter: float) -> float:
    """Re = 4ρQ / (πμd)"""
    return 4.0 * AIR_DENSITY * flow / (math.pi * AIR_VISCOSITY * diameter)


def radial_diffusion_time(diameter: float, D_m: float) -> float:
    """径向扩散时间 t_D = a² / D_m"""
    return (diameter / 2.0) ** 2 / D_m


def diffusion_regime(seg: TubeSegment, D_m: float) -> str:
    """返回 'convection'（纯层流对流）、'transition'（过渡区）或 'taylor'（长管极限）。"""
    if D_m <= 0:
        return "convection"
    ratio = radial_diffusion_time(seg.diameter, D_m) / seg.mean_residence_time
    if ratio > REGIME_RATIO:
        return "convection"
    if ratio < 1.0 / REGIME_RATIO:
        return "taylor"
    return "transition"


# ---------------------------------------------------------------------------
# 解析参照解
# ---------------------------------------------------------------------------

def laminar_convection_step(t: np.ndarray, t_m: float) -> np.ndarray:
    """纯层流对流（无扩散）阶跃响应：F(t) = 1 − (t_m / 2t)²，t ≥ t_m/2。"""
    t = np.asarray(t, dtype=float)
    out = np.zeros_like(t)
    m = t >= t_m / 2.0
    out[m] = 1.0 - (t_m / (2.0 * t[m])) ** 2
    return out


def taylor_dispersion_coefficient(seg: TubeSegment, D_m: float) -> float:
    """Taylor 弥散项 D_T = U²a² / (48 D_m)。

    完整的 Taylor–Aris 系数还要加上分子扩散 D_m；模型 D 不含轴向扩散，
    所以与模型 D 对照时只用 Taylor 项。
    """
    return seg.mean_velocity**2 * seg.radius**2 / (48.0 * D_m)


def taylor_aris_step(t: np.ndarray, seg: TubeSegment, D_m: float, include_molecular: bool = False) -> np.ndarray:
    """一维对流—弥散方程阶跃响应（Ogata–Banks 解）在 x = L 处的值。"""
    t = np.asarray(t, dtype=float)
    D = taylor_dispersion_coefficient(seg, D_m) + (D_m if include_molecular else 0.0)
    U, L = seg.mean_velocity, seg.length
    out = np.zeros_like(t)
    m = t > 0
    s = 2.0 * np.sqrt(D * t[m])
    z1 = (L - U * t[m]) / s
    z2 = (L + U * t[m]) / s
    # 第二项 exp(UL/D)·erfc(z2) 用 erfcx 改写，避免溢出
    second = np.exp(U * L / D - z2**2) * erfcx(z2)
    out[m] = 0.5 * (erfc(z1) + second)
    return out


# ---------------------------------------------------------------------------
# 模型 D：二维轴对称对流—扩散
# ---------------------------------------------------------------------------

def radial_grid(a: float, nr: int):
    """均匀径向网格：返回环的内外半径（面）和每个环的面积。"""
    faces = np.linspace(0.0, a, nr + 1)
    areas = math.pi * (faces[1:] ** 2 - faces[:-1] ** 2)
    return faces, areas


def ring_velocities(seg: TubeSegment, nr: int) -> np.ndarray:
    """每个环的环内平均轴向速度（抛物线剖面 u = 2U(1 − r²/a²) 在环上的面积平均）。

    该取法使 Σ u_i A_i 精确等于 Q，因此出口流量加权与体积守恒都是精确的。
    """
    faces, _ = radial_grid(seg.radius, nr)
    r_lo, r_hi = faces[:-1], faces[1:]
    return 2.0 * seg.mean_velocity * (1.0 - (r_lo**2 + r_hi**2) / (2.0 * seg.radius**2))


def radial_diffusion_operator(a: float, nr: int, D_m: float):
    """有限体积径向扩散算子 dC/dt = op @ C。

    - 相邻环之间按面上的扩散通量 D_m·2πr_f·(C_{i+1} − C_i)/Δr 交换；
    - r = 0：对称边界，面周长为 0，通量自动为 0；
    - 管壁：零通量（暂不考虑管壁吸附）。
    返回 (op, areas)，面积加权总量 Σ A_i C_i 守恒。
    """
    faces, areas = radial_grid(a, nr)
    dr = a / nr
    op = np.zeros((nr, nr))
    for i in range(nr - 1):
        g = D_m * 2.0 * math.pi * faces[i + 1] / dr  # 内部面 i+1/2 的传导系数
        op[i, i] -= g / areas[i]
        op[i, i + 1] += g / areas[i]
        op[i + 1, i + 1] -= g / areas[i + 1]
        op[i + 1, i] += g / areas[i + 1]
    return op, areas


@dataclass
class StepResponse:
    """阶跃响应结果：t（s）与出口流量加权浓度 c（归一化，入口为 1）。"""

    t: np.ndarray
    c: np.ndarray
    info: dict = field(default_factory=dict)


def _cubic_weights(theta: np.ndarray) -> np.ndarray:
    """三次拉格朗日插值权重，节点偏移 −1, 0, 1, 2，插值点位于 0 与 1 之间的 θ 处。"""
    th = theta
    w_m1 = -th * (th - 1.0) * (th - 2.0) / 6.0
    w_0 = (th + 1.0) * (th - 1.0) * (th - 2.0) / 2.0
    w_1 = -(th + 1.0) * th * (th - 2.0) / 2.0
    w_2 = (th + 1.0) * th * (th - 1.0) / 6.0
    return np.stack([w_m1, w_0, w_1, w_2], axis=-1)


def model_d_step_response(
    seg: TubeSegment,
    D_m: float,
    t_end: float,
    nr: int = 96,
    nx: int = 800,
    dt: float | None = None,
    max_shift: float = 4.0,
    diff_dt_frac: float = 0.05,
    radial_enhancement: float = 1.0,
    stop_tol: float | None = None,
) -> StepResponse:
    """模型 D 的阶跃响应。

    方程：∂C/∂t + u(r) ∂C/∂x = D_m (1/r) ∂/∂r (r ∂C/∂r)，不含轴向扩散。

    数值方法（已与用户确认的方案 A）：Strang 算子分裂
      1. 半步径向扩散：用矩阵指数 expm(½dt·op) 精确推进（无时间步稳定性限制）；
      2. 一步轴向对流：每个径向环按自己的速度做半拉格朗日平移，
         三次插值 + 限幅（夹在相邻两个节点值之间），保证不产生新的极值；
      3. 再半步径向扩散。
    时间步默认取 min(max_shift·Δx/u_max, diff_dt_frac·a²/D_m)。

    参数单位：seg 为国际单位；D_m m²/s；t_end、dt 为 s。
    radial_enhancement：径向混合增强系数（Dean 二次流，默认 1 即关闭）。
    stop_tol：出口浓度达到 1 − stop_tol 后提前结束，其余时刻保持该值（默认不提前结束）。
    """
    a, L = seg.radius, seg.length
    D_eff_r = D_m * radial_enhancement
    dx = L / nx
    u = ring_velocities(seg, nr)
    _, areas = radial_grid(a, nr)
    weights = u * areas / seg.flow  # 出口流量加权，Σ = 1

    if dt is None:
        dt = max_shift * dx / u.max()
        if D_eff_r > 0:
            dt = min(dt, diff_dt_frac * a**2 / D_eff_r)
    nsteps = int(math.ceil(t_end / dt))

    # 径向扩散半步传播矩阵
    if D_eff_r > 0:
        op, _ = radial_diffusion_operator(a, nr, D_eff_r)
        half = expm(0.5 * dt * op)
    else:
        half = None

    # 对流：每个环的平移量 s = u·dt/Δx = k + f
    s = u * dt / dx
    k = np.floor(s).astype(int)
    f = s - k
    theta = 1.0 - f  # 出发点位于节点 p = j−k−1 与 p+1 之间的 θ 处
    w = _cubic_weights(theta)  # (nr, 4)

    n_nodes = nx + 1
    ghost = int(k.max()) + 3
    j = np.arange(n_nodes)
    # 在左侧补 ghost 个入口值后的数组中的下标
    p = j[None, :] - k[:, None] - 1 + ghost  # (nr, n_nodes)
    idx = np.stack([p - 1, p, p + 1, p + 2], axis=-1)  # (nr, n_nodes, 4)
    idx_flat = idx.reshape(nr, -1)

    C = np.zeros((nr, n_nodes))
    C[:, 0] = 1.0  # t = 0⁺ 入口浓度跃升为 1
    c_out = np.empty(nsteps + 1)
    c_out[0] = weights @ C[:, -1]

    pad = np.empty((nr, ghost + n_nodes + 2))
    pad[:, :ghost] = 1.0  # 入口上游：进入管路的都是浓度 1 的气体
    for n in range(1, nsteps + 1):
        if half is not None:
            C = half @ C
        pad[:, ghost:ghost + n_nodes] = C
        pad[:, ghost + n_nodes:] = C[:, -1:]  # 出口外推（只用于插值模板）
        vals = np.take_along_axis(pad, idx_flat, axis=1).reshape(nr, n_nodes, 4)
        new = np.einsum("rjm,rm->rj", vals, w)
        lo = np.minimum(vals[..., 1], vals[..., 2])
        hi = np.maximum(vals[..., 1], vals[..., 2])
        C = np.clip(new, lo, hi)
        C[:, 0] = 1.0
        if half is not None:
            C = half @ C
        c_out[n] = weights @ C[:, -1]
        if stop_tol is not None and c_out[n] >= 1.0 - stop_tol:
            c_out[n + 1:] = c_out[n]
            break

    t = np.arange(nsteps + 1) * dt
    info = {"nr": nr, "nx": nx, "dt": dt, "nsteps": nsteps, "D_m": D_m}
    return StepResponse(t=t, c=c_out, info=info)


# ---------------------------------------------------------------------------
# 经验模型 A、B 与模型 C
# ---------------------------------------------------------------------------

def model_a_step(t: np.ndarray, t_delay: float, tau: float) -> np.ndarray:
    """模型 A：推流时延 + 一阶惯性。只作经验拟合，参数无物理意义。"""
    t = np.asarray(t, dtype=float)
    out = np.zeros_like(t)
    m = t >= t_delay
    if tau <= 0:
        out[m] = 1.0
    else:
        out[m] = 1.0 - np.exp(-(t[m] - t_delay) / tau)
    return out


def model_b_step(t: np.ndarray, mean: float, n: float) -> np.ndarray:
    """模型 B：串联 n 个搅拌釜（总平均停留时间 mean）。n 可取非整数（伽马分布）。"""
    t = np.asarray(t, dtype=float)
    return gammainc(n, np.maximum(t, 0.0) * n / mean)


def model_c_step(t: np.ndarray, seg: TubeSegment, D_m: float) -> np.ndarray:
    """模型 C：一维 Taylor–Aris，D_eff = D_m + U²a²/(48 D_m)。只在长管极限有效。"""
    return taylor_aris_step(t, seg, D_m, include_molecular=True)


def response_moments(t: np.ndarray, s: np.ndarray):
    """阶跃响应对应的停留时间分布的均值与方差（按增量加权，取区间中点）。"""
    t = np.asarray(t, dtype=float)
    ds = np.diff(s)
    tm = 0.5 * (t[1:] + t[:-1])
    w = ds.sum()
    mean = float((tm * ds).sum() / w)
    var = float((((tm - mean) ** 2) * ds).sum() / w)
    return mean, var


def match_model_b(mean: float, var: float) -> float:
    """模型 B 的 N：使均值与方差和参照响应一致，N = mean² / var。"""
    return mean**2 / var


def match_model_a(mean: float, var: float):
    """模型 A 的 (t_delay, tau)：一阶惯性方差 = tau²，均值 = t_delay + tau。"""
    tau = math.sqrt(var)
    return max(mean - tau, 0.0), tau


@lru_cache(maxsize=64)
def _model_d_cached(L, d, Q, D_m, t_end, nr, nx, max_shift, diff_dt_frac, radial_enhancement, stop_tol):
    res = model_d_step_response(
        TubeSegment(L, d, Q), D_m, t_end, nr=nr, nx=nx, max_shift=max_shift,
        diff_dt_frac=diff_dt_frac, radial_enhancement=radial_enhancement, stop_tol=stop_tol,
    )
    return res.t, res.c


# 在整条气路中使用模型 D 时的数值设置：时间步放大到 max_shift = 16
# （默认工况下与 max_shift = 4 相比，t10/t50/上升时间差别 ≤ 0.03%，速度快 4 倍）
DELIVERY_NUMERICS = {
    "nr": 96, "nx": 800, "max_shift": 16.0, "diff_dt_frac": 0.05,
    "radial_enhancement": 1.0, "stop_tol": 1e-6,
}


def stretch_step(t: np.ndarray, s: np.ndarray, factor: float) -> np.ndarray:
    """管路系数 κ：把阶跃响应在时间上拉伸 κ 倍（κ = 1 不变）。

    用来吸收模型 D（直管、充分发展层流）以外的效应：管壁吸附、弯管与接头混合、内径偏差等。
    κ 要用 PID 实测数据标定（见 odor_sim/wu2024.py），不是物理推导值。
    """
    if factor == 1.0:
        return s
    return np.interp(t / factor, t, s)


def segment_step_response(seg: TubeSegment, D_m: float, model: str, t: np.ndarray,
                          numerics: dict | None = None, model_params: dict | None = None):
    """统一接口：返回该管段在时间网格 t 上的阶跃响应，以及警告列表。

    model：'D'（主模型）、'A'、'B'（经验模型，默认自动匹配模型 D 的均值与方差）、'C'（Taylor–Aris）。
    model_params：A 可给 {'t_delay', 'tau'}，B 可给 {'n'}（均值固定为 V/Q）；不给则自动匹配。
    """
    t = np.asarray(t, dtype=float)
    num = {**DELIVERY_NUMERICS, **(numerics or {})}
    model_params = model_params or {}
    warnings = []
    re = reynolds_number(seg.flow, seg.diameter)
    if re > RE_LAMINAR_LIMIT:
        warnings.append(f"雷诺数 Re = {re:.0f} 超过 2300，可能不是层流，模型不适用")

    def model_d(t_end):
        td, cd = _model_d_cached(seg.length, seg.diameter, seg.flow, D_m, float(t_end),
                                 num["nr"], num["nx"], num["max_shift"], num["diff_dt_frac"],
                                 num["radial_enhancement"], num["stop_tol"])
        return np.interp(t, td, cd)

    def d_moments():
        t_match = max(float(t[-1]), 12.0 * seg.mean_residence_time)
        tt = np.linspace(0.0, t_match, 20001)
        td, cd = _model_d_cached(seg.length, seg.diameter, seg.flow, D_m, t_match,
                                 num["nr"], num["nx"], num["max_shift"], num["diff_dt_frac"],
                                 num["radial_enhancement"], num["stop_tol"])
        return response_moments(tt, np.interp(tt, td, cd))

    if model == "D":
        s = model_d(t[-1])
    elif model == "A":
        if "t_delay" in model_params:
            t_delay, tau = model_params["t_delay"], model_params.get("tau", 0.0)
        else:
            t_delay, tau = match_model_a(*d_moments())
        s = model_a_step(t, t_delay, tau)
    elif model == "B":
        if "n" in model_params:
            mean, n = seg.mean_residence_time, model_params["n"]
        else:
            mean, var = d_moments()
            n = match_model_b(mean, var)
        s = model_b_step(t, mean, n)
    elif model == "C":
        s = model_c_step(t, seg, D_m)
        regime = diffusion_regime(seg, D_m)
        if regime != "taylor":
            warnings.append(f"模型 C（Taylor–Aris）在当前区间（{regime}）不成立，该模型仅供参考，以实测标定为准")
    else:
        raise ValueError(f"未知模型：{model}")
    return s, warnings


# ---------------------------------------------------------------------------
# 指标辅助
# ---------------------------------------------------------------------------

def arrival_time(t: np.ndarray, c: np.ndarray, level: float) -> float:
    """C 首次达到 level 的时刻（线性插值）。未达到时返回 nan。"""
    idx = np.nonzero(c >= level)[0]
    if idx.size == 0:
        return float("nan")
    i = int(idx[0])
    if i == 0:
        return float(t[0])
    c0, c1 = c[i - 1], c[i]
    return float(t[i - 1] + (level - c0) / (c1 - c0) * (t[i] - t[i - 1]))
