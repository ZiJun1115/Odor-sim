"""气路各模块与整条气路的仿真（M2）。

气路（拓扑 1，阀在瓶子上游）：
  气源 → 三通阀 → 气味瓶（顶空） → 瓶后管段 → 汇合点（+ 恒定纯空气支路）→ 接头死体积 → 主管路 → 鼻导管出口
拓扑 2（阀在瓶子下游）：气味瓶持续被吹扫（关阀时气流经旁路排走），阀 → 汇合点这段管关阀时是干净空气。

浓度一律以"饱和顶空浓度 = 1"归一化。时间 t = 0 为开阀命令时刻。

已与用户确认的建模选择：
- 支路流量爬升：q(t) = q_nom·(1 − e^{−(t−t_o)/τ_flow})；支路管段按"已流过的体积"换算时间
  τ_v(t) = ∫q dt / q_nom，在 τ_v 上使用额定流量下的管段响应（对流精确，扩散按额定流量近似）；
- 三通阀切换时总流量不变：汇合点之后流量恒为总流量，气味贡献 = c_branch·q(t)/Q_total。
"""

from __future__ import annotations

import dataclasses
import math
from dataclasses import dataclass, field

import numpy as np
from scipy.signal import fftconvolve

from .odorants import resolve_D_m
from .transport import (
    DELIVERY_NUMERICS,
    TubeSegment,
    lpm_to_m3s,
    mm_to_m,
    ms_to_s,
    segment_step_response,
)


@dataclass(frozen=True)
class DeliveryParams:
    """整条气路的参数，全部为国际单位制。"""

    q_total: float          # 总流量 m³/s
    q_const: float          # 恒定纯空气支路 m³/s
    pre_length: float       # 瓶后管段长度 m
    pre_diameter: float     # 瓶后管段内径 m
    down_length: float      # 主管路长度 m
    down_diameter: float    # 主管路内径 m
    v_head: float           # 顶空体积 m³
    k_evap: float           # 蒸发补充系数 1/s
    v_dead: float           # 接头死体积 m³
    tau_flow: float         # 支路流量建立时间常数 s
    valve_delay: float      # 阀门动作延迟 s
    open_duration: float    # 开阀时长 s
    topology: int = 1       # 1：阀在瓶上游；2：阀在瓶下游（持续吹扫）
    D_m: float = 7e-6       # 扩散系数 m²/s
    model: str = "D"        # 管路传输模型
    c_bottle_init: float = 1.0  # 开阀前顶空浓度（相对饱和）
    numerics: dict = field(default_factory=lambda: dict(DELIVERY_NUMERICS), compare=False)

    @property
    def q_odor(self) -> float:
        """气味支路额定流量 = 总流量 − 恒定支路"""
        return self.q_total - self.q_const

    def replace(self, **kw) -> "DeliveryParams":
        return dataclasses.replace(self, **kw)

    @classmethod
    def from_config(cls, cfg: dict) -> "DeliveryParams":
        """从 default.yaml 读取（配置单位：L/min、m、mm、ms、mL）。"""
        md = cfg.get("model_d", {})
        numerics = dict(DELIVERY_NUMERICS)
        numerics.update({
            "nr": md.get("nr", numerics["nr"]),
            "nx": md.get("nx", numerics["nx"]),
            "max_shift": md.get("delivery_max_shift", numerics["max_shift"]),
            "diff_dt_frac": md.get("diff_dt_frac", numerics["diff_dt_frac"]),
            "radial_enhancement": md.get("radial_enhancement", numerics["radial_enhancement"]),
            "stop_tol": md.get("stop_tol", numerics["stop_tol"]),
        })
        return cls(
            q_total=lpm_to_m3s(cfg["flow"]["total_lpm"]),
            q_const=lpm_to_m3s(cfg["flow"]["const_lpm"]),
            pre_length=cfg["pre_tube"]["length_m"],
            pre_diameter=mm_to_m(cfg["pre_tube"]["diameter_mm"]),
            down_length=cfg["tube"]["length_m"],
            down_diameter=mm_to_m(cfg["tube"]["diameter_mm"]),
            v_head=cfg["bottle"]["head_volume_ml"] * 1e-6,
            k_evap=cfg["bottle"]["k_evap_per_s"],
            v_dead=cfg["dead_volume_ml"] * 1e-6,
            tau_flow=ms_to_s(cfg["flow"]["tau_flow_ms"]),
            valve_delay=ms_to_s(cfg["valve"]["delay_ms"]),
            open_duration=ms_to_s(cfg["valve"]["open_ms"]),
            topology=int(cfg["bottle"]["topology"]),
            D_m=resolve_D_m(cfg),
            model=cfg.get("transport_model", "D"),
            c_bottle_init=cfg["bottle"].get("init_saturation", 1.0),
            numerics=numerics,
        )


@dataclass
class DeliveryResult:
    t: np.ndarray          # s，0 = 开阀命令
    c_out: np.ndarray      # 鼻导管出口浓度（流量加权，相对饱和顶空）
    q_branch: np.ndarray   # 气味支路流量 m³/s
    c_bottle: np.ndarray   # 顶空浓度
    c_branch: np.ndarray   # 支路到达汇合点的浓度
    c_merge: np.ndarray    # 汇合后浓度
    info: dict


# ---------------------------------------------------------------------------
# 各模块
# ---------------------------------------------------------------------------

def branch_flow(t: np.ndarray, p: DeliveryParams) -> np.ndarray:
    """气味支路流量：开阀后一阶建立，关阀后一阶衰减。"""
    t_o = p.valve_delay
    t_c = p.valve_delay + p.open_duration
    tau = max(p.tau_flow, 1e-12)
    q = np.zeros_like(t)
    on = (t >= t_o) & (t < t_c)
    q[on] = p.q_odor * (1.0 - np.exp(-(t[on] - t_o) / tau))
    q_c = p.q_odor * (1.0 - math.exp(-(t_c - t_o) / tau))
    off = t >= t_c
    q[off] = q_c * np.exp(-(t[off] - t_c) / tau)
    return q


def bottle_headspace(t: np.ndarray, q: np.ndarray, p: DeliveryParams) -> np.ndarray:
    """气味瓶顶空（搅拌釜 + 蒸发补充）：dC/dt = −(q/V)·C + k·(1 − C)。

    拓扑 1：初值为 c_bottle_init（关阀时静置、接近饱和），用指数积分逐步精确推进；
    拓扑 2：持续以额定流量吹扫，保持稳态 C_ss = k / (k + q_nom/V)。
    """
    if p.topology == 2:
        c_ss = p.k_evap / (p.k_evap + p.q_odor / p.v_head)
        return np.full_like(t, c_ss)
    c = np.empty_like(t)
    c[0] = p.c_bottle_init
    for n in range(len(t) - 1):
        dt = t[n + 1] - t[n]
        q_mid = 0.5 * (q[n] + q[n + 1])
        rate = q_mid / p.v_head + p.k_evap
        if rate <= 0:
            c[n + 1] = c[n]
            continue
        c_eq = p.k_evap / rate
        c[n + 1] = c_eq + (c[n] - c_eq) * math.exp(-rate * dt)
    return c


def convolve_step(step: np.ndarray, x: np.ndarray) -> np.ndarray:
    """线性时不变系统：已知阶跃响应 step（同一时间网格），求输入 x 的输出。"""
    ds = np.diff(step, prepend=0.0)
    return fftconvolve(x, ds)[: len(x)]


def first_order_lag(t: np.ndarray, x: np.ndarray, tau: float) -> np.ndarray:
    """一阶惯性（接头死体积），指数积分。"""
    if tau <= 0:
        return x.copy()
    y = np.empty_like(x)
    y[0] = 0.0
    a = math.exp(-(t[1] - t[0]) / tau)
    for n in range(len(x) - 1):
        y[n + 1] = a * y[n] + (1.0 - a) * x[n + 1]
    return y


# ---------------------------------------------------------------------------
# 整条气路
# ---------------------------------------------------------------------------

def simulate_delivery(p: DeliveryParams, t_end: float, dt: float = 5e-4) -> DeliveryResult:
    """单次开阀的确定性气路响应（M2）。阀门抖动等随机因素在 M4 中加入。"""
    if p.q_odor <= 0:
        raise ValueError("恒定支路流量必须小于总流量（气味支路流量 = 总流量 − 恒定支路 > 0）")
    t = np.arange(0.0, t_end + 0.5 * dt, dt)
    pre = TubeSegment(p.pre_length, p.pre_diameter, p.q_odor)    # 汇合点之前：气味支路流量
    down = TubeSegment(p.down_length, p.down_diameter, p.q_total)  # 汇合点之后：总流量
    warnings: list[str] = []

    q = branch_flow(t, p)
    c_b = bottle_headspace(t, q, p)

    # 支路管段：按已流过的体积换算时间
    tv = np.concatenate([[0.0], np.cumsum(0.5 * (q[1:] + q[:-1]) * dt)]) / p.q_odor
    n_tau = int(math.floor(tv[-1] / dt)) + 1
    tau_grid = np.arange(n_tau) * dt
    s_pre, w = segment_step_response(pre, p.D_m, p.model, tau_grid if n_tau > 1 else t[:2],
                                     numerics=p.numerics)
    warnings += w
    if n_tau > 1:
        # 体积时间 τ 对应的真实时刻（τ_v 单调不减）
        t_of_tau = np.interp(tau_grid, tv, t)
        c_in = np.interp(t_of_tau, t, c_b)
        if p.topology == 1:
            # 瓶后管段关阀时充满气味（浓度 = 开阀前顶空浓度）
            c0 = p.c_bottle_init
            out_tau = c0 - convolve_step(s_pre, c0 - c_in)
        else:
            out_tau = convolve_step(s_pre, c_in)
        c_br = np.interp(tv, tau_grid, out_tau)
    else:
        c_br = np.zeros_like(t)

    # 汇合点：三通阀切换时总流量不变，气味按流量加权混合
    c_merge = c_br * q / p.q_total
    c_dead = first_order_lag(t, c_merge, p.v_dead / p.q_total)

    s_down, w = segment_step_response(down, p.D_m, p.model, t, numerics=p.numerics)
    warnings += w
    c_out = convolve_step(s_down, c_dead)

    info = {
        "segments": {"pre": pre, "down": down},
        "warnings": list(dict.fromkeys(warnings)),
        "c_ref": p.q_odor / p.q_total,  # 饱和顶空 × 汇合稀释（理论上限）
        "t_m": {
            "pre": pre.mean_residence_time,
            "dead": p.v_dead / p.q_total,
            "down": down.mean_residence_time,
        },
    }
    return DeliveryResult(t=t, c_out=c_out, q_branch=q, c_bottle=c_b,
                          c_branch=c_br, c_merge=c_merge, info=info)
