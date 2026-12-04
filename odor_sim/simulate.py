"""单次 trial（M3）与蒙特卡洛（M4）。

单次 trial：先模拟 K 个呼吸周期作为历史，在第 K 个周期的吸气上触发；
出口浓度 = 名义气路响应（M2，确定性）按开阀命令时刻平移，再叠加本次的随机扰动（M4）。
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import yaml

from .breathing import Breath, BreathParams, Events, detect_events, generate_breathing
from .components import DeliveryParams, DeliveryResult, simulate_delivery
from .metrics import first_crossing_after, hit_rate
from .odorants import load_odorants, vapor_pressure
from .transport import arrival_time
from .trigger import TriggerParams, command_time

ROOT = Path(__file__).resolve().parents[1]
K_TARGET = 5   # 第 K 个周期为目标吸气（之前的周期作为历史）
DT = 1e-3      # trial 时间网格 s


@dataclass
class Nominal:
    """名义气路响应（开阀命令在 t = 0，无抖动）。"""

    delivery: DeliveryResult
    t: np.ndarray
    y: np.ndarray          # 归一化浓度（除以开阀期间峰值）
    peak: float            # 归一化参照（相对饱和顶空）
    t10: float
    t50: float
    t90: float

    @classmethod
    def compute(cls, p: DeliveryParams) -> "Nominal":
        res = simulate_delivery(p, t_end=p.valve_delay + p.open_duration + 1.0)
        peak = float(res.c_out.max())
        y = res.c_out / peak
        t10, t50, t90 = (arrival_time(res.t, y, lv) for lv in (0.1, 0.5, 0.9))
        return cls(res, res.t, y, peak, t10, t50, t90)


@dataclass
class TrialSetup:
    delivery: DeliveryParams
    breath: BreathParams
    nominal: Nominal
    jitter: dict = field(default_factory=dict)  # M4：随机扰动参数
    odorant: dict | None = None                 # 气味预设（决定温度对浓度的影响）
    temperature_K: float = 298.15

    @classmethod
    def from_config(cls, cfg: dict) -> "TrialSetup":
        p = DeliveryParams.from_config(cfg)
        jit = cfg.get("noise", {})
        jitter = {
            "valve_sd": cfg["valve"].get("jitter_ms", 0.0) * 1e-3,
            "flow_rel": jit.get("flow_rel", 0.0),
            "temp_sd_K": jit.get("temp_sd_K", 0.0),
        }
        oc = cfg.get("odorant", {})
        od = load_odorants().get(oc.get("preset")) if oc.get("preset") else None
        T = oc.get("temperature_C", 25.0) + 273.15
        return cls(p, BreathParams.from_config(cfg), Nominal.compute(p), jitter, od, T)

    def with_odorant(self, key: str, override_D_m: float | None = None) -> "TrialSetup":
        """切换气味预设；扩散系数改变时重新计算名义气路响应。"""
        od = load_odorants()[key]
        D_m = override_D_m if override_D_m is not None else od["D_m"]["value"]
        p = self.delivery.replace(D_m=D_m)
        nominal = self.nominal if D_m == self.delivery.D_m else Nominal.compute(p)
        return dataclasses.replace(self, delivery=p, nominal=nominal, odorant=od)

    @classmethod
    def from_default_config(cls) -> "TrialSetup":
        cfg = yaml.safe_load((ROOT / "config" / "default.yaml").read_text(encoding="utf-8"))
        return cls.from_config(cfg)

    def with_breath(self, bp: BreathParams) -> "TrialSetup":
        return dataclasses.replace(self, breath=bp)

    def with_jitter(self, **kw) -> "TrialSetup":
        return dataclasses.replace(self, jitter={**self.jitter, **kw})


@dataclass
class TrialResult:
    strategy: int
    t: np.ndarray
    flow: np.ndarray
    conc: np.ndarray            # 归一化出口浓度
    breath: Breath
    events: Events
    target_inhale: float        # 目标吸气的真实起点
    target_exhale: float        # 该吸气结束（呼气起点）
    t_cmd: float                # 开阀命令时刻
    t_open: float               # 阀门实际打开时刻
    late: bool
    t10: float                  # 绝对时刻
    t50: float
    t90: float
    marker: float               # 按固定偏移（名义 t50）补打的 marker 时刻
    hit_rate: float
    amp: float = 1.0            # 本次幅值（相对名义），反映温度等对浓度的影响
    valid: bool = True          # 触发所需事件漏检时为 False，统计时剔除

    @property
    def onset(self) -> float:
        return self.t10 - self.t_cmd

    @property
    def rise(self) -> float:
        return self.t90 - self.t10

    @property
    def t50_rel(self) -> float:
        return self.t50 - self.t_cmd

    @property
    def marker_error(self) -> float:
        return self.marker - self.t50


def _per_cycle(times: np.ndarray, onsets: np.ndarray) -> np.ndarray:
    """把检测事件分配到呼吸周期：每个周期取落在 [起点, 下一起点) 内的第一个事件。"""
    out = np.full(len(onsets), np.nan)
    bounds = np.concatenate([onsets, [np.inf]])
    for i in range(len(onsets)):
        m = times[(times >= bounds[i]) & (times < bounds[i + 1])]
        if m.size:
            out[i] = m[0]
    return out


def run_trial(setup: TrialSetup, trig: TriggerParams, rng: np.random.Generator) -> TrialResult:
    bp, nom, jit = setup.breath, setup.nominal, setup.jitter
    br = generate_breathing(bp, n_cycles=K_TARGET + 3, dt=DT, rng=rng)
    ev = detect_events(br, bp, rng=rng)
    det_in = _per_cycle(ev.inhale, br.inhale_onsets)
    # 呼气事件按"吸气起点 → 下一吸气起点"分配到同一周期
    det_ex = _per_cycle(ev.exhale, br.inhale_onsets)

    cmd = command_time(trig, bp, det_in, det_ex, K_TARGET, lead=nom.t50)

    # 随机扰动（M4）：阀门延迟抖动、流量波动（时间按 Q0/Q 伸缩）、温度（幅值）
    dv = rng.normal(0.0, jit.get("valve_sd", 0.0)) if jit.get("valve_sd", 0.0) > 0 else 0.0
    eps = rng.uniform(-1.0, 1.0) * jit.get("flow_rel", 0.0)
    amp = 1.0
    t_sd = jit.get("temp_sd_K", 0.0)
    if t_sd > 0 and setup.odorant is not None:
        p_ref = vapor_pressure(setup.odorant, setup.temperature_K)
        if p_ref is not None:
            dT = rng.normal(0.0, t_sd)
            amp = vapor_pressure(setup.odorant, setup.temperature_K + dT) / p_ref
    tau = br.t - cmd.t_cmd - dv
    # 阀门之后的部分按流量伸缩：t' = t_v + (t − t_v)·(1 + eps)
    tv0 = setup.delivery.valve_delay
    tau_scaled = np.where(tau > tv0, tv0 + (tau - tv0) * (1.0 + eps), tau)
    conc = amp * np.interp(tau_scaled, nom.t, nom.y, left=0.0, right=0.0)

    t10, t50, t90 = (first_crossing_after(br.t, conc, lv, cmd.t_cmd) for lv in (0.1, 0.5, 0.9))
    inhaling = br.flow > 0
    return TrialResult(
        strategy=trig.strategy, t=br.t, flow=br.flow, conc=conc, breath=br, events=ev,
        target_inhale=float(br.inhale_onsets[K_TARGET]),
        target_exhale=float(br.exhale_onsets[K_TARGET]),
        t_cmd=cmd.t_cmd, t_open=cmd.t_cmd + tv0 + dv, late=cmd.late,
        t10=t10, t50=t50, t90=t90, marker=cmd.t_cmd + nom.t50,
        hit_rate=hit_rate(conc, inhaling) if cmd.valid else float("nan"), amp=amp,
        valid=cmd.valid,
    )


# ---------------------------------------------------------------------------
# 蒙特卡洛（M4）
# ---------------------------------------------------------------------------

CURVE_GRID = np.arange(-0.3, 1.8, 2e-3)  # 叠加曲线的相对时间网格 s

METRIC_NAMES = {
    "onset": "起始时间（开阀命令 → 10%）",
    "rise": "上升时间（10% → 90%）",
    "t50": "t50（开阀命令 → 50%）",
    "hit_rate": "吸气命中率",
    "marker_error": "marker 误差（marker − 真实 t50）",
    "t50_vs_inhale": "t50 相对吸气起点",
}


@dataclass
class MCResult:
    trials: "pd.DataFrame"        # 每次 trial 的指标（时间单位 s）
    summary: "pd.DataFrame"       # 有效 trial 的均值、标准差（抖动）、最小、最大
    n_valid: int
    n_invalid: int
    late_fraction: float
    curves_cmd: np.ndarray        # 对齐到开阀命令的浓度曲线（有效 trial）
    curves_marker: np.ndarray     # 对齐到 marker 的浓度曲线
    grid: np.ndarray = field(default_factory=lambda: CURVE_GRID.copy())


def monte_carlo(setup: TrialSetup, trig: TriggerParams, n: int = 200, seed: int = 0) -> MCResult:
    import pandas as pd

    rng = np.random.default_rng(seed)
    rows, cc, cm = [], [], []
    for _ in range(n):
        tr = run_trial(setup, trig, rng)
        rows.append({
            "onset": tr.onset, "rise": tr.rise, "t50": tr.t50_rel, "hit_rate": tr.hit_rate,
            "marker_error": tr.marker_error, "t50_vs_inhale": tr.t50 - tr.target_inhale,
            "late": tr.late, "valid": tr.valid, "amp": tr.amp,
        })
        if tr.valid:
            cc.append(np.interp(tr.t_cmd + CURVE_GRID, tr.t, tr.conc))
            cm.append(np.interp(tr.marker + CURVE_GRID, tr.t, tr.conc))
    df = pd.DataFrame(rows)
    ok = df[df["valid"]]
    cols = list(METRIC_NAMES)
    summary = pd.DataFrame({
        "mean": ok[cols].mean(), "std": ok[cols].std(ddof=1),
        "min": ok[cols].min(), "max": ok[cols].max(),
        # 有效样本数：浓度未达到 10%/50%/90%（如温度使幅值偏低）的 trial 记为 nan，不参与该指标
        "n": ok[cols].notna().sum(),
    })
    return MCResult(
        trials=df, summary=summary, n_valid=len(ok), n_invalid=n - len(ok),
        late_fraction=float(ok["late"].mean()) if len(ok) else float("nan"),
        curves_cmd=np.array(cc).reshape(len(cc), len(CURVE_GRID)),
        curves_marker=np.array(cm).reshape(len(cm), len(CURVE_GRID)),
    )
