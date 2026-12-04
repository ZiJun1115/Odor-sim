"""阀门时间表与时变流量（M8）。

用途：做"一次吸气内先后送出两种气味"这类实验（如 Wu et al. 2024, Nat Hum Behav：两种气味相隔 60 ms、
送气精度 18 ms）。每个阀门有自己的动作时刻：
  t_on_ms  ：开阀命令后多少 ms 从"常态"切换（常闭阀打开 / 常开阀关闭）；
  t_off_ms ：多少 ms 切换回常态（≤ t_on_ms 表示不切回，即一直保持）。
所有时刻再加上全局阀门延迟（以及蒙特卡洛中每个阀门自己的抖动）。

计算方法：
1. 时间轴按阀门动作切成若干段，每段各阀状态固定，用泊肃叶管网求各段流量（M7）。
   可选 tau_flow：各连线流量按同一时间常数一阶过渡（同一时间常数保证每个节点流入 = 流出）。
2. 浓度按流向逐个元件传播，每个气味瓶单独算（线性系统）。
   - 管子：按"已流过的体积"计时 τ_v(t) = ∫q dt / q_ref，在 τ_v 上用 q_ref 下的阶跃响应（模型 D）。
     对流部分精确（体积守恒），扩散部分按 q_ref 近似（M2 已用同样方法处理流量爬升）。
     q_ref = 该管子各段中的最大流量。
   - 死体积 / 气味瓶：按瞬时流量逐步指数积分。
   - 没有气流的元件保持原浓度。
3. 开阀前（t < 0）的初始状态：所有阀门处于常态时的稳态（M7 的规则：静置的气味瓶为饱和，
   静置管段继承上游，关着的阀不传递）。
限制：实验过程中某段管子流向反转时报错（暂不支持）。
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import pandas as pd

from .breathing import BreathParams, detect_events, generate_breathing
from .components import convolve_step
from .device import Device, DeviceError, Flows, _initial_state, solve_flows, valve_is_open
from .transport import DELIVERY_NUMERICS, TubeSegment, arrival_time, segment_step_response, stretch_step


def valve_switch_times(n, valve_delay: float, offset: float = 0.0) -> list[float]:
    on = float(n.params.get("t_on_ms", 0.0) or 0.0) / 1000
    off = float(n.params.get("t_off_ms", 0.0) or 0.0) / 1000
    times = [valve_delay + offset + on]
    if off > on:
        times.append(valve_delay + offset + off)
    return times


def physical_valve(vid: str) -> str:
    """三通阀展开出的两个阀（"X·开阀后通"、"X·开阀前通"）属于同一个实物阀，抖动相同。"""
    return vid.split("·")[0]


@dataclass
class ScheduleResult:
    t: np.ndarray
    conc: dict              # 元件 → {气味瓶 → 浓度数组}
    species: list
    q: dict                 # 元件 → 流量数组 m³/s
    segments: list          # 各段的 Flows
    seg_start: list         # 各段开始时刻 s
    f_pre: Flows
    warnings: list

    def node(self, nid: str, species: str | None = None) -> np.ndarray:
        d = self.conc[nid]
        if species is not None:
            return d[species]
        return np.sum([d[s] for s in self.species], axis=0) if self.species else np.zeros_like(self.t)


def _ffill(x: np.ndarray, first: float) -> np.ndarray:
    """把 nan（没有气流流入的时刻）用前一个有效值填充。"""
    x = x.copy()
    if np.isnan(x[0]):
        x[0] = first
    idx = np.where(~np.isnan(x), np.arange(len(x)), 0)
    np.maximum.accumulate(idx, out=idx)
    return x[idx]


def simulate_schedule(dev: Device, t_end: float, dt: float = 5e-4, valve_delay: float = 0.003,
                      D_m: float = 7e-6, model: str = "D", numerics: dict | None = None,
                      tau_flow: float = 0.0, offsets: dict | None = None) -> ScheduleResult:
    num = {**DELIVERY_NUMERICS, **(numerics or {})}
    offsets = offsets or {}
    t = np.arange(0.0, t_end + 0.5 * dt, dt)
    N = len(t)
    valves = {k: n for k, n in dev.nodes.items() if n.type == "valve"}
    switch = {k: valve_switch_times(n, valve_delay, offsets.get(physical_valve(k), 0.0)) for k, n in valves.items()}

    def state_at(time):
        return {k: valve_is_open(n, False) != (sum(ts <= time + 1e-12 for ts in switch[k]) % 2 == 1)
                for k, n in valves.items()}

    f_pre = solve_flows(dev, open_map={k: valve_is_open(n, False) for k, n in valves.items()})
    bounds = sorted({0.0} | {max(ts, 0.0) for v in switch.values() for ts in v if ts <= t[-1]})
    segments, seg_idx = [], []
    for b in bounds:
        segments.append(solve_flows(dev, open_map=state_at(b)))
        seg_idx.append(min(int(round(b / dt)), N - 1))

    # 连线方向：整个实验（含开阀前）必须一致
    orient = {}
    for f in [f_pre] + segments:
        for (a, b) in f.edge_flow:
            if orient.get(frozenset((a, b)), (a, b)) != (a, b):
                raise DeviceError(f"连线 {a} — {b} 的流向在实验中反转，暂不支持这种设计")
            orient[frozenset((a, b))] = (a, b)
    edges = list(orient.values())

    # 各连线、各元件的流量时间序列
    eq = {}
    for e in edges:
        arr = np.empty(N)
        for s_i, (f, i0) in enumerate(zip(segments, seg_idx)):
            i1 = seg_idx[s_i + 1] if s_i + 1 < len(seg_idx) else N
            arr[i0:i1] = f.edge_flow.get(e, 0.0)
        if tau_flow > 0:   # 一阶过渡，初值为开阀前流量
            a_ = math.exp(-dt / tau_flow)
            y = np.empty(N)
            prev = f_pre.edge_flow.get(e, 0.0)
            for i in range(N):
                prev = a_ * prev + (1 - a_) * arr[i]
                y[i] = prev
            arr = y
        eq[e] = arr
    q = {k: np.zeros(N) for k in dev.nodes}
    for (a, b), arr in eq.items():
        q[b] += arr
    for k, n in dev.nodes.items():
        if n.type == "source":
            q[k] = sum(arr for (a, b), arr in eq.items() if a == k) if any(a == k for a, _ in eq) else np.zeros(N)

    # 流向拓扑顺序
    indeg = {k: 0 for k in dev.nodes}
    outs = {k: [] for k in dev.nodes}
    for a, b in edges:
        indeg[b] += 1
        outs[a].append(b)
    order, stack = [], [k for k in dev.nodes if indeg[k] == 0]
    while stack:
        u = stack.pop()
        order.append(u)
        for v in outs[u]:
            indeg[v] -= 1
            if indeg[v] == 0:
                stack.append(v)

    # 管子：参考流量下的阶跃响应
    warnings, steps = [], {}
    for k, n in dev.nodes.items():
        if n.type == "tube" and q[k].max() > 0:
            q_ref = float(q[k].max())
            seg = TubeSegment(n.params["length_m"], n.params["diameter_mm"] * 1e-3, q_ref)
            s, w = segment_step_response(seg, D_m, model, t, numerics=num)
            s = stretch_step(t, s, float(n.params.get("delay_factor", 1.0)))   # 管路系数 κ
            steps[k] = (q_ref, s)
            warnings += [f"{k}：{x}" for x in w]

    species = [k for k, n in dev.nodes.items() if n.type == "bottle"]
    ins = {k: [(a, eq[(a, b)]) for (a, b) in edges if b == k] for k in dev.nodes}
    conc = {k: {} for k in dev.nodes}
    for sp in species:
        c0 = _initial_state(dev, f_pre, sp)
        y = {}
        for k in order:
            n = dev.nodes[k]
            if n.type == "source":
                y[k] = np.zeros(N)
                continue
            if not ins[k]:
                y[k] = np.full(N, c0[k])
                continue
            qin = sum(arr for _, arr in ins[k])
            num_ = sum(arr * y[a] for a, arr in ins[k])
            with np.errstate(invalid="ignore", divide="ignore"):
                u = np.where(qin > 0, num_ / np.where(qin > 0, qin, 1.0), np.nan)
            u = _ffill(u, c0[k])
            if n.type == "tube":
                if k not in steps:
                    y[k] = np.full(N, c0[k])
                    continue
                q_ref, s = steps[k]
                tv = np.concatenate([[0.0], np.cumsum(q[k][:-1]) * dt]) / q_ref   # 体积时间
                m = int(math.floor(tv[-1] / dt + 1e-9)) + 1
                tau_grid = np.arange(m) * dt
                c_in = np.interp(tau_grid, tv, u)            # 体积 τ 进入管子时的入口浓度
                out_tau = c0[k] + convolve_step(s[:m], c_in - c0[k])
                y[k] = np.interp(tv, tau_grid, out_tau)
            elif n.type in ("dead_volume", "bottle"):
                V = (n.params["volume_ml"] if n.type == "dead_volume" else n.params["head_ml"]) * 1e-6
                kk = n.params.get("k_evap", 0.0) if (n.type == "bottle" and k == sp) else 0.0
                c = np.empty(N)
                c[0] = c0[k]
                for i in range(N - 1):
                    rq = q[k][i] / V
                    rate = rq + kk
                    if rate <= 0:
                        c[i + 1] = c[i]
                        continue
                    ui = 0.5 * (u[i] + u[i + 1]) if n.type == "bottle" else u[i + 1]
                    c_eq = (rq * ui + kk) / rate
                    c[i + 1] = c_eq + (c[i] - c_eq) * math.exp(-rate * dt)
                y[k] = c
            else:
                y[k] = np.where(qin > 0, u, np.nan)
                y[k] = _ffill(y[k], c0[k])
        for k in dev.nodes:
            conc[k][sp] = y.get(k, np.full(N, c0.get(k, 0.0)))
    return ScheduleResult(t, conc, species, q, segments, [t[i] for i in seg_idx], f_pre,
                          list(dict.fromkeys(warnings)))


# ---------------------------------------------------------------------------
# 吸气触发 + 时序精度蒙特卡洛
# ---------------------------------------------------------------------------

def nose_outlet(dev: Device) -> str:
    noses = [k for k, n in dev.nodes.items() if n.type == "outlet" and n.params.get("kind") == "nose"]
    if not noses:
        raise DeviceError("装置里没有鼻导管出口")
    return noses[0]


def precision_mc(dev: Device, n: int, valve_sigma: float, valve_delay: float, D_m: float, t_end: float,
                 species: tuple, breath: BreathParams | None = None, breath_noise: float | None = None,
                 seed: int = 0, numerics: dict | None = None, tau_flow: float = 0.0) -> pd.DataFrame:
    """吸气触发（检测到吸气即发开阀命令）下的时序精度。

    每次 trial：生成呼吸并检测吸气起点（检测滞后 = 阈值 + 去抖 + 传感器延迟 + 噪声），
    每个实物阀各自抖动 N(0, valve_sigma)，重新计算整套时变气路。
    输出：各气味在鼻导管处 t50（相对真实吸气起点，各自按本次峰值归一化）、送达间隔 soa_ms（第二种 − 第一种）。
    """
    rng = np.random.default_rng(seed)
    bp = breath or BreathParams()
    if breath_noise is not None:
        bp = BreathParams(**{**bp.__dict__, "noise": breath_noise})
    nose = nose_outlet(dev)
    phys = sorted({physical_valve(k) for k, x in dev.nodes.items() if x.type == "valve"})
    rows = []
    for _ in range(n):
        br = generate_breathing(bp, 2, 5e-4, rng)
        ev = detect_events(br, bp, rng)
        ok = len(ev.inhale) > 0 and ev.inhale[0] < br.exhale_onsets[0]
        lag = float(ev.inhale[0] - br.inhale_onsets[0]) if ok else float("nan")
        offs = {v: valve_sigma * rng.standard_normal() for v in phys}
        row = {"valid": ok, "lag_ms": lag * 1e3}
        if ok:
            res = simulate_schedule(dev, t_end, valve_delay=valve_delay, D_m=D_m, numerics=numerics,
                                    tau_flow=tau_flow, offsets=offs)
            for sp in species:
                c = res.node(nose, sp)
                row[f"t50_{sp}_ms"] = (arrival_time(res.t, c / c.max(), 0.5) + lag) * 1e3 if c.max() > 0 else np.nan
            if len(species) >= 2:
                row["soa_ms"] = row[f"t50_{species[1]}_ms"] - row[f"t50_{species[0]}_ms"]
        rows.append(row)
    return pd.DataFrame(rows)
