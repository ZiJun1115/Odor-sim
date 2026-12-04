"""3D 物理回放：把精确计算（时间表引擎）的结果整理成 3D 动画要用的数据。

动画里的颗粒按物理计算移动：
- 每根管子每一时刻的流量来自计算结果；颗粒每帧沿管前进 流量 ÷（κ × 管体积）× Δt（管长的比例），
  所以颗粒走完一根管的时间 = 该管的平均停留时间 × κ；
- 颗粒进入管子时，按该时刻入口（上游元件）的气味浓度上色；
- 阀门按时间表切换；吸气从显示时间 0 开始，开阀命令在吸气检测滞后之后。
时间：显示时间 = 计算时间 + 吸气检测滞后（以真实吸气起点为 0），单位 ms。
"""

from __future__ import annotations

import math

import numpy as np

from .builder import SIGNAL_TYPES, _endpoint
from .device import Device
from .schedule import ScheduleResult, valve_switch_times

DIRECT_LINK_ML = 0.05   # 直接相连在动画里按 0.05 mL 的短接处理（只为了让颗粒能走过去）


def _r(x, nd=5):
    return [round(float(v), nd) for v in x]


def _edge_series(res: ScheduleResult, a: str, b: str, t: np.ndarray) -> np.ndarray:
    """直接相连 a—b 的流量（按段分段常数），沿画图方向为正。"""
    out = np.zeros_like(t)
    for f, t0 in zip(res.segments, res.seg_start):
        q = f.edge_flow.get((a, b), 0.0) - f.edge_flow.get((b, a), 0.0)
        out[t >= t0] = q
    return out


def build_payload(layout: dict, dev: Device, res: ScheduleResult, lag_s: float, inhale_s: float,
                  valve_delay: float, dt: float = 0.002) -> dict:
    step = max(1, int(round(dt / (res.t[1] - res.t[0]))))
    idx = np.arange(0, res.t.size, step)
    t = res.t[idx]
    types = {n["id"]: n["type"] for n in layout.get("nodes", [])}
    sp = list(res.species)
    tubes, signals = {}, []
    for tb in layout.get("tubes", []):
        if tb.get("signal") or types.get(tb["from"]) in SIGNAL_TYPES or types.get(tb["to"]) in SIGNAL_TYPES:
            signals.append(tb["id"])
            continue
        if tb["from"] not in types or tb["to"] not in types:
            continue
        a = _endpoint(tb["from"], tb.get("fromPort", "out"), types)
        b = _endpoint(tb["to"], tb.get("toPort", "in"), types)
        tid = tb["id"]
        if tid in dev.nodes:                       # 真正的管子元件
            n = dev.nodes[tid]
            q = res.q[tid][idx]
            last = [f for f in res.segments if f.node_flow.get(tid, 0.0) > 0]
            d = 0
            if last:
                d = 1 if (a, tid) in last[-1].edge_flow else -1
            vol = n.params["length_m"] * math.pi * (n.params["diameter_mm"] / 20) ** 2 * 100   # cm³ = mL
            kap = float(n.params.get("delay_factor", 1.0))
            qs = q
        else:                                      # 直接相连
            qs_signed = _edge_series(res, a, b, res.t)[idx]
            d = int(np.sign(qs_signed[np.argmax(np.abs(qs_signed))])) if np.any(qs_signed) else 0
            qs, vol, kap = np.abs(qs_signed), DIRECT_LINK_ML, 1.0
        up = a if d >= 0 else b
        tubes[tid] = {
            "flow_lpm": _r(qs * 60000), "dir": d, "vol_ml": vol, "kappa": kap,
            "inlet": {s: _r(res.conc[up][s][idx]) for s in sp},
            "init": {s: round(float(res.conc[tid][s][0] if tid in res.conc else res.conc[up][s][0]), 5) for s in sp},
        }
    nodes = {}
    for n in layout.get("nodes", []):
        nid = n["id"]
        if nid in res.conc:
            nodes[nid] = {s: _r(res.conc[nid][s][idx], 4) for s in sp}
    valves = {}
    for n in layout.get("nodes", []):
        nid, ty = n["id"], n["type"]
        if ty == "valve3":
            dn = dev.nodes[f"{nid}·开阀后通"]
        elif ty == "valve":
            dn = dev.nodes[nid]
        else:
            continue
        valves[nid] = {"switch_ms": [round((x + lag_s) * 1e3, 3) for x in valve_switch_times(dn, valve_delay)],
                       "normally": "closed" if ty == "valve3" else dn.params.get("normally", "closed")}
    return {"t_ms": _r((t + lag_s) * 1e3, 3), "lag_ms": lag_s * 1e3, "inhale_ms": [0.0, inhale_s * 1e3],
            "species": sp, "tubes": tubes, "nodes": nodes, "valves": valves, "signals": signals}
