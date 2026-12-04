"""对照 Wu et al.（bioRxiv 2020.08.29.271254 预印本 / Nat Hum Behav 2024）的 PID 实测，检验模型 D。

论文装置（预印本方法部分）：
- 两根管子内径 4.5 mm，短管 10 cm，长管 10 + ΔL cm，经 Y 形接头汇合到鼻塞；
- 每根管子前端接单向阀 + 200 mL 玻璃气味瓶（10 mL 液体）；单向阀平时关闭，气味进不了管子；
- 验证时用真空泵代替吸气：总流量 100 mL/s，每根管 50 mL/s（= 3 L/min）；
- 在 Y 接头前用两个 miniPID 测浓度；起始时刻 = 达到各自最大值的 20%；
- 实测（每个 ΔL 32 次）：SOA = 3.9·ΔL + 2.1 ms（ΔL 单位 cm）；ΔL = 40 cm 时 158 ± 9.7 ms（均值 ± SEM）；
  ΔL = 5 cm 时约 20 ms。
- 正式发表版（吸气驱动，Q̄1 = 吸气第 1 秒平均流量 mL/s）：SOA = 478·ΔL / Q̄1。

本脚本在平台里搭出同样的装置：每个通道"气源 3 L/min → 气味瓶 → 常闭阀（0 时刻打开，代替单向阀）→ 管子 → Y"，
开阀前气源走排空。算出两个 PID 位置（两根管子出口）的浓度，按 20% 定义起始时刻，扫描 ΔL 和流量。
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from odor_sim.builder import layout_to_device  # noqa: E402
from odor_sim.schedule import simulate_schedule  # noqa: E402
from odor_sim.transport import arrival_time  # noqa: E402

D_TRACER = 6.8e-6   # 乙酸异戊酯在空气中的扩散系数 m²/s（论文补充表 1：0.068 cm²/s）
ID_MM = 4.5
L_SHORT = 0.10      # m


def node(id_, type_, **params):
    return {"id": id_, "type": type_, "x": 0, "y": 0, "params": params}


def tube(id_, a, b, L, d=ID_MM):
    return {"id": id_, "from": a, "fromPort": "out", "to": b, "toPort": "in", "length_m": L, "diameter_mm": d}


def wu_layout(dL_m: float, q_tube_mls: float) -> dict:
    q_lpm = q_tube_mls * 60 / 1000
    nodes = [node("Y", "junction"), node("鼻", "outlet", kind="nose")]
    tubes = [tube("出", "Y", "鼻", 0.0)]
    for ch, L in (("短", L_SHORT), ("长", L_SHORT + dL_m)):
        nodes += [node(f"泵{ch}", "source", flow_lpm=q_lpm), node(f"分{ch}", "junction"),
                  node(f"排阀{ch}", "valve", normally="open", t_on_ms=0.0),
                  node(f"排{ch}", "outlet", kind="exhaust"),
                  node(f"瓶{ch}", "bottle", head_ml=190.0, k_evap=1e6, c_init=1.0),
                  node(f"单向阀{ch}", "valve", normally="closed", t_on_ms=0.0)]
        tubes += [tube(f"a{ch}", f"泵{ch}", f"分{ch}", 0.0), tube(f"b{ch}", f"分{ch}", f"排阀{ch}", 0.0),
                  tube(f"c{ch}", f"排阀{ch}", f"排{ch}", 0.0), tube(f"d{ch}", f"分{ch}", f"瓶{ch}", 0.0),
                  tube(f"e{ch}", f"瓶{ch}", f"单向阀{ch}", 0.0),
                  tube(f"管{ch}", f"单向阀{ch}", "Y", L)]
    return {"nodes": nodes, "tubes": tubes}


def onset_times(dL_m: float, q_tube_mls: float, level: float = 0.2, t_end: float = 0.6, dt: float = 2e-4):
    dev = layout_to_device(wu_layout(dL_m, q_tube_mls))
    res = simulate_schedule(dev, t_end=t_end, dt=dt, valve_delay=0.0, D_m=D_TRACER)
    out = {}
    for ch in ("短", "长"):
        c = res.node(f"管{ch}", f"瓶{ch}")   # PID 在管子出口（Y 接头前）
        out[ch] = arrival_time(res.t, c / c.max(), level) * 1e3
    return out


def main():
    dLs_cm = [0, 5, 10, 20, 30, 40]
    print("== 泵 100 mL/s（每管 50 mL/s），起始 = 20% 最大值 ==")
    print(" ΔL(cm)  短管起始(ms)  长管起始(ms)  SOA 模型(ms)  SOA 实测拟合 3.9ΔL+2.1(ms)  纯对流平均 ΔV/q(ms)")
    soa = []
    area = np.pi * (ID_MM * 5e-4) ** 2
    for dL in dLs_cm:
        o = onset_times(dL / 100, 50.0)
        s = o["长"] - o["短"]
        soa.append(s)
        plug = area * dL / 100 / 50e-6 * 1e3
        print(f" {dL:5d}  {o['短']:11.1f}  {o['长']:11.1f}  {s:11.1f}  {3.9 * dL + 2.1:22.1f}  {plug:18.1f}")
    k, b = np.polyfit(dLs_cm, soa, 1)
    print(f"模型拟合：SOA = {k:.2f}·ΔL + {b:.1f} ms；实测 3.9·ΔL + 2.1；纯对流平均时延斜率 {area / 50e-6 * 1e3 / 100:.2f} ms/cm")

    print("\n== ΔL = 30 cm，扫描总流量（检验 SOA ∝ ΔL/Q；发表版 k = 478）==")
    print(" 总流量 Q(mL/s)  SOA 模型(ms)  k = SOA·Q/ΔL  实测公式 478·ΔL/Q(ms)")
    for Q in (60, 100, 140):
        o = onset_times(0.30, Q / 2)
        s = o["长"] - o["短"]
        print(f" {Q:12d}  {s:11.1f}  {s * Q / 30:11.0f}  {478 * 30 / Q:18.1f}")

    print("\n== 起始阈值的影响（泵 100 mL/s，ΔL = 30 cm）==")
    for lv in (0.05, 0.1, 0.2, 0.5):
        o = onset_times(0.30, 50.0, level=lv)
        print(f" 阈值 {lv:4.0%}：SOA = {o['长'] - o['短']:.1f} ms")


if __name__ == "__main__":
    main()
