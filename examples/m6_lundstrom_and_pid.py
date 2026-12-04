"""M6 示例：
1. Lundström 2010 量级对比（总流量 3 L/min，恒定 0.5 L/min，1/8 英寸 = 3.175 mm 内径）；
   管长等未报告的参数用估计值，扫描主管路长度，找出与实测起始时间一致的长度，再比较上升时间与 t50。
2. 生成示例 PID 数据（examples/pid_example.csv，模型 + 1% 噪声）并用标定接口拟合。

运行：.venv/Scripts/python examples/m6_lundstrom_and_pid.py
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from odor_sim.calibrate import fit_delivery, read_pid_csv  # noqa: E402
from odor_sim.components import simulate_delivery  # noqa: E402
from odor_sim.simulate import Nominal, TrialSetup  # noqa: E402
from odor_sim.transport import lpm_to_m3s, mm_to_m  # noqa: E402

LUND = {"onset": 160.8, "rise": 160.0, "t50": 215.8}  # ms，PID 实测


def lundstrom():
    base = TrialSetup.from_default_config().delivery.replace(
        q_total=lpm_to_m3s(3.0), q_const=lpm_to_m3s(0.5),
        pre_diameter=mm_to_m(3.175), down_diameter=mm_to_m(3.175),
    )
    print("Lundström 2010 实测：起始 160.8 ms，上升 160 ms，t50 215.8 ms")
    print("估计参数：瓶后管 0.2 m、死体积 0.5 mL、阀门延迟 3 ms、τ_flow 20 ms、D_m 7.1e-6（苯乙醇）")
    rows = []
    for topo in (1, 2):
        for L in np.arange(0.6, 2.01, 0.1):
            nom = Nominal.compute(base.replace(topology=topo, down_length=float(L)))
            rows.append({"拓扑": topo, "管长 m": round(L, 2), "起始 ms": nom.t10 * 1e3,
                         "上升 ms": (nom.t90 - nom.t10) * 1e3, "t50 ms": nom.t50 * 1e3})
    df = pd.DataFrame(rows)
    for topo in (1, 2):
        d = df[df["拓扑"] == topo]
        i = (d["起始 ms"] - LUND["onset"]).abs().idxmin()
        r = d.loc[i]
        print(f"拓扑 {topo}：管长 ≈ {r['管长 m']} m 时起始 {r['起始 ms']:.1f} ms，"
              f"上升 {r['上升 ms']:.1f} ms（实测 160），t50 {r['t50 ms']:.1f} ms（实测 215.8）")
    df.round(1).to_csv(ROOT / "examples" / "m6_lundstrom_scan.csv", index=False, encoding="utf-8-sig")


def pid_demo():
    p = TrialSetup.from_default_config().delivery.replace(topology=2)
    truth = p.replace(v_dead=1.0e-6, tau_flow=0.030)
    res = simulate_delivery(truth, t_end=0.8)
    y = res.c_out / res.c_out.max() + 0.01 * np.random.default_rng(0).standard_normal(len(res.t))
    f = ROOT / "examples" / "pid_example.csv"
    pd.DataFrame({"time_ms": res.t * 1e3, "pid_signal": y * 2.5}).to_csv(f, index=False)
    t, c = read_pid_csv(f)
    fit = fit_delivery(p, t, c, names=("v_dead", "tau_flow"))
    print(f"\n示例 PID 数据：{f.name}（真值：死体积 1.0 mL，τ_flow 30 ms，噪声 1%）")
    print(f"拟合：死体积 {fit.params['v_dead']*1e6:.2f} mL，τ_flow {fit.params['tau_flow']*1e3:.1f} ms，"
          f"R² = {fit.r2:.4f}，RMSE = {fit.rmse:.4f}")


if __name__ == "__main__":
    lundstrom()
    pid_demo()
