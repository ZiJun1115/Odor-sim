"""M2 示例：完整气路，比较两种拓扑与四种传输模型。

运行：.venv/Scripts/python examples/m2_delivery.py
输出：examples/m2_delivery.png，并在终端打印各段时延、起始时间、上升时间、t50。
"""

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from odor_sim.components import DeliveryParams, simulate_delivery  # noqa: E402
from odor_sim.transport import arrival_time  # noqa: E402

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


def metrics(res):
    # 暂时相对本次曲线自身峰值计算（指标的归一化方式在 M4 与用户确认）
    y = res.c_out / res.c_out.max()
    t10, t50, t90 = (arrival_time(res.t, y, lv) for lv in (0.1, 0.5, 0.9))
    return t10, t50, t90 - t10


def main():
    cfg = yaml.safe_load((ROOT / "config" / "default.yaml").read_text(encoding="utf-8"))
    p0 = DeliveryParams.from_config(cfg)
    t_end = p0.valve_delay + p0.open_duration + 0.8

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    ms = 1e3

    # 左图：两种拓扑（模型 D）
    ax = axes[0]
    for topo, name in [(1, "拓扑 1：阀在瓶上游"), (2, "拓扑 2：阀在瓶下游（持续吹扫）")]:
        res = simulate_delivery(p0.replace(topology=topo), t_end)
        y = res.c_out / res.info["c_ref"]
        t10, t50, rise = metrics(res)
        print(f"{name}：起始 {t10*ms:.1f} ms，t50 {t50*ms:.1f} ms，上升 {rise*ms:.1f} ms")
        ax.plot(res.t * ms, y, lw=2, label=name)
        if topo == 1:
            ax.plot(res.t * ms, res.c_bottle, ":", color="C0", lw=1, label="拓扑 1 顶空浓度")
            tm = res.info["t_m"]
            print("各段平均停留时间（V/Q，各用自己的流量）："
                  f"瓶后管 {tm['pre']*ms:.1f} ms，死体积 {tm['dead']*ms:.1f} ms，主管路 {tm['down']*ms:.1f} ms")
            for w in res.info["warnings"]:
                print("⚠", w)
    ax.axvspan(p0.valve_delay * ms, (p0.valve_delay + p0.open_duration) * ms, color="gray", alpha=0.08, label="阀门打开")
    ax.set_xlabel("时间（ms，自开阀命令起）")
    ax.set_ylabel("出口浓度 / (饱和 × 汇合稀释)")
    ax.set_title("两种拓扑（模型 D）")
    ax.set_ylim(0, 1.05)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8, loc="upper right")

    # 右图：四种传输模型（拓扑 1，放大前 500 ms）
    ax = axes[1]
    for model in ("D", "A", "B", "C"):
        res = simulate_delivery(p0.replace(model=model), t_end)
        y = res.c_out / res.info["c_ref"]
        t10, t50, rise = metrics(res)
        print(f"模型 {model}：起始 {t10*ms:.1f} ms，t50 {t50*ms:.1f} ms，上升 {rise*ms:.1f} ms")
        ax.plot(res.t * ms, y, lw=2 if model == "D" else 1.3, label=f"模型 {model}")
    ax.set_xlim(0, 500)
    ax.set_ylim(0, 1.05)
    ax.set_xlabel("时间（ms，自开阀命令起）")
    ax.set_title("四种传输模型（拓扑 1；A、B 自动匹配模型 D）")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8, loc="lower right")

    fig.tight_layout()
    out = ROOT / "examples" / "m2_delivery.png"
    fig.savefig(out, dpi=150)
    print(f"图已保存：{out}")


if __name__ == "__main__":
    main()
