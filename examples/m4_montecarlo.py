"""M4 示例：默认参数下三种触发策略各 200 次蒙特卡洛。

运行：.venv/Scripts/python examples/m4_montecarlo.py
输出：examples/m4_montecarlo.png 与终端汇总表（时间单位 ms）。
"""

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from odor_sim.simulate import TrialSetup, monte_carlo  # noqa: E402
from odor_sim.trigger import TriggerParams  # noqa: E402

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


def main():
    setup = TrialSetup.from_default_config()
    fig, axes = plt.subplots(2, 3, figsize=(15, 7.5))
    for col, s in enumerate((1, 2, 3)):
        mc = monte_carlo(setup, TriggerParams(strategy=s), n=200, seed=s)
        tab = mc.summary.copy()
        for c in ("mean", "std", "min", "max"):
            tab.loc[tab.index != "hit_rate", c] *= 1e3
        print(f"\n=== 策略 {s}（有效 {mc.n_valid}，无效 {mc.n_invalid}，偏晚比例 {100*mc.late_fraction:.0f}%）===")
        print(tab.round(2).to_string())

        ax = axes[0, col]
        ax.hist(mc.trials.loc[mc.trials.valid, "t50_vs_inhale"] * 1e3, bins=30, color=f"C{col}")
        ax.axvline(0, color="k", lw=1)
        ax.set_title(f"策略 {s}：t50 相对吸气起点（ms）\n均值 {tab.loc['t50_vs_inhale','mean']:.0f}，"
                     f"标准差 {tab.loc['t50_vs_inhale','std']:.0f}；命中率 {100*mc.summary.loc['hit_rate','mean']:.0f}%",
                     fontsize=10)
        ax.set_xlabel("ms")

        ax = axes[1, col]
        g = mc.grid * 1e3
        for c in mc.curves_cmd[:60]:
            ax.plot(g, c, color="gray", alpha=0.25, lw=0.7)
        for c in mc.curves_marker[:60]:
            ax.plot(g + 1e3 * setup.nominal.t50, c, color="C3", alpha=0.25, lw=0.7)
        ax.set_xlim(0, 600)
        ax.set_title(f"叠加曲线：灰 = 对齐开阀命令，红 = 对齐 marker\n起始时间抖动 {tab.loc['onset','std']:.1f} ms",
                     fontsize=10)
        ax.set_xlabel("ms（自开阀命令；红线按名义 t50 平移）")
        ax.grid(alpha=0.3)
    fig.tight_layout()
    out = ROOT / "examples" / "m4_montecarlo.png"
    fig.savefig(out, dpi=120)
    print(f"\n图已保存：{out}")


if __name__ == "__main__":
    main()
