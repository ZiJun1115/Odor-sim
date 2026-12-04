"""M3 示例：单次 trial 时间轴，比较三种触发策略（默认参数，含噪声与抖动）。

运行：.venv/Scripts/python examples/m3_trial.py
输出：examples/m3_trial.png
"""

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from odor_sim.simulate import TrialSetup, run_trial  # noqa: E402
from odor_sim.trigger import TriggerParams  # noqa: E402

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

NAMES = {1: "策略 1：吸气起点开阀", 2: "策略 2：呼气起点预测", 3: "策略 3：3 周期平均预测"}


def plot_trial(ax, tr):
    t0 = tr.target_inhale - 2.0
    m = (tr.t >= t0) & (tr.t <= tr.target_inhale + 2.5)
    t = tr.t[m] - tr.target_inhale
    ax.fill_between(t, 0, 1, where=tr.flow[m] > 0, color="C2", alpha=0.12, label="吸气相（真实）")
    ax.plot(t, 0.5 + 0.45 * tr.flow[m], color="C2", lw=0.8, label="鼻腔气流")
    ax.plot(t, tr.conc[m], color="C3", lw=2, label="出口浓度（归一化）")
    ax.axvline(tr.t_cmd - tr.target_inhale, color="k", ls="--", lw=1, label="开阀命令")
    ax.axvline(tr.marker - tr.target_inhale, color="C4", ls=":", lw=1.5, label="marker")
    ax.plot(tr.t50 - tr.target_inhale, 0.5, "o", color="C3")
    late = "（偏晚）" if tr.late else ""
    ax.set_title(f"{NAMES[tr.strategy]}{late}：t50 相对吸气起点 {1e3*(tr.t50-tr.target_inhale):+.0f} ms，"
                 f"命中率 {100*tr.hit_rate:.0f}%", fontsize=10)
    ax.set_ylim(-0.05, 1.1)
    ax.grid(alpha=0.3)


def main():
    setup = TrialSetup.from_default_config()
    fig, axes = plt.subplots(3, 1, figsize=(10, 9), sharex=True)
    for ax, s in zip(axes, (1, 2, 3)):
        tr = run_trial(setup, TriggerParams(strategy=s), rng=np.random.default_rng(7))
        plot_trial(ax, tr)
        print(f"策略 {s}：开阀命令相对吸气起点 {1e3*(tr.t_cmd-tr.target_inhale):+.0f} ms，"
              f"t50 相对吸气起点 {1e3*(tr.t50-tr.target_inhale):+.0f} ms，命中率 {100*tr.hit_rate:.0f}%，"
              f"偏晚={tr.late}")
    axes[0].legend(fontsize=8, loc="upper left", ncol=3)
    axes[-1].set_xlabel("时间（s，相对目标吸气的真实起点）")
    fig.tight_layout()
    out = ROOT / "examples" / "m3_trial.png"
    fig.savefig(out, dpi=130)
    print(f"图已保存：{out}")


if __name__ == "__main__":
    main()
