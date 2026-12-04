"""M1 示例：单段管路模型 D 的阶跃响应，并与两个解析解对照。

运行：.venv/Scripts/python examples/m1_step_response.py
输出：examples/m1_step_response.png，并在终端打印起始时间、上升时间、t50。
"""

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from odor_sim.odorants import resolve_D_m  # noqa: E402
from odor_sim.transport import (  # noqa: E402
    RE_LAMINAR_LIMIT,
    TubeSegment,
    arrival_time,
    diffusion_regime,
    laminar_convection_step,
    lpm_to_m3s,
    mm_to_m,
    model_d_step_response,
    ms_to_s,
    radial_diffusion_time,
    reynolds_number,
    taylor_aris_step,
)

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


def main():
    cfg = yaml.safe_load((ROOT / "config" / "default.yaml").read_text(encoding="utf-8"))
    tc, nd = cfg["tube"], cfg["model_d"]
    D_m = resolve_D_m(cfg)
    seg = TubeSegment(
        length=tc["length_m"],
        diameter=mm_to_m(tc["diameter_mm"]),
        flow=lpm_to_m3s(cfg["flow"]["total_lpm"]),
    )
    t_m = seg.mean_residence_time
    t_D = radial_diffusion_time(seg.diameter, D_m)
    re = reynolds_number(seg.flow, seg.diameter)

    print(f"Re = {re:.0f}" + ("  ⚠ 超过 2300，可能不是层流" if re > RE_LAMINAR_LIMIT else "（层流）"))
    print(f"t_m = V/Q = {t_m*1e3:.1f} ms，t_D = a²/D_m = {t_D*1e3:.0f} ms，"
          f"t_D/t_m = {t_D/t_m:.2f} → 区间：{diffusion_regime(seg, D_m)}")

    kw = dict(nr=nd["nr"], nx=nd["nx"], max_shift=nd["max_shift"],
              diff_dt_frac=nd["diff_dt_frac"], radial_enhancement=nd["radial_enhancement"])
    t_end = ms_to_s(nd["t_end_ms"])
    res = model_d_step_response(seg, D_m=D_m, t_end=t_end, **kw)
    res0 = model_d_step_response(seg, D_m=0.0, t_end=t_end, **kw)

    t10 = arrival_time(res.t, res.c, 0.1)
    t50 = arrival_time(res.t, res.c, 0.5)
    t90 = arrival_time(res.t, res.c, 0.9)
    print(f"模型 D：起始时间 t10 = {t10*1e3:.1f} ms，t50 = {t50*1e3:.1f} ms，"
          f"上升时间 t90−t10 = {(t90-t10)*1e3:.1f} ms")
    print("（只含这一段管路；阀门、气味瓶、汇合点在 M2 加入）")

    fig, ax = plt.subplots(figsize=(8, 4.5))
    ms = 1e3
    ax.plot(res.t * ms, res.c, lw=2.2, label=f"模型 D（D_m = {D_m:.1e} m²/s）")
    ax.plot(res0.t * ms, res0.c, lw=1.5, label="模型 D（D_m = 0）")
    ax.plot(res.t * ms, laminar_convection_step(res.t, t_m), "k--", lw=1, label="纯层流对流解析解")
    ax.plot(res.t * ms, taylor_aris_step(res.t, seg, D_m), ":", lw=1.5, label="Taylor–Aris（仅供对照，过渡区不适用）")
    ax.axvline(t_m * ms, color="gray", lw=0.8)
    ax.text(t_m * ms, 0.02, " t_m = V/Q", color="gray")
    ax.set_xlabel("时间（ms，自入口阶跃起）")
    ax.set_ylabel("出口浓度（流量加权，归一化）")
    ax.set_title(f"单段管路阶跃响应：L = {seg.length} m，d = {tc['diameter_mm']} mm，Q = {cfg['flow']['total_lpm']} L/min")
    ax.set_xlim(0, t_end * ms)
    ax.set_ylim(0, 1.05)
    ax.grid(alpha=0.3)
    ax.legend(loc="lower right", fontsize=9)
    fig.tight_layout()
    out = ROOT / "examples" / "m1_step_response.png"
    fig.savefig(out, dpi=150)
    print(f"图已保存：{out}")


if __name__ == "__main__":
    main()
