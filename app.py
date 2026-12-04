"""气味递送装置气流仿真平台：Streamlit 交互界面（M5）。

启动：.venv/Scripts/streamlit run app.py
布局（计划第 5 节）：左侧参数；主区依次为气路示意图、单次 trial 时间轴、蒙特卡洛结果；
标签页：参数扫描热图、PID 标定、气味对比。
"""

import copy
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
import yaml

from odor_sim.odorants import load_odorants, saturation_ppm
from odor_sim.simulate import METRIC_NAMES, TrialSetup, monte_carlo, run_trial
from odor_sim.sweep import feasible, sweep_flow_length
from odor_sim.transport import RE_LAMINAR_LIMIT, diffusion_regime, radial_diffusion_time, reynolds_number
from odor_sim.trigger import TriggerParams

ROOT = Path(__file__).resolve().parent
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

st.set_page_config(page_title="气味递送气流仿真", layout="wide")

DEFAULT_CFG = yaml.safe_load((ROOT / "config" / "default.yaml").read_text(encoding="utf-8"))
ODORANTS = load_odorants()
STRATEGY_NAMES = {1: "1：吸气起点开阀", 2: "2：呼气起点预测", 3: "3：多周期平均预测"}


@st.cache_resource(show_spinner="计算名义气路响应（模型 D）…")
def get_setup(cfg_json: str) -> TrialSetup:
    return TrialSetup.from_config(json.loads(cfg_json))


@st.cache_data(show_spinner="蒙特卡洛…")
def get_mc(cfg_json: str, strategy: int, n_avg: int, n: int, seed: int):
    mc = monte_carlo(get_setup(cfg_json), TriggerParams(strategy=strategy, n_avg=n_avg), n=n, seed=seed)
    return mc


# ---------------------------------------------------------------------------
# 左侧栏：参数
# ---------------------------------------------------------------------------
cfg = copy.deepcopy(DEFAULT_CFG)
sb = st.sidebar
sb.header("参数")

sb.subheader("气味")
keys = list(ODORANTS)
cfg["odorant"]["preset"] = sb.selectbox("气味预设", keys, index=keys.index(cfg["odorant"]["preset"]),
                                        format_func=lambda k: ODORANTS[k]["name"])
cfg["odorant"]["temperature_C"] = sb.number_input("室温（°C）", 10.0, 40.0, float(cfg["odorant"]["temperature_C"]), 0.5)

sb.subheader("气路")
cfg["bottle"]["topology"] = sb.radio("拓扑", [1, 2], index=cfg["bottle"]["topology"] - 1,
                                     format_func=lambda x: "1：阀在瓶上游" if x == 1 else "2：阀在瓶下游（持续吹扫）")
cfg["transport_model"] = sb.selectbox("传输模型", ["D", "A", "B", "C"],
                                      format_func=lambda m: {"D": "D：二维轴对称（主模型）", "A": "A：推流+一阶（经验）",
                                                             "B": "B：串联搅拌釜（经验）", "C": "C：Taylor–Aris"}[m])
cfg["flow"]["total_lpm"] = sb.number_input("总流量（L/min）", 0.6, 15.0, float(cfg["flow"]["total_lpm"]), 0.1)
cfg["flow"]["const_lpm"] = sb.number_input("恒定支路（L/min）", 0.0, 5.0, float(cfg["flow"]["const_lpm"]), 0.1)
cfg["tube"]["length_m"] = sb.number_input("主管路长度（m）", 0.05, 5.0, float(cfg["tube"]["length_m"]), 0.05)
cfg["tube"]["diameter_mm"] = sb.number_input("主管路内径（mm）", 0.5, 10.0, float(cfg["tube"]["diameter_mm"]), 0.1)
cfg["pre_tube"]["length_m"] = sb.number_input("瓶后管长度（m）", 0.01, 2.0, float(cfg["pre_tube"]["length_m"]), 0.01)
cfg["bottle"]["head_volume_ml"] = sb.number_input("顶空体积（mL）", 1.0, 500.0, float(cfg["bottle"]["head_volume_ml"]), 1.0)
cfg["bottle"]["k_evap_per_s"] = sb.number_input("蒸发系数（1/s，估计值）", 0.0, 50.0, float(cfg["bottle"]["k_evap_per_s"]), 0.1)
cfg["dead_volume_ml"] = sb.number_input("接头死体积（mL）", 0.0, 10.0, float(cfg["dead_volume_ml"]), 0.1)
cfg["flow"]["tau_flow_ms"] = sb.number_input("支路流量建立时间常数（ms）", 0.0, 200.0, float(cfg["flow"]["tau_flow_ms"]), 1.0)

sb.subheader("阀门")
cfg["valve"]["delay_ms"] = sb.number_input("动作延迟（ms）", 0.0, 50.0, float(cfg["valve"]["delay_ms"]), 0.5)
cfg["valve"]["jitter_ms"] = sb.number_input("延迟抖动 σ（ms）", 0.0, 20.0, float(cfg["valve"]["jitter_ms"]), 0.5)
cfg["valve"]["open_ms"] = sb.number_input("开阀时长（ms）", 100.0, 5000.0, float(cfg["valve"]["open_ms"]), 50.0)

sb.subheader("呼吸与检测")
cfg["breathing"]["period_ms"] = sb.number_input("呼吸周期（ms）", 1000.0, 10000.0, float(cfg["breathing"]["period_ms"]), 100.0)
cfg["breathing"]["cv"] = sb.number_input("周期变异系数", 0.0, 0.5, float(cfg["breathing"]["cv"]), 0.01)
cfg["breathing"]["inhale_frac"] = sb.number_input("吸气占比", 0.2, 0.7, float(cfg["breathing"]["inhale_frac"]), 0.05)
cfg["breathing"]["threshold"] = sb.number_input("检测阈值（相对峰值）", 0.02, 0.5, float(cfg["breathing"]["threshold"]), 0.01)
cfg["breathing"]["debounce_ms"] = sb.number_input("去抖（ms）", 0.0, 200.0, float(cfg["breathing"]["debounce_ms"]), 5.0)
cfg["breathing"]["sensor_delay_ms"] = sb.number_input("传感器延迟（ms）", 0.0, 200.0, float(cfg["breathing"]["sensor_delay_ms"]), 5.0)

sb.subheader("触发与蒙特卡洛")
strategy = sb.radio("触发策略", [1, 2, 3], index=cfg["trigger"]["strategy"] - 1, format_func=STRATEGY_NAMES.get)
n_avg = sb.number_input("策略 3 平均周期数", 1, 10, int(cfg["trigger"]["n_avg"]))
n_mc = sb.number_input("蒙特卡洛次数", 20, 1000, 200, 20)
seed = sb.number_input("随机种子", 0, 10_000, 0)
cfg["trigger"]["strategy"], cfg["trigger"]["n_avg"] = strategy, n_avg
sb.download_button("导出当前配置（YAML）", yaml.safe_dump(cfg, allow_unicode=True, sort_keys=False),
                   file_name="odor_sim_config.yaml")

if cfg["flow"]["const_lpm"] >= cfg["flow"]["total_lpm"]:
    st.error("恒定支路流量必须小于总流量。")
    st.stop()

cfg_json = json.dumps(cfg, sort_keys=True)
setup = get_setup(cfg_json)
p, nom = setup.delivery, setup.nominal
info = nom.delivery.info

# ---------------------------------------------------------------------------
# 第一行：气路示意图与各段延迟
# ---------------------------------------------------------------------------
st.title("气味递送装置气流仿真")
tm = info["t_m"]
q_odor = p.q_odor * 6e4
dot = f"""digraph G {{ rankdir=LR; node [shape=box, fontname="Microsoft YaHei", fontsize=11];
 src [label="气源\\n{cfg['flow']['total_lpm']:.1f} L/min"];
 valve [label="三通阀\\n{cfg['valve']['delay_ms']:.0f} ms"];
 bottle [label="气味瓶\\n{ODORANTS[cfg['odorant']['preset']]['name']}\\n{cfg['bottle']['head_volume_ml']:.0f} mL"];
 pre [label="瓶后管\\n{q_odor:.2f} L/min\\nV/Q = {tm['pre']*1e3:.1f} ms"];
 merge [label="汇合 + 死体积\\n{tm['dead']*1e3:.1f} ms"];
 const [label="恒定支路\\n{cfg['flow']['const_lpm']:.1f} L/min"];
 down [label="主管路 {cfg['tube']['length_m']} m\\nV/Q = {tm['down']*1e3:.1f} ms"];
 nose [label="鼻导管出口"];
 {"src -> valve -> bottle -> pre" if p.topology == 1 else "src -> bottle -> valve -> pre"} -> merge -> down -> nose; const -> merge; }}"""
c1, c2 = st.columns([3, 2])
c1.graphviz_chart(dot)
seg = info["segments"]["down"]
re = reynolds_number(seg.flow, seg.diameter)
c2.metric("雷诺数（主管路）", f"{re:.0f}", "层流" if re < RE_LAMINAR_LIMIT else "超过 2300", delta_color="off")
regime = diffusion_regime(seg, p.D_m)
c2.write(f"扩散区间：**{ {'convection': '纯层流对流', 'transition': '过渡区', 'taylor': 'Taylor–Aris 长管区'}[regime] }**"
         f"（t_D/t_m = {radial_diffusion_time(seg.diameter, p.D_m)/seg.mean_residence_time:.2f}）")
c2.write(f"名义响应：起始 {nom.t10*1e3:.1f} ms，t50 {nom.t50*1e3:.1f} ms，上升 {(nom.t90-nom.t10)*1e3:.1f} ms")
ppm = saturation_ppm(setup.odorant, setup.temperature_K) if setup.odorant else None
c2.write(f"出口峰值浓度：{'待 PID 标定' if ppm is None else f'{ppm * nom.peak:.2f} ppm'}"
         f"（顶空饱和 {'—' if ppm is None else f'{ppm:.1f} ppm'}）")
for w in info["warnings"]:
    st.warning(w)

# ---------------------------------------------------------------------------
# 第二行：单次 trial 时间轴
# ---------------------------------------------------------------------------
st.subheader("单次 trial 时间轴")
tr = run_trial(setup, TriggerParams(strategy=strategy, n_avg=n_avg), np.random.default_rng(int(seed)))
fig, ax = plt.subplots(figsize=(12, 3.2))
m = (tr.t >= tr.target_inhale - 2) & (tr.t <= tr.target_inhale + 2.5)
t = tr.t[m] - tr.target_inhale
ax.fill_between(t, 0, 1, where=tr.flow[m] > 0, color="C2", alpha=0.12, label="吸气相")
ax.plot(t, 0.5 + 0.45 * tr.flow[m], color="C2", lw=0.8, label="鼻腔气流")
ax.plot(t, tr.conc[m], color="C3", lw=2, label="出口浓度（归一化）")
ax.axvline(tr.t_cmd - tr.target_inhale, color="k", ls="--", lw=1, label="开阀命令")
ax.axvline(tr.marker - tr.target_inhale, color="C4", ls=":", lw=1.5, label="marker")
ax.set_xlabel("时间（s，相对目标吸气起点）")
ax.legend(fontsize=8, ncol=5, loc="upper left")
ax.grid(alpha=0.3)
st.pyplot(fig)
plt.close(fig)
if not tr.valid:
    st.warning("本次 trial 漏检了所需的呼吸事件，无效。")
else:
    st.caption(f"t50 相对吸气起点 {1e3*(tr.t50-tr.target_inhale):+.0f} ms；命中率 {100*tr.hit_rate:.0f}%"
               + ("；**开阀偏晚**" if tr.late else ""))

# ---------------------------------------------------------------------------
# 第三行：蒙特卡洛
# ---------------------------------------------------------------------------
st.subheader(f"蒙特卡洛（{n_mc} 次）")
mc = get_mc(cfg_json, strategy, n_avg, int(n_mc), int(seed))
tab = mc.summary.copy()
for col in ("mean", "std", "min", "max"):
    tab.loc[tab.index != "hit_rate", col] *= 1e3
tab.index = [METRIC_NAMES[i] + ("" if i == "hit_rate" else "（ms）") for i in tab.index]
tab.columns = ["均值", "标准差（抖动）", "最小", "最大", "有效样本"]
c1, c2, c3 = st.columns([2, 1.3, 1.3])
c1.dataframe(tab.round(2), use_container_width=True)
c1.caption(f"有效 {mc.n_valid}，漏检无效 {mc.n_invalid}，偏晚比例 {100*mc.late_fraction:.0f}%")
fig, ax = plt.subplots(figsize=(4.5, 3.2))
ax.hist(mc.trials.loc[mc.trials.valid, "onset"] * 1e3, bins=30, color="C0")
ax.set_title("起始时间直方图")
ax.set_xlabel("ms")
c2.pyplot(fig)
plt.close(fig)
fig, ax = plt.subplots(figsize=(4.5, 3.2))
for c in mc.curves_cmd[:80]:
    ax.plot(mc.grid * 1e3, c, color="gray", alpha=0.25, lw=0.6)
for c in mc.curves_marker[:80]:
    ax.plot(mc.grid * 1e3 + nom.t50 * 1e3, c, color="C3", alpha=0.25, lw=0.6)
ax.set_xlim(0, 600)
ax.set_title("叠加：灰=对齐开阀，红=对齐 marker")
ax.set_xlabel("ms")
c3.pyplot(fig)
plt.close(fig)

# ---------------------------------------------------------------------------
# 标签页
# ---------------------------------------------------------------------------
tab_sweep, tab_pid, tab_odor = st.tabs(["参数扫描", "PID 标定", "气味对比"])

with tab_sweep:
    st.write("总流量 × 主管路长度：起始时间均值、抖动、上升时间（策略 1，每格独立重算模型 D，较慢）。")
    c1, c2, c3 = st.columns(3)
    flows = c1.text_input("总流量（L/min，逗号分隔）", "2, 3, 4, 5")
    lengths = c2.text_input("管长（m，逗号分隔）", "0.5, 1.0, 1.5, 2.0")
    jit_max = c3.number_input("抖动上限（ms）", 0.1, 100.0, 3.0, 0.5)
    if st.button("开始扫描"):
        fl = [float(x) for x in flows.split(",")]
        ln = [float(x) for x in lengths.split(",")]
        bar = st.progress(0.0)
        df = sweep_flow_length(setup, fl, ln, n_mc=100, progress=bar.progress)
        st.session_state["sweep"] = df
    if "sweep" in st.session_state:
        df = st.session_state["sweep"]
        cols = st.columns(3)
        for col, (key, title) in zip(cols, [("onset_mean", "起始时间均值"), ("onset_std", "起始时间抖动"),
                                            ("rise_mean", "上升时间")]):
            piv = df.pivot(index="length_m", columns="flow_lpm", values=key) * 1e3
            fig, ax = plt.subplots(figsize=(4.2, 3.4))
            im = ax.imshow(piv.values, origin="lower", aspect="auto", cmap="viridis")
            ax.set_xticks(range(len(piv.columns)), [f"{v:g}" for v in piv.columns])
            ax.set_yticks(range(len(piv.index)), [f"{v:g}" for v in piv.index])
            for (i, j), v in np.ndenumerate(piv.values):
                ax.text(j, i, f"{v:.1f}", ha="center", va="center", color="w", fontsize=8)
            ax.set_xlabel("总流量（L/min）")
            ax.set_ylabel("管长（m）")
            ax.set_title(f"{title}（ms）")
            fig.colorbar(im, ax=ax)
            col.pyplot(fig)
            plt.close(fig)
        ok = feasible(df, jit_max * 1e-3)
        st.write(f"满足抖动 ≤ {jit_max} ms 的组合（按起始时间排序）：")
        st.dataframe(ok.assign(**{c: ok[c] * 1e3 for c in ("onset_mean", "onset_std", "rise_mean", "t50_mean")}).round(2))

with tab_pid:
    st.write("上传 PID 实测 CSV：第一列时间（ms，0 = 开阀命令），第二列信号（任意单位）。"
             "没有实测数据时可用 `examples/pid_example.csv`（模型生成，真值：死体积 1.0 mL，τ_flow 30 ms）。")
    up = st.file_uploader("PID CSV", type="csv")
    c1, c2 = st.columns(2)
    which = c1.selectbox("拟合对象", ["气路参数（主模型 D）", "经验模型 A", "经验模型 B"])
    names = c2.multiselect("要拟合的气路参数", ["v_dead", "tau_flow", "valve_delay", "D_m"],
                           default=["v_dead", "tau_flow"])
    tau_pid = c1.number_input("PID 响应时间常数（ms，已知）", 0.0, 200.0, 0.0, 1.0) * 1e-3
    if up is not None and st.button("开始拟合"):
        from odor_sim.calibrate import fit_delivery, fit_model_a, fit_model_b, read_pid_csv
        t_d, y_d = read_pid_csv(up)
        with st.spinner("拟合中…"):
            if which.startswith("气路"):
                fit = fit_delivery(p, t_d, y_d, names=tuple(names), tau_pid=tau_pid)
            elif which.endswith("A"):
                fit = fit_model_a(t_d, y_d)
            else:
                fit = fit_model_b(t_d, y_d)
        unit = {"v_dead": (1e6, "mL"), "tau_flow": (1e3, "ms"), "valve_delay": (1e3, "ms"), "D_m": (1, "m²/s"),
                "t_delay": (1e3, "ms"), "tau": (1e3, "ms"), "mean": (1e3, "ms"), "n": (1, "")}
        st.write("拟合结果：" + "，".join(f"{k} = {v*unit[k][0]:.4g} {unit[k][1]}" for k, v in fit.params.items())
                 + f"；R² = {fit.r2:.4f}，RMSE = {fit.rmse:.4f}")
        fig, ax = plt.subplots(figsize=(8, 3))
        ax.plot(fit.t * 1e3, fit.y_data, ".", ms=2, color="gray", label="PID 实测")
        ax.plot(fit.t * 1e3, fit.y_fit, color="C3", lw=2, label="拟合")
        ax.set_xlabel("ms")
        ax.legend()
        ax.grid(alpha=0.3)
        st.pyplot(fig)
        plt.close(fig)

with tab_odor:
    st.write("同一气路下各气味预设的名义出口曲线（扩散系数不同）与饱和浓度。")
    T = setup.temperature_K
    rows = []
    fig, ax = plt.subplots(figsize=(8, 3.2))
    for k, od in ODORANTS.items():
        s2 = setup.with_odorant(k)
        ax.plot(s2.nominal.t * 1e3, s2.nominal.y, label=od["name"])
        ppm_k = saturation_ppm(od, T)
        rows.append({"气味": od["name"], "D_m（m²/s）": od["D_m"]["value"],
                     "饱和浓度（ppm）": "待标定" if ppm_k is None else round(ppm_k, 2),
                     "起始（ms）": round(s2.nominal.t10 * 1e3, 1), "t50（ms）": round(s2.nominal.t50 * 1e3, 1)})
    ax.set_xlim(0, p.valve_delay * 1e3 + p.open_duration * 1e3 + 500)
    ax.set_xlabel("ms（自开阀命令）")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    st.pyplot(fig)
    plt.close(fig)
    st.dataframe(pd.DataFrame(rows), hide_index=True)
