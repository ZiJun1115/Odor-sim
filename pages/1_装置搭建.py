"""装置搭建页（M7）：自己设计气味递送装置。

- 左侧器材栏拖进画布，器材显示为实物样式；从一个接口拖到另一个接口接管子；
- 管长默认 = 画出来的长度（1 格 = 10 cm），也可以固定为输入值；
- 设计时不计算；点画布上的"计算"才做快速估算（体积 ÷ 流量），再点下方"精确计算"用模型 D 算完整曲线。
画布是自定义前端（odor_sim/builder_frontend/index.html），器材图标在 static/icons/。
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from odor_sim.anim3d import build_payload
from odor_sim.builder import apply_moves, flow_signature, layout_to_device, quick_estimate
from odor_sim.breathing import BreathParams, detect_events, generate_breathing
from odor_sim.device import DeviceError, tube_summary
from odor_sim.schedule import nose_outlet, precision_mc, simulate_schedule
from odor_sim.odorants import load_odorants
from odor_sim.simulate import TrialSetup
from odor_sim.transport import arrival_time

ROOT = Path(__file__).resolve().parents[1]
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
st.set_page_config(page_title="装置搭建", layout="wide")

from odor_sim.builder_ui import builder_canvas as builder, view3d  # noqa: E402


def template(kind: str) -> dict:
    """模板布局。管长用默认配置并固定；器材之间的短接视为直接相连（长度 0）。"""
    if kind == "空白":
        return {"nodes": [], "tubes": []}
    if kind.startswith("吸气内双气味"):
        return two_odor_template()
    p = TrialSetup.from_default_config().delivery

    def n(id_, kind_, x, y, **params):
        t = "outlet" if kind_ in ("nose", "exhaust") else kind_
        if kind_ in ("nose", "exhaust"):
            params = {"kind": kind_}
        return {"id": id_, "type": t, "kind": kind_, "x": x, "y": y, "params": params}

    def t(id_, a, b, L=0.0, d=3.2, ap="out", bp="in"):
        return {"id": id_, "from": a, "fromPort": ap, "to": b, "toPort": bp,
                "length_m": L, "diameter_mm": d, "fixed": True}

    bottle = dict(head_ml=p.v_head * 1e6, k_evap=p.k_evap, c_init=p.c_bottle_init)
    nodes = [n("气源-气味", "source", 90, 200, flow_lpm=round(p.q_odor * 60000, 4)),
             n("气源-恒定", "source", 90, 420, flow_lpm=round(p.q_const * 60000, 4)),
             n("汇合", "junction", 600, 300), n("接头", "dead_volume", 680, 300, volume_ml=p.v_dead * 1e6),
             n("鼻导管", "nose", 900, 300)]
    pre_d = p.pre_diameter * 1e3
    tubes = [t("管-恒定", "气源-恒定", "汇合"), t("管-接头", "汇合", "接头"),
             t("主管路", "接头", "鼻导管", p.down_length, p.down_diameter * 1e3)]
    if kind.startswith("拓扑 1"):
        nodes += [n("三通阀", "valve3", 250, 200, t_on_ms=0.0, t_off_ms=0.0), n("气味瓶", "bottle", 420, 140, **bottle)]
        tubes += [t("管-阀", "气源-气味", "三通阀"), t("管-瓶", "三通阀", "气味瓶", ap="nc"),
                  t("瓶后管", "气味瓶", "汇合", p.pre_length, pre_d), t("旁路", "三通阀", "汇合", ap="no")]
    else:
        nodes += [n("气味瓶", "bottle", 230, 200, **bottle), n("三通阀", "valve3", 400, 200, t_on_ms=0.0, t_off_ms=0.0),
                  n("排空", "exhaust", 560, 120)]
        tubes += [t("管-瓶", "气源-气味", "气味瓶"), t("管-阀", "气味瓶", "三通阀"),
                  t("瓶后管", "三通阀", "汇合", p.pre_length, pre_d, ap="nc"), t("排空管", "三通阀", "排空", ap="no")]
    return {"nodes": nodes, "tubes": tubes}


def two_odor_template() -> dict:
    """一次吸气内先后送两种气味（参考 Wu et al. 2024 的实验思路；论文正文未读到，管长/流量为估计值）。
    每种气味一条通道：MFC → 三通阀（动作后 → 气味瓶 → 瓶后管；动作前 → 空白旁路）→ 汇合，
    加恒定载气；阀 A 0→250 ms，阀 B 60→310 ms。旁路与瓶后管同长，切换时鼻子处流量不变。"""
    def n(id_, kind_, x, y, **params):
        t = "outlet" if kind_ in ("nose", "exhaust") else kind_
        if t == "outlet":
            params = {"kind": kind_}
        return {"id": id_, "type": t, "kind": kind_, "x": x, "y": y, "params": params}

    def t(id_, a, b, L=0.0, d=1.6, ap="out", bp="in"):
        return {"id": id_, "from": a, "fromPort": ap, "to": b, "toPort": bp,
                "length_m": L, "diameter_mm": d, "fixed": True}

    nodes = [n("载气", "source", 90, 340, flow_lpm=1.0), n("汇合", "junction", 620, 260),
             n("接头", "dead_volume", 700, 260, volume_ml=0.2), n("鼻导管", "nose", 900, 260)]
    tubes = [t("载气管", "载气", "汇合"), t("管-接头", "汇合", "接头"), t("主管路", "接头", "鼻导管", 0.5, 1.6)]
    for ch, y, on, off in (("A", 120, 0.0, 250.0), ("B", 470, 60.0, 310.0)):
        nodes += [n(f"气源{ch}", "source", 90, y, flow_lpm=0.5),
                  n(f"阀{ch}", "valve3", 240, y, t_on_ms=on, t_off_ms=off),
                  n(f"气味{ch}", "bottle", 420, y - 50, head_ml=10.0, k_evap=5.0, c_init=1.0)]
        tubes += [t(f"进{ch}", f"气源{ch}", f"阀{ch}"), t(f"瓶管{ch}", f"阀{ch}", f"气味{ch}", ap="nc"),
                  t(f"瓶后{ch}", f"气味{ch}", "汇合", 0.3), t(f"旁路{ch}", f"阀{ch}", "汇合", 0.3, ap="no")]
    # 控制与信号（只展示）：鼻导管测压腔 → 差压传感器 → 单片机 → 驱动电路 → 两个阀；单片机开阀时发 TTL 给 EEG
    nodes += [n("传感器", "sensor", 900, 420), n("单片机", "mcu", 700, 470), n("驱动", "driver", 420, 600),
              n("脑电", "eeg", 900, 600)]

    def s(id_, a, b):
        return {"id": id_, "from": a, "fromPort": "sig", "to": b, "toPort": "sig", "signal": True, "length_m": 0}
    tubes += [s("信号线1", "鼻导管", "传感器"), s("信号线2", "传感器", "单片机"), s("信号线3", "单片机", "驱动"),
              s("信号线4", "驱动", "阀A"), s("信号线5", "驱动", "阀B"), s("信号线6", "单片机", "脑电")]
    return {"nodes": nodes, "tubes": tubes}


ss = st.session_state
if "init" not in ss:
    ss.init, ss.init_version = template("拓扑 1（三通阀在瓶前）"), 1
    ss.layout, ss.est, ss.est_nonce, ss.last_nonce, ss.precise = None, None, None, None, None

st.title("装置搭建")
c1, c2, c3, c4, c5 = st.columns([2.2, 1, 1.4, 1.2, 1.2])
tpl = c1.selectbox("模板", ["拓扑 1（三通阀在瓶前）", "拓扑 2（三通阀在瓶后，持续吹扫）", "吸气内双气味顺序（Wu 2024 类实验）", "空白"])
if c2.button("载入模板"):
    ss.init, ss.init_version = template(tpl), ss.init_version + 1
    ss.layout = ss.est = ss.precise = None
    st.rerun()
ODORANTS = load_odorants()
od_key = c3.selectbox("气味（决定扩散系数）", list(ODORANTS), format_func=lambda k: ODORANTS[k].get("name", k),
                      index=list(ODORANTS).index("pea") if "pea" in ODORANTS else 0)
valve_ms = c4.number_input("阀门延迟 ms", value=3.0, min_value=0.0, step=1.0)
t_end_ms = c5.number_input("精确计算时长 ms", value=800.0, min_value=50.0, step=100.0)

val = builder(init=ss.init, init_version=ss.init_version, analysis=ss.est, analysis_nonce=ss.est_nonce,
              moves=ss.get("moves3d"), moves_nonce=ss.get("moves3d_nonce"), key="odor_builder", default=None)
if val and val.get("nonce") != ss.last_nonce:
    ss.last_nonce = val["nonce"]
    old_sig = flow_signature(ss.layout) if ss.layout else None
    ss.layout = val["layout"]
    if flow_signature(ss.layout) != old_sig:   # 只挪了位置、管长没变（如固定长度的管、信号器材）→ 保留精确结果
        ss.precise = None
        ss.mc = None
    try:
        ss.est = quick_estimate(layout_to_device(ss.layout), valve_delay=valve_ms / 1000)
    except DeviceError as e:
        ss.est = {"error": str(e)}
    ss.est_nonce = val["nonce"]
    st.rerun()

# ---------------------------------------------------------------- 快速估算结果
est = ss.est
if est is None:
    st.info("设计好装置后，点画布上方的红色“计算”按钮。")
elif est.get("error"):
    st.error(f"装置结构有问题：{est['error']}")
else:
    st.subheader("快速估算（体积 ÷ 流量）")
    rows = []
    for k, o in est["outlets"].items():
        rows.append({
            "出口": k, "类型": "鼻导管" if o["kind"] == "nose" else "排空", "流量 L/min": o["q_lpm"],
            "平均到达 ms": o["mean_s"] * 1e3 if o["reached"] else None,
            "最早到达 ms": o["earliest_s"] * 1e3 if o["reached"] else None,
            "初始浓度": o["c_initial"], "稳态浓度": o["c_steady"],
        })
    st.dataframe(pd.DataFrame(rows).round(3), hide_index=True)
    st.caption("时间从开阀命令算起。平均到达 = 阀门延迟 + 沿途 Σ 体积/流量（关阀时已充满气味的管段不计）；"
               "最早到达 = 层流中心线最先到达（V/2Q），实际 10% 起始时间会稍晚。"
               "浓度相对饱和顶空：初始 = 瓶内饱和时，稳态 = 瓶子长期吹扫后。")
    for w in est.get("warnings", []):
        st.warning(f"适用范围提醒 · 管子 {w['tube']}（{w['kind']}）：{w['text']}")
    st.download_button("导出装置 JSON（上次计算时的设计）", json.dumps(ss.layout, ensure_ascii=False, indent=1),
                       file_name="device_layout.json", mime="application/json")

    st.divider()
    st.subheader("精确计算：阀门时间表 + 吸气触发（模型 D）")
    with st.expander("吸气与触发设置", expanded=False):
        b1, b2, b3, b4, b5 = st.columns(5)
        period = b1.number_input("呼吸周期 s", value=4.0, min_value=1.0, step=0.5)
        inh_frac = b2.number_input("吸气占比", value=0.4, min_value=0.1, max_value=0.9, step=0.05)
        thr = b3.number_input("检测阈值（相对峰值）", value=0.10, min_value=0.01, max_value=0.9, step=0.01)
        deb = b4.number_input("去抖 ms", value=20.0, min_value=0.0, step=5.0)
        sdel = b5.number_input("传感器延迟 ms", value=20.0, min_value=0.0, step=5.0)
    bp = BreathParams(period=period, cv=0.0, inhale_frac=inh_frac, noise=0.0, threshold=thr,
                      debounce=deb / 1000, sensor_delay=sdel / 1000)
    st.caption("触发方式：检测到吸气起点就发开阀命令（吸气触发）。各阀的动作时刻在画布上点阀门设置。")

    if st.button("精确计算（模型 D，完整浓度曲线）", type="primary"):
        D_m = float(ODORANTS[od_key]["D_m"]["value"])
        try:
            with st.spinner("模型 D 计算中，每根新管子第一次需要几秒…"):
                dev = layout_to_device(ss.layout)
                res = simulate_schedule(dev, t_end=t_end_ms / 1000, valve_delay=valve_ms / 1000, D_m=D_m)
                br = generate_breathing(bp, 2, 5e-4, np.random.default_rng(0))
                ev = detect_events(br, bp, np.random.default_rng(0))
                lag = float(ev.inhale[0] - br.inhale_onsets[0]) if len(ev.inhale) else 0.0
                ss.precise = (dev, res, br, lag)
                ss.precise_ver = ss.get("precise_ver", 0) + 1
        except DeviceError as e:
            st.error(f"装置结构有问题：{e}")

    st.subheader("3D 视图：物理回放")
    st.caption("按你在画布上的设计自动生成（位置是示意比例）。拖动旋转、滚轮缩放。精确计算后，颗粒按计算出的每根管流量移动"
               "（走完一根管的时间 = 该管停留时间 × κ），颜色按入口气味浓度；阀门按时间表动作；时间以吸气起点为 0，可慢放。"
               "控制与信号器材只作展示。")
    pay = None
    if ss.precise is not None:
        dev3, res3, _, lag3 = ss.precise
        pay = build_payload(ss.layout, dev3, res3, lag_s=lag3, inhale_s=period * inh_frac, valve_delay=valve_ms / 1000)
    v3 = view3d(layout=ss.layout, layout_version=ss.est_nonce, payload=pay,
                payload_version=ss.get("precise_ver", 0) if pay else 0, key="view3d", default=None)
    if v3 and v3.get("nonce") != ss.get("moves3d_nonce"):
        # 3D 里拖动了器材：先更新本页布局，再交给画布重新量管长并快速估算（画布收到后自动发回新布局）
        ss.moves3d, ss.moves3d_nonce = v3["moves"], v3["nonce"]
        ss.layout = apply_moves(ss.layout, v3["moves"])
        st.rerun()

    if ss.precise is not None:
        dev, res, br, lag = ss.precise
        for w in res.warnings:
            st.warning(w)
        nose = [k for k, n in dev.nodes.items() if n.type == "outlet" and n.params["kind"] == "nose"]
        left, right = st.columns([3, 2])
        with left:
            per_sp = st.checkbox("按气味分开显示", value=len(res.species) > 1)
            shown = st.multiselect("看哪些位置的浓度（沿程浓度）", list(dev.nodes), default=nose)
            fig, ax = plt.subplots(figsize=(8, 3.8))
            tt = (res.t + lag) * 1e3   # 相对真实吸气起点
            m = (br.t <= res.t[-1] + lag)
            ax2 = ax.twinx()
            ax2.fill_between(br.t[m] * 1e3, 0, np.clip(br.flow[m], 0, None), color="#93c5fd", alpha=0.25, label="吸气气流")
            ax2.set_ylim(0, 3)
            ax2.set_yticks([])
            for k in shown:
                for sp in (res.species if per_sp else [None]):
                    ax.plot(tt, res.node(k, sp), label=f"{k}" + (f" · {sp}" if sp else ""))
            ax.axvline(lag * 1e3, color="k", ls=":", lw=1, label="开阀命令（检测到吸气）")
            ax.set_xlabel("相对吸气起点的时间 ms")
            ax.set_ylabel("浓度（相对饱和顶空）")
            ax.legend(fontsize=8, loc="upper right")
            ax.grid(alpha=0.3)
            st.pyplot(fig)
            st.caption(f"蓝色阴影 = 吸气。吸气检测滞后 {lag * 1e3:.1f} ms（阈值 + 去抖 + 传感器延迟）。")
        with right:
            rows = []
            for k in nose:
                for sp in res.species:
                    c = res.node(k, sp)
                    if c.max() <= 0:
                        continue
                    t10, t50, t90 = (arrival_time(res.t, c / c.max(), lv) * 1e3 + lag * 1e3 for lv in (0.1, 0.5, 0.9))
                    rows.append({"出口": k, "气味": sp, "起始(10%) ms": t10, "t50 ms": t50,
                                 "上升 ms": t90 - t10, "峰值浓度": c.max()})
            st.write("**鼻导管处时序**（相对真实吸气起点，各气味按自己的峰值归一化）")
            df = pd.DataFrame(rows)
            st.dataframe(df.round(2), hide_index=True)
            if len(df) >= 2:
                st.metric("送达间隔（第 2 种 − 第 1 种的 t50）", f"{df['t50 ms'].iloc[1] - df['t50 ms'].iloc[0]:.1f} ms")
            st.write("**管子**（最后一段）")
            st.dataframe(pd.DataFrame(tube_summary(dev, res.segments[-1])).round(2), hide_index=True)

        st.subheader("时序精度（蒙特卡洛）")
        m1, m2, m3, m4 = st.columns(4)
        n_mc = m1.number_input("试次数", value=100, min_value=10, max_value=1000, step=50)
        v_sig = m2.number_input("阀门抖动 σ ms", value=2.0, min_value=0.0, step=0.5)
        b_noise = m3.number_input("呼吸传感器噪声（相对峰值）", value=0.02, min_value=0.0, step=0.01)
        sp_sel = m4.multiselect("比较的两种气味（先、后）", res.species, default=res.species[:2])
        if st.button("运行时序精度检查"):
            D_m = float(ODORANTS[od_key]["D_m"]["value"])
            with st.spinner("每个试次重新计算整套时变气路…"):
                bp_mc = BreathParams(period=period, cv=0.0, inhale_frac=inh_frac, noise=b_noise, threshold=thr,
                                     debounce=deb / 1000, sensor_delay=sdel / 1000)
                ss.mc = precision_mc(dev, int(n_mc), v_sig / 1000, valve_ms / 1000, D_m, t_end_ms / 1000,
                                     tuple(sp_sel), breath=bp_mc, seed=0)
        if ss.get("mc") is not None:
            mc = ss.mc[ss.mc["valid"]]
            cols = [c for c in mc.columns if c.startswith("t50_") or c in ("soa_ms", "lag_ms")]
            summ = mc[cols].agg(["mean", "std", "min", "max"]).T.round(2)
            summ.index = [c.replace("t50_", "t50 ").replace("_ms", " ms").replace("soa ms", "送达间隔 ms")
                          .replace("lag ms", "吸气检测滞后 ms") for c in summ.index]
            st.dataframe(summ)
            st.caption(f"有效试次 {len(mc)}/{len(ss.mc)}。标准差 = 时序精度（Wu et al. 2024 报告装置精度 18 ms）。"
                       "随机来源：每个实物阀的动作抖动、呼吸传感器噪声导致的检测时刻变化；流量波动暂未计入。")
            if "soa_ms" in mc:
                fig, ax = plt.subplots(figsize=(6, 2.6))
                ax.hist(mc["soa_ms"], bins=25, color="#ec4899", alpha=0.8)
                ax.set_xlabel("鼻导管处送达间隔 ms")
                ax.set_ylabel("试次")
                st.pyplot(fig)

with st.expander("导入装置 JSON"):
    up = st.file_uploader("选择文件", type="json")
    if up is not None and st.button("载入到画布"):
        ss.init, ss.init_version = json.load(up), ss.init_version + 1
        ss.layout = ss.est = ss.precise = None
        st.rerun()
