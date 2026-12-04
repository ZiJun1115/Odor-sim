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
import pandas as pd
import streamlit as st

from odor_sim.builder import layout_to_device, quick_estimate
from odor_sim.device import DeviceError, simulate_device, tube_summary
from odor_sim.odorants import load_odorants
from odor_sim.simulate import TrialSetup
from odor_sim.transport import arrival_time

ROOT = Path(__file__).resolve().parents[1]
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
st.set_page_config(page_title="装置搭建", layout="wide")

from odor_sim.builder_ui import builder_canvas as builder  # noqa: E402


def template(kind: str) -> dict:
    """模板布局。管长用默认配置并固定；器材之间的短接视为直接相连（长度 0）。"""
    if kind == "空白":
        return {"nodes": [], "tubes": []}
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
        nodes += [n("三通阀", "valve3", 250, 200), n("气味瓶", "bottle", 420, 140, **bottle)]
        tubes += [t("管-阀", "气源-气味", "三通阀"), t("管-瓶", "三通阀", "气味瓶", ap="nc"),
                  t("瓶后管", "气味瓶", "汇合", p.pre_length, pre_d), t("旁路", "三通阀", "汇合", ap="no")]
    else:
        nodes += [n("气味瓶", "bottle", 230, 200, **bottle), n("三通阀", "valve3", 400, 200),
                  n("排空", "exhaust", 560, 120)]
        tubes += [t("管-瓶", "气源-气味", "气味瓶"), t("管-阀", "气味瓶", "三通阀"),
                  t("瓶后管", "三通阀", "汇合", p.pre_length, pre_d, ap="nc"), t("排空管", "三通阀", "排空", ap="no")]
    return {"nodes": nodes, "tubes": tubes}


ss = st.session_state
if "init" not in ss:
    ss.init, ss.init_version = template("拓扑 1（三通阀在瓶前）"), 1
    ss.layout, ss.est, ss.est_nonce, ss.last_nonce, ss.precise = None, None, None, None, None

st.title("装置搭建")
c1, c2, c3, c4, c5 = st.columns([2.2, 1, 1.4, 1.2, 1.2])
tpl = c1.selectbox("模板", ["拓扑 1（三通阀在瓶前）", "拓扑 2（三通阀在瓶后，持续吹扫）", "空白"])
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
              key="odor_builder", default=None)
if val and val.get("nonce") != ss.last_nonce:
    ss.last_nonce = val["nonce"]
    ss.layout = val["layout"]
    ss.precise = None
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
    st.download_button("导出装置 JSON（上次计算时的设计）", json.dumps(ss.layout, ensure_ascii=False, indent=1),
                       file_name="device_layout.json", mime="application/json")

    if st.button("精确计算（模型 D，完整浓度曲线）", type="primary"):
        D_m = float(ODORANTS[od_key]["D_m"]["value"])
        try:
            with st.spinner("模型 D 计算中，每根新管子第一次需要几秒…"):
                dev = layout_to_device(ss.layout)
                ss.precise = (dev, simulate_device(dev, t_end=t_end_ms / 1000, valve_delay=valve_ms / 1000, D_m=D_m))
        except DeviceError as e:
            st.error(f"装置结构有问题：{e}")

    if ss.precise is not None:
        dev, res = ss.precise
        for w in res.warnings:
            st.warning(w)
        noses = [k for k, n in dev.nodes.items() if n.type == "outlet"]
        left, right = st.columns([3, 2])
        with left:
            shown = st.multiselect("看哪些位置的浓度（沿程浓度）", list(dev.nodes),
                                   default=[k for k in noses if dev.nodes[k].params["kind"] == "nose"])
            fig, ax = plt.subplots(figsize=(8, 3.6))
            for k in shown:
                ax.plot(res.t * 1e3, res.node(k), label=k)
            ax.axvline(valve_ms, color="k", ls=":", lw=1, label="阀门动作")
            ax.set_xlabel("开阀命令后时间 ms")
            ax.set_ylabel("浓度（相对饱和顶空）")
            ax.legend(fontsize=8)
            ax.grid(alpha=0.3)
            st.pyplot(fig)
        with right:
            rows = []
            for k in noses:
                c = res.node(k)
                if c.max() <= 0:
                    continue
                t10, t50, t90 = (arrival_time(res.t, c / c.max(), lv) * 1e3 for lv in (0.1, 0.5, 0.9))
                rows.append({"出口": k, "起始(10%) ms": t10, "t50 ms": t50, "上升 ms": t90 - t10, "峰值浓度": c.max()})
            st.write("**精确时序**（相对本次峰值）")
            st.dataframe(pd.DataFrame(rows).round(3), hide_index=True)
            st.write("**管子**（开阀后）")
            st.dataframe(pd.DataFrame(tube_summary(dev, res.flows_post)).round(2), hide_index=True)

with st.expander("导入装置 JSON"):
    up = st.file_uploader("选择文件", type="json")
    if up is not None and st.button("载入到画布"):
        ss.init, ss.init_version = json.load(up), ss.init_version + 1
        ss.layout = ss.est = ss.precise = None
        st.rerun()
