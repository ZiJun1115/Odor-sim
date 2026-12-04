"""装置搭建页（M7）：在画布上拖拽元件、连线，自由设计气味递送装置，然后仿真。

操作：
- 上方按钮添加元件；拖动元件调整位置；从一个元件右侧的圆点拖到另一个元件左侧的圆点即可连线；
- 右键元件或连线可删除；单击元件，在右侧修改参数；
- "运行仿真"计算各段流量和各元件的气味浓度。
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from streamlit_flow import streamlit_flow
from streamlit_flow.elements import StreamlitFlowEdge, StreamlitFlowNode
from streamlit_flow.state import StreamlitFlowState

from odor_sim.device import (
    DEFAULTS,
    TYPE_NAMES,
    Device,
    DeviceError,
    example_device,
    simulate_device,
    tube_summary,
)
from odor_sim.odorants import load_odorants
from odor_sim.simulate import TrialSetup
from odor_sim.transport import arrival_time

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
st.set_page_config(page_title="装置搭建", layout="wide")

COLORS = {
    "source": "#dbeafe", "valve": "#fde68a", "bottle": "#fbcfe8", "tube": "#e5e7eb",
    "dead_volume": "#ddd6fe", "junction": "#ffffff", "outlet": "#bbf7d0",
}
PARAM_LABELS = {
    "flow_lpm": ("流量 L/min", 0.01), "head_ml": ("顶空体积 mL", 1.0), "k_evap": ("蒸发补充系数 1/s", 0.5),
    "c_init": ("开阀前浓度（相对饱和）", 0.05), "length_m": ("长度 m", 0.05),
    "diameter_mm": ("内径 mm", 0.1), "volume_ml": ("体积 mL", 0.1),
}
CHOICES = {"normally": {"closed": "常闭（开阀命令后打开）", "open": "常开（开阀命令后关闭）"},
           "kind": {"nose": "鼻导管", "exhaust": "排空"}}


def base_params():
    return TrialSetup.from_default_config().delivery


def label(nid: str, n) -> str:
    p = n.params
    detail = {
        "source": lambda: f"{p['flow_lpm']:g} L/min",
        "valve": lambda: "常闭" if p["normally"] == "closed" else "常开",
        "bottle": lambda: f"{p['head_ml']:g} mL, k={p['k_evap']:g}",
        "tube": lambda: f"{p['length_m']:g} m × Ø{p['diameter_mm']:g} mm",
        "dead_volume": lambda: f"{p['volume_ml']:g} mL",
        "junction": lambda: "",
        "outlet": lambda: CHOICES["kind"][p["kind"]],
    }[n.type]()
    icon = f"outlet_{p['kind']}" if n.type == "outlet" else n.type
    return f"![{TYPE_NAMES[n.type]}](/app/static/icons/{icon}.svg)\n\n**{nid}**\n\n{detail}"


def to_flow_state(dev: Device, edge_labels: dict | None = None) -> StreamlitFlowState:
    nodes = []
    for nid, n in dev.nodes.items():
        kind = "input" if n.type == "source" else "output" if n.type == "outlet" else "default"
        nodes.append(StreamlitFlowNode(
            nid, n.pos, {"content": label(nid, n)}, node_type=kind,
            source_position="right", target_position="left", connectable=True,
            selectable=True, deletable=True,
            style={"background": COLORS[n.type], "border": "1px solid #555", "fontSize": "11px", "color": "#111", "textAlign": "center", "padding": "4px 8px",
                   "width": "auto", "height": "auto"}))
    edges = []
    for a, b in dev.edges:
        v = (edge_labels or {}).get((a, b), {})
        src, dst = (b, a) if v.get("reverse") else (a, b)   # 按实际流向画（箭头和流动动画方向）
        edges.append(StreamlitFlowEdge(
            f"{a}->{b}", src, dst, edge_type="smoothstep", deletable=True,
            marker_end={"type": "arrowclosed", "color": v.get("color", "#888")},
            animated=v.get("animated", False), style=v.get("style", {}),
            label=v.get("label", ""), label_show_bg=True))
    return StreamlitFlowState(nodes, edges)


def flow_view(dev: Device, res, after: bool) -> dict:
    """根据仿真结果生成连线的显示方式：
    有气流的连线按实际流向流动（动画），线宽随流量变化；
    带气味的气流为粉色，干净空气为蓝色，没有气流为灰色虚线。"""
    f = res.flows_post if after else res.flows_pre
    idx = -1 if after else 0
    q_max = max(f.edge_flow.values(), default=1.0)
    view = {}
    for a, b in dev.edges:
        if (a, b) in f.edge_flow:
            up, q, rev = a, f.edge_flow[(a, b)], False
        elif (b, a) in f.edge_flow:
            up, q, rev = b, f.edge_flow[(b, a)], True
        else:
            view[(a, b)] = {"style": {"stroke": "#9ca3af", "strokeDasharray": "4 4"},
                            "color": "#9ca3af", "label": "无气流"}
            continue
        c = float(res.node(up)[idx])
        color = "#ec4899" if c > 1e-3 else "#3b82f6"
        view[(a, b)] = {
            "reverse": rev, "animated": True, "color": color,
            "style": {"stroke": color, "strokeWidth": 1.5 + 4.5 * q / q_max},
            "label": f"{q * 60000:.2f} L/min" + (f" · 气味 {c:.2f}" if c > 1e-3 else ""),
        }
    return view


def sync_from_canvas(dev: Device, state: StreamlitFlowState) -> None:
    """把画布上的位置、删除、新连线写回装置。"""
    ids = {n.id for n in state.nodes}
    for nid in list(dev.nodes):
        if nid not in ids:
            dev.remove(nid)
    for n in state.nodes:
        if n.id in dev.nodes:
            dev.nodes[n.id].pos = (n.position["x"], n.position["y"])
    dev.edges = []
    for e in state.edges:
        # 程序画的连线 id 为 "上游->下游"（画图方向）；显示时可能按流向反画，所以以 id 为准
        a, sep, b = e.id.partition("->")
        if not (sep and a in dev.nodes and b in dev.nodes):
            a, b = e.source, e.target
        if a in dev.nodes and b in dev.nodes:
            dev.connect(a, b)


def refresh(edge_labels: dict | None = None) -> None:
    """程序修改了装置后重建画布。换一个组件 key 让画布重新创建：
    否则画布组件会用它自己存的旧元件覆盖新状态（streamlit-flow 1.6 的行为）。"""
    st.session_state.flow = to_flow_state(st.session_state.dev, edge_labels)
    st.session_state.canvas_ver = st.session_state.get("canvas_ver", 0) + 1


def new_id(dev: Device, type_: str) -> str:
    i = 1
    while f"{TYPE_NAMES[type_]}{i}" in dev.nodes:
        i += 1
    return f"{TYPE_NAMES[type_]}{i}"


# ---------------------------------------------------------------------------
# 状态
# ---------------------------------------------------------------------------
if "dev" not in st.session_state:
    st.session_state.dev = example_device(base_params().replace(tau_flow=1e-5), topology=1)
    st.session_state.result = None
    refresh()
dev: Device = st.session_state.dev

st.title("装置搭建")
st.caption("拖动元件调整位置；从元件右侧圆点拖到另一个元件左侧圆点连线（箭头为画图方向，实际流向由压力决定）；"
           "右键元件或连线删除；单击元件后在右侧改参数。三通阀 = 一个常闭阀 + 一个常开阀。")

c1, c2, c3 = st.columns([2, 2, 3])
with c1:
    tpl = st.selectbox("从模板开始", ["（保持当前）", "示例：拓扑 1（阀在瓶前）", "示例：拓扑 2（阀在瓶后，持续吹扫）", "空白"])
    if st.button("载入模板") and tpl != "（保持当前）":
        p = base_params().replace(tau_flow=1e-5)
        st.session_state.dev = Device() if tpl == "空白" else example_device(p, topology=1 if "1" in tpl else 2)
        st.session_state.result = None
        refresh()
        st.rerun()
with c2:
    up = st.file_uploader("导入装置 JSON", type="json")
    if up is not None and st.button("载入文件"):
        st.session_state.dev = Device.from_dict(json.load(up))
        st.session_state.result = None
        refresh()
        st.rerun()
with c3:
    st.write("添加元件：")
    cols = st.columns(len(DEFAULTS))
    for col, t in zip(cols, DEFAULTS):
        if col.button(TYPE_NAMES[t], key=f"add_{t}"):
            nid = new_id(dev, t)
            dev.add(nid, t, (40 * len(dev.nodes), 380))
            refresh()
            st.rerun()

_res = st.session_state.get("result")
if _res is not None and set(_res.conc) == set(dev.nodes):
    v1, v2 = st.columns([2, 3])
    choice = v1.radio("画布显示气体流向", ["开阀后", "开阀前"], horizontal=True,
                      index=0 if st.session_state.get("view_after", True) else 1)
    v2.caption("线条流动方向 = 气体实际流向；线越粗流量越大。"
               "粉色 = 带气味的气流（数字为开阀前 / 仿真结束时的浓度，相对饱和顶空），蓝色 = 干净空气，灰色虚线 = 没有气流。")
    if (choice == "开阀后") != st.session_state.get("view_after", True):
        st.session_state.view_after = choice == "开阀后"
        refresh(flow_view(dev, _res, after=st.session_state.view_after))
        st.rerun()

canvas_col, edit_col = st.columns([3, 1])
with canvas_col:
    ours = st.session_state.flow
    back = streamlit_flow(
        f"device_canvas_{st.session_state.canvas_ver}", ours, height=520, fit_view=True, allow_new_edges=True,
        get_node_on_click=True, enable_node_menu=True, enable_edge_menu=True, show_minimap=False,
        hide_watermark=True)
    # 程序刚更新过画布时，画布第一次送回的是它手里的旧状态，不能覆盖新状态
    if back.timestamp >= ours.timestamp:
        st.session_state.flow = back
        sync_from_canvas(dev, back)

with edit_col:
    sel = st.session_state.flow.selected_id
    if sel in dev.nodes:
        n = dev.nodes[sel]
        st.subheader(f"{sel}（{TYPE_NAMES[n.type]}）")
        changed = False
        for k, v in n.params.items():
            if k in CHOICES:
                opts = list(CHOICES[k])
                nv = st.radio({"normally": "阀门类型", "kind": "出口类型"}[k], opts, index=opts.index(v), format_func=CHOICES[k].get, key=f"{sel}_{k}")
            else:
                lab, step = PARAM_LABELS[k]
                nv = st.number_input(lab, value=float(v), step=step, min_value=0.0, format="%g", key=f"{sel}_{k}")
            if nv != v:
                n.params[k] = nv
                changed = True
        if changed:
            refresh()
            st.rerun()
    else:
        st.info("单击画布上的元件来修改参数。")
    st.download_button("导出装置 JSON", json.dumps(dev.to_dict(), ensure_ascii=False, indent=1),
                       file_name="device.json", mime="application/json")

# ---------------------------------------------------------------------------
# 仿真
# ---------------------------------------------------------------------------
st.divider()
ODORANTS = load_odorants()
r1, r2, r3, r4 = st.columns(4)
od_key = r1.selectbox("气味（决定扩散系数）", list(ODORANTS), format_func=lambda k: ODORANTS[k].get("name", k),
                      index=list(ODORANTS).index("pea") if "pea" in ODORANTS else 0)
D_m = float(ODORANTS[od_key]["D_m"]["value"])
valve_ms = r2.number_input("阀门延迟 ms", value=3.0, min_value=0.0, step=1.0)
t_end_ms = r3.number_input("仿真时长 ms", value=600.0, min_value=50.0, step=100.0)
r4.write("")
if r4.button("运行仿真", type="primary"):
    try:
        with st.spinner("计算中（模型 D，每根管子第一次计算较慢）…"):
            res = simulate_device(dev, t_end=t_end_ms / 1000, valve_delay=valve_ms / 1000, D_m=D_m)
        st.session_state.result = res
        st.session_state.view_after = True
        refresh(flow_view(dev, res, after=True))
        st.rerun()
    except DeviceError as e:
        st.session_state.result = None
        st.error(f"装置结构有问题：{e}")

res = st.session_state.result
if res is not None and set(res.conc) == set(dev.nodes):
    for w in res.warnings:
        st.warning(w)
    if not res.species:
        st.warning("装置里没有气味瓶，出口浓度全为 0。")
    noses = [k for k, n in dev.nodes.items() if n.type == "outlet" and n.params["kind"] == "nose"]
    left, right = st.columns([3, 2])
    with left:
        shown = st.multiselect("看哪些元件的浓度（沿程浓度）", list(dev.nodes), default=noses)
        per_sp = st.checkbox("按气味瓶分开显示", value=False)
        fig, ax = plt.subplots(figsize=(8, 3.6))
        for k in shown:
            if per_sp:
                for sp in res.species:
                    ax.plot(res.t * 1e3, res.node(k, sp), label=f"{k} · {sp}")
            else:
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
            top = c.max()
            if top <= 0:
                continue
            t10, t50, t90 = (arrival_time(res.t, c / top, lv) * 1e3 for lv in (0.1, 0.5, 0.9))
            rows.append({"出口": k, "起始 ms": t10, "t50 ms": t50, "上升 ms": t90 - t10, "峰值浓度": top})
        st.write("**出口时序**（相对本次峰值归一化）")
        st.dataframe(pd.DataFrame(rows).round(3), hide_index=True)
        st.write("**管子基本物理量**（开阀后）")
        st.dataframe(pd.DataFrame(tube_summary(dev, res.flows_post)).round(2), hide_index=True)
        st.caption("流量由泊肃叶管阻自动分配；更详细的物理指标（入口段、扩散区间等）后续再加。")
elif res is not None:
    st.info("装置已修改，请重新运行仿真。")
