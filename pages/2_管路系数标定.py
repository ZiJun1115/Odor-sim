"""管路系数 κ 标定页：导入 PID 实测数据 → 拟合 κ（和 t0）→ 留一交叉检验。"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from odor_sim import kappa_calib as kc  # noqa: E402

st.set_page_config(page_title="管路系数标定", layout="wide")
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

st.title("管路系数 κ 标定（用 PID 实测数据）")
st.markdown(
    "模型 D 只算直管里的层流；真实装置还有管壁吸附、弯管、接头混合等效应。"
    "用 PID 实测把它们折算成**管路系数 κ**（时延拉长 κ 倍），再把 κ 填到装置搭建页对应管子里。"
    "κ 只对**同一种管材、内径、气味**有效。")

fmt = st.radio("数据格式", ["到达时刻（每行一根管）", "时间差 SOA（每行两根管，Wu 2024 的做法）"], horizontal=True)
arrival = fmt.startswith("到达")
c1, c2 = st.columns(2)
D_cm2 = c1.number_input("气味在空气中的扩散系数 cm²/s", value=0.068, min_value=0.01, max_value=0.3, step=0.005,
                        help="乙酸异戊酯 0.068；苯乙醇约 0.07；薄荷醇约 0.055")
level = c2.number_input("起始水平（相对最大值）", value=0.20, min_value=0.05, max_value=0.9, step=0.05)

if arrival:
    st.caption("列：length_m（管长 m）、diameter_mm（内径）、flow_lpm（这根管的流量 L/min）、t_meas_ms（从开阀到达到起始水平的实测时间）；"
               "可选 n（该行是几次试验的平均，作为权重）。拟合 t = κ·t_模型 + t0。")
    template = pd.DataFrame({"length_m": [0.2, 0.5, 1.0], "diameter_mm": [1.6] * 3, "flow_lpm": [1.0] * 3,
                             "t_meas_ms": [None] * 3, "n": [10] * 3})
else:
    st.caption("列：short_m、long_m（两根管长 m）、diameter_mm、flow_lpm（每根管的流量 L/min）、soa_meas_ms（实测时间差）；"
               "可选 n。管前部分相减抵消，只拟合 κ。")
    template = kc.wu_pump_example().iloc[:0]
st.download_button("下载空白模板 CSV", template.to_csv(index=False).encode("utf-8-sig"),
                   file_name="kappa_template.csv", mime="text/csv")

ss = st.session_state
up = st.file_uploader("上传 PID 数据 CSV", type="csv")
if up is not None:
    ss.kdata = pd.read_csv(up)
if not arrival and st.button("载入示例：Wu 2024 泵驱动表（4.5 mm 管，乙酸异戊酯）"):
    ss.kdata = kc.wu_pump_example()

df = ss.get("kdata")
if df is not None:
    df = st.data_editor(df, num_rows="dynamic", key="kedit")
    if st.button("标定 κ", type="primary"):
        try:
            with st.spinner("逐行计算模型 D …"):
                ss.kfit = (kc.fit_arrival if arrival else kc.fit_soa)(df, D_m=D_cm2 * 1e-4, level=level)
                ss.kfit_arrival = arrival
        except ValueError as e:
            st.error(str(e))
            ss.kfit = None

fit = ss.get("kfit")
if fit and ss.get("kfit_arrival") == arrival:
    m = st.columns(4)
    m[0].metric("管路系数 κ", f"{fit['kappa']:.2f}")
    if arrival:
        m[1].metric("共有偏移 t0", f"{fit['t0_ms']:.1f} ms")
    m[2].metric("拟合平均误差", f"{fit['mae_ms']:.1f} ms")
    m[3].metric("留一交叉检验误差", f"{fit['cv_mae_ms']:.1f} ms",
                help="每次留出一行、用其余行标定、再预测它；这是对新数据的预测误差，比拟合误差更可信")
    st.caption("参考：Wu et al. 2024 报告的装置精度为 18.3 ms（预测与实测时间差的平均绝对偏差）。"
               "如果交叉检验误差明显大于拟合误差，说明数据太少或 κ 随条件变化（例如不同流量下 κ 不同）。")
    tab = fit["table"]
    meas, pred, cv = ("t_meas_ms", "t_fit_ms", "t_cv_ms") if arrival else ("soa_meas_ms", "soa_fit_ms", "soa_cv_ms")
    fig, ax = plt.subplots(figsize=(5, 4))
    ax.scatter(tab[meas], tab[cv], label="交叉检验预测")
    ax.scatter(tab[meas], tab[pred], marker="x", label="拟合")
    lim = [0, max(tab[meas].max(), tab[cv].max()) * 1.05]
    ax.plot(lim, lim, "k--", lw=1)
    ax.set_xlabel("实测 ms")
    ax.set_ylabel("模型 ms")
    ax.legend()
    st.pyplot(fig, use_container_width=False)
    st.dataframe(tab.round(2), hide_index=True)
    st.info(f"到装置搭建页，点同类管子，在“管路系数 κ”里填 {fit['kappa']:.2f}。")
