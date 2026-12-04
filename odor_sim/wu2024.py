"""场景验证：Wu et al. 2024（Nat Hum Behav）的 PID 实测，以及管路系数 κ 的标定。

数据：data/wu2024/（CC0，doi:10.57760/sciencedb.psych.00224），装置参数来自 bioRxiv 预印本方法部分：
  两根管内径 4.5 mm，短管 10 cm，长管 10 + ΔL cm；起始 = 浓度到达各自最大值的 20%；
  泵驱动表：Q = 泵总流量（mL/s），两根管各一半；吸气驱动表：Q̄1 = 吸气第 1 秒平均总流量（mL/s）。

做法（与平台引擎一致）：
- 模型 D 在恒定流量下算出管子阶跃响应 → 20% 起始时刻 t20；乘以管路系数 κ（时间拉伸）。
- 流量随时间变化时，按"已流过的体积"计时（平台 schedule 引擎的同一方法）：
  20% 起始发生在已过体积 = q·t20·κ 时；吸气流量曲线形状取自公开原始数据（sniff_flow_shape.csv）。
- κ 只用泵驱动表标定（最小二乘，恒定流量下 SOA 与 κ 成正比），再独立预测吸气驱动表。
"""

from __future__ import annotations

import zipfile
import xml.etree.ElementTree as ET
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from .transport import TubeSegment, arrival_time, segment_step_response

DATA = Path(__file__).resolve().parents[1] / "data" / "wu2024"
ID_M = 4.5e-3
L_SHORT = 0.10
D_TRACER = 6.8e-6     # 乙酸异戊酯，补充表 1：0.068 cm²/s
LEVEL = 0.2
_A = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"


def load_table(sheet: str) -> pd.DataFrame:
    """读 PID measurements.xlsx 的 pump / sniffing 表 → 列 dL_cm、q_mls（总流量）、soa_ms、n。"""
    z = zipfile.ZipFile(DATA / "PID measurements.xlsx")
    ss = [''.join(t.text or '' for t in si.iter(_A + 't'))
          for si in ET.fromstring(z.read('xl/sharedStrings.xml')).findall(_A + 'si')]
    wb = ET.fromstring(z.read('xl/workbook.xml'))
    names = [s.get('name') for s in wb.find(_A + 'sheets')]
    root = ET.fromstring(z.read(f'xl/worksheets/sheet{names.index(sheet) + 1}.xml'))
    rows = []
    for row in root.find(_A + 'sheetData').findall(_A + 'row')[1:]:
        vals = []
        for c in row.findall(_A + 'c')[:4]:
            v = c.find(_A + 'v')
            x = v.text if v is not None else ''
            vals.append(ss[int(x)] if c.get('t') == 's' else x)
        if len(vals) < 4 or any(x == '' for x in vals):
            break   # 表格结束（下方是空行和说明文字）
        rows.append([float(x) for x in vals])
    df = pd.DataFrame(rows, columns=["dL_cm", "q_mls", "soa_ms", "n"])
    df["dL_cm"] = df["dL_cm"].astype(int)
    return df


@lru_cache(maxsize=None)
def _t20(length_m: float, q_tube_mls: float) -> float:
    """模型 D（κ = 1）：恒定流量下管子出口到达 20% 的时刻，s。"""
    q = q_tube_mls * 1e-6
    t_m = length_m * np.pi * (ID_M / 2) ** 2 / q
    t = np.linspace(0.0, 4 * t_m + 0.05, 4001)
    s, _ = segment_step_response(TubeSegment(length_m, ID_M, q), D_TRACER, "D", t)
    return arrival_time(t, s / s[-1], LEVEL)


def predict_pump(kappa: float) -> pd.DataFrame:
    df = load_table("pump").copy()
    soa1 = [(_t20(L_SHORT + r.dL_cm / 100, r.q_mls / 2) - _t20(L_SHORT, r.q_mls / 2)) * 1e3 if r.dL_cm else 0.0
            for r in df.itertuples()]
    df["soa_model1_ms"] = soa1
    df["soa_pred_ms"] = kappa * np.asarray(soa1)
    df = df.rename(columns={"soa_ms": "soa_meas_ms"})
    return df


def calibrate_on_pump() -> dict:
    """最小二乘标定 κ（恒定流量下 SOA_pred = κ·SOA_模型D）。"""
    df = predict_pump(1.0)
    x, y, w = df["soa_model1_ms"].to_numpy(), df["soa_meas_ms"].to_numpy(), df["n"].to_numpy()
    kappa = float(np.sum(w * x * y) / np.sum(w * x * x))
    pred = kappa * x
    return {"kappa": kappa, "mae_ms": float(np.mean(np.abs(pred - y))), "table": predict_pump(kappa)}


@lru_cache(maxsize=1)
def sniff_flow_shape() -> tuple[np.ndarray, np.ndarray]:
    d = np.loadtxt(DATA / "sniff_flow_shape.csv", delimiter=",", skiprows=2, encoding="utf-8")
    return d[:, 0] / 1000.0, d[:, 1]


def _time_at_volume(v_target: float, q_mean_tube: float) -> float:
    """吸气流量 = q_mean_tube × 平均形状；返回累计体积达到 v_target 的时刻（1 s 后按平均流量外推）。"""
    t, shape = sniff_flow_shape()
    q = q_mean_tube * shape
    v = np.concatenate([[0.0], np.cumsum((q[1:] + q[:-1]) / 2 * np.diff(t))])
    if v_target <= v[-1]:
        return float(np.interp(v_target, v, t))
    return float(t[-1] + (v_target - v[-1]) / q_mean_tube)


def predict_sniff(kappa: float) -> pd.DataFrame:
    df = load_table("sniffing").copy()
    pred = []
    for r in df.itertuples():
        qt = r.q_mls / 2                       # 每根管
        vs = kappa * qt * _t20(L_SHORT, qt)    # 20% 起始时的已过体积，mL
        vl = kappa * qt * _t20(L_SHORT + r.dL_cm / 100, qt)
        pred.append((_time_at_volume(vl, qt) - _time_at_volume(vs, qt)) * 1e3)
    df["soa_pred_ms"] = pred
    return df.rename(columns={"soa_ms": "soa_meas_ms"})
