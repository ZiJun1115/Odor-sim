"""3D 物理回放的数据，以及信号器材（传感器、单片机等）不影响气流计算。"""

import json

import numpy as np
import pytest

from odor_sim.anim3d import build_payload
from odor_sim.builder import layout_to_device
from odor_sim.schedule import simulate_schedule


def node(id_, type_, **params):
    return {"id": id_, "type": type_, "x": 0, "y": 0, "params": params}


def tube(id_, a, b, L, ap="out", bp="in", **kw):
    return {"id": id_, "from": a, "fromPort": ap, "to": b, "toPort": bp, "length_m": L, "diameter_mm": 1.6, **kw}


def base_layout():
    """载气 + 一条三通阀气味通道（阀在 50 ms 打开）→ 汇合 → 鼻导管。"""
    return {"nodes": [node("载气", "source", flow_lpm=1.0), node("MFC", "source", flow_lpm=0.5),
                      node("阀", "valve3", t_on_ms=50.0, t_off_ms=0.0),
                      node("瓶", "bottle", head_ml=10.0, k_evap=1e6, c_init=1.0),
                      node("合", "junction"), node("鼻", "outlet", kind="nose")],
            "tubes": [tube("t1", "载气", "合", 0.0), tube("t2", "MFC", "阀", 0.0),
                      tube("t3", "阀", "瓶", 0.0, ap="nc"), tube("瓶后", "瓶", "合", 0.3),
                      tube("旁路", "阀", "合", 0.3, ap="no"), tube("主管", "合", "鼻", 0.5, delay_factor=2.0)]}


def with_signals(lay):
    lay = json.loads(json.dumps(lay))
    lay["nodes"] += [node("传感器", "sensor"), node("单片机", "mcu"), node("脑电", "eeg")]
    lay["tubes"] += [{"id": "s1", "from": "鼻", "fromPort": "sig", "to": "传感器", "toPort": "sig", "signal": True},
                     {"id": "s2", "from": "传感器", "fromPort": "sig", "to": "单片机", "toPort": "sig", "signal": True},
                     {"id": "s3", "from": "单片机", "fromPort": "sig", "to": "脑电", "toPort": "sig", "signal": True}]
    return lay


def test_signal_items_do_not_change_device():
    a = layout_to_device(base_layout())
    b = layout_to_device(with_signals(base_layout()))
    assert set(a.nodes) == set(b.nodes) and set(a.edges) == set(b.edges)


@pytest.fixture(scope="module")
def payload():
    lay = with_signals(base_layout())
    dev = layout_to_device(lay)
    res = simulate_schedule(dev, t_end=0.4, valve_delay=0.0, D_m=7e-6)
    return build_payload(lay, dev, res, lag_s=0.1, inhale_s=1.6, valve_delay=0.0, dt=0.002), res


def test_payload_json_serializable(payload):
    p, _ = payload
    json.dumps(p)
    assert p["lag_ms"] == pytest.approx(100.0) and p["inhale_ms"] == [0.0, pytest.approx(1600.0)]
    assert p["t_ms"][0] == pytest.approx(100.0)          # 显示时间 = 计算时间 + 吸气检测滞后


def test_tube_flow_and_direction(payload):
    p, res = payload
    main = p["tubes"]["主管"]
    assert main["dir"] == 1 and main["kappa"] == pytest.approx(2.0)
    assert main["vol_ml"] == pytest.approx(50 * np.pi * 0.08 ** 2, rel=1e-6)   # 50 cm × π × (0.08 cm)² = 1.005 mL
    assert main["flow_lpm"][-1] == pytest.approx(res.q["主管"][-1] * 60000, rel=1e-6)
    # 阀开之前瓶后管没有气流、旁路有；开阀后相反
    assert p["tubes"]["瓶后"]["flow_lpm"][0] == pytest.approx(0.0, abs=1e-9)
    assert p["tubes"]["旁路"]["flow_lpm"][0] == pytest.approx(0.5, rel=1e-6)
    assert p["tubes"]["瓶后"]["flow_lpm"][-1] == pytest.approx(0.5, rel=1e-6)
    # 直接相连也有流量（画布上的短接）
    assert p["tubes"]["t1"]["flow_lpm"][-1] == pytest.approx(1.0, rel=1e-6)


def test_inlet_concentration_is_upstream_node(payload):
    p, res = payload
    k = np.asarray(p["tubes"]["主管"]["inlet"]["瓶"])
    ref = res.node("合", "瓶")[:: int(round(0.002 / (res.t[1] - res.t[0])))]
    assert np.allclose(k, ref[: k.size], atol=1e-6)


def test_valve_switch_times_and_signals(payload):
    p, _ = payload
    v = p["valves"]["阀"]
    assert v["switch_ms"] == [pytest.approx(150.0)]     # 显示时间：滞后 100 + 开阀 50
    assert set(p["signals"]) == {"s1", "s2", "s3"}
    assert "s1" not in p["tubes"]
