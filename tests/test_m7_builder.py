"""M7 测试：画布布局（器材 + 管子连线）→ 装置，以及快速估算。"""

import numpy as np
import pytest

from odor_sim.builder import layout_to_device, quick_estimate
from odor_sim.components import simulate_delivery
from odor_sim.device import simulate_device
from odor_sim.simulate import TrialSetup
from odor_sim.transport import lpm_to_m3s, TubeSegment


def node(id_, type_, **params):
    return {"id": id_, "type": type_, "x": 0, "y": 0, "params": params}


def tube(id_, a, b, L, d=3.2, ap="out", bp="in"):
    return {"id": id_, "from": a, "fromPort": ap, "to": b, "toPort": bp, "length_m": L, "diameter_mm": d}


def topo1_layout(p):
    """拓扑 1：三通阀在瓶前（开阀后通 → 气味瓶，开阀前通 → 旁路）。"""
    return {
        "nodes": [
            node("MFC1", "source", flow_lpm=p.q_odor * 60000),
            node("MFC2", "source", flow_lpm=p.q_const * 60000),
            node("V", "valve3"),
            node("瓶", "bottle", head_ml=p.v_head * 1e6, k_evap=p.k_evap, c_init=p.c_bottle_init),
            node("合", "junction"),
            node("接头", "dead_volume", volume_ml=p.v_dead * 1e6),
            node("鼻", "outlet", kind="nose"),
        ],
        "tubes": [
            tube("t0", "MFC1", "V", 0.0),
            tube("t1", "V", "瓶", 0.0, ap="nc"),
            tube("pre", "瓶", "合", p.pre_length, p.pre_diameter * 1e3),
            tube("bypass", "V", "合", 0.0, ap="no"),
            tube("t2", "MFC2", "合", 0.0),
            tube("t3", "合", "接头", 0.0),
            tube("down", "接头", "鼻", p.down_length, p.down_diameter * 1e3),
        ],
    }


@pytest.fixture(scope="module")
def p():
    return TrialSetup.from_default_config().delivery.replace(tau_flow=1e-5, open_duration=10.0, topology=1)


def test_zero_length_tube_is_direct_connection(p):
    dev = layout_to_device(topo1_layout(p))
    assert "t0" not in dev.nodes and "pre" in dev.nodes
    assert dev.nodes["pre"].params["length_m"] == pytest.approx(p.pre_length)


def test_three_way_valve_ports(p):
    dev = layout_to_device(topo1_layout(p))
    kinds = {k: n.params.get("normally") for k, n in dev.nodes.items() if n.type == "valve"}
    assert sorted(kinds.values()) == ["closed", "open"]
    # 开阀后通（nc）口连到气味瓶，开阀前通（no）口连到汇合点
    nc = [k for k, v in kinds.items() if v == "closed"][0]
    no = [k for k, v in kinds.items() if v == "open"][0]
    assert (nc, "瓶") in dev.edges and (no, "合") in dev.edges


def test_layout_reproduces_m2(p):
    ref = simulate_delivery(p, t_end=0.6)
    dev = layout_to_device(topo1_layout(p))
    res = simulate_device(dev, t_end=0.6, valve_delay=p.valve_delay, D_m=p.D_m, numerics=p.numerics)
    assert np.max(np.abs(res.node("鼻") - ref.c_out)) < 0.01 * ref.c_out.max()


def test_quick_estimate_mean_delay_is_sum_v_over_q(p):
    """拓扑 1：瓶后管关阀时已充满气味，不计时延；平均到达 = 阀门延迟 + 死体积/Q + 主管路 V/Q。"""
    dev = layout_to_device(topo1_layout(p))
    est = quick_estimate(dev, valve_delay=p.valve_delay)
    nose = est["outlets"]["鼻"]
    v_down = TubeSegment(p.down_length, p.down_diameter, p.q_total).volume
    expect = p.valve_delay + (p.v_dead + v_down) / p.q_total
    assert nose["mean_s"] == pytest.approx(expect, rel=1e-6)
    assert nose["earliest_s"] == pytest.approx(p.valve_delay + v_down / p.q_total / 2, rel=1e-6)
    # 瓶内饱和时的初始浓度 = 气味支路流量占比
    assert nose["c_initial"] == pytest.approx(p.q_odor / p.q_total, rel=1e-3)


def test_quick_estimate_follows_tube_length(p):
    lay = topo1_layout(p)
    for t in lay["tubes"]:
        if t["id"] == "down":
            t["length_m"] *= 2
    dev = layout_to_device(lay)
    est = quick_estimate(dev, valve_delay=0.0)
    v_down = TubeSegment(2 * p.down_length, p.down_diameter, p.q_total).volume
    assert est["outlets"]["鼻"]["mean_s"] == pytest.approx((p.v_dead + v_down) / p.q_total, rel=1e-6)


def test_quick_estimate_tube_flows_and_direction(p):
    dev = layout_to_device(topo1_layout(p))
    est = quick_estimate(dev, valve_delay=0.0)
    post, pre = est["tubes"]["post"], est["tubes"]["pre"]
    assert post["pre"]["q_lpm"] == pytest.approx(p.q_odor * 60000, rel=1e-6)
    assert post["pre"]["dir"] == 1 and post["pre"]["odor"]
    assert pre["pre"]["dir"] == 0                       # 开阀前瓶后管没有气流
    assert pre["down"]["q_lpm"] == pytest.approx(p.q_total * 60000, rel=1e-6)
    assert not pre["down"]["odor"]


def test_reversed_drawing_direction(p):
    """管子从下游画到上游时，流向为 −1，计算结果不变。"""
    lay = topo1_layout(p)
    for t in lay["tubes"]:
        if t["id"] == "down":
            t.update({"from": "鼻", "fromPort": "in", "to": "接头", "toPort": "out"})
    est = quick_estimate(layout_to_device(lay), valve_delay=0.0)
    assert est["tubes"]["post"]["down"]["dir"] == -1
    assert est["tubes"]["post"]["down"]["q_lpm"] == pytest.approx(p.q_total * 60000, rel=1e-6)


def test_estimate_reports_structure_error():
    lay = {"nodes": [node("MFC", "source", flow_lpm=1.0), node("V", "valve", normally="closed"),
                     node("鼻", "outlet", kind="nose")],
           "tubes": [tube("a", "MFC", "V", 0.1), tube("b", "V", "鼻", 0.1)]}
    est = quick_estimate(layout_to_device(lay), valve_delay=0.0)
    assert est["error"]


def test_direct_links_report_flow(p):
    """长度 0 的直接相连也要给出流量和方向（画布显示流向用）。"""
    est = quick_estimate(layout_to_device(topo1_layout(p)), valve_delay=0.0)
    assert est["tubes"]["pre"]["bypass"]["dir"] == 1 and est["tubes"]["post"]["bypass"]["dir"] == 0
    assert est["tubes"]["post"]["t1"]["q_lpm"] == pytest.approx(p.q_odor * 60000, rel=1e-6)
