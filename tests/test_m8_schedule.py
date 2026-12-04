"""M8 测试：阀门时间表（每个阀门单独的开/关时刻）、一次实验中流量多次切换、吸气触发时序精度。

对应用户需求：做出 Wu et al. 2024（Nat Hum Behav）那类"一次吸气内两种气味先后送达、相隔 60 ms"的实验。
"""

import numpy as np
import pytest

from odor_sim.builder import layout_to_device
from odor_sim.device import DeviceError, example_device, simulate_device
from odor_sim.schedule import precision_mc, simulate_schedule
from odor_sim.simulate import TrialSetup
from odor_sim.transport import arrival_time


def node(id_, type_, **params):
    return {"id": id_, "type": type_, "x": 0, "y": 0, "params": params}


def tube(id_, a, b, L, d=1.6, ap="out", bp="in"):
    return {"id": id_, "from": a, "fromPort": ap, "to": b, "toPort": bp, "length_m": L, "diameter_mm": d}


def two_odor_layout(t_on_b=60.0, t_off=(0.0, 0.0), k_evap=1e6):
    """两条对称的气味通道 + 恒定载气，汇合到鼻导管。
    每条通道一个三通阀：开阀后通 → 气味瓶 → 瓶后管；开阀前通 → 空白旁路（同长度）回到汇合点，
    所以阀门切换时鼻子处总流量不变。k_evap 很大 = 理想气味源（瓶内始终饱和，浓度有稳定平台）。"""
    nodes = [node("载气", "source", flow_lpm=1.0), node("合", "junction"), node("鼻", "outlet", kind="nose")]
    tubes = [tube("载气管", "载气", "合", 0.0), tube("主管", "合", "鼻", 0.5)]
    for ch, t_on, toff in (("A", 0.0, t_off[0]), ("B", t_on_b, t_off[1])):
        vp = {"t_on_ms": t_on, "t_off_ms": toff}
        nodes += [node(f"MFC{ch}", "source", flow_lpm=0.5), node(f"阀{ch}", "valve3", **vp),
                  node(f"瓶{ch}", "bottle", head_ml=10.0, k_evap=k_evap, c_init=1.0)]
        tubes += [tube(f"进{ch}", f"MFC{ch}", f"阀{ch}", 0.0), tube(f"瓶管{ch}", f"阀{ch}", f"瓶{ch}", 0.0, ap="nc"),
                  tube(f"旁{ch}", f"阀{ch}", "合", 0.3, ap="no"), tube(f"后{ch}", f"瓶{ch}", "合", 0.3)]
    return {"nodes": nodes, "tubes": tubes}


@pytest.fixture(scope="module")
def p():
    return TrialSetup.from_default_config().delivery.replace(tau_flow=1e-5, open_duration=10.0, topology=1)


def test_single_switch_matches_simulate_device(p):
    """所有阀只在 t = 阀门延迟 时切换一次：与 M7 的 simulate_device 一致。"""
    dev = example_device(p, topology=1)
    ref = simulate_device(dev, t_end=0.6, valve_delay=p.valve_delay, D_m=p.D_m, numerics=p.numerics)
    res = simulate_schedule(dev, t_end=0.6, valve_delay=p.valve_delay, D_m=p.D_m, numerics=p.numerics)
    assert np.max(np.abs(res.node("nose") - ref.node("nose"))) < 1e-3 * ref.node("nose").max()


def test_soa_preserved_by_symmetric_channels():
    """对称的两条通道：B 阀晚开 60 ms → 鼻子处 B 的 t50 比 A 晚 60 ms。"""
    dev = layout_to_device(two_odor_layout(t_on_b=60.0))
    res = simulate_schedule(dev, t_end=0.8, valve_delay=0.0, D_m=7e-6)
    a, b = res.node("鼻", "瓶A"), res.node("鼻", "瓶B")
    # 各自相对自己的最终平台归一化（两种气味的通道相同，平台相同）
    t50a = arrival_time(res.t, a / a[-1], 0.5)
    t50b = arrival_time(res.t, b / b[-1], 0.5)
    assert t50b - t50a == pytest.approx(0.060, abs=1e-3)


def test_mass_conservation_with_changing_flow():
    """管子流量在实验中途改变（1 → 1.5 L/min），气味脉冲开 150 ms 后关，最后管子被冲干净：
    从管子流出的气味总量 = 流入的气味总量（检验"按已流过体积计时"的方法在变流量下守恒）。"""
    lay = {"nodes": [node("S", "source", flow_lpm=1.0), node("V", "valve3", t_on_ms=0.0, t_off_ms=150.0),
                     node("瓶", "bottle", head_ml=10.0, k_evap=0.0, c_init=1.0), node("J", "junction"),
                     node("S2", "source", flow_lpm=0.5), node("V2", "valve3", t_on_ms=100.0, t_off_ms=0.0),
                     node("排", "outlet", kind="exhaust"), node("鼻", "outlet", kind="nose")],
           "tubes": [tube("a", "S", "V", 0.0), tube("b", "V", "瓶", 0.0, ap="nc"), tube("c", "瓶", "J", 0.0),
                     tube("d", "V", "J", 0.0, ap="no"), tube("e", "S2", "V2", 0.0),
                     tube("f", "V2", "J", 0.0, ap="nc"), tube("g", "V2", "排", 0.0, ap="no"),
                     tube("T", "J", "鼻", 1.0, d=3.2)]}
    dev = layout_to_device(lay)
    res = simulate_schedule(dev, t_end=2.0, valve_delay=0.0, D_m=7e-6)
    dt = res.t[1] - res.t[0]
    assert res.q["T"][0] * 60000 == pytest.approx(1.0) and res.q["T"][-1] * 60000 == pytest.approx(1.5)
    m_in = np.sum(res.q["T"] * res.node("J", "瓶")) * dt
    m_out = np.sum(res.q["T"] * res.node("T", "瓶")) * dt
    assert m_out == pytest.approx(m_in, rel=0.01)
    assert res.node("鼻", "瓶")[-1] < 0.01 * res.node("鼻", "瓶").max()   # 脉冲结束后被冲干净


def test_flows_conserved_in_every_segment():
    dev = layout_to_device(two_odor_layout(t_on_b=60.0, t_off=(200.0, 260.0)))
    res = simulate_schedule(dev, t_end=0.5, valve_delay=0.0, D_m=7e-6)
    assert len(res.segments) == 4   # 0（A 在 0 时刻打开，不另起一段）、B 开、A 关、B 关
    for f in res.segments:
        for nid, n in dev.nodes.items():
            if n.type in ("source", "outlet"):
                continue
            qi = sum(q for (a, b), q in f.edge_flow.items() if b == nid)
            qo = sum(q for (a, b), q in f.edge_flow.items() if a == nid)
            assert qi == pytest.approx(qo, abs=1e-12)


def test_nose_flow_constant_with_exhaust_design():
    """三通阀把气流在气味瓶和空白旁路之间切换：鼻子处总流量始终不变（避免吸气中流量跳变）。"""
    dev = layout_to_device(two_odor_layout(t_on_b=60.0, t_off=(200.0, 260.0)))
    res = simulate_schedule(dev, t_end=0.5, valve_delay=0.0, D_m=7e-6)
    assert np.ptp(res.q["鼻"]) < 1e-9


def test_flow_reversal_rejected():
    """实验中某段管子的流向反转：暂不支持，应报错而不是给出错误结果。"""
    lay = {"nodes": [node("S1", "source", flow_lpm=1.0), node("S2", "source", flow_lpm=1.0),
                     node("V1", "valve", normally="open", t_on_ms=50.0, t_off_ms=0.0),
                     node("V2", "valve", normally="closed", t_on_ms=50.0, t_off_ms=0.0),
                     node("J1", "junction"), node("J2", "junction"),
                     node("O1", "outlet", kind="exhaust"), node("O2", "outlet", kind="exhaust")],
           "tubes": [tube("a", "S1", "J1", 0.0), tube("x", "J1", "J2", 0.5), tube("b", "S2", "J2", 0.0),
                     tube("c", "J1", "V1", 0.0), tube("d", "V1", "O1", 0.0),
                     tube("e", "J2", "V2", 0.0), tube("f", "V2", "O2", 0.0)]}
    with pytest.raises(DeviceError):
        simulate_schedule(layout_to_device(lay), t_end=0.2, valve_delay=0.0, D_m=7e-6)


def test_precision_mc_zero_jitter():
    dev = layout_to_device(two_odor_layout(t_on_b=60.0))
    mc = precision_mc(dev, n=20, valve_sigma=0.0, valve_delay=0.003, D_m=7e-6, t_end=0.6,
                      species=("瓶A", "瓶B"), breath_noise=0.0, seed=1)
    assert mc["soa_ms"].std() < 0.5
    assert mc["soa_ms"].mean() == pytest.approx(60.0, abs=1.5)


def test_precision_mc_valve_jitter():
    """两个阀各自独立抖动 σ：送达间隔（SOA）的标准差 ≈ √2·σ。"""
    dev = layout_to_device(two_odor_layout(t_on_b=60.0))
    mc = precision_mc(dev, n=150, valve_sigma=0.005, valve_delay=0.003, D_m=7e-6, t_end=0.6,
                      species=("瓶A", "瓶B"), breath_noise=0.0, seed=2)
    assert mc["soa_ms"].std() == pytest.approx(5.0 * np.sqrt(2), rel=0.25)
