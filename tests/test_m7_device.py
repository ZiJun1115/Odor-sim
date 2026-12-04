"""M7 测试：自定义装置（元件 + 连线）的流量分配与浓度传播。

核心检验：用自定义装置重新搭出原来的拓扑 1 / 拓扑 2，结果必须与 M2 的 simulate_delivery 一致。
"""

import math

import numpy as np
import pytest

from odor_sim.components import simulate_delivery
from odor_sim.device import (
    Device,
    DeviceError,
    example_device,
    simulate_device,
    solve_flows,
    tube_resistance,
)
from odor_sim.simulate import TrialSetup
from odor_sim.transport import lpm_to_m3s


@pytest.fixture(scope="module")
def base():
    # 支路流量瞬间建立（自定义装置暂不模拟流量爬升），开阀时长足够长
    return TrialSetup.from_default_config().delivery.replace(tau_flow=1e-5, open_duration=10.0)


def test_tube_resistance_hagen_poiseuille():
    # ΔP = 128 μ L Q / (π d⁴)
    r = tube_resistance(1.0, 3.2e-3)
    assert r == pytest.approx(128 * 1.8e-5 * 1.0 / (math.pi * 3.2e-3**4), rel=1e-9)


def test_parallel_tubes_split_inverse_to_resistance():
    d = Device()
    d.add("src", "source", flow_lpm=2.0)
    d.add("j", "junction")
    d.add("a", "tube", length_m=1.0, diameter_mm=2.0)
    d.add("b", "tube", length_m=3.0, diameter_mm=2.0)
    d.add("out1", "outlet")
    d.add("out2", "outlet")
    for e in [("src", "j"), ("j", "a"), ("j", "b"), ("a", "out1"), ("b", "out2")]:
        d.connect(*e)
    f = solve_flows(d, switched=False)
    qa, qb = f.node_flow["a"], f.node_flow["b"]
    assert qa + qb == pytest.approx(lpm_to_m3s(2.0), rel=1e-6)
    assert qa / qb == pytest.approx(3.0, rel=0.01)   # 管阻比 1:3 → 流量比 3:1


def test_flow_conservation_at_junction():
    d = example_device(TrialSetup.from_default_config().delivery, topology=1)
    for switched in (False, True):
        f = solve_flows(d, switched=switched)
        for nid, node in d.nodes.items():
            if node.type in ("source", "outlet"):
                continue
            q_in = sum(q for (a, b), q in f.edge_flow.items() if b == nid)
            q_out = sum(q for (a, b), q in f.edge_flow.items() if a == nid)
            assert q_in == pytest.approx(q_out, abs=1e-12)


def test_blocked_source_raises():
    d = Device()
    d.add("src", "source", flow_lpm=1.0)
    d.add("v", "valve", normally="closed")
    d.add("out", "outlet")
    d.connect("src", "v")
    d.connect("v", "out")
    with pytest.raises(DeviceError):
        solve_flows(d, switched=False)   # 阀关着，气源无处可去


def test_no_outlet_raises():
    d = Device()
    d.add("src", "source", flow_lpm=1.0)
    d.add("t", "tube", length_m=0.5, diameter_mm=2.0)
    d.connect("src", "t")
    with pytest.raises(DeviceError):
        solve_flows(d, switched=True)


@pytest.mark.parametrize("topology", [1, 2])
def test_reproduces_m2_delivery(base, topology):
    p = base.replace(topology=topology)
    ref = simulate_delivery(p, t_end=0.6)
    dev = example_device(p, topology=topology)
    res = simulate_device(dev, t_end=0.6, valve_delay=p.valve_delay, D_m=p.D_m, numerics=p.numerics)
    c = res.outlet("nose")
    np.testing.assert_allclose(res.t, ref.t)
    assert np.max(np.abs(c - ref.c_out)) < 0.01 * ref.c_out.max()


def test_two_bottles_plateau_dilution():
    """两个气味瓶各一条支路汇合：每种气味的出口平台 = 瓶内稳态浓度 × 支路流量占比。"""
    d = Device()
    d.add("s1", "source", flow_lpm=1.0)
    d.add("s2", "source", flow_lpm=2.0)
    d.add("b1", "bottle", head_ml=20.0, k_evap=0.0)
    d.add("b2", "bottle", head_ml=20.0, k_evap=0.0)
    d.add("m", "junction")
    d.add("t", "tube", length_m=0.3, diameter_mm=3.2)
    d.add("nose", "outlet")
    for e in [("s1", "b1"), ("s2", "b2"), ("b1", "m"), ("b2", "m"), ("m", "t"), ("t", "nose")]:
        d.connect(*e)
    res = simulate_device(d, t_end=0.3, valve_delay=0.0, D_m=7e-6)
    # 没有阀：瓶子一直被吹扫，k_evap = 0 时稳态为 0
    assert res.outlet("nose", "b1").max() < 1e-9
    # 有蒸发：稳态 C = k/(k + q/V)
    d.nodes["b1"].params["k_evap"] = 50.0
    d.nodes["b2"].params["k_evap"] = 50.0
    res = simulate_device(d, t_end=0.3, valve_delay=0.0, D_m=7e-6)
    for b, q in (("b1", 1.0), ("b2", 2.0)):
        qs = lpm_to_m3s(q)
        c_ss = 50.0 / (50.0 + qs / 20e-6)
        assert res.outlet("nose", b)[-1] == pytest.approx(c_ss * q / 3.0, rel=1e-3)


def test_device_json_roundtrip():
    d = example_device(TrialSetup.from_default_config().delivery, topology=2)
    d2 = Device.from_dict(d.to_dict())
    assert d2.to_dict() == d.to_dict()
