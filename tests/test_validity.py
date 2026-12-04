"""适用范围提醒：快速估算对每根管子检查流动状态，超出模型 D 已验证范围时给出提示。"""

from odor_sim.builder import layout_to_device, quick_estimate


def layout(d_mm, flow_lpm, L=0.5, kappa=None):
    tb = {"id": "T", "from": "S", "to": "N", "length_m": L, "diameter_mm": d_mm}
    if kappa is not None:
        tb["delay_factor"] = kappa
    return {"nodes": [{"id": "S", "type": "source", "x": 0, "y": 0, "params": {"flow_lpm": flow_lpm}},
                      {"id": "N", "type": "outlet", "x": 0, "y": 0, "params": {"kind": "nose"}}],
            "tubes": [tb]}


def warn(lay):
    return quick_estimate(layout_to_device(lay))["warnings"]


def test_thin_tube_low_flow_no_warning():
    assert warn(layout(1.6, 0.5)) == []          # Re ≈ 440，入口段 3.5 cm ≪ 50 cm


def test_wide_tube_high_flow_warns_uncalibrated():
    w = warn(layout(4.5, 3.0, L=0.1))            # Wu 的装置：每管 50 mL/s，Re ≈ 940
    assert any(x["tube"] == "T" and x["kind"] == "未标定" for x in w)
    assert any(x["kind"] == "入口段" for x in w)


def test_calibrated_tube_no_uncalibrated_warning():
    w = warn(layout(4.5, 3.0, L=0.1, kappa=2.0))
    assert not any(x["kind"] == "未标定" for x in w)


def test_turbulent_warning():
    w = warn(layout(3.2, 10.0))                  # Re ≈ 4400
    assert any(x["kind"] == "湍流" for x in w)
