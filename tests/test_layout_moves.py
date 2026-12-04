"""3D 里拖动器材：只改位置时判断"气流计算用到的东西"有没有变，决定精确结果能不能保留。"""

import copy

from odor_sim.builder import apply_moves, flow_signature


def node(id_, type_, x=0, y=0, **params):
    return {"id": id_, "type": type_, "x": x, "y": y, "params": params}


def layout():
    return {"nodes": [node("气源", "source", 0, 0, flow_lpm=1.0), node("鼻", "outlet", 200, 0, kind="nose"),
                      node("传感器", "sensor", 300, 100)],
            "tubes": [{"id": "管1", "from": "气源", "fromPort": "out", "to": "鼻", "toPort": "in",
                       "length_m": 1.0, "diameter_mm": 3.2, "fixed": False},
                      {"id": "信号线1", "from": "鼻", "fromPort": "sig", "to": "传感器", "toPort": "sig",
                       "signal": True, "length_m": 0}]}


def test_only_positions_changed_keeps_signature():
    a = layout()
    b = apply_moves(a, {"气源": [50, 80], "传感器": [10, 10]})
    assert flow_signature(a) == flow_signature(b)


def test_tube_length_change_changes_signature():
    a = layout()
    b = copy.deepcopy(a)
    b["tubes"][0]["length_m"] = 1.2          # 拖动后画布重新算出的管长不同
    assert flow_signature(a) != flow_signature(b)


def test_param_or_diameter_change_changes_signature():
    a = layout()
    b = copy.deepcopy(a)
    b["nodes"][0]["params"]["flow_lpm"] = 2.0
    c = copy.deepcopy(a)
    c["tubes"][0]["diameter_mm"] = 1.6
    assert len({flow_signature(a), flow_signature(b), flow_signature(c)}) == 3


def test_signal_items_not_in_signature():
    a = layout()
    b = copy.deepcopy(a)
    b["nodes"].append(node("单片机", "mcu", 5, 5))
    b["tubes"].append({"id": "信号线2", "from": "传感器", "fromPort": "sig", "to": "单片机", "toPort": "sig",
                       "signal": True, "length_m": 0})
    assert flow_signature(a) == flow_signature(b)


def test_apply_moves_rounds_ignores_unknown_and_copies():
    a = layout()
    b = apply_moves(a, {"气源": [50.4, 79.6], "不存在": [1, 1]})
    assert (b["nodes"][0]["x"], b["nodes"][0]["y"]) == (50, 80)
    assert (a["nodes"][0]["x"], a["nodes"][0]["y"]) == (0, 0)      # 原布局不被修改
    assert [n["id"] for n in b["nodes"]] == [n["id"] for n in a["nodes"]]
