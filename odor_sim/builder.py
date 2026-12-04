"""画布布局 → 装置，以及快速估算（M7）。

画布布局（前端发来的 JSON）：
  nodes：[{id, type, x, y, params}]，type 为 source / valve / valve3（三通阀）/ bottle / junction /
         dead_volume / outlet；
  tubes：[{id, from, fromPort, to, toPort, length_m, diameter_mm}]，端口为 in / out，三通阀另有
         nc（开阀后通）、no（开阀前通）。长度 0 的管子视为直接相连。

三通阀展开为：入口三通 + 常闭阀（nc 口）+ 常开阀（no 口）。

快速估算（不跑模型 D，毫秒级）：
- 平均到达时间 = 阀门延迟 + 沿途 Σ 体积 ÷ 该段流量（管子、死体积）。M2 已验证模型 D 的平均时延等于该值。
  关阀时已经充满气味的管段（如拓扑 1 的瓶后管）不计时延。
- 最早到达时间 = 阀门延迟 + Σ 管子 V/(2Q)：层流中心线流速是平均流速的 2 倍，纯对流时最早到达为 t_m/2；
  扩散会让实际的 10% 起始时间更晚。
- 浓度：瓶内饱和时的出口浓度（开阀初期上限）、瓶子长期吹扫后的稳态浓度。
"""

from __future__ import annotations

import copy
import json

from .device import Device, DeviceError, _initial_state, solve_flows

PORT_NODE_TYPES = {"source", "valve", "valve3", "bottle", "junction", "dead_volume", "outlet"}
# 控制与信号器材：只用于展示（画布、3D 动画），不参与气流计算
SIGNAL_TYPES = {"sensor", "mcu", "driver", "rpi", "eprime", "eeg"}
MIN_TUBE_LENGTH = 1e-4  # m，短于此视为直接相连


def _endpoint(nid: str, port: str, types: dict) -> str:
    """布局里的 (元件, 端口) → 装置里的元件 id。"""
    if types.get(nid) == "valve3":
        return {"nc": f"{nid}·开阀后通", "no": f"{nid}·开阀前通"}.get(port, nid)
    return nid


def apply_moves(layout: dict, moves: dict) -> dict:
    """返回新布局：把 moves = {器材 id: [x, y]}（画布像素）写进去，取整；不认识的 id 忽略；不改原布局。"""
    out = copy.deepcopy(layout)
    for n in out.get("nodes", []):
        if n["id"] in moves:
            x, y = moves[n["id"]]
            n["x"], n["y"] = int(round(float(x))), int(round(float(y)))
    return out


def flow_signature(layout: dict) -> str:
    """气流计算用到的全部内容（不含位置、不含信号器材和信号线）。

    签名不变 = 装置在物理上没变，之前的精确计算结果可以保留（例如在 3D 里只挪动了位置、管长没变）。
    """
    types = {n["id"]: n["type"] for n in layout.get("nodes", [])}
    nodes = sorted((n["id"], n["type"], json.dumps(n.get("params", {}), sort_keys=True, ensure_ascii=False))
                   for n in layout.get("nodes", []) if n["type"] not in SIGNAL_TYPES)
    tubes = sorted((tb["id"], tb["from"], tb.get("fromPort", "out"), tb["to"], tb.get("toPort", "in"),
                    round(float(tb.get("length_m", 0.0)), 6), float(tb.get("diameter_mm", 3.2)),
                    float(tb.get("delay_factor") or 1.0))
                   for tb in layout.get("tubes", [])
                   if not tb.get("signal") and types.get(tb["from"]) not in SIGNAL_TYPES
                   and types.get(tb["to"]) not in SIGNAL_TYPES)
    return json.dumps([nodes, tubes], ensure_ascii=False)


def layout_to_device(layout: dict) -> Device:
    dev = Device()
    dev.direct_links = {}
    types = {}
    for n in layout.get("nodes", []):
        nid, t, prm = n["id"], n["type"], dict(n.get("params", {}))
        if t in SIGNAL_TYPES:
            continue
        if t not in PORT_NODE_TYPES:
            raise DeviceError(f"未知器材类型：{t}")
        types[nid] = t
        pos = (n.get("x", 0), n.get("y", 0))
        if t == "valve3":
            dev.add(nid, "junction", pos)
            timing = {k: prm[k] for k in ("t_on_ms", "t_off_ms") if k in prm}   # 两个口同一个实物阀，同时动作
            dev.add(f"{nid}·开阀后通", "valve", pos, normally="closed", **timing)
            dev.add(f"{nid}·开阀前通", "valve", pos, normally="open", **timing)
            dev.connect(nid, f"{nid}·开阀后通")
            dev.connect(nid, f"{nid}·开阀前通")
        else:
            dev.add(nid, t, pos, **prm)
    for tb in layout.get("tubes", []):
        if tb.get("signal") or tb["from"] not in types or tb["to"] not in types:
            continue   # 信号线、或连到信号器材的线：不是气路
        a = _endpoint(tb["from"], tb.get("fromPort", "out"), types)
        b = _endpoint(tb["to"], tb.get("toPort", "in"), types)
        L = float(tb.get("length_m", 0.0))
        if L < MIN_TUBE_LENGTH:
            dev.connect(a, b)
            dev.direct_links[tb["id"]] = (a, b)   # 直接相连：没有管子元件，但画布上要显示流向
        else:
            extra = {"delay_factor": float(tb["delay_factor"])} if tb.get("delay_factor") not in (None, "", 1, 1.0) else {}
            dev.add(tb["id"], "tube", length_m=L, diameter_mm=float(tb.get("diameter_mm", 3.2)), **extra)
            dev.connect(a, tb["id"])
            dev.connect(tb["id"], b)
    return dev


def _tube_states(dev: Device, f, c_state: dict) -> dict:
    out = {}
    for k, n in dev.nodes.items():
        if n.type != "tube":
            continue
        q = f.node_flow[k]
        ups = [a for a, b in dev.edges if b == k]   # 画图方向的上游
        d = 0
        if q > 0:
            d = 1 if any((u, k) in f.edge_flow for u in ups) else -1
        V = n.params["length_m"] * 3.141592653589793 * (n.params["diameter_mm"] * 5e-4) ** 2
        out[k] = {"q_lpm": q * 60000, "dir": d, "odor": bool(q > 0 and c_state.get(k, 0.0) > 1e-3),
                  "t_m_ms": V / q * 1e3 if q > 0 else None}
    for lid, (a, b) in getattr(dev, "direct_links", {}).items():
        if (a, b) in f.edge_flow:
            q, d, up = f.edge_flow[(a, b)], 1, a
        elif (b, a) in f.edge_flow:
            q, d, up = f.edge_flow[(b, a)], -1, b
        else:
            q, d, up = 0.0, 0, a
        out[lid] = {"q_lpm": q * 60000, "dir": d, "odor": bool(q > 0 and c_state.get(up, 0.0) > 1e-3),
                    "t_m_ms": 0.0 if q > 0 else None}
    return out


def _path(f, src: str, dst: str) -> list | None:
    """沿流向从 src 到 dst 的路径（有分支时走流量最大的那条能到达 dst 的路）。"""
    out = {}
    for (a, b), q in f.edge_flow.items():
        out.setdefault(a, []).append((q, b))
    reach = {dst}
    changed = True
    while changed:
        changed = False
        for (a, b) in f.edge_flow:
            if b in reach and a not in reach:
                reach.add(a)
                changed = True
    if src not in reach:
        return None
    path, u = [src], src
    while u != dst:
        u = max((qb for qb in out.get(u, []) if qb[1] in reach), key=lambda qb: qb[0])[1]
        path.append(u)
    return path


AIR_NU = 1.5e-5            # 空气运动黏度 m²/s
RE_CHECKED = 500           # 雷诺数超过它、或内径 ≥ 4 mm：Wu 2024 实测比纯模型 D 慢约 2 倍（κ ≈ 2.0）


def validity_warnings(dev: Device, f) -> list[dict]:
    """适用范围提醒：对每根有气流的管子检查雷诺数、入口段、是否需要标定管路系数 κ。"""
    out = []
    for k, n in dev.nodes.items():
        q = f.node_flow.get(k, 0.0)
        if n.type != "tube" or q <= 0:
            continue
        d = n.params["diameter_mm"] * 1e-3
        L = n.params["length_m"]
        re = 4 * q / (3.141592653589793 * d * AIR_NU)
        le = 0.05 * re * d
        kap = float(n.params.get("delay_factor", 1.0))
        if re > 2000:
            out.append({"tube": k, "kind": "湍流", "text": f"Re = {re:.0f} > 2000，可能是湍流，模型 D（层流）不适用"})
        if le > L:
            out.append({"tube": k, "kind": "入口段", "text": f"入口段约 {le * 100:.0f} cm，比管长 {L * 100:.0f} cm 还长，速度剖面没有充分发展"})
        if kap == 1.0 and (re > RE_CHECKED or d >= 4e-3):
            out.append({"tube": k, "kind": "未标定", "text": f"Re = {re:.0f}、内径 {d * 1e3:.1f} mm：同类装置（Wu 2024）实测时延约为模型的 2 倍；"
                                                         "建议用 PID 实测标定管路系数 κ（参考值 2.0）"})
    return out


def quick_estimate(dev: Device, valve_delay: float = 0.0) -> dict:
    """快速估算；结构有问题时返回 {'error': 说明}。"""
    try:
        f_pre = solve_flows(dev, switched=False)
        f_post = solve_flows(dev, switched=True)
    except DeviceError as e:
        return {"error": str(e)}
    species = [k for k, n in dev.nodes.items() if n.type == "bottle"]
    pre_c = {sp: _initial_state(dev, f_pre, sp) for sp in species}
    post_ss = {sp: _initial_state(dev, f_post, sp) for sp in species}
    # 瓶内一直饱和时的稳态（开阀初期浓度上限）：把蒸发系数设得极大
    sat = dev.copy()
    for sp in species:
        sat.nodes[sp].params["k_evap"] = 1e12
    post_sat = {sp: _initial_state(sat, f_post, sp) for sp in species}

    def total(states, k):
        return sum(states[sp].get(k, 0.0) for sp in species)

    tubes = {
        "pre": _tube_states(dev, f_pre, {k: total(pre_c, k) for k in dev.nodes}),
        "post": _tube_states(dev, f_post, {k: total(post_sat, k) for k in dev.nodes}),
    }
    outlets = {}
    for k, n in dev.nodes.items():
        if n.type != "outlet":
            continue
        best = None
        for sp in species:
            path = _path(f_post, sp, k)
            if path is None:
                continue
            mean = earliest = valve_delay
            for u in path[1:]:
                nu, q = dev.nodes[u], f_post.node_flow[u]
                prefilled = f_pre.node_flow[u] <= 0 and pre_c[sp].get(u, 0.0) > 0.5 * dev.nodes[sp].params["c_init"]
                if nu.type == "tube" and not prefilled:
                    V = nu.params["length_m"] * 3.141592653589793 * (nu.params["diameter_mm"] * 5e-4) ** 2
                    kap = float(nu.params.get("delay_factor", 1.0))   # 管路系数 κ
                    mean += kap * V / q
                    earliest += kap * V / q / 2
                elif nu.type == "dead_volume":
                    mean += nu.params["volume_ml"] * 1e-6 / q
            if best is None or mean < best[0]:
                best = (mean, earliest, sp)
        outlets[k] = {
            "kind": n.params["kind"],
            "q_lpm": f_post.node_flow[k] * 60000,
            "reached": best is not None,
            "mean_s": best[0] if best else None,
            "earliest_s": best[1] if best else None,
            "c_initial": total(post_sat, k),
            "c_steady": total(post_ss, k),
        }
    warnings = validity_warnings(dev, f_post)
    return {"error": None, "tubes": tubes, "outlets": outlets, "warnings": warnings}
