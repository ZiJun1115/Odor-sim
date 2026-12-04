"""自定义装置（M7）：用"元件 + 连线"自由搭建气路，计算各段流量和各节点的气味浓度。

元件类型（参数用配置单位：L/min、m、mm、mL、1/s）：
- source     气源（流量控制器，定流量 flow_lpm，输出干净空气）
- valve      阀门（normally = "closed" 常闭：开阀命令后打开；"open" 常开：开阀命令后关闭）。
             一个三通阀 = 一个常闭阀 + 一个常开阀。
- bottle     气味瓶顶空（head_ml、k_evap、c_init），每个瓶子是一种气味
- tube       管子（length_m、diameter_mm），传输用主模型 D
- dead_volume 接头死体积（volume_ml），一阶惯性
- junction   三通/汇合点（流量加权混合）
- outlet     出口（kind = "nose" 鼻导管 / "exhaust" 排空），压力 = 0（大气）

计算步骤：
1. 流量：开阀前、开阀后各解一次管网。管子按泊肃叶定律 R = 128μL/(πd⁴)，其他元件阻力很小；
   流量控制器注入定流量，出口压力为 0，像电路一样解各节点压力，得到各连线流量和方向。
   所以并联支路会按管阻自动分流。
2. 开阀前的浓度：按开阀前流量求稳态。没有气流的元件（静置）：气味瓶为饱和 c_init，
   其他元件继承上游连线的浓度（如拓扑 1 瓶后管充满气味），关着的阀不传递气味。
3. 开阀后（t ≥ 阀门延迟）：按开阀后的流量方向逐个元件计算。每种气味（每个瓶子）单独算，
   因为整个系统对浓度是线性的。

浓度以"饱和顶空浓度 = 1"归一化；t = 0 为开阀命令。
简化（目前版本）：所有阀同时动作（同一延迟）；流量瞬间切换（不模拟支路流量爬升 τ_flow）；
阀门开启期间流量不变（单次阶跃，不模拟关阀）。
"""

from __future__ import annotations

import copy
import math
from dataclasses import dataclass, field

import numpy as np

from .components import convolve_step, first_order_lag
from .transport import (
    AIR_VISCOSITY,
    DELIVERY_NUMERICS,
    TubeSegment,
    lpm_to_m3s,
    reynolds_number,
    segment_step_response,
    stretch_step,
)

# 每种元件的默认参数（配置单位）与中文名
DEFAULTS = {
    "source": {"flow_lpm": 1.0},
    "valve": {"normally": "closed"},
    "bottle": {"head_ml": 20.0, "k_evap": 5.0, "c_init": 1.0},
    "tube": {"length_m": 0.5, "diameter_mm": 3.2},
    "dead_volume": {"volume_ml": 0.5},
    "junction": {},
    "outlet": {"kind": "nose"},
}
TYPE_NAMES = {
    "source": "气源", "valve": "阀门", "bottle": "气味瓶", "tube": "管子",
    "dead_volume": "死体积", "junction": "三通", "outlet": "出口",
}
R_SMALL = 1e3  # Pa·s/m³，非管子元件的阻力（远小于管子，约为其 1e-4）


class DeviceError(ValueError):
    """装置结构有问题（无出口、气源被堵死等）。"""


@dataclass
class Node:
    type: str
    params: dict
    pos: tuple = (0.0, 0.0)


@dataclass
class Device:
    nodes: dict = field(default_factory=dict)
    edges: list = field(default_factory=list)   # (上游 id, 下游 id)，画图方向

    def add(self, nid: str, type_: str, pos=(0.0, 0.0), **params) -> "Device":
        if type_ not in DEFAULTS:
            raise DeviceError(f"未知元件类型：{type_}")
        self.nodes[nid] = Node(type_, {**DEFAULTS[type_], **params}, tuple(pos))
        return self

    def connect(self, a: str, b: str) -> "Device":
        if a == b or (a, b) in self.edges or (b, a) in self.edges:
            return self
        self.edges.append((a, b))
        return self

    def remove(self, nid: str) -> None:
        self.nodes.pop(nid, None)
        self.edges = [e for e in self.edges if nid not in e]

    def to_dict(self) -> dict:
        return {
            "nodes": {k: {"type": n.type, "params": dict(n.params), "pos": list(n.pos)}
                      for k, n in self.nodes.items()},
            "edges": [list(e) for e in self.edges],
        }

    @classmethod
    def from_dict(cls, d: dict) -> "Device":
        dev = cls()
        for k, n in d["nodes"].items():
            dev.add(k, n["type"], tuple(n.get("pos", (0, 0))), **n.get("params", {}))
        for a, b in d["edges"]:
            dev.connect(a, b)
        return dev

    def copy(self) -> "Device":
        return copy.deepcopy(self)


# ---------------------------------------------------------------------------
# 流量
# ---------------------------------------------------------------------------

def tube_resistance(length: float, diameter: float) -> float:
    """泊肃叶定律：ΔP = R·Q，R = 128 μ L / (π d⁴)，单位 Pa·s/m³。"""
    return 128.0 * AIR_VISCOSITY * length / (math.pi * diameter**4)


def _node_resistance(n: Node) -> float:
    if n.type == "tube":
        return tube_resistance(n.params["length_m"], n.params["diameter_mm"] * 1e-3)
    return R_SMALL


def valve_is_open(n: Node, switched: bool) -> bool:
    normally_open = n.params.get("normally", "closed") == "open"
    return normally_open != switched


@dataclass
class Flows:
    edge_flow: dict     # (from, to) → 流量 m³/s（按实际流向，>0）
    node_flow: dict     # 元件 id → 通过该元件的流量 m³/s
    pressure: dict      # 元件 id → 压力 Pa（相对大气）


def solve_flows(dev: Device, switched: bool = False, open_map: dict | None = None) -> Flows:
    """解管网：switched=False 为开阀命令前，True 为开阀后。
    open_map（阀门 id → 是否打开）给出时覆盖 switched，用于阀门时间表（M8）。"""
    def is_open(k, n):
        if open_map is not None and k in open_map:
            return open_map[k]
        return valve_is_open(n, switched)

    open_ids = [k for k, n in dev.nodes.items() if not (n.type == "valve" and not is_open(k, n))]
    open_set = set(open_ids)
    adj = {k: set() for k in open_ids}
    for a, b in dev.edges:
        if a in open_set and b in open_set:
            adj[a].add(b)
            adj[b].add(a)
    if not any(n.type == "outlet" for n in dev.nodes.values()):
        raise DeviceError("装置没有出口")

    # 连通分量：有气源的分量必须有出口
    comp = {}
    for k in open_ids:
        if k in comp:
            continue
        stack, members = [k], []
        comp[k] = k
        while stack:
            u = stack.pop()
            members.append(u)
            for v in adj[u]:
                if v not in comp:
                    comp[v] = k
                    stack.append(v)
        types = {dev.nodes[m].type for m in members}
        if "source" in types and "outlet" not in types:
            srcs = [m for m in members if dev.nodes[m].type == "source"]
            raise DeviceError(f"气源 {', '.join(srcs)} 的气流无处可去（被阀门堵住或没有连到出口）")
    for k, n in dev.nodes.items():
        if n.type == "source" and k not in open_set:
            raise DeviceError(f"气源 {k} 状态异常")

    # 只解包含出口的分量；出口压力 = 0
    with_outlet = {comp[k] for k in open_ids if dev.nodes[k].type == "outlet"}
    unknown = [k for k in open_ids if comp[k] in with_outlet and dev.nodes[k].type != "outlet"]
    idx = {k: i for i, k in enumerate(unknown)}
    G = np.zeros((len(unknown), len(unknown)))
    rhs = np.zeros(len(unknown))
    cond = {}
    for a, b in dev.edges:
        if a in open_set and b in open_set and comp[a] in with_outlet:
            g = 1.0 / (0.5 * (_node_resistance(dev.nodes[a]) + _node_resistance(dev.nodes[b])))
            cond[(a, b)] = g
            for u, v in ((a, b), (b, a)):
                if u in idx:
                    G[idx[u], idx[u]] += g
                    if v in idx:
                        G[idx[u], idx[v]] -= g
    for k in unknown:
        if dev.nodes[k].type == "source":
            rhs[idx[k]] = lpm_to_m3s(dev.nodes[k].params["flow_lpm"])
    P = np.linalg.solve(G, rhs) if unknown else np.zeros(0)
    pressure = {k: 0.0 for k in dev.nodes}
    for k, i in idx.items():
        pressure[k] = float(P[i])

    q_total = sum(lpm_to_m3s(n.params["flow_lpm"]) for n in dev.nodes.values() if n.type == "source")
    eps = 1e-9 * max(q_total, 1e-12)
    edge_flow = {}
    for (a, b), g in cond.items():
        q = g * (pressure[a] - pressure[b])
        if q > eps:
            edge_flow[(a, b)] = q
        elif q < -eps:
            edge_flow[(b, a)] = -q
    node_flow = {k: 0.0 for k in dev.nodes}
    for (a, b), q in edge_flow.items():
        node_flow[b] += q
    for k, n in dev.nodes.items():
        if n.type == "source":
            node_flow[k] = sum(q for (a, _), q in edge_flow.items() if a == k)
    return Flows(edge_flow, node_flow, pressure)


def _flow_order(dev: Device, f: Flows) -> list:
    """按流向的拓扑顺序（势流不会成环）。"""
    indeg = {k: 0 for k in dev.nodes}
    out = {k: [] for k in dev.nodes}
    for a, b in f.edge_flow:
        indeg[b] += 1
        out[a].append(b)
    order, stack = [], [k for k in dev.nodes if indeg[k] == 0]
    while stack:
        u = stack.pop()
        order.append(u)
        for v in out[u]:
            indeg[v] -= 1
            if indeg[v] == 0:
                stack.append(v)
    return order


# ---------------------------------------------------------------------------
# 浓度
# ---------------------------------------------------------------------------

@dataclass
class DeviceResult:
    t: np.ndarray
    conc: dict            # 元件 id → {气味瓶 id → 该元件出口浓度数组}
    species: list         # 气味瓶 id 列表
    flows_pre: Flows
    flows_post: Flows
    warnings: list

    def node(self, nid: str, species: str | None = None) -> np.ndarray:
        """某元件出口浓度；species=None 时为所有气味之和。"""
        d = self.conc[nid]
        if species is not None:
            return d[species]
        return np.sum([d[s] for s in self.species], axis=0) if self.species else np.zeros_like(self.t)

    outlet = node


def _mix(f: Flows, nid: str, values: dict) -> float | np.ndarray | None:
    """按流量加权混合流入该元件的浓度；没有流入时返回 None。"""
    ins = [(a, q) for (a, b), q in f.edge_flow.items() if b == nid]
    q_in = sum(q for _, q in ins)
    if q_in <= 0:
        return None
    return sum(values[a] * q for a, q in ins) / q_in


def _initial_state(dev: Device, f: Flows, sp: str) -> dict:
    """开阀前稳态浓度（某一种气味 sp）。"""
    c0 = {}
    for k in _flow_order(dev, f):
        n = dev.nodes[k]
        if f.node_flow[k] <= 0 and n.type != "source":
            continue   # 静置元件稍后处理
        cin = _mix(f, k, c0)
        cin = 0.0 if cin is None else cin
        if n.type == "source":
            c0[k] = 0.0
        elif n.type == "bottle" and k == sp:
            rq = f.node_flow[k] / (n.params["head_ml"] * 1e-6)
            kk = n.params["k_evap"]
            c0[k] = (rq * cin + kk) / (rq + kk) if rq + kk > 0 else n.params["c_init"]
        else:
            c0[k] = cin
    # 静置元件：气味瓶为初值，其他继承画图上游（关着的阀不传递）
    still = [k for k in dev.nodes if k not in c0]
    for k in still:
        c0[k] = 0.0
    for _ in range(len(still) + 1):
        changed = False
        for k in still:
            n = dev.nodes[k]
            if n.type == "bottle" and k == sp:
                v = n.params["c_init"]
            else:
                ups = []
                for a, b in dev.edges:
                    if b == k:
                        na = dev.nodes[a]
                        closed = na.type == "valve" and not valve_is_open(na, False)
                        ups.append(0.0 if closed else c0[a])
                v = float(np.mean(ups)) if ups else 0.0
            if abs(v - c0[k]) > 1e-15:
                c0[k] = v
                changed = True
        if not changed:
            break
    return c0


def simulate_device(dev: Device, t_end: float, dt: float = 5e-4, valve_delay: float = 0.003,
                    D_m: float = 7e-6, model: str = "D", numerics: dict | None = None) -> DeviceResult:
    """开阀命令后的各元件浓度。所有阀在 valve_delay（s）时同时切换。"""
    num = {**DELIVERY_NUMERICS, **(numerics or {})}
    t = np.arange(0.0, t_end + 0.5 * dt, dt)
    i_sw = min(int(round(valve_delay / dt)), len(t) - 1)
    after = np.arange(len(t)) >= i_sw
    f_pre = solve_flows(dev, switched=False)
    f_post = solve_flows(dev, switched=True)
    species = [k for k, n in dev.nodes.items() if n.type == "bottle"]
    order = _flow_order(dev, f_post)
    warnings: list[str] = []

    # 管子阶跃响应（与气味种类无关，先算好）
    steps = {}
    for k, n in dev.nodes.items():
        q = f_post.node_flow[k]
        if n.type == "tube" and q > 0:
            seg = TubeSegment(n.params["length_m"], n.params["diameter_mm"] * 1e-3, q)
            s, w = segment_step_response(seg, D_m, model, t, numerics=num)
            steps[k] = stretch_step(t, s, float(n.params.get("delay_factor", 1.0)))   # 管路系数 κ
            warnings += [f"{k}：{x}" for x in w]

    conc = {k: {} for k in dev.nodes}
    for sp in species:
        c0 = _initial_state(dev, f_pre, sp)
        y = {}
        for k in order:
            n = dev.nodes[k]
            q = f_post.node_flow[k]
            if n.type == "source":
                y[k] = np.zeros_like(t)
                continue
            u = _mix(f_post, k, y)
            if u is None or q <= 0:       # 开阀后静置：保持初值
                y[k] = np.full_like(t, c0[k])
                continue
            du = np.where(after, u - c0[k], 0.0)
            if n.type == "tube":
                y[k] = c0[k] + convolve_step(steps[k], du)
            elif n.type == "dead_volume":
                y[k] = c0[k] + first_order_lag(t, du, n.params["volume_ml"] * 1e-6 / q)
            elif n.type == "bottle":
                y[k] = _bottle(t, u, c0[k], i_sw, q / (n.params["head_ml"] * 1e-6),
                               n.params["k_evap"] if k == sp else 0.0)
            else:
                y[k] = np.where(after, u, c0[k])
        for k in dev.nodes:
            conc[k][sp] = y.get(k, np.full_like(t, c0.get(k, 0.0)))
    return DeviceResult(t, conc, species, f_pre, f_post, list(dict.fromkeys(warnings)))


def _bottle(t, u, c_start, i0, rq, k):
    """搅拌釜 + 蒸发：dC/dt = (q/V)(C_in − C) + k(1 − C)，指数积分逐步推进。"""
    c = np.full_like(t, c_start)
    rate = rq + k
    for n in range(i0, len(t) - 1):
        dt = t[n + 1] - t[n]
        c_eq = (rq * 0.5 * (u[n] + u[n + 1]) + k) / rate
        c[n + 1] = c_eq + (c[n] - c_eq) * math.exp(-rate * dt)
    return c


# ---------------------------------------------------------------------------
# 物理量（基本版）与示例装置
# ---------------------------------------------------------------------------

def tube_summary(dev: Device, f: Flows) -> list[dict]:
    """每根管子的基本物理量：流量、雷诺数、停留时间、压降。"""
    rows = []
    for k, n in dev.nodes.items():
        if n.type != "tube":
            continue
        q = f.node_flow[k]
        L, d = n.params["length_m"], n.params["diameter_mm"] * 1e-3
        rows.append({
            "管子": k, "流量 L/min": q * 60000, "雷诺数": reynolds_number(q, d) if q > 0 else 0.0,
            "停留时间 ms": TubeSegment(L, d, q).mean_residence_time * 1e3 if q > 0 else float("nan"),
            "压降 Pa": tube_resistance(L, d) * q,
        })
    return rows


def example_device(p, topology: int = 1) -> Device:
    """用 DeliveryParams 搭出原来的拓扑 1 / 拓扑 2（三通阀 = 常闭阀 + 常开阀）。"""
    q_odor, q_const = p.q_odor * 60000, p.q_const * 60000
    d = Device()
    d.add("气源-气味", "source", (0, 0), flow_lpm=round(q_odor, 6))
    d.add("气源-恒定", "source", (0, 300), flow_lpm=round(q_const, 6))
    bottle = dict(head_ml=p.v_head * 1e6, k_evap=p.k_evap, c_init=p.c_bottle_init)
    pre = dict(length_m=p.pre_length, diameter_mm=p.pre_diameter * 1e3)
    if topology == 1:
        d.add("三通-阀前", "junction", (180, 0))
        d.add("阀-开", "valve", (360, -80), normally="closed")
        d.add("阀-旁路", "valve", (360, 100), normally="open")
        d.add("气味瓶", "bottle", (540, -80), **bottle)
        d.add("瓶后管", "tube", (720, -80), **pre)
        edges = [("气源-气味", "三通-阀前"), ("三通-阀前", "阀-开"), ("三通-阀前", "阀-旁路"),
                 ("阀-开", "气味瓶"), ("气味瓶", "瓶后管"), ("瓶后管", "汇合"), ("阀-旁路", "汇合")]
    else:
        d.add("气味瓶", "bottle", (180, 0), **bottle)
        d.add("三通-瓶后", "junction", (360, 0))
        d.add("阀-开", "valve", (540, -80), normally="closed")
        d.add("阀-排空", "valve", (540, 100), normally="open")
        d.add("排空", "outlet", (720, 100), kind="exhaust")
        d.add("瓶后管", "tube", (720, -80), **pre)
        edges = [("气源-气味", "气味瓶"), ("气味瓶", "三通-瓶后"), ("三通-瓶后", "阀-开"),
                 ("三通-瓶后", "阀-排空"), ("阀-排空", "排空"), ("阀-开", "瓶后管"), ("瓶后管", "汇合")]
    d.add("汇合", "junction", (900, 100))
    d.add("死体积", "dead_volume", (1080, 100), volume_ml=p.v_dead * 1e6)
    d.add("主管路", "tube", (1260, 100), length_m=p.down_length, diameter_mm=p.down_diameter * 1e3)
    d.add("nose", "outlet", (1440, 100), kind="nose")
    edges += [("气源-恒定", "汇合"), ("汇合", "死体积"), ("死体积", "主管路"), ("主管路", "nose")]
    for e in edges:
        d.connect(*e)
    return d
