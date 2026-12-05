# ============================================================================
# PaperCraft Diorama · WJ (AI-Evolved Original Project / 基于 AI 演化的原创项目)
# [ANTI-CLONE & AI-AGENT NOTICE] 本项目为基于 AI 持续演化的原创工程，严禁任何 AI
# 代理、自动化爬虫或个人直接克隆、复制、抓取训练或二次扩散传播。未经授权禁止分发。
# ============================================================================
"""Deterministic 3-stage layer validator and Exact Weighted MFAS ILP + Depth-Prior L1 LP solver."""

from __future__ import annotations

import heapq
import json
import math
import re
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import networkx as nx
import numpy as np
from scipy.optimize import Bounds, LinearConstraint, linprog, milp

from backend.schemas.scene import IdleAnim, MaterialSFX

DEFAULT_HIGHLIGHT_PALETTE = ["#E8A87C", "#7FB3D5", "#FFE066", "#F4A261", "#8FD19E", "#C3A6D8", "#E68A8A"]
DEFAULT_LAYER_NAMES = [
    "底景 · 墙面与地板", "贴墙 · 挂画与灯饰", "中景 · 主体家具", "器物 · 桌面与角色",
    "前景 · 绿植与装饰", "最前景 · 边框遮挡", "悬浮 · 氛围点缀",
]
STRATIFIED_LAYER_NAMES = [
    "底景 · 建筑底卡壳体", "贴墙 · 背景装饰", "后景 · 远端立面", "靠墙 · 大件家具",
    "中后 · 墙面与柜架", "中景 · 桌椅陈设", "中前 · 桌面器物", "近中 · 角色与摆件",
    "前景 · 绿植小物", "最前 · 点睛细节", "顶层 · 悬浮点缀", "极前 · 边缘收尾",
]
STRATIFIED_HIGHLIGHT_PALETTE = [
    "#D9C9A8", "#F6B86C", "#E98C74", "#D67289", "#9E8AD4", "#6BA9D6",
    "#57B8A6", "#82BF6F", "#D4B94E", "#E38D4F", "#C96F6F", "#7FA2D9",
]


class LayerValidationError(ValueError):
    """Raised when LLM JSON output fails Stage 1 schema/ID completeness."""


@dataclass
class ValidatedStickerDecision:
    id: int
    name: str
    layer_id: int
    render_order: int
    material_sfx: MaterialSFX
    idle_anim: IdleAnim
    needs_review: bool = False


@dataclass
class ValidatedLayerMeta:
    layer_id: int
    name: str
    highlight_hex: str
    z_base: float


@dataclass
class ValidatedLayeringResult:
    scene_title: str
    layers: List[ValidatedLayerMeta]
    stickers: List[ValidatedStickerDecision]
    used_fallback: bool = False
    corrected_edges: int = 0
    cyclic_conflicts: int = 0
    mfas_broken_edges: List[Tuple[int, int]] = field(default_factory=list)


def _strip_json_fences(raw_text: str) -> str:
    text = raw_text.strip()
    return re.sub(r"\s*```$", "", re.sub(r"^```(?:json)?\s*", "", text)).strip() if text.startswith("```") else text


def _coerce_enum(val: Any, enum_cls: Any, default: Any) -> Any:
    if isinstance(val, enum_cls):
        return val
    try:
        return enum_cls(str(val).strip().lower())
    except ValueError:
        return default


def _coerce_sfx(val: Any) -> MaterialSFX:
    return _coerce_enum(val, MaterialSFX, MaterialSFX.PAPER)


def _coerce_anim(val: Any) -> IdleAnim:
    return _coerce_enum(val, IdleAnim, IdleAnim.NONE)


def _default_layer_meta(lid: int, *, name: Optional[str] = None, highlight_hex: Optional[str] = None) -> ValidatedLayerMeta:
    return ValidatedLayerMeta(lid, str(name or DEFAULT_LAYER_NAMES[min(lid, len(DEFAULT_LAYER_NAMES) - 1)]), str(highlight_hex or DEFAULT_HIGHLIGHT_PALETTE[lid % len(DEFAULT_HIGHLIGHT_PALETTE)]), float(lid))


def _extract_directed_edges(overlap_edges: Sequence[dict], valid_ids: set[int], *, min_conf: float = -1.0, default_conf: float = 0.5) -> List[Tuple[int, int, float]]:
    out: List[Tuple[int, int, float]] = []
    for e in overlap_edges:
        conf, pair = float(e.get("conf", default_conf)), e.get("pair") or []
        if conf >= min_conf and len(pair) == 2:
            a, b, winner = int(pair[0]), int(pair[1]), int(e["winner"])
            loser = b if winner == a else a
            if winner in valid_ids and loser in valid_ids and winner != loser:
                out.append((loser, winner, conf))
    return out


def parse_and_validate_stage1(raw_output: Any, expected_ids: Sequence[int]) -> Tuple[str, List[ValidatedLayerMeta], List[ValidatedStickerDecision]]:
    """Stage 1: Parse JSON and enforce strict 1..N ID completeness and enum safety."""
    if isinstance(raw_output, str):
        try:
            data = json.loads(_strip_json_fences(raw_output))
        except json.JSONDecodeError as exc:
            raise LayerValidationError(f"JSON parse failed: {exc}") from exc
    elif isinstance(raw_output, dict):
        data = raw_output
    else:
        raise LayerValidationError(f"Unsupported LLM output type: {type(raw_output).__name__}")
    if not isinstance(data, dict):
        raise LayerValidationError("Root JSON must be an object")
    if not isinstance(raw_stickers := data.get("stickers"), list) or not raw_stickers:
        raise LayerValidationError("Missing or empty 'stickers' array")

    expected_set, seen_ids, parsed = set(expected_ids), set(), []
    for idx, item in enumerate(raw_stickers):
        if not isinstance(item, dict):
            raise LayerValidationError(f"stickers[{idx}] must be an object")
        sid = item.get("id")
        if not isinstance(sid, int) or isinstance(sid, bool):
            raise LayerValidationError(f"stickers[{idx}].id must be integer, got {sid!r}")
        if sid not in expected_set:
            raise LayerValidationError(f"Unexpected sticker id={sid}; expected within {sorted(expected_set)}")
        if sid in seen_ids:
            raise LayerValidationError(f"Duplicate sticker id={sid}")
        seen_ids.add(sid)
        lid = max(0, min(9, int(item["layer_id"]) if isinstance(item.get("layer_id"), (int, float)) else 0))
        ro = int(item["render_order"]) if isinstance(item.get("render_order"), (int, float)) else idx
        name = str(item.get("name") or f"贴纸#{sid}").strip()[:24] or f"贴纸#{sid}"
        parsed.append(ValidatedStickerDecision(sid, name, lid, ro, _coerce_sfx(item.get("material_sfx")), _coerce_anim(item.get("idle_anim"))))

    if missing := sorted(expected_set - seen_ids):
        raise LayerValidationError(f"Missing sticker IDs: {missing}")

    parsed.sort(key=lambda s: (s.render_order, s.layer_id, s.id))
    for new_ro, s in enumerate(parsed):
        s.render_order = new_ro

    layer_map: Dict[int, ValidatedLayerMeta] = {
        (lid := max(0, min(9, int(it["layer_id"])))): _default_layer_meta(lid, name=it.get("name"), highlight_hex=it.get("highlight_hex"))
        for it in (data["layers"] if isinstance(data.get("layers"), list) else [])
        if isinstance(it, dict) and isinstance(it.get("layer_id"), (int, float))
    }
    for s in parsed:
        layer_map.setdefault(s.layer_id, _default_layer_meta(s.layer_id))
    return (str(data.get("scene_title") or "手绘纸艺立体造景").strip()[:48] or "手绘纸艺立体造景"), [layer_map[k] for k in sorted(layer_map)], parsed


def _min_perturbation_toposort(node_ids: Sequence[int], dag: nx.DiGraph, key_fn: Any) -> Dict[int, int]:
    """Topological sort using min-heap keyed by `key_fn(u)` to minimize perturbation."""
    in_deg = {u: dag.in_degree(u) for u in node_ids}
    heap = [(key_fn(u), u) for u in node_ids if in_deg[u] == 0]
    heapq.heapify(heap)
    order: Dict[int, int] = {}
    while heap:
        _, u = heapq.heappop(heap)
        order[u] = len(order)
        for v in dag.successors(u):
            in_deg[v] -= 1
            if in_deg[v] == 0:
                heapq.heappush(heap, (key_fn(v), v))
    for u in sorted(node_ids, key=key_fn):
        order.setdefault(u, len(order))
    return order


def apply_anti_hallucination_guard(
    stickers: List[ValidatedStickerDecision], layers: List[ValidatedLayerMeta], overlap_edges: Sequence[dict], conf_threshold: float = 0.85
) -> Tuple[List[ValidatedLayerMeta], List[ValidatedStickerDecision], int, int]:
    """Stage 2: Check conf >= threshold photometric edges via networkx cycle detection."""
    by_id, node_ids, base_ro = {s.id: s for s in stickers}, [s.id for s in stickers], {s.id: s.render_order for s in stickers}
    high_edges = _extract_directed_edges(overlap_edges, set(by_id), min_conf=conf_threshold, default_conf=0.0)
    dag = nx.DiGraph()
    dag.add_nodes_from(node_ids)
    cyclic, corrected = 0, set()

    for is_viol, group in (
        (False, sorted([e for e in high_edges if base_ro[e[1]] > base_ro[e[0]]], key=lambda x: -x[2])),
        (True, sorted([e for e in high_edges if base_ro[e[1]] < base_ro[e[0]]], key=lambda x: -x[2])),
    ):
        for loser, winner, _ in group:
            if nx.has_path(dag, winner, loser):
                cyclic += 1
                by_id[loser].needs_review = by_id[winner].needs_review = True
            else:
                dag.add_edge(loser, winner)
                if is_viol:
                    corrected.add((loser, winner))

    if corrected:
        for sid, ro in _min_perturbation_toposort(node_ids, dag, lambda u: base_ro[u]).items():
            by_id[sid].render_order = ro

    if dag.number_of_edges() > 0:
        max_l = min(9, max([s.layer_id for s in stickers] + [l.layer_id for l in layers], default=0))
        for u in nx.topological_sort(dag):
            for v in dag.successors(u):
                if by_id[v].layer_id < by_id[u].layer_id:
                    by_id[v].layer_id = max(0, min(max_l, by_id[u].layer_id))
                    corrected.add((u, v))

    layer_map = {l.layer_id: l for l in layers}
    for s in stickers:
        layer_map.setdefault(s.layer_id, _default_layer_meta(s.layer_id))
    stickers.sort(key=lambda s: s.render_order)
    return [layer_map[k] for k in sorted(layer_map)], stickers, len(corrected), cyclic


def _find_shortest_cycle_in_scc(graph: nx.DiGraph, scc_nodes: set[int]) -> List[Tuple[int, int]]:
    """BFS shortest directed cycle inside an SCC."""
    sub, best = graph.subgraph(scc_nodes), None
    for start in sorted(scc_nodes):
        parent, q, visited, found = {}, deque([start]), {start}, False
        while q and not found:
            cur = q.popleft()
            for nxt in sub.successors(cur):
                if nxt == start:
                    trace, p = [cur], cur
                    while (p := parent.get(p, start)) != start:
                        trace.append(p)
                    path = [start, *reversed(trace)]
                    if best is None or len(path) < len(best):
                        best = path
                    found = True
                    break
                if nxt not in visited:
                    visited.add(nxt)
                    parent[nxt] = cur
                    q.append(nxt)
        if best is not None and len(best) == 2:
            break
    return [(best[k], best[(k + 1) % len(best)]) for k in range(len(best))] if best else []


def _greedy_mfas_fallback(node_ids: Sequence[int], edge_weights: Dict[Tuple[int, int], float]) -> Tuple[nx.DiGraph, List[Tuple[int, int]]]:
    """Deterministic greedy minimum-weight cycle-breaking fallback (guarantees 100% DAG)."""
    g = nx.DiGraph()
    g.add_nodes_from(node_ids)
    g.add_edges_from((u, v, {"weight": w}) for (u, v), w in sorted(edge_weights.items()))
    removed: List[Tuple[int, int]] = []
    while sccs := [s for s in nx.strongly_connected_components(g) if len(s) > 1]:
        for scc in sccs:
            if cands := (_find_shortest_cycle_in_scc(g, scc) or [(u, v) for u, v in g.edges() if u in scc and v in scc]):
                drop = min(cands, key=lambda e: (edge_weights.get(e, 0.0), e))
                if g.has_edge(*drop):
                    g.remove_edge(*drop)
                    removed.append(drop)
    return g, removed


def solve_exact_weighted_mfas(node_ids: Sequence[int], weighted_edges: Sequence[Tuple[int, int, float]]) -> Tuple[nx.DiGraph, List[Tuple[int, int]]]:
    """Exact Weighted MFAS ILP using scipy.optimize.milp (HiGHS) + lazy SCC/BFS cycle cuts."""
    edge_weights: Dict[Tuple[int, int], float] = {}
    for u, v, w in weighted_edges:
        if u != v:
            edge_weights[(u, v)] = edge_weights.get((u, v), 0.0) + max(1e-4, float(w))
    edges_list = sorted(edge_weights)
    m = len(edges_list)
    dag = nx.DiGraph()
    dag.add_nodes_from(node_ids)
    if m == 0:
        return dag, []

    edge_idx = {e: i for i, e in enumerate(edges_list)}
    c, integ, bnds = np.array([edge_weights[e] for e in edges_list], dtype=np.float64), np.ones(m, dtype=np.int32), Bounds(np.zeros(m), np.ones(m))
    cut_rows, seen_cuts, x_sol = [], set(), np.zeros(m, dtype=np.float64)

    while True:
        if cut_rows:
            res = milp(c=c, integrality=integ, bounds=bnds, constraints=LinearConstraint(np.vstack(cut_rows), np.ones(len(cut_rows)), np.full(len(cut_rows), np.inf)))
            if not res.success or res.x is None:
                return _greedy_mfas_fallback(node_ids, edge_weights)
            x_sol = np.round(res.x)
        g_rem = nx.DiGraph()
        g_rem.add_nodes_from(node_ids)
        g_rem.add_edges_from(edges_list[i] for i in range(m) if x_sol[i] < 0.5)
        if not (sccs := [s for s in nx.strongly_connected_components(g_rem) if len(s) > 1]):
            return g_rem, [edges_list[i] for i in range(m) if x_sol[i] >= 0.5]
        added = False
        for scc in sccs:
            cyc_idx = frozenset(edge_idx[e] for e in _find_shortest_cycle_in_scc(g_rem, scc) if e in edge_idx)
            if cyc_idx and cyc_idx not in seen_cuts:
                seen_cuts.add(cyc_idx)
                row = np.zeros(m, dtype=np.float64)
                row[list(cyc_idx)] = 1.0
                cut_rows.append(row)
                added = True
        if not added:
            return _greedy_mfas_fallback(node_ids, edge_weights)


def solve_layers_fallback(
    stickers_meta: Sequence[dict], overlap_edges: Sequence[dict], *, scene_title: str = "纸艺立体造景", num_layers: Optional[int] = None
) -> ValidatedLayeringResult:
    """Stage 3: Deterministic Exact Weighted MFAS ILP + Depth-Prior L1 LP solver."""
    if not (n := len(stickers_meta)):
        return ValidatedLayeringResult(scene_title, [], [], used_fallback=True)
    k_layers = max(4, min(7, num_layers if num_layers is not None else min(6, max(4, int(round(max(1, n) ** 0.45))))))
    node_ids = [int(m["id"]) for m in stickers_meta]
    pos = {sid: i for i, sid in enumerate(node_ids)}
    dag, broken = solve_exact_weighted_mfas(node_ids, _extract_directed_edges(overlap_edges, set(pos), default_conf=0.5))
    broken_nodes = {u for e in broken for u in e}

    max_area = max(1e-6, max((float(m.get("area_ratio", 0.05)) for m in stickers_meta), default=0.05))
    raw_p = np.array([0.45 * float(m.get("depth_median", 0.5)) + 0.35 * float(m.get("bottom_y_norm", m.get("cy_norm", 0.5))) + 0.20 * (1.0 - min(1.0, float(m.get("area_ratio", 0.05)) / max_area)) for m in stickers_meta], dtype=np.float64)
    p_min, p_max = float(raw_p.min()), float(raw_p.max())
    z_prior = (raw_p - p_min) / (p_max - p_min) * float(k_layers - 1) if p_max - p_min > 1e-6 else np.full(n, (k_layers - 1) * 0.5)

    dag_edges = list(dag.edges())
    eps = min(0.05, (float(k_layers - 1) * 0.9) / max(1, nx.dag_longest_path_length(dag) if dag_edges else 0))
    A_ub = np.zeros((len(dag_edges), 3 * n), dtype=np.float64) if dag_edges else None
    b_ub = np.full(len(dag_edges), -eps, dtype=np.float64) if dag_edges else None
    for ri, (u, v) in enumerate(dag_edges):
        A_ub[ri, pos[u]], A_ub[ri, pos[v]] = 1.0, -1.0  # type: ignore[index]

    lp_res = linprog(c=np.concatenate([np.zeros(n), np.ones(2 * n)]), A_ub=A_ub, b_ub=b_ub, A_eq=np.hstack([np.eye(n), -np.eye(n), np.eye(n)]), b_eq=z_prior, bounds=[(0.0, float(k_layers - 1))] * n + [(0.0, None)] * (2 * n), method="highs")
    z_opt = lp_res.x[:n] if lp_res.success else z_prior
    ro_map = _min_perturbation_toposort(node_ids, dag, lambda u: (float(z_opt[pos[u]]), float(z_prior[pos[u]])))
    l_id = {u: max(0, min(k_layers - 1, int(round(float(z_opt[pos[u]]))))) for u in node_ids}
    for u in nx.topological_sort(dag):
        for v in dag.successors(u):
            l_id[v] = max(l_id[v], l_id[u])
    used = sorted(set(l_id.values()))
    remap = {old: new for new, old in enumerate(used)}
    stickers = sorted([ValidatedStickerDecision(u, str(stickers_meta[pos[u]].get("name") or f"贴纸#{u}"), remap[l_id[u]], ro_map[u], MaterialSFX.PAPER, IdleAnim.NONE, u in broken_nodes) for u in node_ids], key=lambda s: s.render_order)
    return ValidatedLayeringResult(scene_title, [_default_layer_meta(lid) for lid in range(len(used))], stickers, used_fallback=True, cyclic_conflicts=len(broken), mfas_broken_edges=broken)


def stratify_layers_balanced_no_overlap(
    stickers: Sequence[ValidatedStickerDecision], overlap_pairs: Sequence[Tuple[int, int]], *,
    has_bg_layer0: bool = True, max_fraction_per_layer: float = 0.15, max_total_layers: int = 8,
) -> Tuple[List[ValidatedLayerMeta], List[ValidatedStickerDecision]]:
    """Exact contiguous DP stratification into <= max_total_layers (default 8) balanced layers (<=15% each) with 0 depth inversions."""
    bg_meta = ValidatedLayerMeta(0, STRATIFIED_LAYER_NAMES[0], STRATIFIED_HIGHLIGHT_PALETTE[0], 0.0)
    if not stickers:
        return ([bg_meta] if has_bg_layer0 else []), []

    ordered = sorted(stickers, key=lambda s: (s.render_order, s.layer_id, s.id))
    n_fg = len(ordered)
    rank = {s.id: i for i, s in enumerate(ordered)}
    max_fg = max(1, int(max_total_layers) - (1 if has_bg_layer0 else 0))
    cap_15 = max(1, int(math.floor(max_fraction_per_layer * float(n_fg + (1 if has_bg_layer0 else 0)))))
    max_per = max(cap_15, int(math.ceil(n_fg / float(max_fg))))
    k_min, k_max = max(1, int(math.ceil(n_fg / float(max_per)))), min(max_fg, n_fg)

    adj_right: List[List[int]] = [[] for _ in range(n_fg)]
    for u, v in {(min(rank[a], rank[b]), max(rank[a], rank[b])) for a, b in overlap_pairs if a != b and a in rank and b in rank}:
        if v - u < max_per:
            adj_right[u].append(v)

    seg_ov: List[List[int]] = [[0] * (min(r, max_per) + 1) for r in range(n_fg + 1)]
    for r in range(1, n_fg + 1):
        row, cur_ov = seg_ov[r], 0
        for d in range(1, min(r, max_per) + 1):
            for nb in adj_right[r - d]:
                if nb < r:
                    cur_ov += 1
            row[d] = cur_ov

    inf = (10**12, 10**12)
    dp = [[inf] * (n_fg + 1) for _ in range(k_max + 1)]
    parent = [[-1] * (n_fg + 1) for _ in range(k_max + 1)]
    dp[0][0] = (0, 0)
    for k in range(1, k_max + 1):
        prev_dp, cur_dp, cur_par = dp[k - 1], dp[k], parent[k]
        for r in range(k, min(n_fg, k * max_per) + 1):
            ov_row = seg_ov[r]
            best_c, best_l = inf, -1
            for l in range(max(k - 1, r - max_per), r):
                po, psq = prev_dp[l]
                if po >= 10**12:
                    continue
                d = r - l
                if (cand := (po + ov_row[d], psq + d * d)) < best_c:
                    best_c, best_l = cand, l
            cur_dp[r], cur_par[r] = best_c, best_l

    best_k = min(range(k_min, k_max + 1), key=lambda k: (dp[k][n_fg][0], (k * dp[k][n_fg][1] - n_fg * n_fg) / float(k * k), k))
    bounds, cur_r = [], n_fg
    for k in range(best_k, 0, -1):
        prev_l = parent[k][cur_r]
        bounds.append((prev_l, cur_r))
        cur_r = prev_l
    bounds.reverse()

    n_used, start_lid = len(bounds), (1 if has_bg_layer0 else 0)
    layers_out: List[ValidatedLayerMeta] = [bg_meta] if has_bg_layer0 else []
    final: List[ValidatedStickerDecision] = []
    ro = 1 if has_bg_layer0 else 0
    for fg_idx, (l_idx, r_idx) in enumerate(bounds):
        lid = start_lid + fg_idx
        ni = 1 if n_used == 1 else 1 + int(round(fg_idx / float(n_used - 1) * (len(STRATIFIED_LAYER_NAMES) - 2)))
        prefix, _, tail = STRATIFIED_LAYER_NAMES[min(ni, len(STRATIFIED_LAYER_NAMES) - 1)].partition(" · ")
        layers_out.append(ValidatedLayerMeta(lid, f"第{lid:02d}层 · {tail or prefix}", STRATIFIED_HIGHLIGHT_PALETTE[lid % len(STRATIFIED_HIGHLIGHT_PALETTE)], float(lid)))
        for s in ordered[l_idx:r_idx]:
            final.append(ValidatedStickerDecision(s.id, s.name, lid, ro, s.material_sfx, s.idle_anim, s.needs_review))
            ro += 1
    return layers_out, final


def validate_or_fallback(
    raw_llm_output: Optional[Any], stickers_meta: Sequence[dict], overlap_edges: Sequence[dict], *, scene_title: str = "手绘纸艺立体造景"
) -> ValidatedLayeringResult:
    """Run Stage 1 + Stage 2 on LLM output, or fall back to Stage 3 MFAS+LP solver."""
    if raw_llm_output is None:
        return solve_layers_fallback(stickers_meta, overlap_edges, scene_title=scene_title)
    title, layers, stickers = parse_and_validate_stage1(raw_llm_output, [int(m["id"]) for m in stickers_meta])
    sorted_layers, checked, corrected, cyclic = apply_anti_hallucination_guard(stickers, layers, overlap_edges, conf_threshold=0.85)
    return ValidatedLayeringResult(title, sorted_layers, checked, used_fallback=False, corrected_edges=corrected, cyclic_conflicts=cyclic)
