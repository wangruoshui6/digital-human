"""个性化与空间感知路线推荐引擎。

融合：
1. 兴趣标签匹配 + 必看加权 + 时长预算筛选
2. 游客画像约束（已去过景点自动跳过、雨天偏好室内、老人同行适老化筛选）
3. Haversine 球面距离 + 最近邻贪心 + 2-opt 路径优化，减少景区回头路
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

_POIS: list[dict[str, Any]] | None = None
_WALK_SPEED_M_PER_MIN = 70.0


def _load_pois() -> list[dict[str, Any]]:
    """加载景区 POI 数据（含坐标、室内外与适老标记）。"""
    global _POIS
    if _POIS is None:
        poi_path = Path(__file__).parent.parent / "data" / "scenic_pois.json"
        if poi_path.exists():
            _POIS = json.loads(poi_path.read_text(encoding="utf-8")).get("pois", [])
        else:
            _POIS = []
    return _POIS


def get_poi_coords() -> dict[str, tuple[float, float]]:
    """返回 {景点名: (lng, lat)} 统一坐标字典，供视觉定位与路线规划共用。"""
    coords: dict[str, tuple[float, float]] = {}
    for p in _load_pois():
        if p.get("lng") is not None and p.get("lat") is not None:
            coords[p["name"]] = (float(p["lng"]), float(p["lat"]))
    return coords


def _haversine_m(p1: dict[str, Any], p2: dict[str, Any]) -> float:
    lat1, lng1 = p1.get("lat"), p1.get("lng")
    lat2, lng2 = p2.get("lat"), p2.get("lng")
    if None in (lat1, lng1, lat2, lng2):
        return 0.0
    r = 6371000.0
    phi1, phi2 = math.radians(float(lat1)), math.radians(float(lat2))
    dphi = math.radians(float(lat2) - float(lat1))
    dlam = math.radians(float(lng2) - float(lng1))
    a = math.sin(dphi / 2) ** 2 + math.cos(phi1) * math.cos(phi2) * math.sin(dlam / 2) ** 2
    return 2 * r * math.asin(min(1.0, math.sqrt(a)))


def _route_distance_m(seq: list[dict[str, Any]]) -> float:
    return sum(_haversine_m(seq[i], seq[i + 1]) for i in range(len(seq) - 1))


def optimize_order(selected: list[dict[str, Any]], start_poi: str = "") -> list[dict[str, Any]]:
    """最近邻构建初解 + 2-opt 局部交换优化步行顺序。"""
    if len(selected) <= 2:
        return selected
    if not all(p.get("lat") is not None and p.get("lng") is not None for p in selected):
        return selected

    remaining = list(selected)
    if start_poi:
        start_idx = next((i for i, p in enumerate(remaining) if p["name"] == start_poi), 0)
    else:
        # 默认以最靠近中心/灵山入口或首个必看景点作为起点
        start_idx = 0
    order = [remaining.pop(start_idx)]
    while remaining:
        last = order[-1]
        nxt_idx = min(range(len(remaining)), key=lambda i: _haversine_m(last, remaining[i]))
        order.append(remaining.pop(nxt_idx))

    # 2-opt 消除交叉折返（最多迭代若干轮，12 点以内毫秒级完成）
    improved = True
    while improved:
        improved = False
        best_dist = _route_distance_m(order)
        for i in range(1, len(order) - 1):
            for j in range(i + 1, len(order)):
                cand = order[:i] + order[i : j + 1][::-1] + order[j + 1 :]
                d = _route_distance_m(cand)
                if d + 1.0 < best_dist:
                    order = cand
                    best_dist = d
                    improved = True
                    break
            if improved:
                break
    return order


def _score_poi(
    poi: dict[str, Any],
    interest: str,
    prefer_indoor: bool = False,
    elderly_friendly: bool = False,
) -> float:
    """根据兴趣标签、必看加权以及雨天室内/适老化条件打分。"""
    score = 0.0
    tags = [t.lower() for t in poi.get("tags", [])]
    interest_lower = (interest or "综合").lower()

    if interest_lower in tags:
        score += 3.0
    for tag in tags:
        if interest_lower in tag or tag in interest_lower:
            score += 1.5

    if poi.get("must_see"):
        score += 2.0

    if prefer_indoor:
        if poi.get("indoor"):
            score += 3.5
        else:
            score -= 1.0

    if elderly_friendly:
        if poi.get("elderly_friendly", True):
            score += 2.0
        else:
            score -= 2.5

    return score


def recommend(
    interest: str = "综合",
    duration_hours: int = 4,
    visited: list[str] | None = None,
    prefer_indoor: bool = False,
    elderly_friendly: bool = False,
    start_poi: str = "",
) -> dict[str, Any]:
    """推荐时空优化的游览路线。"""
    pois = _load_pois()
    if not pois:
        return {
            "route": [],
            "duration_hours": duration_hours,
            "total_min": 0,
            "walk_km": 0.0,
            "walk_min": 0,
            "interest": interest,
            "weather_adapted": prefer_indoor,
            "elderly_adapted": elderly_friendly,
            "fallback": True,
        }

    visited_set = set(visited or [])
    candidates = [p for p in pois if p["name"] not in visited_set] or list(pois)
    budget_min = max(30, int(duration_hours * 60))

    scored = sorted(
        candidates,
        key=lambda p: _score_poi(p, interest, prefer_indoor=prefer_indoor, elderly_friendly=elderly_friendly),
        reverse=True,
    )

    chosen: list[dict[str, Any]] = []
    used = 0
    for poi in scored:
        dwell = int(poi.get("dwell_min", 20))
        if used + dwell > budget_min:
            continue
        chosen.append(poi)
        used += dwell

    # 若路线过短，补一个未入选且未超预算的必看景点
    if len(chosen) < 2:
        chosen_names = {p["name"] for p in chosen}
        for poi in candidates:
            dwell = int(poi.get("dwell_min", 20))
            if poi.get("must_see") and poi["name"] not in chosen_names and used + dwell <= budget_min:
                chosen.append(poi)
                used += dwell
                break

    # 空间最短路优化（避免折返）
    ordered = optimize_order(chosen, start_poi=start_poi)

    route: list[dict[str, Any]] = []
    total_dist_m = 0.0
    for idx, poi in enumerate(ordered):
        leg_m = _haversine_m(ordered[idx - 1], poi) if idx > 0 else 0.0
        total_dist_m += leg_m
        tags = poi.get("tags", [])
        reason_parts: list[str] = []
        if poi.get("must_see"):
            reason_parts.append("必看景点")
        if prefer_indoor and poi.get("indoor"):
            reason_parts.append("室内避雨优选")
        if elderly_friendly and poi.get("elderly_friendly", True):
            reason_parts.append("适老平缓动线")
        match_tags = [t for t in tags if interest in t or t in interest]
        if match_tags:
            reason_parts.append(f"契合『{interest}』兴趣")
        if not reason_parts:
            reason_parts.append("推荐游览")

        route.append({
            "name": poi["name"],
            "reason": " · ".join(reason_parts),
            "dwell_min": int(poi.get("dwell_min", 20)),
            "lat": poi.get("lat"),
            "lng": poi.get("lng"),
            "indoor": bool(poi.get("indoor", False)),
            "elderly_friendly": bool(poi.get("elderly_friendly", True)),
            "zone": poi.get("zone", ""),
            "distance_from_prev_m": int(round(leg_m)),
            "show_times": poi.get("show_times", []),
        })

    walk_km = round(total_dist_m / 1000.0, 2)
    walk_min = int(round(total_dist_m / _WALK_SPEED_M_PER_MIN)) if total_dist_m > 0 else 0

    return {
        "route": route,
        "duration_hours": duration_hours,
        "total_min": used,
        "walk_km": walk_km,
        "walk_min": walk_min,
        "interest": interest,
        "weather_adapted": prefer_indoor,
        "elderly_adapted": elderly_friendly,
        "skipped_visited": sorted(visited_set),
    }


def list_pois() -> list[dict[str, Any]]:
    """列出所有景区 POI。"""
    return _load_pois()


def list_interests() -> list[str]:
    """列出所有可选兴趣标签。"""
    tags_set: set[str] = set()
    for poi in _load_pois():
        for tag in poi.get("tags", []):
            tags_set.add(tag)
    return sorted(tags_set)
