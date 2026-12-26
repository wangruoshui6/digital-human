"""轻量级景区知识图谱（GraphRAG）。

基于 JSON 节点/边做多跳查询：支持雨天室内替代、适老化筛选、演艺场次、
周边配套设施与文化主题关联，无需额外部署 Neo4j 服务。
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

_KG_CACHE: dict[str, Any] | None = None
_KG_PATH = Path(__file__).parent.parent / "data" / "scenic_kg.json"
_POI_PATH = Path(__file__).parent.parent / "data" / "scenic_pois.json"


def _load_kg() -> dict[str, Any]:
    global _KG_CACHE
    if _KG_CACHE is None:
        if _KG_PATH.exists():
            _KG_CACHE = json.loads(_KG_PATH.read_text(encoding="utf-8"))
        else:
            _KG_CACHE = {"nodes": [], "edges": []}
    return _KG_CACHE


def _load_poi_coords() -> dict[str, tuple[float, float]]:
    if not _POI_PATH.exists():
        return {}
    data = json.loads(_POI_PATH.read_text(encoding="utf-8")).get("pois", [])
    coords: dict[str, tuple[float, float]] = {}
    for p in data:
        if "lat" in p and "lng" in p:
            coords[p["name"]] = (float(p["lat"]), float(p["lng"]))
    return coords


def haversine_m(lat1: float, lng1: float, lat2: float, lng2: float) -> float:
    """计算两点间球面距离（米）。"""
    r = 6371000.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lng2 - lng1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * r * math.asin(min(1.0, math.sqrt(a)))


def reset_cache() -> None:
    global _KG_CACHE
    _KG_CACHE = None


def query_graph(question: str, weather: str = "") -> dict[str, Any]:
    """根据问题与天气执行多跳图谱查询，返回结构化事实与文本摘要。"""
    kg = _load_kg()
    nodes = {n["id"]: n for n in kg.get("nodes", [])}
    edges = kg.get("edges", [])
    coords = _load_poi_coords()

    q = question or ""
    q_low = q.lower()
    want_rain = any(k in q for k in ("下雨", "雨天", "躲雨", "避雨", "室内")) or any(
        k in weather for k in ("雨", "雷", "雪")
    )
    want_elderly = any(k in q for k in ("老人", "长辈", "父母", "腿脚", "轮椅", "无障碍", "累"))
    want_show = any(k in q for k in ("演出", "表演", "演艺", "几点", "场次", "灯光秀", "show"))
    want_food = any(k in q for k in ("吃饭", "素斋", "餐厅", "吃什么", "饿", "美食"))
    want_story = any(k in q for k in ("典故", "历史", "故事", "文化", "手印", "艺术"))

    mentioned_spots = [nid for nid, n in nodes.items() if n.get("type") == "spot" and nid in q]
    facts: list[str] = []
    matched_triples: list[dict[str, str]] = []

    def _add_fact(src: str, rel: str, dst: str, note: str = "") -> None:
        triple = {"src": src, "rel": rel, "dst": dst, "note": note}
        if triple not in matched_triples:
            matched_triples.append(triple)
            desc = f"{src} —[{rel}]→ {dst}"
            if note:
                desc += f"（{note}）"
            facts.append(desc)

    # 1. 已提及景点的 1-hop 关系 + 邻近景点步行距离
    for spot in mentioned_spots:
        for e in edges:
            if e["src"] == spot or e["dst"] == spot:
                _add_fact(e["src"], e["rel"], e["dst"], e.get("note", ""))
        if spot in coords:
            lat0, lng0 = coords[spot]
            dists = []
            for other, (lat1, lng1) in coords.items():
                if other == spot:
                    continue
                d = haversine_m(lat0, lng0, lat1, lng1)
                if d <= 1200:
                    dists.append((d, other))
            dists.sort()
            if dists:
                near_str = "、".join(
                    f"{name}(约{int(round(dist))}m/步行{max(1, round(dist / 70))}分钟)"
                    for dist, name in dists[:3]
                )
                facts.append(f"{spot}周边步行可达：{near_str}")

    # 2. 雨天 / 室内多跳筛选
    if want_rain:
        indoor_spots = [n for n in nodes.values() if n.get("type") == "spot" and n.get("indoor")]
        names = "、".join(n["id"] for n in indoor_spots)
        if names:
            facts.append(f"室内可避雨景点：{names}")
        for e in edges:
            if e["rel"] == "rain_alt" and (not mentioned_spots or e["src"] in mentioned_spots):
                _add_fact(e["src"], "雨天替代", e["dst"], e.get("note", ""))

    # 3. 适老化 + 室内/典故交叉多跳
    if want_elderly:
        friendly = [
            n["id"] for n in nodes.values()
            if n.get("type") == "spot" and n.get("elderly_friendly")
            and (not want_rain or n.get("indoor"))
        ]
        if friendly:
            facts.append(f"适老友好景点推荐：{'、'.join(friendly[:6])}")
        for e in edges:
            if e["rel"] in ("served_by", "near_facility") and e["dst"] in ("景区观光车", "无障碍通道"):
                _add_fact(e["src"], e["rel"], e["dst"], e.get("note", ""))

    # 4. 演艺场次关联
    if want_show:
        for e in edges:
            if e["rel"] == "hosts_show":
                sn = nodes.get(e["dst"], {})
                _add_fact(e["src"], "演艺项目", e["dst"], sn.get("summary", ""))

    # 5. 餐饮/素斋关联
    if want_food:
        for e in edges:
            if e["dst"] == "灵山素斋馆":
                sn = nodes.get("灵山素斋馆", {})
                _add_fact(e["src"], "餐饮配套", e["dst"], sn.get("summary", ""))

    # 6. 文化典故主题聚合
    if want_story and not mentioned_spots:
        story_spots = [
            e["src"] for e in edges
            if e["rel"] == "belongs_theme" and e["dst"] == "佛教艺术与典故"
            and (not want_rain or nodes.get(e["src"], {}).get("indoor"))
            and (not want_elderly or nodes.get(e["src"], {}).get("elderly_friendly"))
        ]
        if story_spots:
            facts.append(f"符合『文化典故』主题的景点：{'、'.join(story_spots)}")

    # 英文关键词轻量提示
    if "indoor" in q_low and not want_rain:
        indoor_spots = [n["id"] for n in nodes.values() if n.get("type") == "spot" and n.get("indoor")]
        if indoor_spots:
            facts.append(f"Indoor spots: {', '.join(indoor_spots)}")

    return {
        "facts": facts,
        "triples": matched_triples,
        "mentioned_spots": mentioned_spots,
        "context": "\n".join(f"- {f}" for f in facts[:10]),
    }
