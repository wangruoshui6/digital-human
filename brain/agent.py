"""Agentic RAG 工具编排器。

替代单纯关键词 if/else 路由：根据游客问题与画像自动拆解并调用多个工具
（混合检索 / 知识图谱多跳查询 / 空间路径规划 / 天气感知），输出可解释的
tool_trace、citations 与结构化 route_plan，供前端展示与论文实验分析。
"""
from __future__ import annotations

import re
import time
from typing import Any, Callable

from brain.rag.knowledge_graph import query_graph
from brain.skills.route_recommender import list_interests, recommend

_RAIN_HINT_WORDS = ("雨", "雷", "雪", "阵雨")
_ELDERLY_WORDS = ("老人", "长辈", "父母", "爸妈", "爷爷", "奶奶", "轮椅", "腿脚")
_INDOOR_WORDS = ("室内", "避雨", "躲雨", "下雨", "雨天")
_SHOW_WORDS = ("演出", "表演", "演艺", "灯光秀", "场次", "吉祥颂", "几点")
_FOOD_WORDS = ("吃饭", "素斋", "餐厅", "吃什么", "饿")

_HOUR_RE = re.compile(r"(\d+(?:\.\d+)?)\s*(?:个)?小时")


def extract_duration_hours(text: str, default: int = 4) -> int:
    lowered = (text or "").lower()
    m = _HOUR_RE.search(text or "")
    if m:
        val = max(1, min(12, int(round(float(m.group(1))))))
        return val
    if any(w in lowered for w in ("一天", "一日", "全天", "full day", "one day")):
        return 8
    if any(w in text for w in ("半天", "半日", "half day")):
        return 4
    return default


def extract_interest(text: str, profile: dict[str, Any] | None = None) -> str:
    for tag in list_interests():
        if tag in (text or ""):
            return tag
    if profile and profile.get("interests"):
        return profile["interests"][-1]
    return "综合"


def plan_tools(
    text: str,
    has_image: bool,
    wants_locate: bool,
    wants_route: bool,
    wants_rag: bool,
    weather: str = "",
    profile: dict[str, Any] | None = None,
) -> list[str]:
    """根据多维信号决定需要协同执行的工具列表（支持单轮多工具串联）。"""
    tools: list[str] = []
    q = text or ""
    if has_image and wants_locate:
        return ["locate_by_photo"]
    if has_image:
        return ["locate_by_photo", "search_knowledge"]
    if wants_locate:
        return ["locate_by_photo"]

    needs_weather = any(w in q for w in ("天气", "下雨", "雨天", "冷不冷", "热不热")) or wants_route or wants_rag
    if needs_weather:
        tools.append("get_weather_context")

    if wants_route:
        tools.append("plan_route")

    need_kg = (
        any(w in q for w in _ELDERLY_WORDS + _INDOOR_WORDS + _SHOW_WORDS + _FOOD_WORDS)
        or (wants_route and wants_rag)
        or any(w in weather for w in _RAIN_HINT_WORDS)
    )
    if need_kg:
        tools.append("query_scenic_graph")

    if wants_rag or (not wants_route and any(w in q for w in _SHOW_WORDS + _FOOD_WORDS)):
        tools.append("search_knowledge")

    # 保底：纯问候走轻量对话（空工具集）
    return tools


def run_compound_agent(
    text: str,
    profile: dict[str, Any],
    history: str,
    weather: str,
    wants_route: bool,
    wants_rag: bool,
    retrieve_fn: Callable[..., dict[str, Any]],
    llm_fn: Callable[[str], str],
    route_fn: Callable[..., dict[str, Any]] = recommend,
    kg_fn: Callable[..., dict[str, Any]] = query_graph,
) -> dict[str, Any]:
    """执行多工具 Agentic 编排（例如：下雨天带老人半天怎么逛？门票多少钱？）。"""
    t_total = time.time()
    trace: list[dict[str, Any]] = []
    stage_timings: dict[str, float] = {}

    prefer_indoor = any(w in text for w in _INDOOR_WORDS) or any(w in weather for w in _RAIN_HINT_WORDS)
    elderly_friendly = any(w in text for w in _ELDERLY_WORDS) or profile.get("companion") == "老人"
    interest = extract_interest(text, profile=profile)
    duration = extract_duration_hours(text, default=4)
    visited = profile.get("visited", [])

    planned = plan_tools(
        text=text, has_image=False, wants_locate=False,
        wants_route=wants_route, wants_rag=wants_rag,
        weather=weather, profile=profile,
    )

    sections: list[str] = []
    citations: list[dict[str, Any]] = []
    route_plan: dict[str, Any] | None = None
    graph_facts: list[str] = []
    confidence = "medium"
    knowledge_gap = False

    if "get_weather_context" in planned and weather:
        trace.append({"tool": "get_weather_context", "summary": weather[:48], "ms": 0})
        sections.append(weather)

    if "plan_route" in planned:
        t0 = time.time()
        route_plan = route_fn(
            interest=interest,
            duration_hours=duration,
            visited=visited,
            prefer_indoor=prefer_indoor,
            elderly_friendly=elderly_friendly,
        )
        ms = round((time.time() - t0) * 1000, 1)
        stage_timings["route_ms"] = ms
        spots_summary = " → ".join(p["name"] for p in route_plan.get("route", [])) or "暂无"
        trace.append({
            "tool": "plan_route",
            "summary": f"{duration}h/{interest} · 步行约{route_plan.get('walk_km', 0)}km：{spots_summary}",
            "ms": ms,
        })
        route_lines = "\n".join(
            f"- {i+1}. {p['name']}（约{p['dwell_min']}分钟，{'室内' if p.get('indoor') else '室外'}，{p['reason']}）"
            for i, p in enumerate(route_plan.get("route", []))
        )
        sections.append(
            f"【空间优化路线（步行总计约{route_plan.get('walk_km', 0)}km/{route_plan.get('walk_min', 0)}分钟）】\n{route_lines}"
        )

    if "query_scenic_graph" in planned:
        t0 = time.time()
        kg_res = kg_fn(text, weather=weather)
        ms = round((time.time() - t0) * 1000, 1)
        stage_timings["graph_ms"] = ms
        graph_facts = kg_res.get("facts", [])
        if graph_facts:
            trace.append({
                "tool": "query_scenic_graph",
                "summary": f"命中 {len(graph_facts)} 条图谱多跳事实",
                "ms": ms,
            })
            sections.append("【知识图谱关系】\n" + kg_res.get("context", ""))

    if "search_knowledge" in planned:
        t0 = time.time()
        rag_res = retrieve_fn(text, history=history, extra_hint=weather)
        ms = round((time.time() - t0) * 1000, 1)
        stage_timings["rag_ms"] = ms
        citations = rag_res.get("citations", [])
        confidence = rag_res.get("confidence", "medium")
        knowledge_gap = bool(rag_res.get("knowledge_gap", False))
        trace.append({
            "tool": "search_knowledge",
            "summary": f"Hybrid 召回 {len(citations)} 条（置信度: {confidence}）",
            "ms": ms,
        })
        if rag_res.get("answer") and not wants_route:
            return {
                "reply": rag_res["answer"],
                "citations": citations,
                "tool_trace": trace,
                "route_plan": route_plan,
                "graph_facts": graph_facts,
                "confidence": confidence,
                "knowledge_gap": knowledge_gap,
                "stage_timings": stage_timings,
                "intent": "agent" if len(trace) >= 2 else "rag",
            }
        if rag_res.get("answer"):
            sections.append(f"【知识库核查结论】\n{rag_res['answer']}")

    prompt = (
        "你是无锡灵山胜境景区的智能导游数字人。\n"
        "请综合下方工具返回的真实结果，用亲切自然的口语一次性回答游客问题：\n"
        "1. 严格以工具返回的数据、路线与票务事实为准，绝不编造；\n"
        "2. 路线请按给定顺路顺序串联，标注室内外/适老化提示；\n"
        "3. 简洁流畅、适合语音播报（控制在 180 字以内）；\n"
        "4. 若游客用英文提问，请用英文作答。\n\n"
        + "\n\n".join(sections)
        + (f"\n\n{history}" if history else "")
        + f"\n\n【游客提问】{text}"
    )
    t_llm = time.time()
    reply = llm_fn(prompt)
    stage_timings["synthesis_ms"] = round((time.time() - t_llm) * 1000, 1)
    stage_timings["agent_total_ms"] = round((time.time() - t_total) * 1000, 1)

    return {
        "reply": reply,
        "citations": citations,
        "tool_trace": trace,
        "route_plan": route_plan,
        "graph_facts": graph_facts,
        "confidence": confidence,
        "knowledge_gap": knowledge_gap,
        "stage_timings": stage_timings,
        "intent": "agent",
    }
