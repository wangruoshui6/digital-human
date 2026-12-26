"""景区导览数字人 核心流水线（Agentic RAG + 混合检索 + 空间路线 + 画像记忆）。

处理用户输入 → 画像更新 → 工具编排（单意图快速通路 / 复合多工具 Agent 通路）→ LiveTalking 推流。
"""
from __future__ import annotations

import json
import time
from typing import Any, Iterator

from brain.adapter.livetalking_bridge import send_text
from brain.agent import extract_duration_hours, extract_interest, run_compound_agent
from brain.llm_client import chat, chat_stream, iter_sentences
from brain.skills.route_recommender import get_poi_coords

# ── POI 坐标库（统一从 scenic_pois.json 读取，保留常量导出兼容旧引用）─────────
POI_COORDS: dict[str, tuple[float, float]] = get_poi_coords() or {
    "灵山大佛": (120.0964, 31.4303),
    "梵宫": (120.1024, 31.4289),
    "五印坛城": (120.1030, 31.4248),
    "九龙灌浴": (120.1001, 31.4248),
    "拈花湾": (120.0765, 31.4193),
    "天下第一掌": (120.0970, 31.4295),
    "曼飞龙塔": (120.0990, 31.4300),
    "灵山博物馆": (120.1000, 31.4230),
    "百子戏弥勒": (120.1020, 31.4265),
    "阿育王柱": (120.1030, 31.4280),
    "灵山花海": (120.1030, 31.4220),
    "禅意小镇": (120.0775, 31.4180),
}

# ── 意图识别（作为 Agent 快速路由信号）─────────────────────────────────

ROUTE_KEYWORDS = [
    "路线", "怎么逛", "怎么玩", "一日游", "半日游",
    "先去", "再去", "游览顺序", "下一站", "route", "itinerary", "day trip",
]
ROUTE_COMBO_KEYWORDS = ["推荐", "行程", "规划", "recommend"]
ROUTE_CONTEXT = ["路线", "游览", "逛", "玩", "route", "itinerary", "tour"]

RAG_KEYWORDS = [
    "历史", "文化", "特色", "介绍", "背景", "典故", "传说",
    "门票", "价格", "开放", "时间", "怎么去", "地址",
    "建筑", "佛像", "佛教", "禅", "景点", "灵山",
    "大佛", "梵宫", "拈花湾", "坛城", "九龙",
    "消费", "预算", "花费", "费用", "多少钱", "玩几天",
    "演出", "表演", "素斋", "餐厅", "几点", "室内", "老人",
    "ticket", "price", "history", "buddha", "lingshan",
    "nianhua", "how tall", "how much", "how to get",
    "opening", "what to do", "grand buddha", "dragon",
]

LOCATE_KEYWORDS = [
    "我在哪", "这是哪", "定位", "这里是什么地方", "我在哪里",
    "这是什么地方", "定位一下", "我在什么位置",
    "where am i", "where is this",
]

_RAIN_WORDS = ("雨", "雷", "雪", "避雨", "躲雨", "室内")
_ELDERLY_WORDS = ("老人", "长辈", "父母", "爸妈", "轮椅", "腿脚")


def _is_route_intent(text: str) -> bool:
    lowered = text.lower()
    has_core = any(k in lowered for k in ROUTE_KEYWORDS)
    has_combo = any(k in lowered for k in ROUTE_COMBO_KEYWORDS)
    route_context = any(k in lowered for k in ROUTE_CONTEXT)
    return has_core or (has_combo and route_context)


def _is_rag_intent(text: str) -> bool:
    lowered = text.lower()
    return any(k in lowered for k in RAG_KEYWORDS)


def _is_locate_intent(text: str) -> bool:
    lowered = text.lower()
    return any(k in lowered for k in LOCATE_KEYWORDS)


# ── 意图处理函数 ────────────────────────────────────────

def _handle_route(
    text: str,
    weather: str = "",
    visited: list[str] | None = None,
    prefer_indoor: bool = False,
    elderly_friendly: bool = False,
    return_meta: bool = False,
) -> Any:
    """处理路线推荐意图（空间 Haversine + 2-opt 路径优化）。天气只进入讲解。"""
    from brain.skills.route_recommender import recommend

    matched_interest = extract_interest(text)
    duration = extract_duration_hours(text, default=4)
    indoor_flag = prefer_indoor or any(w in text for w in _RAIN_WORDS) or any(w in weather for w in ("雨", "雷", "雪"))
    elderly_flag = elderly_friendly or any(w in text for w in _ELDERLY_WORDS)

    rec = recommend(
        interest=matched_interest,
        duration_hours=duration,
        visited=visited,
        prefer_indoor=indoor_flag,
        elderly_friendly=elderly_flag,
    )

    if not rec.get("route"):
        reply = chat(f"请为游客推荐一条游览路线。游客偏好：{text}")
        return {"reply": reply, "route_plan": rec} if return_meta else reply

    spots = "\n".join(
        f"- {p['name']}（约{p['dwell_min']}分钟，{'室内' if p.get('indoor') else '室外'}，{p['reason']}）"
        for p in rec["route"]
    )
    polish_prompt = (
        f"你是灵山胜境的真人导游。请根据以下经空间距离优化后的顺路景点列表，用亲切自然的口语为游客推荐一条"
        f"{rec['duration_hours']}小时『{matched_interest}』主题游览路线（步行总计约{rec.get('walk_km', 0)}公里）。\n\n"
        f"要求：\n"
        f"1. 用\"首先、接着、然后、最后\"等连接词按给定顺路顺序串联景点\n"
        f"2. 每个景点附带一句简短介绍（1句话，体现景点特色）\n"
        f"3. 总字数不超过 160 字\n"
        f"4. 语气热情但不过度，像真人导游在说话\n"
        f"5. 若游客用英文提问，用英文回答\n\n"
        f"景点列表：\n{spots}"
    )
    if weather:
        polish_prompt += f"\n{weather}"
    reply = chat(polish_prompt)
    return {"reply": reply, "route_plan": rec} if return_meta else reply


_rag_local = __import__("threading").local()


def _handle_rag(text: str, history: str = "", weather: str = "") -> str:
    """处理知识问答意图（Hybrid BM25+BGE-M3 + GraphRAG）。兼容旧返回类型 str，同时通过线程局部保留溯源元数据。"""
    from brain.rag.retriever import answer_with_rag

    result = answer_with_rag(text, history=history, extra_hint=weather)
    _rag_local.meta = result
    return result["answer"]


def _handle_rag_detailed(text: str, history: str = "", weather: str = "") -> dict[str, Any]:
    from brain.rag.retriever import answer_with_rag

    return answer_with_rag(text, history=history, extra_hint=weather)


def _handle_chat(text: str, image_path: str | None = None, image_base64: str | None = None, history: str = "") -> str:
    if history:
        text = f"{history}\n【当前问题】{text}"
    return chat(text, image_path=image_path, image_base64=image_base64)


def _handle_photo(text: str, image_base64: str, history: str = "") -> str:
    prompt = text.strip() if text.strip() else "请识别这张照片中的景点，并为我详细介绍"
    full_prompt = (
        "这张照片是游客在灵山胜境景区（无锡太湖之滨）拍摄的。"
        "请仔细观察照片内容，识别这是哪个景点（如灵山大佛、灵山梵宫、拈花湾、"
        "九龙灌浴、五印坛城、天下第一掌等），然后以数字人导游的身份，"
        "用亲切自然的口语为游客详细介绍这个景点。"
        "如果照片中没有明显的景区地标，请根据照片中的可见元素"
        "（建筑风格、佛像、自然景观、标识物等）推测可能的景点并推荐游览信息。"
        f"\n\n游客说：{prompt}"
    )
    if history:
        full_prompt = f"{history}\n{full_prompt}"
    return chat(full_prompt, image_base64=image_base64)


def _handle_locate(text: str, image_base64: str) -> dict[str, Any]:
    poi_list = "\n".join(f"- {name}" for name in POI_COORDS)
    prompt = text.strip() if text.strip() else "这里是灵山胜境的哪个位置？"
    full_prompt = (
        "这张照片是游客在灵山胜境景区拍摄的。请仔细观察照片中的地标、建筑、"
        "雕塑、自然景观等视觉特征，判断这是景区的哪个具体位置。\n\n"
        f"景区有以下景点：\n{poi_list}\n\n"
        "请用JSON格式回复（只返回JSON，不要其他文字）：\n"
        '{"landmark":"景点名称","message":"用一句话告诉游客他在哪里，距哪个景点最近"}\n\n'
        f"游客说：{prompt}"
    )
    raw = chat(full_prompt, image_base64=image_base64)
    landmark, message = "", raw
    try:
        raw_clean = raw.strip()
        if "```" in raw_clean:
            raw_clean = raw_clean.split("```")[1]
            if raw_clean.startswith("json"):
                raw_clean = raw_clean[4:]
            raw_clean = raw_clean.strip()
        data = json.loads(raw_clean)
        landmark = data.get("landmark", "")
        message = data.get("message", raw)
    except (json.JSONDecodeError, IndexError):
        for name in POI_COORDS:
            if name in raw:
                landmark = name
                break
    lng, lat = POI_COORDS.get(landmark, (None, None))
    return {"reply": message, "landmark": landmark, "lat": lat, "lng": lng}


_weather_memo = {"text": "", "ts": 0.0}


def _get_weather_context() -> str:
    """获取当前天气简报。成功结果按配置缓存；失败不缓存。"""
    try:
        import os
        import urllib.request
        from pathlib import Path
        import yaml

        cfg_path = Path(__file__).parent / "config" / "settings.yaml"
        cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))["weather"]
        cache_sec = int(cfg.get("cache_minutes", 30)) * 60
        now = time.time()
        if _weather_memo["text"] and now - _weather_memo["ts"] < cache_sec:
            return _weather_memo["text"]
        api_key = os.getenv(cfg["api_key_env"], "")
        if not api_key:
            return ""
        lat, lng = cfg["lat"], cfg["lng"]
        url = (
            f"https://api.openweathermap.org/data/2.5/weather?"
            f"lat={lat}&lon={lng}&appid={api_key}&units=metric&lang=zh_cn"
        )
        with urllib.request.urlopen(url, timeout=3) as resp:
            raw = json.loads(resp.read())
        cond = raw["weather"][0]["description"]
        temp = round(raw["main"]["temp"])
        text = (
            f"【今日天气】{cond}，温度{temp}°C。"
            "如涉及户外景点（九龙灌浴、大佛登顶、拈花湾夜游等），"
            "请主动提醒游客天气影响并推荐室内替代（梵宫、博物馆等）。"
        )
        _weather_memo["text"] = text
        _weather_memo["ts"] = now
        return text
    except Exception:
        return ""


# ── 主入口 ──────────────────────────────────────────────

def handle_user_input(
    text: str,
    image_path: str | None = None,
    image_base64: str | None = None,
    sessionid: str = "",
) -> dict[str, Any]:
    """完整链路：画像提取 → 单意图/复合 Agent 路由 → LiveTalking 推流。"""
    t0 = time.time()
    from brain.memory import add as mem_add, get_context, get_profile

    history = get_context(sessionid)
    profile = get_profile(sessionid)
    has_image = bool(image_path or image_base64)
    wants_locate = _is_locate_intent(text)
    wants_route = _is_route_intent(text)
    wants_rag = _is_rag_intent(text)

    citations: list[dict[str, Any]] = []
    tool_trace: list[dict[str, Any]] = []
    route_plan: dict[str, Any] | None = None
    confidence = "medium"
    knowledge_gap = False
    stage_timings: dict[str, float] = {}

    if has_image and wants_locate:
        intent = "locate"
        result = _handle_locate(text, image_base64=image_base64 or "")
        tool_trace.append({"tool": "locate_by_photo", "summary": result.get("landmark") or "未识别", "ms": 0})
    elif has_image:
        intent = "photo"
        result = {"reply": _handle_photo(text, image_base64=image_base64 or "", history=history)}
        tool_trace.append({"tool": "locate_by_photo", "summary": "拍照识景讲解", "ms": 0})
    elif wants_locate:
        intent = "locate"
        result = _handle_locate(text, image_base64="")
        tool_trace.append({"tool": "locate_by_photo", "summary": result.get("landmark") or "文本定位", "ms": 0})
    elif wants_route and wants_rag and (
        any(w in text for w in ("门票", "价格", "多少钱", "预算", "开放", "几点", "演出", "素斋", "老人", "下雨", "室内"))
    ):
        # 复合多意图请求 → 启动 Agentic 多工具协同编排
        weather_ctx = _get_weather_context()
        agent_res = run_compound_agent(
            text=text,
            profile=profile,
            history=history,
            weather=weather_ctx,
            wants_route=True,
            wants_rag=True,
            retrieve_fn=_handle_rag_detailed,
            llm_fn=chat,
        )
        intent = agent_res["intent"]
        result = {"reply": agent_res["reply"]}
        citations = agent_res.get("citations", [])
        tool_trace = agent_res.get("tool_trace", [])
        route_plan = agent_res.get("route_plan")
        confidence = agent_res.get("confidence", "medium")
        knowledge_gap = bool(agent_res.get("knowledge_gap", False))
        stage_timings = agent_res.get("stage_timings", {})
    elif wants_route:
        intent = "route"
        weather_ctx = _get_weather_context()
        t_r = time.time()
        # 兼容单元测试直接 mock _handle_route；真实运行额外携带空间优化后的 route_plan
        route_plan_holder: dict[str, Any] = {}
        reply_or_dict = _handle_route(text, weather=weather_ctx)
        if isinstance(reply_or_dict, dict):
            result = {"reply": reply_or_dict["reply"]}
            route_plan = reply_or_dict.get("route_plan")
        else:
            result = {"reply": reply_or_dict}
            try:
                from brain.skills.route_recommender import recommend
                indoor_flag = any(w in text for w in _RAIN_WORDS) or any(w in weather_ctx for w in ("雨", "雷", "雪"))
                elderly_flag = any(w in text for w in _ELDERLY_WORDS) or profile.get("companion") == "老人"
                route_plan = recommend(
                    interest=extract_interest(text, profile=profile),
                    duration_hours=extract_duration_hours(text, default=4),
                    visited=profile.get("visited", []),
                    prefer_indoor=indoor_flag,
                    elderly_friendly=elderly_flag,
                )
            except Exception:
                route_plan = route_plan_holder or None
        stage_timings["route_ms"] = round((time.time() - t_r) * 1000, 1)
        tool_trace.append({"tool": "plan_route", "summary": "Haversine+2-opt 空间路径规划", "ms": stage_timings["route_ms"]})
    elif wants_rag:
        intent = "rag"
        weather_ctx = _get_weather_context()
        t_r = time.time()
        _rag_local.meta = None
        # 兼容单元测试直接 mock _handle_rag
        rag_out = _handle_rag(text, history=history, weather=weather_ctx)
        result = {"reply": rag_out}
        meta = getattr(_rag_local, "meta", None)
        if isinstance(meta, dict):
            citations = meta.get("citations", [])
            confidence = meta.get("confidence", "medium")
            knowledge_gap = bool(meta.get("knowledge_gap", False))
            if meta.get("graph_facts"):
                tool_trace.append({"tool": "query_scenic_graph", "summary": f"命中 {len(meta['graph_facts'])} 条图谱关系", "ms": 0})
        stage_timings["rag_ms"] = round((time.time() - t_r) * 1000, 1)
        tool_trace.append({"tool": "search_knowledge", "summary": f"Hybrid BM25+BGE-M3 召回 {len(citations)} 条（置信度: {confidence}）", "ms": stage_timings["rag_ms"]})
    else:
        intent = "chat"
        result = {"reply": _handle_chat(text, image_path=image_path, history=history)}

    reply = result.get("reply", "")

    if sessionid:
        mem_add(sessionid, "user", text)
        mem_add(sessionid, "assistant", reply)
        profile = get_profile(sessionid)

    t_tts = time.time()
    delivered = False
    if sessionid:
        delivered = bool(send_text(reply, sessionid))
    stage_timings["delivery_ms"] = round((time.time() - t_tts) * 1000, 1)

    return {
        "reply": reply,
        "delivered": delivered,
        "latency_sec": round(time.time() - t0, 2),
        "intent": intent,
        "landmark": result.get("landmark", ""),
        "lat": result.get("lat"),
        "lng": result.get("lng"),
        "citations": citations,
        "tool_trace": tool_trace,
        "route_plan": route_plan,
        "profile": profile,
        "knowledge_gap": knowledge_gap,
        "confidence": confidence,
        "stage_timings": stage_timings,
    }


def stream_user_input(
    text: str,
    image_path: str | None = None,
    image_base64: str | None = None,
    sessionid: str = "",
) -> Iterator[dict[str, Any]]:
    """SSE 流式问答流水线：检索/规划 → 流式 token → 首句立即送 TTS/LiveTalking → 引用溯源。"""
    t0 = time.time()
    from brain.memory import add as mem_add, get_context, get_profile
    from brain.rag.knowledge_graph import query_graph
    from brain.rag.retriever import _build_citations, _confidence_label, _expand_query, build_rag_prompt, retrieve

    history = get_context(sessionid)
    profile = get_profile(sessionid)
    has_image = bool(image_path or image_base64)
    wants_locate = _is_locate_intent(text)
    wants_route = _is_route_intent(text)
    wants_rag = _is_rag_intent(text)

    # 图片/定位/复合请求走结构化管线后一次性推送
    if has_image or wants_locate or wants_route:
        res = handle_user_input(text=text, image_path=image_path, image_base64=image_base64, sessionid=sessionid)
        for t in res.get("tool_trace", []):
            yield {"event": "tool", "data": t}
        if res.get("route_plan"):
            yield {"event": "route", "data": res["route_plan"]}
        if res.get("reply"):
            yield {"event": "delta", "data": {"text": res["reply"]}}
        if res.get("citations"):
            yield {"event": "citations", "data": {"items": res["citations"], "confidence": res.get("confidence", "medium")}}
        yield {"event": "done", "data": res}
        return

    citations: list[dict[str, Any]] = []
    tool_trace: list[dict[str, Any]] = []
    confidence = "medium"
    knowledge_gap = False
    stage_timings: dict[str, float] = {}
    weather_ctx = _get_weather_context() if wants_rag else ""

    if wants_rag:
        intent = "rag"
        yield {"event": "stage", "data": {"stage": "retrieving", "label": "正在检索本地知识库与图谱..."}}
        t_r = time.time()
        expanded_q, disambig_hint = _expand_query(text)
        hits = retrieve(expanded_q, top_k=6, mode="hybrid")
        kg_res = query_graph(text, weather=weather_ctx)
        ms = round((time.time() - t_r) * 1000, 1)
        stage_timings["retrieval_ms"] = ms
        citations = _build_citations(hits)
        confidence, knowledge_gap = _confidence_label(hits)
        t_info = {"tool": "search_knowledge", "summary": f"Hybrid 召回 {len(citations)} 条（置信度: {confidence}）", "ms": ms}
        tool_trace.append(t_info)
        yield {"event": "tool", "data": t_info}
        if kg_res.get("facts"):
            kg_info = {"tool": "query_scenic_graph", "summary": f"命中 {len(kg_res['facts'])} 条图谱关联", "ms": 0}
            tool_trace.append(kg_info)
            yield {"event": "tool", "data": kg_info}
        prompt = build_rag_prompt(
            text, hits, history=history, extra_hint=weather_ctx,
            graph_context=kg_res.get("context", ""), disambig_hint=disambig_hint,
        )
    else:
        intent = "chat"
        prompt = f"{history}\n【当前问题】{text}" if history else text

    yield {"event": "stage", "data": {"stage": "generating", "label": "正在生成讲解..."}}
    t_gen = time.time()
    ttft_ms: float | None = None
    first_audio_ms: float | None = None
    full_reply_parts: list[str] = []
    delivered_any = False

    try:
        for kind, payload in iter_sentences(chat_stream(prompt)):
            if kind == "delta":
                if ttft_ms is None:
                    ttft_ms = round((time.time() - t0) * 1000, 1)
                full_reply_parts.append(payload)
                yield {"event": "delta", "data": {"text": payload}}
            elif kind == "sentence":
                if sessionid:
                    ok = bool(send_text(payload, sessionid))
                    delivered_any = delivered_any or ok
                    if first_audio_ms is None:
                        first_audio_ms = round((time.time() - t0) * 1000, 1)
                yield {"event": "sentence", "data": {"text": payload}}
    except Exception:
        if not full_reply_parts:
            fallback_reply = chat(prompt)
            full_reply_parts.append(fallback_reply)
            yield {"event": "delta", "data": {"text": fallback_reply}}
            if sessionid:
                delivered_any = bool(send_text(fallback_reply, sessionid))

    reply = "".join(full_reply_parts)
    stage_timings["generation_ms"] = round((time.time() - t_gen) * 1000, 1)
    if ttft_ms is not None:
        stage_timings["ttft_ms"] = ttft_ms
    if first_audio_ms is not None:
        stage_timings["first_audio_ms"] = first_audio_ms

    if sessionid:
        mem_add(sessionid, "user", text)
        mem_add(sessionid, "assistant", reply)
        profile = get_profile(sessionid)

    if citations:
        yield {"event": "citations", "data": {"items": citations, "confidence": confidence}}

    yield {
        "event": "done",
        "data": {
            "reply": reply,
            "delivered": delivered_any,
            "latency_sec": round(time.time() - t0, 2),
            "intent": intent,
            "citations": citations,
            "tool_trace": tool_trace,
            "profile": profile,
            "knowledge_gap": knowledge_gap,
            "confidence": confidence,
            "stage_timings": stage_timings,
        },
    }
