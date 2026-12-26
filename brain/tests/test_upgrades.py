"""新增核心升级模块离线单元测试（Hybrid BM25+RRF、GraphRAG、空间2-opt路线、画像记忆、Agentic多工具编排、流式切句、方面级情感与盲区告警）。"""
from datetime import datetime
from types import SimpleNamespace

from brain.adapter.livetalking_bridge import interrupt_talk
from brain.agent import plan_tools, run_compound_agent
from brain.llm_client import iter_sentences
from brain.memory import add, clear, format_profile, get_context, get_profile
from brain.rag.evaluate import _hit_keywords, _is_abstained
from brain.rag.hybrid import BM25Index, rrf_fuse
from brain.rag.knowledge_graph import query_graph
from brain.skills.route_recommender import optimize_order, recommend

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "admin" / "backend"))
from app.analyzer import aspect_sentiment, classify_sentiment, knowledge_gaps  # noqa: E402


class TestHybridRetrieval:
    def test_bm25_exact_number_recall(self):
        docs = [
            {"id": "1", "text": "灵山大佛通高88米，是露天青铜释迦牟尼立像。", "source": "a.txt"},
            {"id": "2", "text": "灵山梵宫是一座融合木雕与壁画的佛教艺术殿堂。", "source": "b.txt"},
            {"id": "3", "text": "天下第一掌高11.7米，是灵山大佛右手的复制品。", "source": "c.txt"},
        ]
        idx = BM25Index(docs)
        hits = idx.search("天下第一掌 11.7米", top_k=2)
        assert hits and hits[0]["id"] == "3"
        assert hits[0]["bm25_score"] == 1.0

    def test_rrf_fuse_promotes_overlap(self):
        dense = [
            {"text": "灵山大佛高88米", "source": "a.txt", "score": 0.9},
            {"text": "梵宫很壮观", "source": "b.txt", "score": 0.7},
        ]
        sparse = [
            {"text": "梵宫很壮观", "source": "b.txt", "bm25_score": 1.0},
            {"text": "门票价格说明", "source": "c.txt", "bm25_score": 0.6},
        ]
        fused = rrf_fuse(dense, sparse, top_k=3)
        # 两者都命中的“梵宫很壮观”应获得最高 RRF 并标记 mode=hybrid
        assert fused[0]["text"] == "梵宫很壮观"
        assert fused[0]["mode"] == "hybrid"


class TestKnowledgeGraph:
    def test_rain_and_elderly_multihop(self):
        res = query_graph("下雨天适合带老人去哪些室内景点听典故？")
        assert res["facts"]
        ctx = res["context"]
        assert "梵宫" in ctx
        assert "灵山博物馆" in ctx

    def test_show_and_food_edges(self):
        res = query_graph("梵宫旁边有什么素斋和演出？")
        ctx = res["context"]
        assert "灵山吉祥颂" in ctx
        assert "灵山素斋馆" in ctx


class TestSpatialRoute:
    def test_optimize_order_has_coords_and_no_backtrack_explosion(self):
        rec = recommend(interest="佛教文化", duration_hours=4, prefer_indoor=True, elderly_friendly=True)
        assert rec["route"]
        assert rec["walk_km"] >= 0
        assert all("lat" in p and "lng" in p for p in rec["route"])
        assert rec["weather_adapted"] is True
        assert rec["elderly_adapted"] is True

    def test_visited_spots_skipped(self):
        rec = recommend(interest="佛教文化", duration_hours=4, visited=["灵山大佛", "梵宫"])
        names = {p["name"] for p in rec["route"]}
        assert "灵山大佛" not in names
        assert "梵宫" not in names

    def test_2opt_preserves_all_nodes(self):
        sample = [
            {"name": "A", "lat": 31.430, "lng": 120.096},
            {"name": "B", "lat": 31.419, "lng": 120.076},
            {"name": "C", "lat": 31.429, "lng": 120.102},
            {"name": "D", "lat": 31.422, "lng": 120.103},
        ]
        out = optimize_order(sample, start_poi="A")
        assert out[0]["name"] == "A"
        assert {p["name"] for p in out} == {"A", "B", "C", "D"}


class TestProfileMemory:
    def test_extracts_companion_visited_budget_interest(self):
        sid = "prof_test_1"
        clear(sid)
        add(sid, "user", "我带父母来玩，已经去过灵山大佛了，喜欢建筑，预算500元")
        prof = get_profile(sid)
        assert prof["companion"] == "老人"
        assert "灵山大佛" in prof["visited"]
        assert "建筑" in prof["interests"]
        assert prof["budget"] == "500元"
        assert "游客画像" in format_profile(sid)
        assert "灵山大佛" in get_context(sid)
        clear(sid)


class TestAgentAndStreaming:
    def test_plan_tools_compound(self):
        tools = plan_tools(
            text="下雨天带老人半天怎么逛？门票多少钱？",
            has_image=False, wants_locate=False,
            wants_route=True, wants_rag=True,
            weather="【今日天气】小雨",
        )
        assert "plan_route" in tools
        assert "query_scenic_graph" in tools
        assert "search_knowledge" in tools

    def test_run_compound_agent_trace_and_citations(self):
        res = run_compound_agent(
            text="下雨天带老人半天怎么逛？门票多少钱？",
            profile={"companion": "老人", "visited": ["灵山大佛"], "interests": ["历史"]},
            history="",
            weather="【今日天气】小雨",
            wants_route=True,
            wants_rag=True,
            retrieve_fn=lambda q, **kw: {
                "answer": "成人门票以景区公告为准。",
                "citations": [{"index": 1, "source": "ticket.txt", "snippet": "票务信息", "score": 0.88, "mode": "hybrid"}],
                "confidence": "high",
                "knowledge_gap": False,
            },
            llm_fn=lambda prompt: "建议先逛梵宫，再去灵山博物馆，全程室内适老。",
        )
        assert res["intent"] == "agent"
        assert len(res["tool_trace"]) >= 3
        assert res["route_plan"] is not None
        assert res["citations"][0]["source"] == "ticket.txt"
        assert "灵山大佛" not in [p["name"] for p in res["route_plan"]["route"]]

    def test_iter_sentences_emits_first_sentence_early(self):
        tokens = ["灵山大佛", "高88米。", "它位于", "无锡太湖畔！"]
        evts = list(iter_sentences(iter(tokens), min_chars=5))
        sents = [p for k, p in evts if k == "sentence"]
        assert sents == ["灵山大佛高88米。", "它位于无锡太湖畔！"]


class TestAdminAnalyticsAndEval:
    def test_negation_aware_sentiment(self):
        assert classify_sentiment("票价不算贵，很值得") == "pos"
        assert classify_sentiment("一点也不好玩") == "neg"
        assert classify_sentiment("不是很满意") == "neg"
        assert classify_sentiment("大佛很震撼") == "pos"

    def test_aspect_sentiment_and_gaps(self):
        logs = [
            SimpleNamespace(content="门票不算贵，值回票价", sentiment="pos", extra={}, created_at=datetime(2026, 12, 26, 10, 0)),
            SimpleNamespace(content="灵山素斋怎么预订", sentiment="neu", extra={"knowledge_gap": True, "confidence": "low"}, created_at=datetime(2026, 12, 26, 11, 0)),
            SimpleNamespace(content="灵山素斋怎么预订", sentiment="neu", extra={"knowledge_gap": True, "confidence": "low"}, created_at=datetime(2026, 12, 26, 12, 0)),
        ]
        aspects = aspect_sentiment(logs)
        ticket = next(a for a in aspects if a["aspect"] == "门票价格")
        assert ticket["total"] == 1 and ticket["pos"] == 1 and ticket["score"] == 100.0
        gaps = knowledge_gaps(logs)
        assert gaps[0]["question"] == "灵山素斋怎么预订"
        assert gaps[0]["count"] == 2

    def test_eval_negation_guard_and_abstention(self):
        assert _hit_keywords("灵山大佛不是88米", ["88米"]) is False
        assert _hit_keywords("灵山大佛通高88米", ["88米"]) is True
        assert _is_abstained("这个问题我需要查一下，您可以换个问题试试") is True

    def test_interrupt_talk_handles_offline(self):
        assert interrupt_talk("") is False
