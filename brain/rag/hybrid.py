"""混合检索模块 —— BM25 稀疏词法检索 + BGE-M3 稠密向量检索 + RRF 融合。

纯 Python + jieba 实现 BM25Okapi（无需额外安装 rank_bm25），
当本地存在 Cross-Encoder 时支持可选重排（RERANK_ENABLED=1）。
"""
from __future__ import annotations

import math
import os
import re
from collections import Counter
from typing import Any

import jieba

_TOKEN_RE = re.compile(r"[\u4e00-\u9fff]+|[a-zA-Z0-9]+(?:\.[0-9]+)?")
_DOMAIN_WORDS = (
    "灵山胜境", "灵山大佛", "灵山梵宫", "梵宫", "五印坛城", "九龙灌浴",
    "天下第一掌", "拈花湾", "曼飞龙塔", "灵山博物馆", "百子戏弥勒",
    "阿育王柱", "灵山花海", "禅意小镇", "施无畏印", "施与愿印", "吉祥颂",
    "素斋馆", "开放时间", "门票价格",
)
for _w in _DOMAIN_WORDS:
    jieba.add_word(_w)

_STOP_TOKENS = {
    "的", "了", "在", "是", "我", "有", "和", "就", "不", "也", "很",
    "到", "说", "要", "去", "你", "吗", "吧", "啊", "呢", "呀", "请问",
    "什么", "怎么", "如何", "哪个", "多少", "一下", "可以", "这个", "那个",
}

_RERANKER = None
_RERANKER_FAILED = False


def tokenize(text: str) -> list[str]:
    """中英文混合分词，保留景区专有名词与数字指标（如 88、11.7、210）。"""
    if not text:
        return []
    tokens: list[str] = []
    for seg in _TOKEN_RE.findall(text.lower()):
        if seg.isascii():
            tokens.append(seg)
        else:
            for w in jieba.cut_for_search(seg):
                w = w.strip()
                if w and w not in _STOP_TOKENS:
                    tokens.append(w)
    return tokens


class BM25Index:
    """轻量内存 BM25Okapi 索引，支持对景区语料做精确词项与数字召回。"""

    def __init__(self, docs: list[dict[str, Any]], k1: float = 1.5, b: float = 0.75):
        self.docs = docs
        self.k1 = k1
        self.b = b
        self._doc_tokens: list[list[str]] = [tokenize(d.get("text", "")) for d in docs]
        self._doc_lens: list[int] = [len(t) for t in self._doc_tokens]
        self._avgdl: float = sum(self._doc_lens) / len(docs) if docs else 0.0
        self._tfs: list[Counter[str]] = [Counter(t) for t in self._doc_tokens]
        self._df: Counter[str] = Counter()
        for tf in self._tfs:
            for tok in tf:
                self._df[tok] += 1
        self._n = len(docs)

    def search(self, query: str, top_k: int = 10) -> list[dict[str, Any]]:
        q_tokens = tokenize(query)
        if not q_tokens or not self._n:
            return []
        scores: list[tuple[int, float]] = []
        for idx, tf in enumerate(self._tfs):
            dl = self._doc_lens[idx]
            if dl == 0:
                continue
            score = 0.0
            for qt in q_tokens:
                freq = tf.get(qt, 0)
                if freq == 0:
                    continue
                df = self._df.get(qt, 0)
                idf = math.log(1.0 + (self._n - df + 0.5) / (df + 0.5))
                denom = freq + self.k1 * (1.0 - self.b + self.b * dl / (self._avgdl or 1.0))
                score += idf * (freq * (self.k1 + 1.0)) / denom
            if score > 0:
                scores.append((idx, score))
        scores.sort(key=lambda x: x[1], reverse=True)
        if not scores:
            return []
        max_score = scores[0][1] or 1.0
        hits: list[dict[str, Any]] = []
        for idx, sc in scores[:top_k]:
            d = self.docs[idx]
            hits.append({
                "id": d.get("id", f"bm25_{idx}"),
                "text": d.get("text", ""),
                "source": d.get("source", ""),
                "bm25_raw": round(sc, 4),
                "bm25_score": round(sc / max_score, 4),
            })
        return hits


def rrf_fuse(
    dense_hits: list[dict[str, Any]],
    sparse_hits: list[dict[str, Any]],
    top_k: int = 6,
    k: int = 60,
    w_dense: float = 1.0,
    w_sparse: float = 0.85,
) -> list[dict[str, Any]]:
    """Reciprocal Rank Fusion (RRF) 融合稠密向量与稀疏 BM25 结果。"""
    merged: dict[str, dict[str, Any]] = {}

    def _key(item: dict[str, Any]) -> str:
        return item.get("text", "").strip()[:200]

    for rank, item in enumerate(dense_hits, start=1):
        key = _key(item)
        if not key:
            continue
        entry = merged.setdefault(key, {
            "text": item.get("text", ""),
            "source": item.get("source", ""),
            "dense_score": 0.0,
            "bm25_score": 0.0,
            "rrf_score": 0.0,
            "mode": "dense",
        })
        entry["dense_score"] = max(entry["dense_score"], float(item.get("score", 0.0)))
        entry["rrf_score"] += w_dense / (k + rank)

    for rank, item in enumerate(sparse_hits, start=1):
        key = _key(item)
        if not key:
            continue
        if key in merged:
            entry = merged[key]
            entry["mode"] = "hybrid"
        else:
            entry = {
                "text": item.get("text", ""),
                "source": item.get("source", ""),
                "dense_score": 0.0,
                "bm25_score": 0.0,
                "rrf_score": 0.0,
                "mode": "bm25",
            }
            merged[key] = entry
        entry["bm25_score"] = max(entry["bm25_score"], float(item.get("bm25_score", 0.0)))
        entry["rrf_score"] += w_sparse / (k + rank)

    ranked = sorted(merged.values(), key=lambda x: x["rrf_score"], reverse=True)
    if not ranked:
        return []
    max_rrf = ranked[0]["rrf_score"] or 1.0
    out: list[dict[str, Any]] = []
    for item in ranked[:top_k]:
        norm_score = round(
            0.5 * (item["rrf_score"] / max_rrf) + 0.35 * item["dense_score"] + 0.15 * item["bm25_score"],
            4,
        )
        out.append({
            "text": item["text"],
            "source": item["source"],
            "score": round(max(item["dense_score"], norm_score), 4),
            "dense_score": round(item["dense_score"], 4),
            "bm25_score": round(item["bm25_score"], 4),
            "rrf_score": round(item["rrf_score"], 6),
            "mode": item["mode"],
        })
    return out


def maybe_rerank(query: str, hits: list[dict[str, Any]], top_k: int = 6) -> list[dict[str, Any]]:
    """可选 Cross-Encoder 重排。仅当 RERANK_ENABLED=1 且本地可加载模型时启用。"""
    global _RERANKER, _RERANKER_FAILED
    if os.getenv("RERANK_ENABLED", "0") != "1" or _RERANKER_FAILED or len(hits) <= 1:
        return hits[:top_k]
    try:
        if _RERANKER is None:
            from sentence_transformers import CrossEncoder
            model_name = os.getenv("RERANK_MODEL", "BAAI/bge-reranker-v2-m3")
            _RERANKER = CrossEncoder(model_name)
        pairs = [(query, h["text"]) for h in hits]
        scores = _RERANKER.predict(pairs)
        reranked = []
        for h, s in zip(hits, scores):
            item = dict(h)
            item["rerank_score"] = round(float(s), 4)
            reranked.append(item)
        reranked.sort(key=lambda x: x["rerank_score"], reverse=True)
        return reranked[:top_k]
    except Exception:
        _RERANKER_FAILED = True
        return hits[:top_k]
