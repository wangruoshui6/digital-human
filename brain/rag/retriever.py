"""RAG 检索 + 混合检索（BM25 + BGE-M3 + RRF）+ 可选 GraphRAG 与引用溯源。"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from brain.llm_client import chat
from brain.rag.chunker import chunk_documents
from brain.rag.hybrid import maybe_rerank, rrf_fuse
from brain.rag.knowledge_graph import query_graph
from brain.rag.store import get_bm25_index, get_collection, invalidate_bm25, reset_collection

# 领域消歧查询扩展字典（替代原先硬编码在函数里的 if/elif）
_QUERY_EXPANSIONS: list[tuple[tuple[str, ...], str, str]] = [
    (
        ("手印", "右手"),
        "右手施无畏印 佛教手印",
        "【注意】\"手印\"指佛教手印，不是\"天下第一掌\"。右手=无畏印，左手=与愿印。",
    ),
    (
        ("手印", "左手"),
        "左手施与愿印 佛教手印",
        "【注意】\"手印\"指佛教手印，不是\"天下第一掌\"。右手=无畏印，左手=与愿印。",
    ),
    (
        ("手印",),
        "施无畏印 施与愿印 佛教手印",
        "",
    ),
    (
        ("天下第一掌",),
        "天下第一掌 高11.7米 宽5.5米 佛手广场",
        "【注意】\"天下第一掌\"是灵山大佛右手的复制品，高11.7米，不是指灵山大佛本身的高度。",
    ),
]

_ABSTAIN_MARKERS = ("需要查一下", "无法确定", "知识库中没有", "暂未找到", "不清楚", "不知道")
GAP_SCORE_THRESHOLD = float(os.getenv("RAG_GAP_THRESHOLD", "0.38"))


def _expand_query(query: str) -> tuple[str, str]:
    for required_words, expansion, hint in _QUERY_EXPANSIONS:
        if all(w in query for w in required_words):
            return f"{expansion} {query}", (f"\n{hint}\n" if hint else "")
    return query, ""


def ingest_folder(folder: Path) -> int:
    chunks = chunk_documents(folder)
    if not chunks:
        return 0
    coll = get_collection()
    existing = set()
    try:
        existing = set(coll.get()["ids"])
    except Exception:
        pass
    new_chunks = [c for c in chunks if c["id"] not in existing]
    if not new_chunks:
        return 0
    coll.add(
        ids=[c["id"] for c in new_chunks],
        documents=[c["text"] for c in new_chunks],
        metadatas=[{"source": c["source"]} for c in new_chunks],
    )
    invalidate_bm25()
    return len(new_chunks)


def _dense_retrieve(query: str, top_k: int = 8) -> list[dict[str, Any]]:
    coll = get_collection()
    try:
        res = coll.query(query_texts=[query], n_results=top_k)
    except Exception:
        return []
    hits: list[dict[str, Any]] = []
    documents = (res.get("documents") or [[]])[0]
    metadatas = (res.get("metadatas") or [[]])[0]
    distances = (res.get("distances") or [[]])[0]
    for text, meta, dist in zip(documents, metadatas, distances):
        score = max(0.0, min(1.0, 1.0 - float(dist)))
        hits.append({
            "text": text,
            "source": meta.get("source", "") if meta else "",
            "score": round(score, 4),
            "dense_score": round(score, 4),
            "bm25_score": 0.0,
            "mode": "dense",
        })
    return hits


def retrieve(query: str, top_k: int = 4, mode: str = "hybrid") -> list[dict[str, Any]]:
    """统一检索入口。

    Args:
        query: 检索句
        top_k: 返回数量
        mode: "dense"（纯 BGE-M3 稠密向量）| "hybrid"（BM25 + BGE-M3 + RRF 融合）
    """
    dense_hits = _dense_retrieve(query, top_k=max(top_k * 2, 8) if mode == "hybrid" else top_k)
    if mode == "dense":
        return dense_hits[:top_k]

    sparse_hits: list[dict[str, Any]] = []
    try:
        coll = get_collection()
        bm25 = get_bm25_index(coll)
        if bm25 is not None:
            sparse_hits = bm25.search(query, top_k=max(top_k * 2, 8))
    except Exception:
        sparse_hits = []

    if not sparse_hits:
        return dense_hits[:top_k]

    fused = rrf_fuse(dense_hits, sparse_hits, top_k=max(top_k, 8))
    return maybe_rerank(query, fused, top_k=top_k)


def _confidence_label(hits: list[dict[str, Any]]) -> tuple[str, bool]:
    """根据最佳稠密分与 BM25 分判断置信度及是否疑似知识盲区。"""
    if not hits:
        return "low", True
    best_dense = max(float(h.get("dense_score", h.get("score", 0.0))) for h in hits)
    best_bm25 = max(float(h.get("bm25_score", 0.0)) for h in hits)
    if best_dense >= 0.62 or (best_dense >= 0.45 and best_bm25 >= 0.6):
        return "high", False
    if best_dense >= GAP_SCORE_THRESHOLD or best_bm25 >= 0.7:
        return "medium", False
    return "low", True


def _build_citations(hits: list[dict[str, Any]]) -> list[dict[str, Any]]:
    citations: list[dict[str, Any]] = []
    for idx, h in enumerate(hits, start=1):
        snippet = (h.get("text") or "").replace("\n", " ").strip()
        if len(snippet) > 120:
            snippet = snippet[:117] + "..."
        citations.append({
            "index": idx,
            "source": h.get("source", ""),
            "snippet": snippet,
            "score": round(float(h.get("score", 0.0)), 4),
            "dense_score": round(float(h.get("dense_score", h.get("score", 0.0))), 4),
            "bm25_score": round(float(h.get("bm25_score", 0.0)), 4),
            "mode": h.get("mode", "dense"),
        })
    return citations


def build_rag_prompt(
    query: str,
    hits: list[dict[str, Any]],
    history: str = "",
    extra_hint: str = "",
    graph_context: str = "",
    disambig_hint: str = "",
) -> str:
    if not hits and not graph_context:
        prompt = (
            f"你是灵山景区导游。请如实回答：{query}\n"
            "（注意：不知道就说不知道，不要编造信息。若游客用英文提问，用英文回答）"
        )
        if extra_hint:
            prompt = f"{extra_hint}\n{prompt}"
        if history:
            prompt = f"{history}\n{prompt}"
        return prompt

    candidates = "\n---\n".join(
        f"[{i}] ({h.get('source', '知识库')}) {h['text']}" for i, h in enumerate(hits, start=1)
    )
    kg_block = f"\n【知识图谱关联】\n{graph_context}\n" if graph_context else ""
    return (
        f"你是灵山胜境景区的智能导游数字人。\n\n"
        f"【规则】\n"
        f"1. 下方有{len(hits)}个知识库片段，部分可能与当前问题不直接相关\n"
        f"2. 请先判断哪些片段与问题直接相关，忽略无关片段\n"
        f"3. 仅基于相关片段与知识图谱事实回答，绝对不要编造，优先引用具体数字\n"
        f"4. 回答简洁专业、口语自然，单次不超过 120 字\n"
        f"5. 如果所有片段都不相关，回答'这个问题我需要查一下，您可以换个问题试试'\n"
        f"6. 若游客用英文提问，用英文回答，事实仍只来自知识库\n"
        f"{disambig_hint}"
        f"{extra_hint + chr(10) if extra_hint else ''}"
        f"【知识库】\n{candidates}\n"
        f"{kg_block}\n"
        f"{history}"
        f"【问题】{query}"
    )


def answer_with_rag(
    query: str,
    history: str = "",
    extra_hint: str = "",
    mode: str = "hybrid+graph",
    top_k: int = 6,
) -> dict[str, Any]:
    """混合 RAG 问答：BM25 + BGE-M3 + RRF（+ 可选轻量知识图谱）→ LLM 筛选回答与溯源。

    extra_hint 只追加到生成提示（例如天气），不进入检索句，避免把向量检索带偏。
    """
    search_query, disambig_hint = _expand_query(query)
    ret_mode = "dense" if mode == "dense" else "hybrid"
    hits = retrieve(search_query, top_k=top_k, mode=ret_mode)

    graph_context = ""
    graph_facts: list[str] = []
    if "graph" in mode:
        kg_res = query_graph(query, weather=extra_hint)
        graph_context = kg_res.get("context", "")
        graph_facts = kg_res.get("facts", [])

    if not hits and not graph_context:
        prompt = build_rag_prompt(query, [], history=history, extra_hint=extra_hint)
        answer = chat(prompt)
        return {
            "answer": answer,
            "sources": [],
            "citations": [],
            "context_used": False,
            "confidence": "low",
            "knowledge_gap": True,
            "retrieval_mode": mode,
            "graph_facts": [],
        }

    prompt = build_rag_prompt(
        query, hits, history=history, extra_hint=extra_hint,
        graph_context=graph_context, disambig_hint=disambig_hint,
    )
    answer = chat(prompt)
    confidence, is_gap = _confidence_label(hits)
    if any(m in answer for m in _ABSTAIN_MARKERS):
        is_gap = True
        if confidence == "high":
            confidence = "medium"

    return {
        "answer": answer,
        "sources": [h["source"] for h in hits],
        "citations": _build_citations(hits),
        "context_used": bool(hits or graph_context),
        "confidence": confidence,
        "knowledge_gap": is_gap,
        "retrieval_mode": mode,
        "graph_facts": graph_facts,
    }


def reingest_folders(folders: list[Path]) -> int:
    """清空向量库后，按顺序重建这些目录。同一进程内的 collection 与 BM25 缓存会一并失效。"""
    reset_collection()
    total = 0
    for folder in folders:
        path = Path(folder)
        if path.is_dir():
            total += ingest_folder(path)
    return total


def reingest_all(folder: Path) -> int:
    return reingest_folders([folder])
