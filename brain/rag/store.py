"""ChromaDB 向量库封装。

提供统一的 collection 获取接口，默认使用 bge-m3 嵌入模型。
"""
import os
from pathlib import Path

import chromadb
from chromadb.config import Settings
from chromadb.utils import embedding_functions
from dotenv import load_dotenv

# 加载 .env（确保 HF_ENDPOINT 等变量生效）
_env_path = Path(__file__).parent.parent.parent / ".env"
if _env_path.exists():
    load_dotenv(_env_path)

_CLIENT = None
_EMBEDDING_FN = None
_COLLECTION = None
_BM25_INDEX = None

# 默认嵌入模型（中文效果最好的开源模型之一，赛题 RAG 核心）
DEFAULT_EMBED_MODEL = "BAAI/bge-m3"
COLLECTION_NAME = "scenic_kb"


def _get_client() -> chromadb.PersistentClient:
    global _CLIENT
    if _CLIENT is None:
        path = os.getenv("CHROMA_PATH", "brain/data/chroma")
        Path(path).mkdir(parents=True, exist_ok=True)
        _CLIENT = chromadb.PersistentClient(
            path=path,
            settings=Settings(anonymized_telemetry=False),
        )
    return _CLIENT


def _get_embedding_fn() -> embedding_functions.SentenceTransformerEmbeddingFunction:
    global _EMBEDDING_FN
    if _EMBEDDING_FN is None:
        model = os.getenv("EMBED_MODEL", DEFAULT_EMBED_MODEL)
        # 本地优先：如果 ModelScope 缓存存在就直接用，不走网络
        local_path = Path("D:/huggingface_models/models/BAAI--bge-m3/snapshots/master")
        model_name = str(local_path) if local_path.exists() else model
        _EMBEDDING_FN = embedding_functions.SentenceTransformerEmbeddingFunction(
            model_name=model_name,
        )
    return _EMBEDDING_FN


def get_collection() -> chromadb.Collection:
    """获取（或创建）景区知识库 collection。

    首次调用会自动加载 bge-m3 模型。
    """
    global _COLLECTION
    if _COLLECTION is None:
        _COLLECTION = _get_client().get_or_create_collection(
            name=COLLECTION_NAME,
            embedding_function=_get_embedding_fn(),
            metadata={"description": "景区导览数字人知识库"},
        )
    return _COLLECTION


def warmup():
    """预加载 embedding 模型 + collection（消除首次 RAG 请求的冷启动 ~17s 延迟）。"""
    import time
    t0 = time.time()
    print("[RAG] 预加载 BGE-M3 嵌入模型...", flush=True)
    get_collection()
    print(f"[RAG] 预加载完成 ({time.time() - t0:.1f}s)", flush=True)


def get_bm25_index(coll=None):
    """构建/复用基于 Chroma 已入库文本的 BM25 索引（供混合检索使用）。"""
    global _BM25_INDEX
    # 若调用方传入自定义/mock collection，避免加载真实 BGE-M3
    if coll is not None and coll is not _COLLECTION:
        from brain.rag.hybrid import BM25Index
        try:
            raw = coll.get(include=["documents", "metadatas"])
            if not isinstance(raw, dict):
                return None
            ids = raw.get("ids") or []
            docs = raw.get("documents") or []
            metas = raw.get("metadatas") or []
            items = [
                {"id": cid, "text": doc or "", "source": (meta or {}).get("source", "")}
                for cid, doc, meta in zip(ids, docs, metas)
                if doc
            ]
            return BM25Index(items) if items else None
        except Exception:
            return None
    if _BM25_INDEX is not None:
        return _BM25_INDEX
    from brain.rag.hybrid import BM25Index
    target = coll if coll is not None else get_collection()
    try:
        raw = target.get(include=["documents", "metadatas"])
        if not isinstance(raw, dict):
            return None
        ids = raw.get("ids") or []
        docs = raw.get("documents") or []
        metas = raw.get("metadatas") or []
        items = [
            {
                "id": cid,
                "text": doc or "",
                "source": (meta or {}).get("source", ""),
            }
            for cid, doc, meta in zip(ids, docs, metas)
            if doc
        ]
        _BM25_INDEX = BM25Index(items) if items else None
    except Exception:
        _BM25_INDEX = None
    return _BM25_INDEX


def invalidate_bm25():
    global _BM25_INDEX
    _BM25_INDEX = None


def reset_collection():
    """清空并重建 collection（用于重新入库），同时清空 BM25 缓存。"""
    global _COLLECTION, _BM25_INDEX
    try:
        _get_client().delete_collection(COLLECTION_NAME)
    except Exception:
        pass
    _COLLECTION = None
    _BM25_INDEX = None
    return get_collection()
