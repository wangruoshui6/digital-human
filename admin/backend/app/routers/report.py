from datetime import datetime, timedelta
from collections import Counter

from fastapi import APIRouter, Depends, Query
from pydantic import BaseModel
from sqlalchemy.orm import Session

from app.analyzer import (
    aspect_sentiment, hourly_distribution, knowledge_gaps, sentiment_counts,
    sentiment_from_rating, suggestions, top_keywords, topic_breakdown,
)
from app.auth import get_current_admin
from app.deps import get_db
from app.models import ChatLog, User

router = APIRouter(prefix="/api/report", tags=["report"])


class RatingRequest(BaseModel):
    session_id: str = ""
    rating: int  # 1-5
    comment: str = ""


@router.post("/rating")
def submit_rating(req: RatingRequest, db: Session = Depends(get_db)):
    """游客提交评分（1-5 星），记录到最近一次 AI 回复的 extra 字段。"""
    # 查找该 session 最近一次 assistant 消息
    log = (
        db.query(ChatLog)
        .filter(ChatLog.session_id == req.session_id, ChatLog.role == "assistant")
        .order_by(ChatLog.id.desc())
        .first()
    )
    sent = sentiment_from_rating(req.rating)
    if log:
        extra = dict(log.extra) if log.extra else {}
        extra["rating"] = req.rating
        extra["comment"] = req.comment
        log.extra = extra
        log.sentiment = sent
        user_log = (
            db.query(ChatLog)
            .filter(ChatLog.session_id == req.session_id, ChatLog.role == "user")
            .order_by(ChatLog.id.desc())
            .first()
        )
        if user_log:
            user_log.sentiment = sent
        db.commit()
        return {"status": "ok", "updated_id": log.id}
    # 找不到对应 session，直接创建一条评价记录
    sid = req.session_id or f"rating_{datetime.utcnow().timestamp()}"
    db.add(ChatLog(
        session_id=sid, role="user",
        content=req.comment or f"游客评分 {req.rating} 星",
        latency_sec=0,
        sentiment=sentiment_from_rating(req.rating),
        extra={"rating": req.rating, "comment": req.comment, "type": "rating"},
    ))
    db.commit()
    return {"status": "ok", "note": "created new rating entry"}


@router.get("/insights")
def insights(
    days: int = Query(7, ge=1, le=365),
    db: Session = Depends(get_db),
    _: User = Depends(get_current_admin),
):
    since = datetime.utcnow() - timedelta(days=days)
    logs = db.query(ChatLog).filter(ChatLog.created_at >= since).all()
    user_msgs = [l for l in logs if l.role == "user"]
    assistant_msgs = [l for l in logs if l.role == "assistant"]

    # 情感分布：游客原话 + 游客打分，不统计数字人套话
    sent = sentiment_counts(user_msgs)
    # 关键词（jieba 分词）
    kw = top_keywords([l.content for l in user_msgs])
    # 时段分布
    hourly = hourly_distribution(user_msgs)
    # 主题分布
    topics = topic_breakdown(user_msgs)
    # 热门问题
    q_counter = Counter(l.content for l in user_msgs)
    hot = [{"question": q, "count": c} for q, c in q_counter.most_common(10)]
    # 平均延迟
    avg_latency = (
        round(sum(l.latency_sec for l in assistant_msgs) / max(len(assistant_msgs), 1), 2)
        if assistant_msgs else 0
    )

    # 方面级情感与知识盲区告警
    aspects = aspect_sentiment(user_msgs)
    gaps = knowledge_gaps(user_msgs)

    return {
        "range_days": days,
        "total_interactions": len(user_msgs),
        "avg_latency_sec": avg_latency,
        "top_keywords": kw,
        "sentiment_trend": sent,
        "hourly_distribution": hourly,
        "topic_breakdown": topics,
        "aspect_sentiment": aspects,
        "knowledge_gaps": gaps,
        "hot_questions": hot,
        "suggestions": suggestions(kw, sent),
    }


class GapDraftRequest(BaseModel):
    question: str


@router.post("/knowledge-gap-draft")
def draft_gap_faq(
    req: GapDraftRequest,
    _: User = Depends(get_current_admin),
):
    """为未命中的知识盲区问题生成待审核 FAQ 草稿（人工核对后再上传入库）。"""
    prompt = (
        f"你是无锡灵山胜境景区的运营编辑。游客近期提问「{req.question}」，当前知识库未命中。\n"
        "请编写一份不超过 120 字的『待人工核实 FAQ 模板』，对于价格、时间、场次等具体数值必须用【待景区公告核实】占位，绝对不要编造。"
    )
    try:
        from brain.llm_client import chat as _llm_chat
        draft = _llm_chat(prompt)
    except Exception as exc:
        draft = f"问题：{req.question}\n标准回答：【待景区工作人员核实并补充】（自动草稿暂不可用：{exc}）"
    return {"question": req.question, "draft": draft}


@router.post("/ai-summary")
def ai_summary(
    days: int = Query(7, ge=1, le=365),
    db: Session = Depends(get_db),
    _: User = Depends(get_current_admin),
):
    """调用 LLM 生成运营洞察总结（临时展示，刷新后消失）。"""
    since = datetime.utcnow() - timedelta(days=days)
    logs = db.query(ChatLog).filter(ChatLog.created_at >= since).all()
    user_msgs = [l for l in logs if l.role == "user"]

    sent = sentiment_counts(user_msgs)
    kw = top_keywords([l.content for l in user_msgs])
    topics = topic_breakdown(user_msgs)
    hourly = hourly_distribution(user_msgs)
    neg_ratio = sent.get("neg", 0) / max(sum(sent.values()), 1)

    # 高峰时段
    peak = sorted(hourly, key=lambda x: -x["count"])[:3]
    peak_str = "、".join(f"{p['hour']}({p['count']}次)" for p in peak if p["count"] > 0)

    prompt = (
        f"你是灵山胜境景区的运营数据分析师，语气轻松像朋友聊天。\n"
        f"根据以下近{days}天数据，写一段180字以内的运营洞察：\n"
        f"- 游客交互：{len(user_msgs)}条消息\n"
        f"- 情感：正面{sent.get('pos',0)} 中性{sent.get('neutral',0)} 负面{sent.get('neg',0)}\n"
        f"- 热门关键词：{', '.join(k['word'] for k in kw[:6])}\n"
        f"- 关注主题：{', '.join(t['topic']+str(t['count'])+'次' for t in topics[:4])}\n"
        f"- 高峰时段：{peak_str or '暂无'}\n"
        f"- 负面占比：{neg_ratio:.0%}\n"
        f"要求：以「嘿，看了下最近的数据」开头；亮点+关注点各1-2句；结尾1条具体建议；轻松口吻。"
    )

    try:
        from brain.llm_client import chat as _llm_chat
        summary = _llm_chat(prompt)
    except Exception as e:
        summary = f"AI 总结生成失败：{e}"

    return {"summary": summary, "prompt_used": prompt}
