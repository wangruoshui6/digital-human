"""景区知识库问答评测框架（支持消融实验、拒答率、时延分位数与可选 LLM-as-Judge）。

使用方式：
  python -m brain.rag.evaluate brain/data/eval/qa_testset_v2.jsonl --mode hybrid+graph
  python -m brain.rag.evaluate brain/data/eval/qa_testset_v2.jsonl --mode dense --save
  python -m brain.rag.evaluate brain/data/eval/qa_testset_v2.jsonl --mode hybrid --judge llm
"""
from __future__ import annotations

import argparse
import json
import math
import re
import time
from datetime import datetime
from pathlib import Path
from typing import Any

from brain.rag.retriever import answer_with_rag

_ABSTAIN_MARKERS = ("需要查一下", "无法确定", "没有相关信息", "知识库中没有", "暂未找到", "不清楚", "不知道", "sorry", "not sure")
_NEG_PREFIXES = ("不是", "并非", "不对", "并没有", "不是在", "绝非")


def _hit_keywords(answer: str, keywords: list[str]) -> bool:
    """检查 answer 是否命中关键词（OR 逻辑、大小写不敏感、空列表默认命中、过滤显式否定误命中）。"""
    if not keywords:
        return True
    a = (answer or "").lower()
    for kw in keywords:
        k = kw.lower()
        idx = a.find(k)
        if idx == -1:
            continue
        prefix = a[max(0, idx - 4) : idx]
        if any(prefix.endswith(neg) for neg in _NEG_PREFIXES):
            continue
        return True
    return False


def _is_abstained(answer: str) -> bool:
    low = (answer or "").lower()
    return any(m in low for m in _ABSTAIN_MARKERS)


def _percentile(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    k = (len(s) - 1) * p
    f = math.floor(k)
    c = math.ceil(k)
    if f == c:
        return round(s[int(k)], 3)
    return round(s[f] * (c - k) + s[c] * (k - f), 3)


def _llm_judge(question: str, answer: str, context_snippets: list[str]) -> dict[str, Any]:
    """RAGAS 风格 LLM-as-Judge（忠实度 / 相关性 / 拒答合理性，1–5 分）。"""
    from brain.llm_client import chat
    ctx = "\n".join(f"- {s}" for s in context_snippets[:5]) or "（无检索上下文）"
    prompt = (
        "请作为严格评审员，对以下 RAG 问答从 1 到 5 打分（只输出 JSON，不要其他文字）：\n"
        '{"faithfulness":1-5,"relevance":1-5,"reason":"简短评语"}\n\n'
        f"【检索上下文】\n{ctx}\n\n【问题】{question}\n【回答】{answer}"
    )
    try:
        raw = chat(prompt).strip()
        if "```" in raw:
            raw = raw.split("```")[1]
            if raw.startswith("json"):
                raw = raw[4:]
            raw = raw.strip()
        m = re.search(r"\{.*\}", raw, re.DOTALL)
        data = json.loads(m.group(0) if m else raw)
        return {
            "faithfulness": int(data.get("faithfulness", 0)),
            "relevance": int(data.get("relevance", 0)),
            "reason": str(data.get("reason", ""))[:80],
        }
    except Exception as exc:
        return {"faithfulness": 0, "relevance": 0, "reason": f"judge_error: {exc}"}


def run(
    testset_path: Path,
    mode: str = "hybrid+graph",
    judge: str = "none",
    sleep_sec: float = 0.0,
) -> dict[str, Any]:
    """运行评测（兼容旧调用 run(path)）。"""
    details: list[dict[str, Any]] = []
    latencies: list[float] = []
    t0 = time.time()

    with open(testset_path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            item = json.loads(line)
            t_q = time.time()
            try:
                res = answer_with_rag(item["q"], mode=mode)
            except TypeError:
                # 兼容旧 mock answer_with_rag(q) 只接收单个参数的情况
                res = answer_with_rag(item["q"])
            lat = round(time.time() - t_q, 3)
            latencies.append(lat)

            ans = res.get("answer", "")
            unanswerable = bool(item.get("unanswerable", False))
            if unanswerable:
                hit = _is_abstained(ans)
            else:
                hit = _hit_keywords(ans, item.get("a_keywords", []))

            entry: dict[str, Any] = {
                "q": item["q"],
                "category": item.get("category", "factoid"),
                "unanswerable": unanswerable,
                "answer": ans,
                "expected_keywords": item.get("a_keywords", []),
                "hit": hit,
                "latency_sec": lat,
                "confidence": res.get("confidence", "medium"),
                "knowledge_gap": bool(res.get("knowledge_gap", False)),
                "sources": res.get("sources", []),
            }
            if judge == "llm":
                snippets = [c.get("snippet", "") for c in res.get("citations", [])]
                entry["judge"] = _llm_judge(item["q"], ans, snippets)

            details.append(entry)
            if sleep_sec > 0:
                time.sleep(sleep_sec)

    total = len(details)
    factoid = [d for d in details if not d["unanswerable"]]
    unans = [d for d in details if d["unanswerable"]]
    correct = sum(1 for d in details if d["hit"])
    abstention_rate = round(sum(1 for d in unans if d["hit"]) / len(unans), 3) if unans else None
    factoid_acc = round(sum(1 for d in factoid if d["hit"]) / len(factoid), 3) if factoid else 0.0

    report: dict[str, Any] = {
        "mode": mode,
        "total": total,
        "correct": correct,
        "accuracy": round(correct / total, 3) if total else 0.0,
        "factoid_count": len(factoid),
        "factoid_accuracy": factoid_acc,
        "unanswerable_count": len(unans),
        "abstention_rate": abstention_rate,
        "latency_p50_sec": _percentile(latencies, 0.5),
        "latency_p95_sec": _percentile(latencies, 0.95),
        "duration_sec": round(time.time() - t0, 1),
        "details": details,
    }
    if judge == "llm":
        f_scores = [d["judge"]["faithfulness"] for d in details if d.get("judge", {}).get("faithfulness", 0) > 0]
        r_scores = [d["judge"]["relevance"] for d in details if d.get("judge", {}).get("relevance", 0) > 0]
        report["avg_faithfulness"] = round(sum(f_scores) / len(f_scores), 2) if f_scores else 0.0
        report["avg_relevance"] = round(sum(r_scores) / len(r_scores), 2) if r_scores else 0.0
    return report


def _print_report(report: dict[str, Any]) -> None:
    print(f"\n{'='*64}")
    print(f"  RAG 消融与准确率评测报告  (mode={report['mode']})")
    print(f"{'='*64}")
    print(f"  总题数:       {report['total']}  (事实/多跳 {report['factoid_count']} | 拒答测试 {report['unanswerable_count']})")
    print(f"  总体通过率:   {report['accuracy']*100:.1f}% ({report['correct']}/{report['total']})")
    print(f"  事实准确率:   {report['factoid_accuracy']*100:.1f}%")
    if report["abstention_rate"] is not None:
        print(f"  拒答成功率:   {report['abstention_rate']*100:.1f}%")
    print(f"  时延分位:     P50={report['latency_p50_sec']:.2f}s | P95={report['latency_p95_sec']:.2f}s")
    if "avg_faithfulness" in report:
        print(f"  LLM-Judge:    忠实度={report['avg_faithfulness']}/5 | 相关性={report['avg_relevance']}/5")
    passed = "✅ 达标" if report["accuracy"] >= 0.90 else "❌ 未达标（需 ≥ 90%）"
    print(f"  判定:         {passed}")
    print(f"{'='*64}")

    failed = [d for d in report["details"] if not d["hit"]]
    if failed:
        print(f"\n错题详情（{len(failed)} 题）：")
        for i, d in enumerate(failed, 1):
            print(f"  [{i}] ({d['category']}) {d['q']}")
            print(f"      期望: {'[拒答]' if d['unanswerable'] else d['expected_keywords']} | 实际: {d['answer'][:120]}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="灵山胜境 RAG 评测与消融实验")
    parser.add_argument("testset", type=Path, help="JSONL 测试集路径")
    parser.add_argument("--mode", default="hybrid+graph", choices=["dense", "hybrid", "hybrid+graph"])
    parser.add_argument("--judge", default="none", choices=["none", "llm"])
    parser.add_argument("--sleep", type=float, default=1.0, help="每题间隔秒数避免触发 QPM 限流")
    parser.add_argument("--save", action="store_true", help="保存 JSON 报告到 brain/data/eval/reports/")
    args = parser.parse_args()

    rep = run(args.testset, mode=args.mode, judge=args.judge, sleep_sec=args.sleep)
    _print_report(rep)

    if args.save:
        out_dir = Path("brain/data/eval/reports")
        out_dir.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        out_path = out_dir / f"eval_{args.mode.replace('+', '_')}_{stamp}.json"
        out_path.write_text(json.dumps(rep, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"报告已保存: {out_path}")
