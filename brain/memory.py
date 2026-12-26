"""会话记忆 + 游客画像记忆模块。

每个 sessionid 保留最近 N 轮对话（短期记忆），并自动抽取游客画像
（同行人、已去过景点、兴趣标签、预算、语言偏好），支持多轮个性化追问。
"""
from __future__ import annotations

import re
import time
from collections import deque
from threading import Lock
from typing import Any

MAX_ROUNDS = 6
SESSION_TTL = 30 * 60

_KNOWN_POIS = (
    "灵山大佛", "梵宫", "五印坛城", "九龙灌浴", "拈花湾",
    "天下第一掌", "曼飞龙塔", "灵山博物馆", "百子戏弥勒",
    "阿育王柱", "灵山花海", "禅意小镇",
)
_KNOWN_INTERESTS = (
    "佛教文化", "历史", "建筑", "艺术", "表演", "亲子",
    "自然风光", "禅意", "休闲", "夜景", "拍照", "祈福",
)
_VISITED_RE = re.compile(r"(?:去过|逛过|看过|打卡过|已经去了|刚离开|参观完)([^，。！？；,.!?]{1,12})")
_BUDGET_RE = re.compile(r"(\d{2,5})\s*(?:元|块|rmb|cny)", re.IGNORECASE)

_store: dict[str, deque[tuple[str, str]]] = {}
_profiles: dict[str, dict[str, Any]] = {}
_timestamps: dict[str, float] = {}
_lock = Lock()


def _empty_profile() -> dict[str, Any]:
    return {
        "companion": "",
        "visited": [],
        "interests": [],
        "budget": "",
        "language": "zh",
    }


def _update_profile_locked(sessionid: str, text: str) -> None:
    prof = _profiles.setdefault(sessionid, _empty_profile())
    if not text:
        return

    # 语言检测
    ascii_letters = sum(1 for ch in text if "a" <= ch.lower() <= "z")
    cjk_chars = sum(1 for ch in text if "\u4e00" <= ch <= "\u9fff")
    if ascii_letters >= 6 and ascii_letters > cjk_chars * 2:
        prof["language"] = "en"
    elif cjk_chars > 0:
        prof["language"] = "zh"

    # 同行人群
    if any(k in text for k in ("老人", "长辈", "父母", "爸妈", "爷爷", "奶奶")):
        prof["companion"] = "老人"
    elif any(k in text for k in ("小孩", "孩子", "小朋友", "娃", "亲子")):
        prof["companion"] = "亲子"
    elif any(k in text for k in ("情侣", "女朋友", "男朋友", "对象")):
        prof["companion"] = "情侣"

    # 已去过景点抽取
    for m in _VISITED_RE.finditer(text):
        seg = m.group(1)
        for poi in _KNOWN_POIS:
            if poi in seg and poi not in prof["visited"]:
                prof["visited"].append(poi)

    # 兴趣偏好
    for tag in _KNOWN_INTERESTS:
        if tag in text and tag not in prof["interests"]:
            prof["interests"].append(tag)

    # 预算
    bm = _BUDGET_RE.search(text)
    if bm:
        prof["budget"] = f"{bm.group(1)}元"


def add(sessionid: str, role: str, text: str) -> None:
    """记录一轮对话；当 role='user' 时同步抽取游客画像。"""
    if not sessionid or not text:
        return
    with _lock:
        if sessionid not in _store:
            _store[sessionid] = deque(maxlen=MAX_ROUNDS * 2)
        _store[sessionid].append((role, text))
        if role == "user":
            _update_profile_locked(sessionid, text)
        _timestamps[sessionid] = time.time()
        _cleanup_expired()


def get_profile(sessionid: str) -> dict[str, Any]:
    """获取当前会话游客画像副本。"""
    if not sessionid:
        return _empty_profile()
    with _lock:
        prof = _profiles.get(sessionid)
        if not prof:
            return _empty_profile()
        return {
            "companion": prof["companion"],
            "visited": list(prof["visited"]),
            "interests": list(prof["interests"]),
            "budget": prof["budget"],
            "language": prof["language"],
        }


def format_profile(sessionid: str) -> str:
    """将游客画像格式化为 prompt 约束块；空画像返回空串。"""
    prof = get_profile(sessionid)
    parts: list[str] = []
    if prof["companion"]:
        parts.append(f"同行人：{prof['companion']}")
    if prof["visited"]:
        parts.append(f"已去过：{'、'.join(prof['visited'])}")
    if prof["interests"]:
        parts.append(f"兴趣偏好：{'、'.join(prof['interests'])}")
    if prof["budget"]:
        parts.append(f"预算参考：{prof['budget']}")
    if not parts:
        return ""
    return "【游客画像】" + "；".join(parts)


def get_context(sessionid: str, max_rounds: int = MAX_ROUNDS) -> str:
    """获取格式化的对话历史 + 游客画像，用于注入 prompt。"""
    with _lock:
        entries = list(_store.get(sessionid, ()))[-(max_rounds * 2):]
    profile_line = format_profile(sessionid)
    if not entries and not profile_line:
        return ""
    lines: list[str] = []
    if profile_line:
        lines.append(profile_line)
    if entries:
        lines.append("【对话历史】")
        for role, text in entries:
            label = "游客" if role == "user" else "数字人"
            lines.append(f"{label}：{text}")
    return "\n".join(lines)


def clear(sessionid: str) -> None:
    """清除指定会话及其画像。"""
    with _lock:
        _store.pop(sessionid, None)
        _profiles.pop(sessionid, None)
        _timestamps.pop(sessionid, None)


def _cleanup_expired() -> None:
    now = time.time()
    expired = [sid for sid, ts in _timestamps.items() if now - ts > SESSION_TTL]
    for sid in expired:
        _store.pop(sid, None)
        _profiles.pop(sid, None)
        _timestamps.pop(sid, None)
