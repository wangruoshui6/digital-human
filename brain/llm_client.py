"""多模态 LLM 客户端（兼容 DashScope 通义千问全模态 + 流式输出 + 句级切分）。"""
from __future__ import annotations

import base64
import mimetypes
import os
import re
from pathlib import Path
from typing import Iterator

import yaml
from dotenv import load_dotenv

_env_path = Path(__file__).parent.parent / ".env"
if _env_path.exists():
    load_dotenv(_env_path, override=True)

_CONFIG = None
_SYSTEM_PROMPT = None
_SENT_SPLIT_RE = re.compile(r"([。！？；\n]+)")


def _config():
    global _CONFIG
    if _CONFIG is None:
        cfg_path = Path(__file__).parent / "config" / "settings.yaml"
        _CONFIG = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    return _CONFIG


def _system_prompt():
    global _SYSTEM_PROMPT
    if _SYSTEM_PROMPT is None:
        p = Path(__file__).parent / "config" / "prompts" / "system.txt"
        _SYSTEM_PROMPT = p.read_text(encoding="utf-8")
    return _SYSTEM_PROMPT


def _build_messages(
    user_text: str,
    image_path: str | None = None,
    image_base64: str | None = None,
) -> list[dict]:
    content = [{"type": "text", "text": user_text}]
    if image_base64:
        if image_base64.startswith("data:"):
            b64 = image_base64.split(",", 1)[-1] if "," in image_base64 else image_base64
            mime = image_base64.split(";")[0].replace("data:", "")
        else:
            b64 = image_base64
            mime = "image/jpeg"
        content.append({"type": "image", "image": f"data:{mime};base64,{b64}"})
    elif image_path:
        mime = mimetypes.guess_type(image_path)[0] or "image/png"
        with open(image_path, "rb") as f:
            b64 = base64.b64encode(f.read()).decode()
        content.append({"type": "image", "image": f"data:{mime};base64,{b64}"})

    return [
        {"role": "system", "content": _system_prompt()},
        {"role": "user", "content": content},
    ]


def chat(user_text: str, image_path: str | None = None, image_base64: str | None = None) -> str:
    """调用多模态 LLM。传入图片时走多模态通路。"""
    import dashscope

    cfg = _config()["llm"]
    api_key = os.getenv(cfg["api_key_env"])
    if not api_key:
        raise ValueError(f"环境变量 {cfg['api_key_env']} 未设置")

    dashscope.api_key = api_key
    messages = _build_messages(user_text, image_path=image_path, image_base64=image_base64)
    resp = dashscope.MultiModalConversation.call(model=cfg["model"], messages=messages)
    try:
        return resp.output.choices[0].message.content[0]["text"]
    except (AttributeError, IndexError, KeyError) as e:
        raise ValueError(f"LLM 返回格式异常: {e}，原始响应: {resp}")


def chat_stream(
    user_text: str,
    image_path: str | None = None,
    image_base64: str | None = None,
) -> Iterator[str]:
    """流式调用多模态 LLM，逐段产出增量文本（用于首字低延迟与首句 TTS 起播）。"""
    import dashscope

    cfg = _config()["llm"]
    api_key = os.getenv(cfg["api_key_env"])
    if not api_key:
        raise ValueError(f"环境变量 {cfg['api_key_env']} 未设置")

    dashscope.api_key = api_key
    messages = _build_messages(user_text, image_path=image_path, image_base64=image_base64)
    responses = dashscope.MultiModalConversation.call(
        model=cfg["model"],
        messages=messages,
        stream=True,
        incremental_output=True,
    )
    for resp in responses:
        try:
            content = resp.output.choices[0].message.content
            if content and isinstance(content, list):
                chunk = content[0].get("text", "")
                if chunk:
                    yield chunk
        except (AttributeError, IndexError, KeyError, TypeError):
            continue


def iter_sentences(token_iter: Iterator[str], min_chars: int = 8) -> Iterator[tuple[str, str]]:
    """消费 token 流并按中文句末标点切句，产出 (kind, payload)：
    - ("delta", token)     实时前端打字机
    - ("sentence", text)   可立即推送给 TTS/LiveTalking 的完整句（大幅降低首音延迟 TTFA）
    """
    buf = ""
    for tok in token_iter:
        if not tok:
            continue
        yield ("delta", tok)
        buf += tok
        parts = _SENT_SPLIT_RE.split(buf)
        # 只要出现完整分隔符就吐出已闭合的句子
        while len(parts) >= 3:
            sent = (parts[0] + parts[1]).strip()
            parts = parts[2:]
            if len(sent) >= min_chars:
                yield ("sentence", sent)
            elif parts:
                parts[0] = sent + parts[0]
        buf = "".join(parts)
    tail = buf.strip()
    if tail:
        yield ("sentence", tail)
