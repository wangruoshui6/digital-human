"""景区导览数字人 — Brain 层 HTTP 服务。

文本输入、语音输入（ASR）、形象管理。
"""
import os
import sys
import tempfile
from pathlib import Path
from contextlib import asynccontextmanager

from dotenv import load_dotenv
from fastapi import Depends, FastAPI, UploadFile, File, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse, Response, HTMLResponse, StreamingResponse
from pydantic import BaseModel, Field

load_dotenv(Path(__file__).parent.parent / ".env")

# 管理路由与 Brain 共用同一套 JWT。角色标记让知识库重建落在本进程的向量库上。
os.environ["DIGITAL_HUMAN_ROLE"] = "brain"
sys.path.insert(0, str(Path(__file__).parent.parent / "admin" / "backend"))
from app.auth import ensure_default_admin, get_current_admin  # noqa: E402
from app.database import Base, engine  # noqa: E402
import app.models  # noqa: E402,F401  注册管理端表
from app.models import ChatLog  # noqa: E402

Base.metadata.create_all(bind=engine)
ensure_default_admin()

import dashscope
from brain.pipeline import handle_user_input

app = FastAPI(title="Scenic Digital Human Brain")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

dashscope.api_key = os.getenv("DASHSCOPE_API_KEY", "")


@app.on_event("startup")
async def startup():
    """预加载重模型，消除首次请求冷启动延迟。"""
    import time
    # BGE-M3 embedding 模型（~17s，消除首次 RAG 冷启动）
    from brain.rag.store import warmup as rag_warmup
    rag_warmup()
    # Whisper ASR 模型（~4s，消除首次语音识别冷启动）
    t0 = time.time()
    print("[STARTUP] 预加载 Whisper 模型...", flush=True)
    _get_whisper()
    print(f"[STARTUP] 全部就绪 ({time.time() - t0:.1f}s)", flush=True)


class AskRequest(BaseModel):
    text: str
    sessionid: str = ""
    image_path: str | None = None
    image_base64: str | None = None  # 浏览器上传的 base64 图片数据


class AskResponse(BaseModel):
    reply: str
    delivered: bool
    latency_sec: float
    intent: str
    landmark: str = ""
    lat: float | None = None
    lng: float | None = None
    citations: list[dict] = Field(default_factory=list)
    tool_trace: list[dict] = Field(default_factory=list)
    route_plan: dict | None = None
    profile: dict | None = None
    knowledge_gap: bool = False
    confidence: str = "medium"
    stage_timings: dict = Field(default_factory=dict)


class InterruptRequest(BaseModel):
    sessionid: str = ""


class VoiceRequest(BaseModel):
    voice: str
    name: str = ""


def _record_chat_log(req: AskRequest, result: dict, elapsed: float) -> None:
    try:
        from app.analyzer import classify_sentiment
        from app.database import SessionLocal
        db = SessionLocal()
        sid = req.sessionid or "anon"
        reply_text = result.get("reply", "")
        gap = bool(result.get("knowledge_gap", False))
        conf = result.get("confidence", "medium")
        db.add(ChatLog(
            session_id=sid, role="user", content=req.text, latency_sec=0,
            sentiment=classify_sentiment(req.text),
            extra={
                "has_image": bool(req.image_base64 or req.image_path),
                "knowledge_gap": gap,
                "confidence": conf,
                "intent": result.get("intent", "chat"),
            },
        ))
        db.add(ChatLog(
            session_id=sid, role="assistant", content=reply_text,
            latency_sec=round(elapsed, 2), sentiment="neu",
            extra={
                "intent": result.get("intent", "chat"),
                "delivered": result.get("delivered", False),
                "knowledge_gap": gap,
                "confidence": conf,
                "tool_trace": result.get("tool_trace", []),
                "stage_timings": result.get("stage_timings", {}),
            },
        ))
        db.commit()
        db.close()
    except Exception:
        pass


@app.post("/ask", response_model=AskResponse)
async def ask(req: AskRequest):
    t_start = __import__("time").time()
    result = handle_user_input(text=req.text, image_path=req.image_path,
                               image_base64=req.image_base64, sessionid=req.sessionid)
    _record_chat_log(req, result, __import__("time").time() - t_start)
    return AskResponse(**result)


@app.post("/ask/stream")
async def ask_stream(req: AskRequest):
    """SSE 流式问答接口：逐 token 输出 + 首句立即送 TTS/LiveTalking + 引用溯源与耗时拆解。"""
    import json as _json
    from brain.pipeline import stream_user_input

    def event_gen():
        t_start = __import__("time").time()
        final_res = None
        for evt in stream_user_input(
            text=req.text,
            image_path=req.image_path,
            image_base64=req.image_base64,
            sessionid=req.sessionid,
        ):
            name = evt["event"]
            data = evt["data"]
            if name == "done":
                final_res = data
            yield f"event: {name}\ndata: {_json.dumps(data, ensure_ascii=False)}\n\n"
        if final_res:
            _record_chat_log(req, final_res, __import__("time").time() - t_start)

    return StreamingResponse(
        event_gen(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@app.post("/avatar/interrupt")
async def avatar_interrupt(req: InterruptRequest):
    """打断当前数字人播报（Barge-in）。"""
    from brain.adapter.livetalking_bridge import interrupt_talk
    ok = interrupt_talk(req.sessionid)
    return {"interrupted": ok, "sessionid": req.sessionid}


@app.get("/api/pois")
async def api_pois():
    """返回统一景区 POI 列表（含坐标、室内外与适老标记）。"""
    from brain.skills.route_recommender import list_pois
    return {"pois": list_pois()}


# ── Whisper 模型常驻内存（ponytail: 每次请求加载 → 启动时加载一次）──
import whisper as _whisper
import threading as _threading
import soundfile as sf
import numpy as np
from scipy import signal

_whisper_model = None
_whisper_lock = _threading.Lock()

# 景区领域词汇（注入 Whisper decoder 做语言模型偏置）
_DOMAIN_PROMPT = (
    "灵山胜境景区智能导览。"
    "灵山大佛 梵宫 拈花湾 五印坛城 九龙灌浴 天下第一掌 "
    "曼飞龙塔 阿育王柱 百子戏弥勒 灵山博物馆 灵山花海 "
    "门票价格 开放时间 占地面积 历史背景 游览路线 交通指南 "
    "半日游 一日游 景点介绍 怎么去 好玩吗 有多高 几点开始"
)

# 领域术语纠错映射（同音/近音词 → 正确术语）
# ponytail: 小映射表兜底，不引入重纠错模型
_ASR_CORRECTIONS: list[tuple[str, list[str]]] = [
    # 景区名称
    ("灵山胜境", ["灵山圣境", "林山胜境", "迎山盛进", "迎山圣境", "灵山胜景", "灵山盛境", "凌山胜境", "铃山胜境"]),
    ("灵山大佛", ["林山大佛", "凌山大佛"]),
    ("拈花湾",   ["年花湾", "莲花湾", "拈花弯", "年花弯"]),
    ("梵宫",     ["凡宫", "繁宫"]),
    ("五印坛城", ["五英坛城", "无印坛城"]),
    ("九龙灌浴", ["九龙冠玉", "九龙关玉"]),
    ("天下第一掌", ["天下第一张"]),
    ("曼飞龙塔", ["满飞龙塔", "慢飞龙塔"]),
    ("阿育王柱", ["阿玉王柱", "啊育王柱"]),
    ("百子戏弥勒", ["百子西弥勒"]),
    ("灵山博物馆", ["林山博物馆"]),
    ("灵山花海", ["林山花海"]),
    # 常见术语
    ("景区",     ["警区", "景气"]),
    ("占地面积", ["战地面积", "占地棉机", "战地棉机"]),
    ("门票",     ["门漂", "门飘"]),
    ("游览",     ["有览", "游缆"]),
    ("开放时间", ["开房时间"]),
    ("导览",     ["岛览", "倒览"]),
    ("历史",     ["利史", "力士"]),
    ("建筑",     ["建住", "见筑"]),
    ("佛教",     ["佛脚", "佛交"]),
    ("佛像",     ["佛相", "佛象"]),
]

# 展开为 {错别: 正确} 查找表
_ASR_CORRECTION_MAP: dict[str, str] = {}
for _correct, _wrongs in _ASR_CORRECTIONS:
    for _w in _wrongs:
        _ASR_CORRECTION_MAP[_w] = _correct


def _get_whisper():
    global _whisper_model
    if _whisper_model is None:
        print("[ASR] 加载 whisper-base 模型...", flush=True)
        _whisper_model = _whisper.load_model("base")
        print("[ASR] 模型就绪", flush=True)
    return _whisper_model


def _correct_asr(text: str) -> str:
    """用领域术语表纠正 ASR 同音错别字。"""
    for wrong, correct in _ASR_CORRECTION_MAP.items():
        if wrong in text:
            text = text.replace(wrong, correct)
    return text


@app.post("/asr")
async def speech_to_text(file: UploadFile = File(...)):
    """语音转文字。支持 WAV/MP3 等常见格式。"""
    ext = (file.filename or "wav").split(".")[-1]
    tmp = tempfile.NamedTemporaryFile(suffix="." + ext, delete=False)
    try:
        tmp.write(await file.read())
        tmp.close()

        audio, sr = sf.read(tmp.name, dtype="float32")
        if audio.ndim > 1:
            audio = audio.mean(axis=1)
        if sr != 16000:
            target_len = int(len(audio) * 16000 / sr)
            audio = signal.resample(audio, target_len)
        peak = abs(audio).max()
        if peak > 0:
            audio = audio / peak * 0.95

        model = _get_whisper()
        with _whisper_lock:
            result = model.transcribe(
                audio, language="zh", fp16=False,
                initial_prompt=_DOMAIN_PROMPT,
                temperature=0,
            )
        text = result["text"].strip()
        try:
            import zhconv
            text = zhconv.convert(text, 'zh-cn')
        except Exception: pass
        text = _correct_asr(text)
        return {"text": text, "status": "ok"}
    except Exception as e:
        return {"text": "", "status": "error", "message": str(e)}
    finally:
        try: os.unlink(tmp.name)
        except Exception: pass


@app.post("/avatar/voice")
def set_voice(req: VoiceRequest, _: object = Depends(get_current_admin)):
    from brain.adapter.livetalking_bridge import update_voice
    update_voice(req.voice, req.name)
    return {"status": "ok", "voice": req.voice, "name": req.name or "小灵"}


@app.get("/avatar/active")
def get_active():
    from brain.adapter.livetalking_bridge import get_active_config
    return get_active_config()


# ── 天气模块 ──
import yaml as _yaml
_weather_cache = {"data": None, "ts": 0}

# 天气敏感景点映射：哪些天气影响哪些景点
_WEATHER_AFFECTED = {
    "Rain": ["九龙灌浴", "大佛登顶", "拈花湾夜游", "灵山花海"],
    "Thunderstorm": ["九龙灌浴", "大佛登顶", "灵山大佛", "拈花湾夜游"],
    "Snow": ["大佛登顶", "灵山花海"],
    "Extreme": ["大佛登顶", "九龙灌浴"],
}
_WEATHER_INDOOR = ["梵宫", "五印坛城", "灵山博物馆"]  # 推荐室内替代

@app.get("/api/weather")
def get_weather():
    global _weather_cache
    # 读取配置
    cfg_path = os.path.join(os.path.dirname(__file__), "config", "settings.yaml")
    cfg = _yaml.safe_load(open(cfg_path, encoding="utf-8"))["weather"]
    cache_sec = cfg.get("cache_minutes", 30) * 60
    now = __import__("time").time()
    if _weather_cache["data"] and (now - _weather_cache["ts"]) < cache_sec:
        return _weather_cache["data"]

    api_key = os.getenv(cfg["api_key_env"], "")
    lat, lng = cfg["lat"], cfg["lng"]
    try:
        import urllib.request as _req, json as _json
        url = f"https://api.openweathermap.org/data/2.5/weather?lat={lat}&lon={lng}&appid={api_key}&units=metric&lang=zh_cn"
        with _req.urlopen(url, timeout=5) as resp:
            raw = _json.loads(resp.read())
        condition_id = raw["weather"][0]["id"]
        condition = raw["weather"][0]["main"]
        description = raw["weather"][0]["description"]
        temp = round(raw["main"]["temp"])
        feels_like = round(raw["main"]["feels_like"])

        alert = None
        if condition_id // 100 == 2:  # Thunderstorm
            alert = "雷暴预警"
        elif condition_id // 100 == 5:  # Rain
            alert = f"{description}，注意带伞"
        elif condition_id // 100 == 6:  # Snow
            alert = "降雪预警"
        elif temp > 38:
            alert = "高温预警，注意防暑"

        affected = _WEATHER_AFFECTED.get(condition, [])
        if alert is None:
            alert = "天气良好，适宜游览"
            affected = []

        data = {
            "temp": temp, "feels_like": feels_like,
            "condition": description, "alert": alert,
            "affected": affected, "suggestion": f"建议优先游览{'、'.join(_WEATHER_INDOOR)}等室内景点" if affected else "全天候适宜户外游览",
        }
        _weather_cache = {"data": data, "ts": now}
        return data
    except Exception as e:
        # 离线或无 API key 时返回兜底数据
        return {"temp": 28, "feels_like": 27, "condition": "多云转晴",
                "alert": None, "affected": [], "suggestion": "", "_fallback": True, "_error": str(e)}


@app.get("/health")
def health():
    return {"status": "ok"}


# ── LiveTalking 代理 ──
import httpx, json as _json, asyncio

LT_BASE = "http://127.0.0.1:8010"
COSY_BASE = "http://127.0.0.1:8091"
DEFAULT_EDGE_VOICE = "Cherry"  # cosyvoice:* refaudio 统一替换为此（Qwen TTS 音色）


async def _cosyvoice_speak_bg(clone: str, sid: str, text: str):
    """后台异步：CosyVoice 合成 → /humanaudio 推送。"""
    try:
        async with httpx.AsyncClient(timeout=120.0, trust_env=False) as _c:
            r = await _c.post(f"{COSY_BASE}/v1/audio/speech",
                              json={"input": text, "voice": clone})
            if r.status_code != 200:
                print(f"[COSY-BG] TTS failed ({clone}): {r.status_code}", flush=True)
                return
            files = {"file": ("tts.wav", r.content, "audio/wav")}
            r2 = await _c.post(f"{LT_BASE}/humanaudio",
                               data={"sessionid": sid}, files=files)
            print(f"[COSY-BG] {clone} → /humanaudio: {r2.status_code}", flush=True)
    except Exception as e:
        print(f"[COSY-BG] ERROR {clone}: {e}", flush=True)


def _strip_cosyvoice_refaudio(body: bytes) -> bytes:
    """把 body 中 refaudio 的 cosyvoice:* 替换为默认 edge-tts 音色。"""
    try:
        data = _json.loads(body)
        ra = data.get("refaudio", "")
        if isinstance(ra, str) and ra.startswith("cosyvoice:"):
            data["refaudio"] = DEFAULT_EDGE_VOICE
            return _json.dumps(data).encode("utf-8")
    except Exception:
        pass
    return body


def _inject_active_avatar(body: bytes) -> bytes:
    """从 brain/config/active_avatar.json 读取 avatar_id，
    注入到 /offer 请求体中（如果请求没有显式传 avatar）。"""
    try:
        data = _json.loads(body)
        if not data.get("avatar"):
            cfg_path = os.path.join(
                os.path.dirname(__file__), "config", "active_avatar.json"
            )
            if os.path.exists(cfg_path):
                with open(cfg_path, "r", encoding="utf-8") as f:
                    cfg = _json.load(f)
                aid = cfg.get("avatar_id", "")
                if aid:
                    data["avatar"] = aid
                    return _json.dumps(data).encode("utf-8")
    except Exception:
        pass
    return body


@app.api_route("/lt/{path:path}", methods=["GET", "POST", "OPTIONS"])
async def proxy_lt(request: Request, path: str):
    body = await request.body()

    # ── /offer：防止 cosyvoice:* 进入 LiveTalking session 的 REF_FILE ──
    if path == "offer" and request.method == "POST":
        body = _strip_cosyvoice_refaudio(body)
        # 注入 active_avatar.json 中的 avatar_id，让用户端也跟随切换
        body = _inject_active_avatar(body)

    # ── /human：cosyvoice 音色走后台异步 CosyVoice → /humanaudio ──
    if path == "human" and request.method == "POST":
        try:
            data = _json.loads(body)
            ref = data.get("tts", {}).get("ref_file", "")
            if ref.startswith("cosyvoice:"):
                clone = ref.replace("cosyvoice:", "")
                sid = data.get("sessionid", "")
                text = data.get("text", "")
                asyncio.create_task(_cosyvoice_speak_bg(clone, sid, text))
                print(f"[PROXY-COSY] {clone} enqueued (bg)", flush=True)
                return Response(content='{"code":0,"message":"ok"}', status_code=200)
        except Exception as e:
            print(f"[PROXY-COSY] ERROR: {e}", flush=True)
            # fall through to normal proxy

    url = f"{LT_BASE}/{path}"
    qs = str(request.url.query)
    if qs: url += "?" + qs
    headers = {k: v for k, v in request.headers.items() if k.lower() not in ("host", "content-length")}
    async with httpx.AsyncClient(timeout=30.0, trust_env=False) as c:
        try:
            r = await c.request(request.method, url, headers=headers, content=body or None)
            print(f"[PROXY] {request.method} {url} → {r.status_code}", flush=True)
            if r.status_code == 502 and not r.content:
                return Response(
                    content=_json.dumps({"sdp": "", "msg": "数字人服务未启动（请先启动 LiveTalking 8010 端口）"}, ensure_ascii=False),
                    status_code=502,
                    media_type="application/json",
                )
            return Response(content=r.content, status_code=r.status_code, headers=dict(r.headers))
        except Exception as e:
            print(f"[PROXY] ERROR {request.method} {url}: {e}", flush=True)
            import json
            return Response(
                content=json.dumps({"sdp": "", "msg": f"数字人服务未启动（8010 端口未监听）: {e}"}, ensure_ascii=False),
                status_code=502,
                media_type="application/json"
            )


# ── TTS 代理（解决跨域问题）──
TTS_BASE = "http://127.0.0.1:8091"


@app.api_route("/tts/{path:path}", methods=["GET", "POST", "PUT", "DELETE", "OPTIONS", "PATCH"])
async def proxy_tts(request: Request, path: str):
    url = f"{TTS_BASE}/{path}"
    qs = str(request.url.query)
    if qs:
        url += "?" + qs
    body = await request.body()
    headers = {k: v for k, v in request.headers.items() if k.lower() not in ("host", "content-length")}
    async with httpx.AsyncClient(timeout=120.0, trust_env=False) as c:
        try:
            r = await c.request(request.method, url, headers=headers, content=body or None)
            print(f"[PROXY-TTS] {request.method} {url} → {r.status_code}", flush=True)
            return Response(content=r.content, status_code=r.status_code, headers=dict(r.headers))
        except Exception as e:
            print(f"[PROXY-TTS] ERROR {request.method} {url}: {e}", flush=True)
            return Response(content=str(e), status_code=502)


# ── 管理后台路由（与 8012 同一套鉴权；游客评分接口保持开放）──
from app.routers import auth as admin_auth  # noqa: E402
from app.routers import avatar as admin_avatar, dashboard, knowledge, report  # noqa: E402
app.include_router(admin_auth.router)
app.include_router(admin_avatar.router, dependencies=[Depends(get_current_admin)])
app.include_router(dashboard.router, dependencies=[Depends(get_current_admin)])
app.include_router(knowledge.router, dependencies=[Depends(get_current_admin)])
app.include_router(report.router)

# ── 页面路由 ──
FRONTEND = Path(__file__).parent.parent / "frontend"

@app.get("/", response_class=HTMLResponse)
def landing():
    return HTMLResponse((FRONTEND / "index.html").read_text(encoding="utf-8"))

@app.get("/tourist", response_class=HTMLResponse)
def tourist():
    return HTMLResponse((FRONTEND / "tourist.html").read_text(encoding="utf-8"))

@app.get("/guide2", response_class=HTMLResponse)
def guide2():
    return HTMLResponse((FRONTEND / "guide.html").read_text(encoding="utf-8"))

@app.get("/test_webrtc", response_class=HTMLResponse)
def test_webrtc():
    return HTMLResponse((FRONTEND / "webrtc_test.html").read_text(encoding="utf-8"))

_ADMIN_FRONT = Path(__file__).parent.parent / "admin" / "frontend"


@app.get("/admin", response_class=HTMLResponse)
@app.get("/admin/", response_class=HTMLResponse)
def admin_page():
    return HTMLResponse((_ADMIN_FRONT / "index.html").read_text(encoding="utf-8"))


@app.get("/login.html", response_class=HTMLResponse)
@app.get("/admin/login.html", response_class=HTMLResponse)
def admin_login_page():
    return HTMLResponse((_ADMIN_FRONT / "login.html").read_text(encoding="utf-8"))

# ── 景区图片 ──
SCENIC_IMG_DIR = Path(__file__).parent.parent / "灵山胜境"
if SCENIC_IMG_DIR.exists():
    app.mount("/scenic_images", StaticFiles(directory=str(SCENIC_IMG_DIR)), name="scenic_images")

@app.get("/scenic_{n}.webp")
def scenic_img(n: int):
    return FileResponse(str(SCENIC_IMG_DIR / f"{n}.webp"))


if __name__ == "__main__":
    import uvicorn
    port = int(os.getenv("FAY_PORT", "8011"))
    uvicorn.run(app, host="0.0.0.0", port=port)
