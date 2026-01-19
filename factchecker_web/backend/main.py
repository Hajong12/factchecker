from __future__ import annotations

import uuid
from pathlib import Path
import time

from dotenv import load_dotenv
from fastapi import Cookie, FastAPI, Response, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from factchecker_web.backend.chatbot import respond
from factchecker_web.backend.config import get_env, get_paths


load_dotenv()

app = FastAPI(title="FactChecker Web API")

paths = get_paths()
static_dir = Path(paths.static_dir)
app.mount("/static", StaticFiles(directory=str(static_dir)), name="static")

# CORS (기본: same-origin만 허용)
_cors_origins = (get_env("FC_CORS_ALLOW_ORIGINS") or "").strip()
if _cors_origins:
    allow_origins = [o.strip() for o in _cors_origins.split(",") if o.strip()]
    app.add_middleware(
        CORSMiddleware,
        allow_origins=allow_origins,
        allow_credentials=True,
        allow_methods=["GET", "POST", "OPTIONS"],
        allow_headers=["*"],
    )


_rate_store: dict[str, list[float]] = {}
_RATE_LIMIT = int(get_env("FC_RATE_LIMIT_PER_MINUTE") or "60")


def _rate_key(request: Request) -> str:  # 요청자의 IP 주소를 추출하여 rate limit 키로 반환
    xff = (request.headers.get("x-forwarded-for") or "").split(",")[0].strip()
    if xff:
        return xff
    client = request.client.host if request.client else "unknown"
    return client


def _enforce_rate_limit(request: Request) -> None:  # 분당 요청 횟수를 제한하여 과도한 요청 차단
    if _RATE_LIMIT <= 0:
        return
    key = _rate_key(request)
    now = time.time()
    window_start = now - 60.0
    hits = _rate_store.get(key, [])
    hits = [t for t in hits if t >= window_start]
    if len(hits) >= _RATE_LIMIT:
        raise RuntimeError(f"rate_limited: {_RATE_LIMIT}/min")
    hits.append(now)
    _rate_store[key] = hits


class ChatRequest(BaseModel):
    message: str
    seed_topic: str | None = None


class ChatResponse(BaseModel):
    answer_md: str
    sources: list[dict]
    did_web_search: bool
    search_reason: str | None
    debug: dict | None = None



# 매우 단순한 in-memory 세션(개발용)
_sessions: dict[str, list[dict]] = {}


def _get_or_create_session(session_id: str | None) -> tuple[str, list[dict]]:  # 세션 ID로 대화 기록을 조회하거나 새 세션 생성
    if not session_id or session_id not in _sessions:
        sid = str(uuid.uuid4())
        _sessions[sid] = []
        return sid, _sessions[sid]
    return session_id, _sessions[session_id]


@app.get("/")
def index():  # 메인 페이지(index.html) 반환
    return FileResponse(str(static_dir / "index.html"))


@app.get("/api/health")
def health():  # 서버 상태 확인용 헬스체크 엔드포인트
    return {"ok": True}


@app.post("/api/reset")
def reset(response: Response, fc_session: str | None = Cookie(default=None)):  # 현재 세션의 대화 기록 초기화
    sid, _ = _get_or_create_session(fc_session)
    _sessions[sid] = []
    response.set_cookie("fc_session", sid, httponly=True, samesite="lax")
    return {"ok": True}


@app.post("/api/chat")
def chat(req: ChatRequest, response: Response, request: Request, fc_session: str | None = Cookie(default=None)):  # 사용자 메시지를 받아 팩트체크 응답 생성
    try:
        _enforce_rate_limit(request)
        # 입력이 지나치게 길면(예: 문서 전체 붙여넣기) 메모리/지연 문제가 생길 수 있으므로 상한만 둔다.
        # (너무 이른 차단 대신, chatbot.py에서 "요약/압축 후 진행"을 수행한다)
        max_in = int(get_env("FC_MAX_HTTP_MESSAGE_CHARS") or "500000")
        if len((req.message or "").strip()) > max_in:
            return JSONResponse(
                status_code=400,
                content={
                    "error": f"message_too_long: max {max_in} chars. 너무 길어 처리할 수 없습니다. 핵심 주장만 남기거나 파일을 나눠서 요청해 주세요."
                },
            )

        sid, history = _get_or_create_session(fc_session)
        response.set_cookie("fc_session", sid, httponly=True, samesite="lax")

        # history는 [{"role":"user"/"assistant","content":"..."}]
        history.append({"role": "user", "content": req.message})

        debug_hdr = (request.headers.get("x-fc-debug") or "").strip().lower()
        debug_enabled = debug_hdr in ("1", "true", "yes", "on")

        ans = respond(
            chat_history=history,
            user_query=req.message,
            seed_topic=req.seed_topic,
            top_k=5,
            max_results=8,
            min_relevance=0.30,
            debug_enabled=debug_enabled,
        )

        history.append({"role": "assistant", "content": ans.answer_md})

        return ChatResponse(
            answer_md=ans.answer_md,
            sources=ans.sources,
            did_web_search=ans.did_web_search,
            search_reason=ans.search_reason,
            debug=ans.debug,
        )
    except ValueError as e:
        # LLM 요청 크기 초과 / OpenAI 400 등을 사용자 친화적 400으로 반환
        return JSONResponse(status_code=400, content={"error": str(e)})
    except Exception as e:
        return JSONResponse(status_code=500, content={"error": str(e)})


