from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI

from factchecker_web.backend.config import get_env, get_paths
from factchecker_web.backend.tools import ingest_query, retrieve_with_scores


@dataclass(frozen=True)
class ChatbotAnswer:
    answer_md: str
    sources: list[dict]
    did_web_search: bool
    search_reason: str | None
    debug: dict | None = None


def _truncate_chars(s: str, max_chars: int) -> str:  # 문자열이 최대 길이를 초과하면 잘라서 반환
    if len(s) <= max_chars:
        return s
    return s[: max_chars - 200] + "\n\n[...prompt truncated for safety...]\n"


def _read_prompt(name: str, max_chars: int = 4000) -> str:  # 프롬프트 파일을 읽어 시스템 메시지로 반환
    paths = get_paths()
    p = Path(paths.prompts_dir) / name
    if p.exists():
        text = p.read_text(encoding="utf-8").strip()
        return _truncate_chars(text, max_chars=max_chars)
    return "너는 근거 기반 팩트체크 챗봇이다. CONTEXT에 있는 내용만 사용하라."


_STOPWORDS = {
    # ko (very small set, just to avoid obvious noise)
    "그", "이", "저", "것", "거", "수", "등", "및", "또는", "그리고", "하지만", "그래서",
    "대한", "관련", "대해", "에서", "으로", "에게", "라고", "라는", "한다", "하는", "했다",
    "입니다", "있다", "없다", "되다", "같다",
    # en
    "the", "a", "an", "and", "or", "to", "of", "in", "on", "for", "with", "as", "is", "are",
}

_GENERIC_KWS = {
    # 너무 범용적이라 관련성 판단에 도움 안 되는 단어들(한국어)
    "요즘", "최근", "화제", "이슈", "사건", "논란", "소식",
    "확인", "검증", "팩트", "팩트체크", "진짜", "사실", "거짓",
    "가능", "주장", "근거", "내용", "정보", "정리",
    "해줘", "해줄래", "알려줘", "맞아", "맞나요", "사실이야",
    # 영어(최소)
    "fact", "check", "verify", "true", "false", "rumor", "issue", "news",
}


def _strip_ko_particle(token: str) -> str:  # 한국어 조사/어미를 제거하여 키워드 매칭률 개선
    t = (token or "").strip().lower()
    if len(t) < 3:
        return t
    # 자주 붙는 조사/어미(짧은 것부터)
    particles = ("은", "는", "이", "가", "을", "를", "에", "의", "로", "과", "와", "도", "만", "에서", "으로", "에게", "한테")
    for p in particles:
        if t.endswith(p) and len(t) > len(p) + 1:
            return t[: -len(p)]
    return t


def _extract_keywords(text: str, max_keywords: int = 8) -> list[str]:  # 텍스트에서 검색용 키워드 추출 (불용어 제거)
    t = (text or "").strip().lower()
    if not t:
        return []

    tokens = re.findall(r"[가-힣]{2,}|[a-z]{3,}", t)
    out: list[str] = []
    seen = set()
    for tok in tokens:
        if tok in _STOPWORDS:
            continue
        tok2 = _strip_ko_particle(tok)
        if tok2 and tok2 not in _STOPWORDS:
            tok = tok2
        if tok in seen:
            continue
        seen.add(tok)
        out.append(tok)
        if len(out) >= max_keywords:
            break
    return out


def _split_sentences(text: str) -> list[str]:  # 텍스트를 문장 단위로 분리
    t = (text or "").strip()
    if not t:
        return []
    # 아주 단순한 문장 분리(ko/en 혼합 대응)
    parts = re.split(r"(?<=[\.\?\!]|[다요죠])\s+|\n+", t)
    return [p.strip() for p in parts if p and p.strip()]


def _extract_snippets(text: str, keywords: list[str], *, max_snippets: int = 3, max_chars: int = 320) -> list[str]:  # 키워드가 포함된 문장을 스니펫으로 추출
    content = (text or "").strip()
    if not content:
        return []
    kws = [k for k in (keywords or []) if k]
    sents = _split_sentences(content)
    if not sents:
        sents = [content]

    picks: list[str] = []
    used = set()
    for i, s in enumerate(sents):
        s_low = s.lower()
        if not kws:
            break
        if any(k in s_low for k in kws):
            # include a little context around the sentence
            prev_s = sents[i - 1] if i - 1 >= 0 else ""
            next_s = sents[i + 1] if i + 1 < len(sents) else ""
            snippet = " ".join([x for x in [prev_s, s, next_s] if x]).strip()
            snippet = re.sub(r"\s+", " ", snippet)
            if len(snippet) > max_chars:
                snippet = snippet[: max_chars - 20] + "...[truncated]"
            if snippet and snippet not in used:
                used.add(snippet)
                picks.append(snippet)
            if len(picks) >= max_snippets:
                break

    if not picks:
        head = re.sub(r"\s+", " ", content)
        if len(head) > max_chars:
            head = head[: max_chars - 20] + "...[truncated]"
        picks = [head]
    return picks


def _build_context(
    scored: list[tuple],
    *,
    query_for_keywords: str,
    per_doc_chars: int = 520,
    max_total_chars: int = 9000,
) -> str:  # 검색된 문서들로부터 LLM에 전달할 CONTEXT 문자열 생성
    keywords = _extract_keywords(query_for_keywords, max_keywords=8)
    parts: list[str] = []
    total = 0
    for i, (d, _s) in enumerate(scored):
        content = (d.page_content or "").strip()
        snippets = _extract_snippets(content, keywords, max_snippets=3, max_chars=per_doc_chars)
        snippet_block = "\n".join([f"- {sn}" for sn in snippets if sn])

        block = (
            f"[{i+1}] title={d.metadata.get('title','')}\n"
            f"source={d.metadata.get('source','')}\n"
            f"snippets:\n{snippet_block}"
        )
        if total + len(block) + 2 > max_total_chars:
            break
        parts.append(block)
        total += len(block) + 2
    return "\n\n".join(parts)


def _docs_to_sources(scored_docs: list[tuple]) -> list[dict]:  # 검색된 문서 메타데이터를 출처 정보 리스트로 변환
    out: list[dict] = []
    seen = set()
    for d, _s in scored_docs:
        md = d.metadata or {}
        src = md.get("source")
        if not src or src in seen:
            continue
        seen.add(src)
        out.append(
            {
                "source": src,
                "title": md.get("title", ""),
                "fetched_at": md.get("fetched_at", ""),
                "source_type": md.get("source_type", ""),
            }
        )
    return out


def _llm_says_insufficient_context(answer: str) -> bool:  # LLM 답변이 "근거 부족"을 시사하는지 판단
    a = (answer or "").lower()
    needles = [
        "현재 제공된 context",
        "현재 context",
        "현재 제공된 정보로는",
        "현재 정보로는",
        "근거가 부족",
        "근거가 없어",
        "확인할 수 없",
        "판단하기 어렵",
        "결론을 내리기 어렵",
        "추가적인 정보가 필요",
    ]
    return any(n in a for n in needles)


def _build_user_prompt(seed_topic: str | None, user_query: str, history_txt: str, context: str) -> str:  # LLM에 전달할 사용자 프롬프트 조합
    return f"""
Seed topic(선택): {seed_topic or "(없음)"}

대화 기록:
{history_txt}

사용자 질문:
{user_query}

CONTEXT:
{context}
""".strip()


def _estimate_tokens(text: str, model: str = "gpt-4o") -> int:  # 텍스트의 토큰 수를 대략적으로 추정
    try:
        import tiktoken  # type: ignore

        try:
            enc = tiktoken.encoding_for_model(model)
        except Exception:
            enc = tiktoken.get_encoding("o200k_base")
        return len(enc.encode(text or ""))
    except Exception:
        # 근사: 한국어/영어 섞인 일반 텍스트 기준 대략 4 chars ~= 1 token
        return int(len(text or "") / 4) + 1


def _summarize_long_input(text: str) -> str:  # 긴 입력을 팩트체크 가능한 형태로 요약/압축
    raw = (text or "").strip()
    if not raw:
        return ""

    model = (get_env("FC_SUMMARY_MODEL") or "gpt-4o-mini").strip()
    chunk_chars = int(get_env("FC_SUMMARY_CHUNK_CHARS") or "6000")
    max_chunks = int(get_env("FC_SUMMARY_MAX_CHUNKS") or "20")

    llm = ChatOpenAI(model=model, temperature=0.1, max_tokens=600)
    sys = (
        "너는 팩트체커 보조원이다. 입력 텍스트를 '팩트체크 가능한 주장/키워드'로 압축하라.\n"
        "규칙:\n"
        "- 불필요한 수사/중복을 제거한다.\n"
        "- 검증 가능한 주장(claim) 3~7개로 쪼개서 bullet로 쓴다.\n"
        "- 고유명사/날짜/수치 등 검색 키워드를 마지막에 'Keywords:'로 5~12개 나열한다.\n"
        "- 800자 이내로 출력한다."
    )

    chunks: list[str] = []
    for i in range(0, min(len(raw), chunk_chars * max_chunks), chunk_chars):
        chunks.append(raw[i : i + chunk_chars])

    partials: list[str] = []
    for c in chunks:
        msg = f"다음 텍스트를 요약해라:\n\n{c}"
        r = llm.invoke([SystemMessage(sys), HumanMessage(msg)])
        partials.append((r.content or "").strip())

    if len(partials) == 1:
        return partials[0]

    # 2차 요약(요약의 요약)
    sys2 = (
        "너는 팩트체커 보조원이다. 여러 요약을 합쳐 '최종 팩트체크 질의'로 압축하라.\n"
        "규칙:\n"
        "- claim 3~7개 bullet\n"
        "- Keywords: 5~12개\n"
        "- 900자 이내"
    )
    joined = "\n\n---\n\n".join(partials)
    r2 = llm.invoke([SystemMessage(sys2), HumanMessage(f"요약들을 통합해라:\n\n{joined}")])
    return (r2.content or "").strip()


def respond(
    chat_history: list[dict],
    user_query: str,
    seed_topic: str | None = None,
    top_k: int = 5,
    max_results: int = 8,
    min_relevance: float = 0.30,
    debug_enabled: bool | None = None,
) -> ChatbotAnswer:  # 사용자 질문에 대해 팩트체크 응답을 생성하는 메인 함수
    did_web_search = False
    search_reason: str | None = None
    if debug_enabled is None:
        debug_enabled = (get_env("FC_DEBUG") or "").strip().lower() in ("1", "true", "yes", "on")

    # 매우 긴 입력은 "차단"보다 "요약/압축 후 진행"이 UX가 좋다.
    # 다만 극단적으로 길면 서버 안전을 위해 일부 truncate fallback을 사용한다.
    max_user_query_chars = int(get_env("FC_MAX_USER_QUERY_CHARS") or "2000")
    uq = (user_query or "").strip()
    long_mode = (get_env("FC_LONG_INPUT_MODE") or "summarize").strip().lower()  # summarize|truncate
    orig_uq_len = len(uq)
    condensed_uq_len = orig_uq_len
    long_input_applied = "none"
    if len(uq) > max_user_query_chars:
        if long_mode == "summarize":
            try:
                uq = _summarize_long_input(uq)
                condensed_uq_len = len(uq)
                long_input_applied = "summarize"
            except Exception:
                uq = _truncate_chars(uq, max_chars=max_user_query_chars)
                condensed_uq_len = len(uq)
                long_input_applied = "truncate_fallback"
        else:
            uq = _truncate_chars(uq, max_chars=max_user_query_chars)
            condensed_uq_len = len(uq)
            long_input_applied = "truncate"

    st = (seed_topic or "").strip()
    max_seed_chars = int(get_env("FC_MAX_SEED_TOPIC_CHARS") or "300")
    if st and len(st) > max_seed_chars:
        st = _truncate_chars(st, max_chars=max_seed_chars)
    seed_topic = st or None
    user_query = uq

    retrieve_query = user_query
    if seed_topic and seed_topic.strip():
        retrieve_query = f"{seed_topic.strip()}\n{user_query}"

    # 검색 트리거 보강: 벡터 검색이 "관련 없어도" 점수가 나오는 경우를 막기 위해
    # 키워드가 실제로 CONTEXT/근거에 등장하는지(coverage)로 한 번 더 판단한다.
    kw_src = f"{seed_topic or ''}\n{user_query}".strip()
    keywords = _extract_keywords(kw_src, max_keywords=8)
    content_keywords = [k for k in keywords if k not in _GENERIC_KWS]

    def _has_any_keyword(s: str) -> bool:
        if not content_keywords:
            return True
        low = (s or "").lower()
        return any(k in low for k in content_keywords)

    def _retrieve_and_score() -> tuple[list[tuple], float, int]:
        scored_local = retrieve_with_scores(retrieve_query, top_k=top_k, fetch_k=top_k * 4, per_source=1)
        best = max([s for (_d, s) in scored_local], default=0.0)
        # keyword coverage
        hits = 0
        for d, _s in scored_local:
            snippets = _extract_snippets((d.page_content or ""), content_keywords, max_snippets=2, max_chars=260)
            if any(_has_any_keyword(sn) for sn in snippets):
                hits += 1
        return scored_local, best, hits

    scored, best_score, keyword_hits = _retrieve_and_score()

    # 질문이 너무 짧거나/모호해서 키워드가 거의 안 잡히면,
    # 벡터 검색이 엉뚱한 문서를 가져올 확률이 높으므로 웹 검색을 우선 수행한다.
    user_q_len = len((user_query or "").strip())
    is_vague_query = (user_q_len < 10) or (len(content_keywords) == 0)

    needs_search = (
        (len(scored) == 0)
        or (best_score < float(min_relevance))
        or (content_keywords and keyword_hits == 0)
        or is_vague_query
    )
    if needs_search:
        q = seed_topic.strip() if seed_topic and seed_topic.strip() else user_query
        ingest_query(q, max_results=max_results)
        did_web_search = True
        if len(scored) == 0:
            search_reason = "no_hits"
        elif content_keywords and keyword_hits == 0:
            search_reason = "no_keyword_hits"
        elif is_vague_query:
            search_reason = "vague_query"
        else:
            search_reason = f"low_relevance<{min_relevance}"
        scored, best_score, keyword_hits = _retrieve_and_score()

    sources = _docs_to_sources(scored)

    first_turn = len([m for m in chat_history if m.get("role") == "user"]) <= 1
    system = _read_prompt("system_first_turn.md" if first_turn else "system_followup.md", max_chars=4000)

    # 출력 토큰도 제한해서 요청 총량 폭주를 방지
    llm = ChatOpenAI(model="gpt-4o", temperature=0.2, max_tokens=2000)

    # 대화 기록도 길이 제한(길게 붙으면 토큰 폭발 가능)
    trimmed_hist = chat_history[-8:]
    hist_lines: list[str] = []
    for m in trimmed_hist:
        role = m.get("role", "")
        content = (m.get("content", "") or "").strip()
        if len(content) > 800:
            content = content[:750] + "\n...[truncated]..."
        hist_lines.append(f"{role}: {content}")
    history_txt = "\n".join(hist_lines)

    # 스니펫 기반 CONTEXT로 토큰/비용 최적화
    context = _build_context(scored, query_for_keywords=kw_src, per_doc_chars=520, max_total_chars=9000)

    user_prompt = _build_user_prompt(seed_topic=seed_topic, user_query=user_query, history_txt=history_txt, context=context)
    # 최종 사용자 프롬프트 총량 안전장치
    max_user_prompt_chars = int(get_env("FC_MAX_USER_PROMPT_CHARS") or "20000")
    if len(user_prompt) > max_user_prompt_chars:
        # 컨텍스트를 더 줄여서 맞춘다.
        context2 = _truncate_chars(context, max_chars=max(2000, max_user_prompt_chars - 6000))
        user_prompt = _build_user_prompt(seed_topic=seed_topic, user_query=user_query, history_txt=history_txt, context=context2)

    # OpenAI max_tokens_per_request(30만) 사전 방지: system+user 합산을 대략 추정해 차단
    approx_in_tokens = _estimate_tokens(system + "\n\n" + user_prompt, model="gpt-4o")
    max_request_tokens = int(get_env("FC_MAX_REQUEST_TOKENS_ESTIMATE") or "260000")
    if approx_in_tokens > max_request_tokens:
        # 먼저 컨텍스트를 더 강하게 축소해본다(차단 대신 자동 축소)
        context2 = _truncate_chars(context, max_chars=2500)
        user_prompt2 = _build_user_prompt(seed_topic=seed_topic, user_query=user_query, history_txt=history_txt, context=context2)
        approx2 = _estimate_tokens(system + "\n\n" + user_prompt2, model="gpt-4o")
        if approx2 > max_request_tokens:
            raise ValueError(
                f"request_too_large: estimated {approx2} tokens (limit~{max_request_tokens}). "
                f"입력이 너무 길어 자동 축소로도 한계를 넘었습니다. 핵심 주장만 남겨 다시 시도해 주세요."
            )
        user_prompt = user_prompt2

    try:
        resp = llm.invoke([SystemMessage(system), HumanMessage(user_prompt)])
    except Exception as e:
        # OpenAI 400(max_tokens_per_request 등)은 main.py에서 400으로 변환하도록 ValueError로 올린다.
        raise ValueError(str(e)) from e
    answer = (resp.content or "").strip()

    # (중요) LLM이 "CONTEXT로는 확인 불가"라고 답하면, 웹 검색/적재 후 1회 재시도
    if (not did_web_search) and _llm_says_insufficient_context(answer):
        q = seed_topic.strip() if seed_topic and seed_topic.strip() else user_query
        ingest_query(q, max_results=max_results)
        did_web_search = True
        search_reason = "llm_insufficient_context"
        scored, best_score, keyword_hits = _retrieve_and_score()
        sources = _docs_to_sources(scored)
        context = _build_context(scored, query_for_keywords=kw_src, per_doc_chars=520, max_total_chars=9000)
        user_prompt = _build_user_prompt(seed_topic=seed_topic, user_query=user_query, history_txt=history_txt, context=context)
        if len(user_prompt) > max_user_prompt_chars:
            context2 = _truncate_chars(context, max_chars=max(2000, max_user_prompt_chars - 6000))
            user_prompt = _build_user_prompt(seed_topic=seed_topic, user_query=user_query, history_txt=history_txt, context=context2)
        resp = llm.invoke([SystemMessage(system), HumanMessage(user_prompt)])
        answer = (resp.content or "").strip()

    # Sources를 마크다운 "링크" 형태로 강제(웹 UI에서 클릭 가능)
    if "Sources" not in answer:
        links = []
        for s in sources:
            url = s.get("source")
            if not url:
                continue
            title = (s.get("title") or "").strip() or url
            links.append(f"- [{title}]({url})")
        if links:
            answer = answer + "\n\n---\n\n### Sources\n" + "\n".join(links)

    debug: dict | None = None
    if debug_enabled:
        debug = {
            "best_relevance": best_score,
            "keywords": keywords,
            "content_keywords": content_keywords,
            "context_chars": len(context),
            "retrieved": [
                {
                    "title": (d.metadata or {}).get("title", ""),
                    "source": (d.metadata or {}).get("source", ""),
                    "relevance": float(s),
                }
                for (d, s) in scored
            ],
            "keyword_hits": int(keyword_hits),
            "is_vague_query": bool(is_vague_query),
            "max_user_query_chars": max_user_query_chars,
            "max_user_prompt_chars": max_user_prompt_chars,
            "long_input_applied": long_input_applied,
            "orig_user_query_chars": int(orig_uq_len),
            "condensed_user_query_chars": int(condensed_uq_len),
        }

    return ChatbotAnswer(
        answer_md=answer,
        sources=sources,
        did_web_search=did_web_search,
        search_reason=search_reason,
        debug=debug,
    )


