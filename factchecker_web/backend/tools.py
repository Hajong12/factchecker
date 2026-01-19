from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from datetime import datetime
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit
from typing import Literal

from langchain_community.document_loaders import WebBaseLoader
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from tavily import TavilyClient

from factchecker_web.backend.config import get_env, get_paths
from factchecker_web.backend.vectorstore import get_vectorstore


SourceType = Literal["official", "news", "community", "blog", "other"]


def _now_str() -> str:  # 현재 시각을 문자열로 반환
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def _normalize_query(query: str) -> str:  # 검색 쿼리 문자열 정규화 (공백 정리)
    q = (query or "").strip()
    q = re.sub(r"\s+", " ", q)
    return q


_DROP_QUERY_KEYS_PREFIX = ("utm_",)
_DROP_QUERY_KEYS_EXACT = {
    "gclid",
    "fbclid",
    "igshid",
    "mc_cid",
    "mc_eid",
    "spm",
    "ref",
    "ref_src",
}


def canonicalize_url(url: str) -> str:  # URL을 정규화하여 중복 제거 (트래킹 파라미터 제거 등)
    u = (url or "").strip()
    if not u:
        return ""
    try:
        parts = urlsplit(u)
    except Exception:
        return u

    scheme = (parts.scheme or "https").lower()
    netloc = (parts.netloc or "").lower()
    path = parts.path or "/"
    if path != "/" and path.endswith("/"):
        path = path[:-1]

    # query cleanup
    kept: list[tuple[str, str]] = []
    for k, v in parse_qsl(parts.query, keep_blank_values=True):
        kl = (k or "").lower()
        if any(kl.startswith(p) for p in _DROP_QUERY_KEYS_PREFIX):
            continue
        if kl in _DROP_QUERY_KEYS_EXACT:
            continue
        kept.append((k, v))
    query = urlencode(kept, doseq=True)

    return urlunsplit((scheme, netloc, path, query, ""))  # fragment 제거


def _tavily_cache_key(query: str, *, max_results: int, search_depth: str, include_raw_content: bool) -> str:  # Tavily 검색 결과 캐시용 고유 키 생성
    payload = {
        "query": _normalize_query(query),
        "max_results": int(max_results),
        "search_depth": str(search_depth),
        "include_raw_content": bool(include_raw_content),
    }
    b = json.dumps(payload, ensure_ascii=False, sort_keys=True).encode("utf-8")
    return hashlib.sha256(b).hexdigest()[:24]


def _read_cache_json(path) -> dict | None:  # JSON 캐시 파일 읽기
    try:
        if not path.exists():
            return None
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None


def _is_cache_valid(cache_obj: dict, ttl_seconds: int) -> bool:  # 캐시가 유효한지 확인
    try:
        created_at = float(cache_obj.get("created_at", 0))
        if created_at <= 0:
            return False
        return (datetime.now().timestamp() - created_at) <= float(ttl_seconds)
    except Exception:
        return False


def _write_cache_json(path, obj: dict) -> None:  # JSON 캐시 파일 저장
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")


def _dedupe_results_by_canonical_url(results: list["SearchResult"]) -> list["SearchResult"]:  # 중복 URL 제거 (콘텐츠가 긴 것 우선)
    best: dict[str, SearchResult] = {}
    for r in results:
        cu = canonicalize_url(r.url)
        if not cu:
            continue
        prev = best.get(cu)
        score = len(r.raw_content or "") + len(r.content or "")
        if prev is None:
            best[cu] = r
            continue
        prev_score = len(prev.raw_content or "") + len(prev.content or "")
        if score > prev_score:
            best[cu] = r
    return list(best.values())


def clean_text(text: str) -> str:  # 텍스트에서 과도한 공백/줄바꿈 정리
    if not text:
        return ""
    t = text.strip()
    t = re.sub(r"\n{3,}", "\n\n", t)
    t = re.sub(r"[ \t]{3,}", "  ", t)
    return t


def guess_source_type(url: str) -> SourceType:  # URL 패턴으로 출처 유형 추정 (공식/뉴스/커뮤니티 등)
    u = (url or "").lower()
    if any(x in u for x in ["gov.", ".go.kr", "korea.kr", "ac.kr", "who.int", "oecd.org", "un.org"]):
        return "official"
    if any(x in u for x in ["news", "press", "journal", "media", "yna.co.kr", "chosun.com", "joongang.co.kr", "hani.co.kr"]):
        return "news"
    if any(x in u for x in ["cafe.naver.com", "dcinside", "ruliweb", "clien.net", "theqoo", "reddit.com"]):
        return "community"
    if any(x in u for x in ["blog", "tistory.com", "brunch.co.kr", "medium.com", "velog.io"]):
        return "blog"
    return "other"


def load_web_page(url: str) -> str:  # 웹 페이지 URL에서 텍스트 콘텐츠 추출
    loader = WebBaseLoader(url, verify_ssl=False)
    docs = loader.load()
    if not docs:
        return ""
    return clean_text(docs[0].page_content)


@dataclass(frozen=True)
class SearchResult:
    title: str
    url: str
    content: str
    raw_content: str


def tavily_search(
    query: str,
    max_results: int = 8,
    search_depth: str = "advanced",
    *,
    ttl_seconds: int | None = None,
    force_refresh: bool = False,
) -> tuple[list[SearchResult], str]:  # Tavily API로 웹 검색 수행 (캐시 지원)
    tavily_api_key = get_env("TAVILY_API_KEY")
    if not tavily_api_key:
        raise ValueError("TAVILY_API_KEY가 설정되지 않았습니다(.env/환경변수).")

    qnorm = _normalize_query(query)
    ttl = int(ttl_seconds if ttl_seconds is not None else int(get_env("TAVILY_CACHE_TTL_SECONDS") or "86400"))
    snapshot_on_miss = (get_env("TAVILY_SAVE_RESOURCES_SNAPSHOT") or "1").strip().lower() not in ("0", "false", "no")

    paths = get_paths()
    key = _tavily_cache_key(qnorm, max_results=max_results, search_depth=search_depth, include_raw_content=True)
    cache_path = paths.cache_dir / f"tavily_{key}.json"

    if not force_refresh:
        cached = _read_cache_json(cache_path)
        if cached and _is_cache_valid(cached, ttl_seconds=ttl):
            items = cached.get("results", []) or []
            out_cached: list[SearchResult] = []
            for r in items:
                out_cached.append(
                    SearchResult(
                        title=(r.get("title", "") or ""),
                        url=(r.get("url", "") or ""),
                        content=(r.get("content", "") or ""),
                        raw_content=(r.get("raw_content", "") or ""),
                    )
                )
            out_cached = _dedupe_results_by_canonical_url(out_cached)
            return out_cached, str(cache_path)

    client = TavilyClient(api_key=tavily_api_key)
    payload = client.search(
        qnorm,
        search_depth=search_depth,
        max_results=max_results,
        include_raw_content=True,
    )
    results = payload.get("results", [])

    out: list[SearchResult] = []
    for r in results:
        url = r.get("url", "") or ""
        raw = r.get("raw_content") or ""
        if not raw and url:
            try:
                raw = load_web_page(url)
            except Exception:
                raw = r.get("content", "") or ""
        out.append(
            SearchResult(
                title=r.get("title", "") or "",
                url=url,
                content=r.get("content", "") or "",
                raw_content=raw,
            )
        )

    out = _dedupe_results_by_canonical_url(out)

    cache_obj = {
        "created_at": datetime.now().timestamp(),
        "ttl_seconds": ttl,
        "query": qnorm,
        "max_results": int(max_results),
        "search_depth": str(search_depth),
        "results": [
            {"title": r.title, "url": r.url, "content": r.content, "raw_content": r.raw_content} for r in out
        ],
    }
    _write_cache_json(cache_path, cache_obj)

    # 기존 동작 유지(선택): 캐시 미스일 때만 스냅샷 파일 저장
    if snapshot_on_miss:
        snap_path = paths.data_dir / f"resources_{datetime.now().strftime('%Y_%m%d_%H%M%S')}.json"
        with snap_path.open("w", encoding="utf-8") as f:
            json.dump(cache_obj["results"], f, ensure_ascii=False, indent=2)
        return out, str(snap_path)

    return out, str(cache_path)


def results_to_documents(results: list[SearchResult], query: str) -> list[Document]:  # 검색 결과를 LangChain Document 객체로 변환
    fetched_at = _now_str()
    docs: list[Document] = []
    for r in results:
        page_content = r.raw_content if len(r.raw_content) >= len(r.content) else r.content
        page_content = clean_text(page_content)
        if not page_content:
            continue
        canonical_source = canonicalize_url(r.url)
        if not canonical_source:
            continue
        docs.append(
            Document(
                page_content=page_content,
                metadata={
                    "title": r.title,
                    "source": r.url,
                    "source_canonical": canonical_source,
                    "query": query,
                    "fetched_at": fetched_at,
                    "source_type": guess_source_type(r.url),
                    "language": "ko",
                },
            )
        )
    return docs


def split_documents(docs: list[Document], chunk_size: int = 1000, chunk_overlap: int = 120) -> list[Document]:  # 문서를 청크 단위로 분할
    splitter = RecursiveCharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    return splitter.split_documents(docs)


def _load_or_build_ingest_index() -> dict:  # 적재된 소스 URL 인덱스 로드 또는 초기 생성
    paths = get_paths()
    idx_path = paths.ingest_index_path
    obj = _read_cache_json(idx_path)
    if isinstance(obj, dict) and isinstance(obj.get("sources"), dict):
        return obj

    # 최초 1회: Chroma 메타데이터를 스캔해서 인덱스를 만든다.
    vs = get_vectorstore()
    stored = vs._collection.get(include=["metadatas"]).get("metadatas", [])  # type: ignore[attr-defined]
    sources: dict[str, dict] = {}
    for m in stored:
        if not isinstance(m, dict):
            continue
        src = canonicalize_url(m.get("source") or m.get("source_canonical") or "")
        if not src:
            continue
        title = (m.get("title") or "").strip()
        q = (m.get("query") or "").strip()
        fetched_at = (m.get("fetched_at") or "").strip()
        entry = sources.get(src) or {"last_fetched_at": fetched_at, "titles": [], "queries": []}
        if fetched_at and (not entry.get("last_fetched_at") or fetched_at > entry.get("last_fetched_at")):
            entry["last_fetched_at"] = fetched_at
        if title and title not in entry["titles"]:
            entry["titles"].append(title)
        if q and q not in entry["queries"]:
            entry["queries"].append(q)
        sources[src] = entry

    built = {"version": 1, "created_at": _now_str(), "sources": sources}
    try:
        _write_cache_json(idx_path, built)
    except Exception:
        pass
    return built


def _save_ingest_index(obj: dict) -> None:  # 적재 인덱스를 파일에 저장
    paths = get_paths()
    try:
        _write_cache_json(paths.ingest_index_path, obj)
    except Exception:
        pass


def ingest_query(query: str, max_results: int = 8, chunk_size: int = 1000, chunk_overlap: int = 120) -> dict:  # 쿼리로 웹 검색 후 결과를 벡터스토어에 적재
    vs = get_vectorstore()
    qnorm = _normalize_query(query)

    idx = _load_or_build_ingest_index()
    known_sources = set((idx.get("sources") or {}).keys())

    results, json_path = tavily_search(query=qnorm, max_results=max_results)
    docs = results_to_documents(results, query=qnorm)

    # 중복 URL 스킵(빠르게): canonical source 기준
    new_docs: list[Document] = []
    for d in docs:
        cs = (d.metadata or {}).get("source_canonical")
        if not cs or cs in known_sources:
            continue
        new_docs.append(d)

    splits = split_documents(new_docs, chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    if splits:
        vs.add_documents(splits)

    # 인덱스 갱신
    src_map = idx.get("sources")
    if not isinstance(src_map, dict):
        src_map = {}
        idx["sources"] = src_map

    for d in new_docs:
        md = d.metadata or {}
        cs = md.get("source_canonical")
        if not cs:
            continue
        entry = src_map.get(cs) or {"last_fetched_at": md.get("fetched_at", ""), "titles": [], "queries": []}
        title = (md.get("title") or "").strip()
        if title and title not in entry["titles"]:
            entry["titles"].append(title)
        if qnorm and qnorm not in entry["queries"]:
            entry["queries"].append(qnorm)
        entry["last_fetched_at"] = md.get("fetched_at", "") or entry.get("last_fetched_at", "")
        src_map[cs] = entry
    _save_ingest_index(idx)

    return {"added_chunks": len(splits), "json_path": json_path}


def _get_chroma_space(vs) -> str:  # Chroma 벡터스토어의 거리 메트릭 타입 추정
    try:
        md = getattr(vs, "_collection").metadata  # type: ignore[attr-defined]
        space = (md or {}).get("hnsw:space") or (md or {}).get("space")
        if isinstance(space, str) and space.strip():
            return space.strip().lower()
    except Exception:
        pass
    return "l2"


def _distance_to_relevance(distance: float, space: str) -> float:  # 거리 값을 0~1 범위의 관련도 점수로 변환
    try:
        d = float(distance)
    except Exception:
        d = 1e9
    s = (space or "l2").lower()

    # cosine distance는 보통 1 - cosine_similarity 형태로 들어온다(0~2 근처).
    if "cos" in s:
        rel = 1.0 - d
    # inner product 계열은 구현/버전에 따라 부호/스케일이 다를 수 있어 보수적으로 squash.
    elif "ip" in s or "inner" in s or "dot" in s:
        rel = 1.0 / (1.0 + max(0.0, d))
    else:
        # l2 distance는 0~무한대. 1/(1+d)로 [0,1]로 squash.
        rel = 1.0 / (1.0 + max(0.0, d))

    # clip to [0, 1]
    if rel < 0.0:
        return 0.0
    if rel > 1.0:
        return 1.0
    return rel


def retrieve_with_scores(
    query: str,
    top_k: int = 5,
    *,
    fetch_k: int | None = None,
    per_source: int = 1,
) -> list[tuple[Document, float]]:  # 벡터스토어에서 유사 문서 검색 (출처 다양성 보장)
    vs = get_vectorstore()
    space = _get_chroma_space(vs)
    k = int(fetch_k) if fetch_k is not None else int(top_k)

    scored_dist = vs.similarity_search_with_score(query, k=k)
    scored_rel: list[tuple[Document, float]] = []
    for d, dist in scored_dist:
        scored_rel.append((d, _distance_to_relevance(dist, space=space)))

    # relevance 높은 순
    scored_rel.sort(key=lambda x: x[1], reverse=True)

    # source 다양성: canonical source 기준 per_source개만 허용
    if per_source <= 0:
        per_source = 1
    by_src_count: dict[str, int] = {}
    out: list[tuple[Document, float]] = []
    for d, rel in scored_rel:
        md = d.metadata or {}
        src = md.get("source_canonical") or md.get("source") or ""
        src_key = canonicalize_url(str(src))
        if not src_key:
            src_key = str(src) or ""
        n = by_src_count.get(src_key, 0)
        if n >= per_source:
            continue
        by_src_count[src_key] = n + 1
        out.append((d, rel))
        if len(out) >= int(top_k):
            break
    return out


