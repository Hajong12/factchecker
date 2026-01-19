from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import os


@dataclass(frozen=True)
class AppPaths:
    base_dir: Path
    data_dir: Path
    chroma_dir: Path
    cache_dir: Path
    ingest_index_path: Path
    prompts_dir: Path
    static_dir: Path


def get_paths() -> AppPaths:  # 애플리케이션에서 사용하는 주요 경로들 반환
    base_dir = Path(__file__).resolve().parent.parent
    data_dir = base_dir / "data"
    chroma_dir = data_dir / "chroma_store"
    cache_dir = data_dir / "cache"
    ingest_index_path = data_dir / "ingest_index.json"
    prompts_dir = base_dir / "prompts"
    static_dir = base_dir / "static"

    data_dir.mkdir(parents=True, exist_ok=True)
    chroma_dir.mkdir(parents=True, exist_ok=True)
    cache_dir.mkdir(parents=True, exist_ok=True)
    prompts_dir.mkdir(parents=True, exist_ok=True)
    static_dir.mkdir(parents=True, exist_ok=True)

    return AppPaths(
        base_dir=base_dir,
        data_dir=data_dir,
        chroma_dir=chroma_dir,
        cache_dir=cache_dir,
        ingest_index_path=ingest_index_path,
        prompts_dir=prompts_dir,
        static_dir=static_dir,
    )


def get_env(name: str) -> str | None:  # 환경변수 값 조회 (빈 값은 None 반환)
    v = os.getenv(name)
    return v if v and v.strip() else None


