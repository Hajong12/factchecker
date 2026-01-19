from __future__ import annotations

from functools import lru_cache

from langchain_chroma import Chroma
from langchain_openai import OpenAIEmbeddings

from factchecker_web.backend.config import get_paths


@lru_cache(maxsize=1)
def get_vectorstore() -> Chroma:  # Chroma 벡터스토어 인스턴스 반환 (싱글톤)
    paths = get_paths()
    embedding = OpenAIEmbeddings(model="text-embedding-3-large")
    return Chroma(
        persist_directory=str(paths.chroma_dir),
        embedding_function=embedding,
    )


