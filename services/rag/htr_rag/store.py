"""Conexão com o banco vetorial (pgvector) e o modelo de embeddings."""

from __future__ import annotations

from functools import lru_cache

from htr_common.config import Settings, get_settings


@lru_cache(maxsize=1)
def get_embeddings(model_name: str, device: str):
    from langchain_huggingface import HuggingFaceEmbeddings

    # O e5 recomenda embeddings normalizados.
    return HuggingFaceEmbeddings(
        model_name=model_name,
        model_kwargs={"device": device},
        encode_kwargs={"normalize_embeddings": True},
    )


def get_vector_store(settings: Settings | None = None):
    from langchain_postgres import PGVector

    settings = settings or get_settings()
    return PGVector(
        embeddings=get_embeddings(settings.embedding_model, settings.embedding_device),
        collection_name=settings.pgvector_collection,
        connection=settings.pgvector_url,
        use_jsonb=True,
    )
