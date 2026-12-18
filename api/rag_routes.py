
from functools import lru_cache

from fastapi import APIRouter, Depends, HTTPException

from rag.retrieval_service import RetrievalService
from schemas.rag import SearchRequest, SearchResponse

from openai import APIError, APITimeoutError

from rag.rag_service import RAGService
from schemas.rag import AskRequest, AskResponse

router = APIRouter(
    prefix="/rag",
    tags=["RAG"],
)


@lru_cache(maxsize=1)
def get_retrieval_service() -> RetrievalService:
    """
    复用同一个RetrievalService实例。
    """
    return RetrievalService()


@router.post(
    "/search",
    response_model=SearchResponse,
)
def rag_search(
    request: SearchRequest,
    service: RetrievalService = Depends(
        get_retrieval_service
    ),
):
    try:
        return service.search(
            query=request.query,
            **({"document_id": request.document_id} if request.document_id else {}),
            method=request.method,
            top_k=request.top_k,
            scope=request.scope,
            rerank=request.rerank,
        )

    except ValueError as exc:
        raise HTTPException(
            status_code=400,
            detail=str(exc),
        ) from exc


@router.post(
    "/ask",
    response_model=AskResponse,
)
def rag_ask(
    request: AskRequest,
    retrieval_service=Depends(get_retrieval_service),
):
    try:
        # 复用已有RetrievalService
        rag_service = RAGService(
            retrieval_service=retrieval_service
        )

        result = rag_service.ask(
            translate=request.translate,
            query=request.query,
            **({"document_id": request.document_id} if request.document_id else {}),
            method=request.method,
            top_k=request.top_k,
            scope=request.scope,
            rerank =request.rerank,
        )

        return result

    except ValueError as exc:
        raise HTTPException(
            status_code=400,
            detail=str(exc),
        ) from exc

    except APITimeoutError as exc:
        raise HTTPException(status_code=504, detail="模型请求超时") from exc
    except APIError as exc:
        raise HTTPException(status_code=502, detail="模型服务调用失败") from exc


@router.get("/documents")
def documents(service: RetrievalService = Depends(get_retrieval_service)):
    from collections import Counter
    return [{"document_id": doc, "chunks": count}
            for doc, count in sorted(Counter(service.document_ids).items())]
