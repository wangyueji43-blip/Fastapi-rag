
from pathlib import Path
from threading import Lock

from rag.embedding_service import EmbeddingService
from rag.reranker import get_reranker
from rag.index_store import load_collection as load_index

from rag.docling_retrieval import (
    select_candidates,
    dense_search,
    BM25Index,
)

from rag.docling_fusion import rrf_fusion


class RetrievalService:
    """
    RAG检索服务。

    负责协调Dense、BM25和RRF，并返回标准化结果。
    """

    def __init__(self):
        self.chunks, self.vectors, self.manifest = load_index()
        self.document_ids = [
            row.get("document_id") or Path(row.get("source") or "sample.pdf").stem
            for row in self.chunks
        ]
        self._indexes = {}
        self._embedding = None
        self._lock = Lock()

    @property
    def embedding_service(self):
        with self._lock:
            if self._embedding is None:
                self._embedding = EmbeddingService()
            return self._embedding

    def _bm25(self, scope, candidates):
        with self._lock:
            if scope not in self._indexes:
                self._indexes[scope] = BM25Index(self.chunks, candidates)
            return self._indexes[scope]

    @staticmethod
    def _union_candidates(*result_lists):
        """
        合并不同检索器的候选结果，并按 chunk_id 去重。
        """
        candidates = {}

        for results in result_lists:
            for item in results:
                chunk_id = item["chunk_id"]

                if chunk_id not in candidates:
                    candidates[chunk_id] = item.copy()

        return list(candidates.values())

    def search(
        self,
        query: str,
        method: str = "hybrid",
        top_k: int = 5,
        scope: str = "body",
        rerank: bool = False,
        document_id: str | None = None,
    ):
        if not query or not query.strip():
            raise ValueError("query不能为空")

        if top_k < 1:
            raise ValueError("top_k必须大于0")

        if method not in {"dense", "bm25", "hybrid"}:
            raise ValueError("不支持的检索方法")

        if scope not in {"body", "reference", "all"}:
            raise ValueError("不支持的检索范围")



        if document_id is not None and document_id not in self.document_ids:
            raise ValueError("Unknown document_id")

        if rerank:
            methods = ("dense", "bm25") if method == "hybrid" else (method,)
            pools = [
                self.search(query, name, max(20, top_k), scope, False, document_id)["results"]
                for name in methods
            ]
            pool = self._union_candidates(*pools)
            ranked = get_reranker().rerank(query, pool, top_k) if pool else []
            return {"query": query, "method": method, "scope": scope,
                    "total": len(ranked), "results": ranked}

        candidates = select_candidates(self.chunks, scope)
        if document_id is not None:
            candidates = [i for i in candidates if self.document_ids[i] == document_id]
        index_key = (scope, document_id)
        if not candidates:
            return {
                "query": query,
                "method": method,
                "scope": scope,
                "total": 0,
                "results": [],
            }

        # Hybrid召回阶段使用较大的候选池
        pool_size = min(
            len(candidates),
            max(top_k * 4, 20),
        )

        if method == "dense":
            ranked = dense_search(
                query,
                self.embedding_service,
                self.vectors,
                candidates,
                top_k,
            )

            score_type = "cosine_similarity"

        elif method == "bm25":
            ranked = self._bm25(index_key, candidates).search(query, top_k)

            score_type = "bm25"

        else:
            dense_results = dense_search(
                query,
                self.embedding_service,
                self.vectors,
                candidates,
                pool_size,
            )

            bm25_results = self._bm25(index_key, candidates).search(query, pool_size)

            ranked = rrf_fusion(
                dense_results,
                bm25_results,
                top_k,
            )

            score_type = "rrf"

        formatted = []

        for rank, item in enumerate(ranked, start=1):
            chunk = self.chunks[item["index"]]

            formatted.append({
                "rank": rank,
                "chunk_id": chunk["chunk_id"],
                "document_id": self.document_ids[item["index"]],
                "source": chunk.get("source", ""),
                "content": chunk["text"],
                "pages": chunk.get("pages", []),
                "headings": chunk.get("headings", []),
                "content_type": chunk.get(
                    "content_type", "unknown"
                ),
                "score": float(item["score"]),
                "score_type": score_type,
            })

        return {
            "query": query,
            "method": method,
            "scope": scope,
            "total": len(formatted),
            "results": formatted,
        }
    
