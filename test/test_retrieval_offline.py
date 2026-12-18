"""Exercise real ranking and HTTP routing without model downloads."""

from unittest.mock import Mock

import numpy as np
import pytest
from fastapi.testclient import TestClient

from api.rag_routes import get_retrieval_service
from main import app
from rag import retrieval_service, rag_service
from rag.reranker import Reranker


@pytest.fixture
def service(monkeypatch):
    chunks = [
        {"chunk_id": str(i), "embed_text": word, "text": word,
         "content_type": scope, "source": "paper.pdf"}
        for i, (word, scope) in enumerate([
            ("alpha", "reference"), ("beta", "body"), ("alpha", "body")
        ])
    ]
    vectors = np.array([[1, 0], [1, 0], [0, 1]], dtype=np.float32)
    monkeypatch.setattr(retrieval_service, "load_index", lambda: (chunks, vectors, {}))
    monkeypatch.setattr(retrieval_service, "EmbeddingService", Mock(side_effect=AssertionError))
    return retrieval_service.RetrievalService()


def test_scope_cache_and_zero_idf(service):
    for scope, row in [("body", "2"), ("reference", "0"), ("body", "2")]:
        results = service.search("alpha", "bm25", scope=scope)["results"]
        assert [item["chunk_id"] for item in results] == [row]
    assert len(service._indexes) == 2


def test_hybrid_and_rerank(service, monkeypatch):
    service._embedding = Mock()
    service._embedding.encode_query.return_value = [1, 0]
    fused = service.search("alpha", "hybrid", top_k=1)["results"]
    assert fused[0]["chunk_id"] == "2"
    reranker = Reranker.__new__(Reranker)
    reranker.model = Mock()
    reranker.model.predict.return_value = [1.0, 0.0]
    monkeypatch.setattr(retrieval_service, "get_reranker", lambda: reranker)
    ranked = service.search("alpha", "hybrid", top_k=1, rerank=True)["results"]
    assert ranked[0]["chunk_id"] == "1"
    assert ranked[0]["score_type"] == "cross_encoder"
    assert len(reranker.model.predict.call_args.args[0]) == 2


def test_ask_without_credentials(service, monkeypatch):
    monkeypatch.setitem(app.dependency_overrides, get_retrieval_service, lambda: service)
    monkeypatch.delenv("LLM_API_KEY", raising=False)
    rag_service.get_answer_client.cache_clear()
    with TestClient(app) as client:
        response = client.post("/rag/ask", json={"query": "absent", "method": "bm25"})
        assert response.status_code == 200
        assert response.json()["sources"] == []
        assert response.json()["model"] is None
        response = client.post("/rag/ask", json={"query": "alpha", "method": "bm25"})
        assert response.status_code == 503
        for route in ["/rag/search", "/rag/ask"]:
            assert client.post(route, json={"query": "   "}).status_code == 422


@pytest.mark.parametrize("answer,expected", [
    ("Evidence [1].", "valid"), ("Evidence [0][4].", "invalid"),
    ("No citation", "missing"), ("", "missing"),
])
def test_answer_references(service, monkeypatch, answer, expected):
    client = Mock()
    choice = Mock()
    choice.message.content = answer
    client.chat.completions.create.return_value = Mock(choices=[choice], model="test")
    monkeypatch.setenv("LLM_MODEL", "test")
    monkeypatch.setattr(rag_service, "get_answer_client", lambda: client)
    result = rag_service.RAGService(service).ask("alpha", method="bm25")
    assert result["citation_status"] == expected
    assert result["cited_ranks"] == ([1] if expected == "valid" else [])


def test_translation_keeps_original_question(service, monkeypatch):
    monkeypatch.setattr(rag_service, "english_query", lambda query: "absent")
    response = rag_service.RAGService(service).ask("中文问题", method="bm25", translate=True)
    assert response["query"] == "中文问题"
    assert response["retrieval_query"] == "absent"
    assert response["citation_status"] == "no_evidence"


def test_document_isolation_and_duplicate_ids(tmp_path, monkeypatch):
    import json
    from rag import index_store
    from rag.embedding_service import MODEL_NAME

    monkeypatch.setattr(index_store, "ROOT", tmp_path)
    monkeypatch.setattr(index_store, "INDEX_DIR", tmp_path / "base")
    other = tmp_path / "data/collections/second"
    for folder, word in [(tmp_path / "base", "alpha"), (other, "beta")]:
        folder.mkdir(parents=True)
        rows = [{"source": "sample.pdf", "chunk_id": "one", "content_type": "body",
                 "text": word, "embed_text": word}]
        meta = dict(model_name=MODEL_NAME, embedding_dim=2, chunk_count=1,
                    normalized=True, text_field="embed_text", row_to_chunk_id=["one"],
                    source_file="input.json")
        (folder / "chunks.json").write_text(json.dumps(rows))
        (folder / "manifest.json").write_text(json.dumps(meta))
        np.save(folder / "embeddings.npy", np.array([[1., 0.]]))
    engine = retrieval_service.RetrievalService()
    assert engine.search("alpha", "bm25", document_id="sample")["total"] == 1
    assert engine.search("alpha", "bm25", document_id="second")["total"] == 0
    hit = engine.search("beta", "bm25", document_id="second")["results"][0]
    assert hit["chunk_id"] == "second:one"
    assert hit["document_id"] == "second"
    with pytest.raises(ValueError):
        engine.search("beta", "bm25", document_id="missing")
    meta["model_name"] = "incompatible"
    (other / "manifest.json").write_text(json.dumps(meta))
    with pytest.raises(ValueError, match="Incompatible"):
        index_store.load_collection()


def test_workspace_and_document_filter(service, monkeypatch):
    monkeypatch.setitem(app.dependency_overrides, get_retrieval_service, lambda: service)
    with TestClient(app) as client:
        assert "Paper Desk" in client.get("/").text
        assert client.get("/rag/documents").json() == [{"document_id": "paper", "chunks": 3}]
        body = {"query": "alpha", "method": "bm25", "document_id": "paper"}
        assert client.post("/rag/search", json=body).json()["total"] == 1
        body["document_id"] = "unknown"
        assert client.post("/rag/search", json=body).status_code == 400
