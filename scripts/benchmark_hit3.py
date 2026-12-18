"""Evaluate known evidence through the same retrieval service as /rag/search."""

import argparse
import json
from pathlib import Path

from rag.retrieval_service import RetrievalService


def evaluate(service, examples, method, rerank):
    if not examples:
        raise ValueError("Empty evaluation set")
    hits = 0
    for case in examples:
        expected = set(case["relevant_chunk_ids"])
        scope = case["scope"]
        available = {
            chunk["chunk_id"] for chunk in service.chunks
            if scope == "all" or chunk["content_type"] == scope
        }
        if not expected or not expected.issubset(available):
            raise ValueError(f"Check annotations and index for {case['query_id']}")
        result = service.search(
            query=case["question"], method=method, scope=scope,
            top_k=3, rerank=rerank,
        )
        ids = [row["chunk_id"] for row in result["results"]]
        hit = bool(expected.intersection(ids))
        hits += int(hit)
        print(case["query_id"], "HIT" if hit else "MISS", ids)
    print(f"{method} rerank={rerank} Hit@3={hits}/{len(examples)}")
    return hits


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bm25-only", action="store_true")
    args = parser.parse_args()
    dataset = Path("evaluation/dcmagrn_retrieval_dev.json")
    cases = json.loads(dataset.read_text(encoding="utf-8"))
    service = RetrievalService()
    evaluate(service, cases, "bm25", False)
    if not args.bm25_only:
        evaluate(service, cases, "dense", False)
        evaluate(service, cases, "hybrid", False)
        evaluate(service, cases, "hybrid", True)
