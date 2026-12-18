"""Evaluate the API retrieval path with partially labeled evidence."""

from pathlib import Path
import json
import argparse
from time import perf_counter

from rag.retrieval_service import RetrievalService


def compare(service, cases):
    rows = []
    for case in cases:
        expected = set(case["relevant_chunk_ids"])
        scope = case["scope"]
        available = {c["chunk_id"] for c in service.chunks if c["content_type"] == scope}
        if not expected or not expected.issubset(available):
            raise ValueError(case["query_id"])
        for method, rerank in [("bm25", False), ("dense", False), ("hybrid", False), ("hybrid", True)]:
            start = perf_counter()
            items = service.search(case["question"], method, 5, scope, rerank, document_id="sample")["results"]
            ranks = [r["rank"] for r in items if r["chunk_id"] in expected]
            rows.append({
                "id": case["query_id"], "group": case.get("group", "direct"), "scope": scope, "method": "rerank" if rerank else method,
                "top5": [r["chunk_id"] for r in items],
                "hit3": int(any(rank <= 3 for rank in ranks)),
                "rr5": 1 / min(ranks) if ranks else 0,
                "recall5": len(ranks) / len(expected),
                "elapsed_ms": round((perf_counter() - start) * 1000, 1),
            })
        print(case["query_id"], "done", flush=True)
    return rows


if __name__ == "__main__":
    cases = json.loads(Path("evaluation/retrieval_checks.json").read_text(encoding="utf8"))
    parser = argparse.ArgumentParser()
    parser.add_argument("--translated", action="store_true", help="Replay four saved English rewrites")
    translated = parser.parse_args().translated
    if translated:
        cases = json.loads(Path("evaluation/translated_checks.json").read_text(encoding="utf8"))
    rows = compare(RetrievalService(), cases)
    output = Path("data/evaluation") / ("translated_checks.json" if translated else "retrieval_checks.json")
    output.parent.mkdir(exist_ok=True, parents=True)
    output.write_text(json.dumps(rows, indent=2), encoding="utf8")
    for method in ("bm25", "dense", "hybrid", "rerank"):
        group = [row for row in rows if row["method"] == method]
        print(method, {key: round(sum(row[key] for row in group) / len(group), 4)
                       for key in ("hit3", "rr5", "recall5")})
