"""Evaluate known evidence without using an LLM, LangSmith or web search."""

import json
from pathlib import Path
from collections import Counter
from statistics import mean

from rag.retrieval_service import RetrievalService


def validate(cases, service):
    expected = dict(keyword=20, paraphrase=20, chinese=20, cross=15, numeric=10, unanswerable=15)
    if Counter(c["group"] for c in cases) != expected:
        raise ValueError("Unexpected group counts")
    for field in ("id", "question"):
        if len({c[field] for c in cases}) != len(cases):
            raise ValueError("Duplicate " + field)
    corpus = {chunk["chunk_id"]: (doc, chunk["pages"])
              for doc, chunk in zip(service.document_ids, service.chunks)}
    for case in cases:
        refs = case["evidence"]
        count = {"cross": 2, "unanswerable": 0}.get(case["group"], 1)
        if len(refs) != count or len({r["document"] for r in refs}) != count:
            raise ValueError(case["id"])
        for ref in refs:
            if corpus.get(ref["chunk_id"]) != (ref["document"], ref["pages"]):
                raise ValueError(case["id"])


def measure(case, items):
    expected = {ref["chunk_id"] for ref in case["evidence"]}
    ids = [item["chunk_id"] for item in items]
    ranks = [i for i, key in enumerate(ids, 1) if key in expected]
    if not expected:
        return {"empty": not ids}
    return {"hit3": int(any(i <= 3 for i in ranks)),
            "mrr5": 1 / min(ranks) if ranks else 0,
            "recall5": len(set(ids) & expected) / len(expected),
            "complete5": int(expected.issubset(ids))}


def main():
    service = RetrievalService()
    cases = json.loads(Path("evaluation/papers_100.json").read_text(encoding="utf8"))
    validate(cases, service)
    output = Path("data/evaluation/papers_100.json")
    output.parent.mkdir(exist_ok=True, parents=True)
    results = []
    for number, case in enumerate(cases, 1):
        for name in ("bm25", "dense", "hybrid", "rerank"):
            method = "hybrid" if name == "rerank" else name
            items = service.search(case["question"], method, 5, "all", name == "rerank")["results"]
            results.append(dict(id=case["id"], group=case["group"], method=name,
                                ids=[item["chunk_id"] for item in items], **measure(case, items)))
        if number % 10 == 0:
            print(number, flush=True)
    temporary = output.with_suffix(".tmp")
    temporary.write_text(json.dumps(results, indent=2), encoding="utf8")
    temporary.replace(output)
    for name in ("bm25", "dense", "hybrid", "rerank"):
        rows = [r for r in results if r["method"] == name]
        valid = [r for r in rows if "hit3" in r]
        print(name, sum(r["hit3"] for r in valid),
              round(mean(r["mrr5"] for r in valid), 4),
              round(mean(r["recall5"] for r in valid), 4),
              sum(r["complete5"] for r in rows if r["group"] == "cross"),
              sum(r.get("empty", False) for r in rows))


if __name__ == "__main__":
    main()
