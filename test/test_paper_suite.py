from scripts.evaluate_papers import measure


def test_cross_document_hit_is_not_complete_coverage():
    case = {"evidence": [{"chunk_id": "a"}, {"chunk_id": "b"}]}
    result = measure(case, [{"chunk_id": "other"}, {"chunk_id": "b"}])
    assert result == {"hit3": 1, "mrr5": 0.5, "recall5": 0.5, "complete5": 0}


def test_empty_retrieval_is_separate_from_ranking_metrics():
    assert measure({"evidence": []}, []) == {"empty": True}
    assert measure({"evidence": []}, [{"chunk_id": "irrelevant"}]) == {"empty": False}
