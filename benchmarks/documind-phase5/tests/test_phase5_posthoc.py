from types import SimpleNamespace

import pytest

from phase5.benchmark import ROOT, checked_suite, read_json
from phase5.posthoc_answers import check_answer, evidence_from_context
from phase5.posthoc_retrieval import BM25, random_expected


def page(text, name, page_number):
    return SimpleNamespace(page_content=text, metadata={"source_file": name, "page": page_number})


def test_answer_keys_cover_all_answerable_questions_without_overriding_legacy_paraphrases():
    _, _, questions = checked_suite()
    keys = read_json(ROOT / "phase5/answer-keys.json")
    assert len(keys) == 70
    for question in questions:
        if question.evidence:
            assert keys[question.parent or question.id]


def test_key_checker_handles_percentage_decimal_and_exact_citation_page():
    keys = read_json(ROOT / "phase5/answer-keys.json")
    assert check_answer({"answer": "It is 50% [2]."}, False, keys["S03"]) == [True]
    assert check_answer({"answer": "It is 0.50."}, False, [r"0\.50"]) == [True]
    assert check_answer({"answer": "It is 0.50."}, False, keys["L21"]) == [False]
    assert check_answer({"answer": "It is 0%."}, True, keys["L21"]) == [False]
    row = {"contexts": {"dense": [{"id": 1, "file": "policy.pdf", "page": 1, "text": "Required evidence"},
                                  {"id": 2, "file": "policy.pdf", "page": 2, "text": "Required evidence"}]},
           "evidence": [("policy", 2, "required evidence")]}
    assert evidence_from_context(row, "dense", [1]) == [False]
    assert evidence_from_context(row, "dense", [2]) == [True]


def test_bm25_ranks_matching_postings_and_uniform_hit_math():
    chunks = [page("pump pump motor", "motor.pdf", 1), page("pump repair manual", "manual.pdf", 1),
              page("credit review", "manual.pdf", 2)]
    bm25 = BM25(chunks, k1=1.5, b=0.75)
    assert bm25.search("repair pump", k=3)[0] == 1
    assert bm25.search("never present", k=3) == [0, 1, 2]
    assert bm25.serialized_bytes() > 0
    q = SimpleNamespace(evidence=(("manual", 2, "credit review"),))
    assert random_expected(chunks, q, 2) == pytest.approx(2 / 3)
