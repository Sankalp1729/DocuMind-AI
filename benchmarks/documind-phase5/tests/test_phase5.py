from collections import Counter

import pytest

from phase5.benchmark import ARMS, checked_suite, paired_summary, rank_scores
from phase5.local_models import is_refusal, valid_answer, valid_judgment
from phase5.review import agreement_table, sample_review


def test_legacy_pairing_and_missing_answers_are_explicit():
    _, _, questions = checked_suite()
    legacy = {row.id: row for row in questions if row.kind == "legacy"}
    assert len(legacy) == 30
    for row in questions:
        if row.parent:
            assert row.evidence == legacy[row.parent].evidence and row.group == legacy[row.parent].group
        if row.kind == "unanswerable":
            assert not row.evidence and row.absence_reason


def test_standard_retrieval_hit_is_distinct_from_complete_evidence():
    metric = rank_scores([1, 4], [1, 3, 5])
    assert metric["hit_at_3"] == 1 and metric["complete_at_3"] == 0
    assert metric["complete_at_5"] == 1 and metric["mrr_at_8"] == 1
    assert rank_scores([None, None], [3])["mrr_at_8"] == 0


def test_bootstrap_pairs_the_same_blocks():
    rows = [{"group": group, "scores": {arm: {"hit": value} for arm in ARMS}}
            for group, value in (("manual-one", 1), ("manual-one", 1), ("manual-two", 0))]
    delta = paired_summary(rows, {"seed": 7, "draws": 250, "confidence_level": .95})["bge_minus_dense"]["hit"]
    assert delta == {"estimate": 0.0, "ci_low": 0.0, "ci_high": 0.0}


def test_manual_sample_contains_unique_questions_and_hides_judge_fields():
    rows = [{"id": str(i), "question": str(i), "contexts": {arm: [] for arm in ARMS}} for i in range(35)]
    answers = {(row["id"], arm): {"output": {"value": {"answer": "Test", "citations": []}}}
               for row in rows for arm in ARMS}
    config = {"seed": 10, "variant_seed": 11, "questions": 30, "arms_balanced": True}
    visible, internal = sample_review(rows, answers, config)
    assert (visible, internal) == sample_review(rows, answers, config)
    assert len({item["id"] for item in internal["assignments"]}) == 30
    assert Counter(item["arm"] for item in internal["assignments"]) == {"dense": 15, "bge": 15}
    assert set(visible["items"][0]) == {"review_id", "question", "passages", "answer"}


def test_agreement_handles_missing_judge_and_duplicate_human_ratings():
    mapping = [{"review_id": str(i), "id": str(i), "arm": "dense"} for i in range(3)]
    ratings = [{"review_id": str(i), "label": label} for i, label in enumerate(("supported", "unsupported", "refusal"))]
    verdicts = {("0", "dense"): {"output": {"value": {"verdict": "supported"}}},
                ("1", "dense"): {"output": {"value": {"verdict": "unsupported"}}},
                ("2", "dense"): {"output": {"value": None}}}
    assert agreement_table(mapping, ratings, verdicts)["cohens_kappa"] == 1
    assert agreement_table(mapping, ratings, verdicts)["invalid_judge_ids"] == ["2"]
    with pytest.raises(ValueError, match="exactly one"):
        agreement_table(mapping, [ratings[0], ratings[0], ratings[2]], verdicts)


def test_refusal_requires_the_exact_text_and_no_citations():
    answer = {"answer": "Insufficient evidence in the supplied documents.", "citations": []}
    assert valid_answer(answer) and is_refusal(answer, {"refusal_text": answer["answer"]})
    assert not is_refusal({**answer, "citations": [1]}, {"refusal_text": answer["answer"]})
    assert not valid_answer({**answer, "citations": [[1]]})
    assert not valid_judgment({"verdict": "probably", "reason": "unavailable"})
