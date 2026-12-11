"""Check the frozen answers and the prompt comparison against authored facts."""

import argparse
import re
import unicodedata
from collections import Counter
from pathlib import Path

from .benchmark import ROOT, checked_suite, digest, paired_summary, read_json, write_json
from .review import checked_results
from .run import entries, provenance

VERDICTS = ("dense", "bge", "alternate_prompt")


def normalize(text):
    text = unicodedata.normalize("NFKC", text).casefold()
    text = re.sub(r"\[\s*\d+\s*\]", " ", text)
    text = re.sub(r"(?<=\d),(?=\d{3}\b)", "", text)
    text = text.replace("%", " percent ").replace("×", " x ")
    text = re.sub(r"(?<!\d)\.|\.(?!\d)", " ", text)
    return " ".join(re.sub(r"[^\w.]+", " ", text).split())


def check_answer(answer, refused, patterns):
    if answer is None or refused:
        return [False for _ in patterns]
    text = normalize(answer["answer"])
    return [bool(re.search(rf"(?<![\w.])(?:{pattern})(?!\w|\.\d)", text)) for pattern in patterns]


def evidence_from_context(row, arm, citation_ids=None):
    context = row["contexts"][arm]
    hits = []
    for source, page, phrase in row["evidence"]:
        ids = [chunk["id"] for chunk in context
               if chunk["file"] == source + ".pdf" and chunk["page"] == page
               and normalize(phrase) in normalize(chunk["text"])]
        hits.append(bool(ids if citation_ids is None else set(ids).intersection(citation_ids)))
    return hits


def summarize(rows, config):
    result = {}
    for arm in VERDICTS:
        answerable = [r["conditions"][arm] for r in rows if r["kind"] != "unanswerable"]
        unanswerable = [r["conditions"][arm] for r in rows if r["kind"] == "unanswerable"]
        refused = [r for r in answerable if r["refused"]]
        result[arm] = {"answerable": len(answerable), "unanswerable": len(unanswerable),
                       "complete_key_match": sum(r["all_match"] for r in answerable),
                       "complete_key_match_with_expected_citations": sum(r["all_match"] and r["all_cited"] for r in answerable),
                       "false_refusals": len(refused), "false_refusals_with_any_gold_in_context": sum(r["any_retrieved"] for r in refused),
                       "false_refusals_with_all_gold_in_context": sum(r["all_retrieved"] for r in refused),
                       "correct_refusals": sum(r["refused"] for r in unanswerable),
                       "invalid_outputs": sum(r["invalid"] for r in [*answerable, *unanswerable])}
    paired = {}
    populations = {"answerable": [r for r in rows if r["kind"] != "unanswerable"],
                   "unanswerable": [r for r in rows if r["kind"] == "unanswerable"]}
    for name, group in populations.items():
        columns = ("all_match", "refused") if name == "answerable" else ("refused",)
        paired[name] = paired_summary([
            {"group": row["group"], "scores": {
                label: {measure: int(row["conditions"][arm][measure]) for measure in columns}
                for label, arm in [("dense", "dense"), ("bge", "alternate_prompt")]}}
            for row in group], config)
        paired[name]["alternate_prompt"] = paired[name].pop("bge")
        paired[name]["alternate_minus_dense"] = paired[name].pop("bge_minus_dense")
    return result, paired


def run(frozen, comparison, output):
    rows, stages, receipts = checked_results(frozen)
    config, _, _ = checked_suite()
    key_file = ROOT / "phase5/answer-keys.json"
    key = read_json(key_file)
    need_pattern = {row["id"] for row in rows if row["kind"] not in ("paraphrase", "unanswerable")}
    if set(key) != need_pattern or any(not facts for facts in key.values()):
        raise ValueError("The expected fact keys must cover every non-paraphrase answerable question.")
    alternative = comparison / "prompt-answers.jsonl"
    alt_receipt = read_json(comparison / "prompt-receipt.json")
    if digest(alternative) != alt_receipt["answers_sha256"] or alt_receipt["sha256"]["retrieval"] != digest(frozen / "retrieval.json"):
        raise ValueError("The alternate answer receipt does not match the saved inputs.")
    if alt_receipt["sha256"]["prompt"] != digest(ROOT / "phase5/posthoc-answer-prompt.txt"):
        raise ValueError("The alternate prompt has changed.")
    alternate = entries(alternative)
    if set(alternate) != {(r["id"], "dense") for r in rows}:
        raise ValueError("The alternate prompt requires one saved output per question.")
    results = []
    for row in rows:
        patterns = key.get(row["parent"] or row["id"], [])
        for pattern in patterns:
            re.compile(pattern)
        item = {"id": row["id"], "kind": row["kind"], "group": row["group"],
                "pattern_key": (row["parent"] or row["id"]) if patterns else None, "conditions": {}}
        for arm in VERDICTS:
            variant = "dense" if arm == "alternate_prompt" else arm
            record = (alternate if arm == "alternate_prompt" else stages["generate"])[row["id"], variant]
            value = record["output"]["value"]
            matches = check_answer(value, record["refused"], patterns)
            gold = evidence_from_context(row, variant)
            cites = evidence_from_context(row, variant, value["citations"] if value else [])
            item["conditions"][arm] = {"refused": record["refused"], "invalid": value is None, "patterns_match": matches,
                                       "all_match": bool(matches) and all(matches), "any_retrieved": any(gold),
                                       "all_retrieved": bool(gold) and all(gold), "all_cited": bool(cites) and all(cites)}
        results.append(item)
    metrics, prompt_interval = summarize(results, config["bootstrap"])
    frozen_ranks = {row["id"]: row for row in rows}
    failures = {}
    for qid in ("L09", "L10", "L28", "U02"):
        row = frozen_ranks[qid]
        failures[qid] = {
            "question": row["question"], "gold": row["evidence"], "ranks": row["ranks"], "why_unanswerable": row["absence_reason"],
            "top_three": {arm: [{k: p[k] for k in ("file", "page")} for p in docs] for arm, docs in row["contexts"].items()},
            "original_answers": {arm: stages["generate"][(qid, arm)]["output"]["value"] for arm in ("dense", "bge")},
            "alternate_dense_answer": alternate[(qid, "dense")]["output"]["value"],
            "raw_judge_labels": {arm: stages["judge"][(qid, arm)]["output"]["value"] for arm in ("dense", "bge")},
        }
    rule_errors = {}
    for arm in ("dense", "bge"):
        exact_refusals = [key for key, answer in stages["generate"].items() if key[1] == arm and answer["refused"]]
        raw = [stages["judge"][key]["output"]["value"] for key in exact_refusals]
        rule_errors[arm] = dict(Counter(v["verdict"] if v else "invalid" for v in raw))
    write_json(output, {**provenance(), "study": "post-hoc",
                        "inputs": {"answer_keys_sha256": digest(key_file), "original_answers_sha256": receipts["generate"]["rows_sha256"],
                                   "original_judgments_sha256": receipts["judge"]["rows_sha256"], "alternate_answers_sha256": digest(alternative)},
                        "bootstrap": config["bootstrap"], "metrics": metrics, "prompt_paired_comparison": prompt_interval,
                        "answers": results, "failure_cases": failures, "raw_judge_labels_on_exact_refusals": rule_errors})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frozen-run", type=Path, required=True)
    parser.add_argument("--comparison", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    run(args.frozen_run, args.comparison, args.output)
