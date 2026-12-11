"""Summarize the machine evaluation and import the user's blind review labels."""

import hashlib
import json
import random
from collections import Counter
from datetime import datetime, timezone

from .benchmark import ARMS, ROOT, canonical, digest, paired_summary, read_json, write_json
from .local_models import LABELS
from .run import entries


def checked_results(run):
    retrieval = run / "retrieval.json"
    rows = read_json(retrieval)["questions"]
    keys = {(row["id"], arm) for row in rows for arm in ARMS}
    results = {}
    receipts = {}
    for stage in ("generate", "judge"):
        path = run / f"{stage}.jsonl"
        receipt = receipts[stage] = read_json(run / f"{stage}-receipt.json")
        if receipt["retrieval_sha256"] != digest(retrieval) or receipt["rows_sha256"] != digest(path):
            raise ValueError(f"{stage} does not match its receipt.")
        results[stage] = entries(path)
        if set(results[stage]) != keys or receipt["rows"] != len(keys):
            raise ValueError(f"The {stage} pass does not contain one row per question and arm.")
    if receipts["judge"]["generation_sha256"] != receipts["generate"]["rows_sha256"]:
        raise ValueError("Judge receipt binds a different generation checkpoint.")
    return rows, results, receipts


def sample_review(rows, generated, cfg):
    by_id = {row["id"]: row for row in rows}
    ids = random.Random(cfg["seed"]).sample(sorted(by_id), cfg["questions"])
    arms = list(ARMS) * (cfg["questions"] // len(ARMS))
    if not cfg["arms_balanced"] or len(arms) != len(ids):
        raise ValueError("The frozen sample requires equal representation of the retrieval methods.")
    random.Random(cfg["variant_seed"]).shuffle(arms)
    visible = []
    mapping = []
    for i, (qid, arm) in enumerate(zip(ids, arms, strict=True), 1):
        key = f"R{i:02}"
        row = by_id[qid]
        output = generated[(qid, arm)]["output"]
        answer = output["value"] or {"answer": output["trials"][-1]["response"], "citations": []}
        visible.append({"review_id": key, "question": row["question"], "passages": row["contexts"][arm], "answer": answer})
        mapping.append({"review_id": key, "id": qid, "arm": arm})
    identity = hashlib.sha256(canonical(visible)).hexdigest()
    return {"sample_sha256": identity, "items": visible}, {"sample_sha256": identity, "assignments": mapping}


def machine_metrics(rows, results, cfg):
    refusal_sets = {"unanswerable": [r for r in rows if r["kind"] == "unanswerable"],
                    "answerable": [r for r in rows if r["kind"] != "unanswerable"]}
    refusal = {}
    for population, group in refusal_sets.items():
        refusal[population] = paired_summary([
            {**r, "scores": {arm: {"refusal_rate": int(results["generate"][(r["id"], arm)]["refused"])}
                              for arm in ARMS}} for r in group], cfg["bootstrap"])
    faithfulness = {}
    for arm in ARMS:
        verdicts = [entry["output"]["value"] for (qid, method), entry in results["judge"].items() if method == arm]
        labels = Counter(verdict["verdict"] if verdict is not None else "invalid_judge_output" for verdict in verdicts)
        bad_answers = sum(entry["output"]["value"] is None for (qid, method), entry in results["generate"].items() if method == arm)
        faithfulness[arm] = {"answers": len(verdicts), **{label: labels[label] for label in (*LABELS, "invalid_judge_output")},
                             "invalid_generation": bad_answers, "supported_share_of_all_answers": labels["supported"] / len(verdicts)}
    return refusal, faithfulness


def render_review(sample, target):
    template = (ROOT / "phase5" / "review.html").read_text(encoding="utf-8")
    embedded = json.dumps(sample, ensure_ascii=True).replace("<", "\\u003c")
    with target.open("x", encoding="utf-8", newline="\n") as stream:
        stream.write(template.replace("__REVIEW_DATA__", embedded, 1))


def prepare_review(run):
    retrieval = run / "retrieval.json"
    answers = run / "generate.jsonl"
    receipt = read_json(run / "generate-receipt.json")
    if digest(answers) != receipt["rows_sha256"] or digest(retrieval) != receipt["retrieval_sha256"]:
        raise ValueError("The human review requires the frozen generation results.")
    protocol = read_json(ROOT / "phase5" / "protocol-v1.json")
    visible, mapping = sample_review(read_json(retrieval)["questions"], entries(answers), protocol["manual_review"])
    visible_path, key_path = run / "review-items.json", run / "review-key.json"
    existing = list(run.glob("DocuMind-Blind-Review-*.html"))
    if existing:
        if read_json(visible_path) != visible or read_json(key_path) != mapping:
            raise ValueError("An existing review is bound to different evidence.")
        return mapping, existing[0]
    write_json(visible_path, visible)
    write_json(key_path, mapping)
    today = datetime.now().astimezone().date().isoformat()
    form = run / f"DocuMind-Blind-Review-{today}.html"
    render_review(visible, form)
    return mapping, form


def report(run, provenance):
    rows, results, receipts = checked_results(run)
    retrieval = read_json(run / "retrieval.json")
    protocol = read_json(ROOT / "phase5" / "protocol-v1.json")
    refusal, faithfulness = machine_metrics(rows, results, protocol)
    mapping, _ = prepare_review(run)
    name = run.name
    date = datetime.now().astimezone().date().isoformat()
    result = {"provenance": read_json(run / "run-start.json"), "report_run": provenance,
              "data_basis": "Local authored text-native PDF manuals, fixed evidence annotations",
              "corpus": {key: retrieval[key] for key in ("documents", "pages", "chunks", "pdf_sha256")},
              "question_counts": dict(Counter(r["kind"] for r in rows)),
              "retrieval": retrieval["metrics"], "refusal": refusal, "judge_faithfulness": faithfulness,
              "ollama_stages": receipts,
              "human_audit": {"status": "pending_human_ratings", "questions": len(mapping["assignments"]),
                              "sample_sha256": mapping["sample_sha256"], "agreement": None},
              "artifacts": {"run_directory": run.resolve().relative_to(ROOT).as_posix(),
                            "retrieval_sha256": digest(run / "retrieval.json")}}
    write_json(run / "evaluation.json", result)
    try:
        write_json(ROOT / "artifacts" / f"phase5-summary-{date}.json", result)
    except FileExistsError:
        # Keep the day's first summary intact. Every run has its own evaluation.json.
        pass
    print(f"Evaluation and blind review saved in {name}.", flush=True)


def agreement_table(assignments, ratings, judgments):
    expected = {item["review_id"] for item in assignments}
    observed = [row["review_id"] for row in ratings]
    if len(observed) != len(expected) or set(observed) != expected or any(r["label"] not in LABELS for r in ratings):
        raise ValueError("The audit needs exactly one permitted human rating for every review item.")
    labels = {row["review_id"]: row["label"] for row in ratings}
    matrix = {human: {judge: 0 for judge in LABELS} for human in LABELS}
    invalid = []
    for item in assignments:
        value = judgments[(item["id"], item["arm"])]["output"]["value"]
        if value is None:
            invalid.append(item["review_id"])
        else:
            matrix[labels[item["review_id"]]][value["verdict"]] += 1
    valid = len(expected) - len(invalid)
    if not valid:
        return {"valid_pairs": 0, "invalid_judge_ids": invalid, "human_by_judge": matrix,
                "exact_agreement": None, "cohens_kappa": None}
    raw = sum(matrix[label][label] for label in LABELS) / valid
    chance = sum(sum(matrix[label].values()) * sum(matrix[key][label] for key in LABELS) for label in LABELS) / valid**2
    return {"valid_pairs": valid, "invalid_judge_ids": invalid, "human_by_judge": matrix,
            "exact_agreement": raw, "cohens_kappa": (raw - chance) / (1 - chance) if chance < 1 else None}


def agreement(run, path, provenance):
    _, results, _ = checked_results(run)
    mapping = read_json(run / "review-key.json")
    visible, submitted = read_json(run / "review-items.json"), read_json(path)
    seen = hashlib.sha256(canonical(visible["items"])).hexdigest()
    if seen != mapping["sample_sha256"] or submitted["sample_sha256"] != seen:
        raise ValueError("Ratings do not belong to the frozen blind sample.")
    agreement_result = agreement_table(mapping["assignments"], submitted["ratings"], results["judge"])
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
    result = {**provenance, "sample_sha256": seen, "submitted_file_sha256": digest(path),
              "judgments_sha256": digest(run / "judge.jsonl"), "manual_questions": len(mapping["assignments"]),
              **agreement_result}
    with (run / f"human-ratings-{stamp}.json").open("xb") as saved:
        saved.write(path.read_bytes())
    write_json(run / f"judge-human-agreement-{stamp}.json", result)
    print(json.dumps(result, indent=2), flush=True)
