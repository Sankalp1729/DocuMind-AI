"""Frozen question loading, exact evidence matching and paired confidence intervals."""

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from evaluate import find_gold_rank, normalized

ROOT = Path(__file__).resolve().parents[1]
PROTOCOL_COMMIT = "d477f4db88d7e093453701bd124909b548b15afe"
ARMS = ("dense", "bge")


@dataclass(frozen=True)
class Question:
    id: str
    kind: str
    question: str
    evidence: tuple[tuple[str, int, str], ...]
    group: str
    parent: str | None = None
    absence_reason: str | None = None


def read_json(path):
    return json.loads(path.read_bytes())


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False).encode()


def write_json(path, value):
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(value, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write("\n")


def questions_from(corpus, expansion):
    questions = []
    for manual in corpus:
        source = manual["slug"]
        for page, text, evidence in manual["questions"]:
            questions.append(Question(f"L{len(questions)+1:02}", "legacy", text, ((source, page, evidence),), source))
    legacy = {item.id: item for item in questions}
    for i, (parent, text) in enumerate(expansion["paraphrases"], 1):
        gold = legacy[parent]
        questions.append(Question(f"P{i:02}", "paraphrase", text, gold.evidence, gold.group, parent))
    for key, prefix in (("single", "S"), ("multi", "M")):
        for i, (text, evidence) in enumerate(expansion[key], 1):
            annotations = [evidence] if key == "single" else evidence
            questions.append(Question(f"{prefix}{i:02}", key, text, tuple(map(tuple, annotations)), annotations[0][0]))
    for i, (text, reason, nearest) in enumerate(expansion["unanswerable"], 1):
        questions.append(Question(f"U{i:02}", "unanswerable", text, (), nearest[0], absence_reason=reason))
    return questions


def checked_suite(root=ROOT):
    protocol = read_json(root / "phase5" / "protocol-v1.json")
    corpus_file = root / "benchmark_corpus.json"
    if digest(corpus_file) != protocol["legacy_corpus_sha256"]:
        raise ValueError("The original corpus and question bytes differ from the frozen benchmark.")
    if digest(root / "artifacts" / "metrics.json") != protocol["legacy_results_sha256"]:
        raise ValueError("The saved original result differs from the frozen benchmark.")
    corpus, expansion = read_json(corpus_file), read_json(root / "phase5" / "questions-v2.json")
    questions = questions_from(corpus, expansion)
    expected = {"legacy": 30, "paraphrase": 15, "single": 25, "multi": 15, "unanswerable": 15}
    if {kind: sum(row.kind == kind for row in questions) for kind in expected} != expected:
        raise ValueError("Unexpected question strata.")
    if len({normalized(row.question) for row in questions}) != len(questions):
        raise ValueError("The suite contains duplicate question wording.")
    pages = {(doc["slug"], i): normalized(text) for doc in corpus for i, text in enumerate(doc["pages"], 1)}
    near_passages = [tuple(nearest) for _, _, nearest in expansion["unanswerable"]]
    for source, page, phrase in [item for row in questions for item in row.evidence] + near_passages:
        if normalized(phrase) not in pages[source, page]:
            raise ValueError(f"Evidence absent from {source} page {page}: {phrase}")
    for row in questions:
        if row.kind == "multi" and len({(source, page) for source, page, _ in row.evidence}) < 2:
            raise ValueError(f"{row.id} needs evidence on different pages.")
    return protocol, corpus, questions


def evidence_ranks(documents, annotations):
    return [find_gold_rank(documents, source + ".pdf", page, phrase) for source, page, phrase in annotations]


def rank_scores(ranks, cutoffs):
    if not ranks:
        raise ValueError("Ranking quality requires at least one annotation.")
    first = min((rank for rank in ranks if rank is not None), default=None)
    return {**{f"hit_at_{k}": int(first is not None and first <= k) for k in cutoffs},
            **{f"complete_at_{k}": int(all(rank is not None and rank <= k for rank in ranks)) for k in cutoffs},
            "mrr_at_8": 1 / first if first else 0.0}


def paired_summary(rows, config):
    """Build all arm and delta intervals from the same resampled manual blocks."""
    groups = sorted({row["group"] for row in rows})
    metrics = tuple(rows[0]["scores"][ARMS[0]])
    data = np.asarray([[list(row["scores"][arm][key] for key in metrics) for arm in ARMS] for row in rows], dtype=float)
    by_group = [[i for i, row in enumerate(rows) if row["group"] == group] for group in groups]
    block = np.stack([data[indices].sum(axis=0) for indices in by_group])
    sizes = np.asarray([len(indices) for indices in by_group])
    rng = np.random.default_rng(config["seed"])
    draws = rng.integers(0, len(groups), size=(config["draws"], len(groups)))
    samples = block[draws].sum(axis=1) / sizes[draws].sum(axis=1)[:, None, None]
    estimate = data.mean(axis=0)
    tail = (1 - config["confidence_level"]) / 2

    def outcomes(center, distribution):
        intervals = np.quantile(distribution, [tail, 1-tail], axis=0)
        return {name: {"estimate": float(center[i]), "ci_low": float(intervals[0, i]), "ci_high": float(intervals[1, i])}
                for i, name in enumerate(metrics)}

    return {"questions": len(rows), "manual_blocks": len(groups),
            **{arm: outcomes(estimate[i], samples[:, i]) for i, arm in enumerate(ARMS)},
            "bge_minus_dense": outcomes(estimate[1] - estimate[0], samples[:, 1] - samples[:, 0])}


def retrieval_summary(rows, protocol):
    answerable = [row for row in rows if row["evidence"]]
    populations = {"legacy": [r for r in answerable if r["kind"] == "legacy"],
                   "new_answerable": [r for r in answerable if r["kind"] != "legacy"],
                   "all_answerable": answerable, "multi_page": [r for r in answerable if r["kind"] == "multi"]}
    return {name: paired_summary([
        {**r, "scores": {arm: rank_scores(r["ranks"][arm], protocol["reported_cutoffs"]) for arm in ARMS}}
        for r in group], protocol["bootstrap"]) for name, group in populations.items()}
