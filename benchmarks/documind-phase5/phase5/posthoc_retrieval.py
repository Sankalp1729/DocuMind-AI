"""Measure lexical, random, dense and reranked retrieval with public distractors."""

import argparse
import math
import os
import random
import re
from collections import Counter, defaultdict
from dataclasses import asdict
from pathlib import Path
from time import perf_counter_ns

import numpy as np

from .benchmark import ROOT, canonical, checked_suite, digest, evidence_ranks, paired_summary, rank_scores, read_json, write_json
from .run import provenance


def words(text):
    return re.findall(r"\w+", text.casefold())


class BM25:
    def __init__(self, chunks, k1, b):
        terms = [Counter(words(chunk.page_content)) for chunk in chunks]
        self.lengths = np.array([sum(counts.values()) for counts in terms])
        self.normalization = k1 * (1 - b + b * self.lengths / self.lengths.mean())
        self.k1 = k1
        self.postings = defaultdict(list)
        for index, counts in enumerate(terms):
            for word, frequency in counts.items():
                self.postings[word].append((index, frequency))

    def search(self, query, k):
        n = len(self.lengths)
        scores = np.zeros(n)
        for word in sorted(set(words(query))):
            matches = self.postings.get(word)
            if matches:
                ids, tf = np.array(matches, dtype=int).T
                idf = math.log1p((n - len(matches) + 0.5) / (len(matches) + 0.5))
                scores[ids] += idf * (tf * (self.k1 + 1)) / (tf + self.normalization[ids])
        return np.argsort(-scores, kind="stable")[:k].tolist()

    def serialized_bytes(self):
        return len(canonical({"lengths": self.lengths.tolist(), "postings": self.postings}))


def load_public(path, config):
    import pymupdf
    from langchain_core.documents import Document

    receipt = read_json(path / "download-receipt.json")
    declared = {url for group in config["groups"] for url in group["urls"]}
    if receipt["errors"] or {row["url"] for row in receipt["files"]} != declared:
        raise ValueError("The download receipt does not cover the manifest.")
    docs = []
    sources = []
    for row in receipt["files"]:
        pdf = path / row["file"]
        if digest(pdf) != row["sha256"]:
            raise ValueError(f"Downloaded PDF differs from its receipt: {pdf.name}")
        selected = []
        with pymupdf.open(pdf) as source:
            for i, page in enumerate(source, 1):
                text = page.get_text(sort=True).strip()
                if sum(c.isalpha() for c in text) >= config["minimum_letters"]:
                    docs.append(Document(page_content=text, metadata={"source_file": pdf.name, "page": i}))
                    selected.append(i)
                if len(selected) >= config["pages_per_distractor"]:
                    break
            sources.append({**row, "total_pages": len(source), "indexed_pages": selected})
    return docs, sources


def label(chunk):
    return {key: chunk.metadata[key] for key in ("source_file", "page")}


def random_expected(chunks, question, k):
    n = len(chunks)
    relevant = sum(any(rank is not None for rank in evidence_ranks([chunk], question.evidence)) for chunk in chunks)
    return 1.0 - (math.comb(n - relevant, k) / math.comb(n, k))


def metrics(rows, bootstrap):
    scored = lambda row, arm: rank_scores(row["ranks"][arm], (1, 3, 5))
    populations = {"all": rows, "legacy": [row for row in rows if row["kind"] == "legacy"],
                   "new": [row for row in rows if row["kind"] != "legacy"],
                   "multi": [row for row in rows if row["kind"] == "multi"]}
    result = {}
    for name, group in populations.items():
        comparisons = {}
        for arm in ("bge", "bm25", "random"):
            paired = paired_summary([{**row, "scores": {"dense": scored(row, "dense"), "bge": scored(row, arm)}}
                                     for row in group], bootstrap)
            comparisons["dense"] = paired["dense"]
            comparisons[arm] = paired["bge"]
            comparisons[f"{arm}_minus_dense"] = paired["bge_minus_dense"]
        for k in (3, 5):
            comparisons[f"random_expected_hit_at_{k}"] = float(np.mean([r[f"random_expected_hit_at_{k}"] for r in group]))
        result[name] = {"questions": len(group), **comparisons}
    return result


def evaluate(docs, questions, config, protocol, embeddings, reranker):
    import faiss
    from langchain_community.vectorstores import FAISS
    from backend.rag.text_splitter import split_documents

    chunks = split_documents(docs)
    rng = random.Random(config["seed"])
    rng.shuffle(chunks)
    start = perf_counter_ns()
    dense = FAISS.from_documents(chunks, embeddings)
    index_ms = {"dense": (perf_counter_ns() - start) / 1e6}
    start = perf_counter_ns()
    bm25 = BM25(chunks, **config["bm25"])
    index_ms["bm25"] = (perf_counter_ns() - start) / 1e6
    k = protocol["retrieval_candidates"]
    query = "Where does a guidance manual describe review procedures?"
    warm_candidates = dense.similarity_search(query, k=k)
    bm25.search(query, k)
    reranker.rerank(query, [chunk.page_content for chunk in warm_candidates])
    rows = []
    for i, q in enumerate(questions, 1):
        query = q.question
        start = perf_counter_ns()
        randomized = rng.sample(chunks, k)
        random_ms = (perf_counter_ns() - start) / 1e6
        start = perf_counter_ns()
        lexical = [chunks[index] for index in bm25.search(query, k)]
        bm25_ms = (perf_counter_ns() - start) / 1e6
        start = perf_counter_ns()
        candidates = dense.similarity_search(query, k=k)
        after_dense = perf_counter_ns()
        order = reranker.rerank(query, [d.page_content for d in candidates])
        if sorted(j for j, _ in order) != list(range(len(candidates))):
            raise ValueError("Reranking changed candidate membership.")
        reranked = [candidates[j] for j, _ in order]
        elapsed = (perf_counter_ns() - start) / 1e6
        arms = {"dense": candidates, "bge": reranked, "bm25": lexical, "random": randomized}
        rows.append({**asdict(q), "ranks": {arm: evidence_ranks(values, q.evidence) for arm, values in arms.items()},
                     "top8": {arm: [label(chunk) for chunk in values] for arm, values in arms.items()},
                     "elapsed_ms": {"dense": (after_dense - start) / 1e6, "bge": elapsed, "bm25": bm25_ms,
                                    "random": random_ms},
                     **{f"random_expected_hit_at_{j}": random_expected(chunks, q, j) for j in (3, 5)}})
        if i % 20 == 0:
            print(f"Retrieval on {len(chunks)} chunks: {i}/{len(questions)}", flush=True)
    metadata_bytes = len(canonical([{**label(d), "text": d.page_content} for d in chunks]))
    faiss_bytes = int(faiss.serialize_index(dense.index).nbytes)
    return {"documents": len({label(d)["source_file"] for d in docs}), "pages": len(docs), "chunks": len(chunks),
            "index_build_ms": index_ms, "serialized_bytes": {"shared_chunk_store": metadata_bytes, "faiss": faiss_bytes,
                                                               "bm25": bm25.serialized_bytes()},
            "queries": rows, "metrics": metrics(rows, protocol["bootstrap"]),
            "latency_ms": {arm: {f"p{p}": float(np.percentile([r["elapsed_ms"][arm] for r in rows], p))
                                for p in (50, 95)} for arm in arms}}


def run(frozen_run, public, output):
    os.environ.update({"HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "TOKENIZERS_PARALLELISM": "false"})
    import torch
    from huggingface_hub.constants import HF_HUB_CACHE
    from backend.rag.multimodal_loader import load_multimodal_documents
    from backend.rag.vector_store import EMBEDDING_MODEL, get_embeddings
    from backend.retrieval.reranker import OnnxBgeReranker

    config_file = ROOT / "phase5/public-sources.json"
    config = read_json(config_file)
    protocol, _, questions = checked_suite()
    questions = [q for q in questions if q.evidence]
    original = read_json(frozen_run / "retrieval.json")
    originals = frozen_run / "pdfs"
    for pdf, checksum in original["pdf_sha256"].items():
        if digest(originals / pdf) != checksum:
            raise ValueError(f"Original PDF differs from its receipt: {pdf}")
    docs = load_multimodal_documents(originals).documents
    distractors, sources = load_public(public, config)
    torch.set_num_threads(3)
    embedding_cache = Path(HF_HUB_CACHE) / "models--sentence-transformers--all-MiniLM-L6-v2"
    revision = (embedding_cache / "refs/main").read_text().strip()
    if EMBEDDING_MODEL != protocol["embedding_model"] or revision != protocol["embedding_revision"]:
        raise ValueError("Unexpected dense embedding snapshot.")
    embeddings = get_embeddings()
    model = ROOT / "model-cache/bge/model_int8.onnx"
    if digest(model) != protocol["bge_model_sha256"]:
        raise ValueError("Unexpected ONNX model.")
    reranker = OnnxBgeReranker(model)
    result = {**provenance(), "study": "post-hoc", "frozen_retrieval_sha256": digest(frozen_run / "retrieval.json"),
              "source_list_sha256": digest(config_file), "download_receipt_sha256": digest(public / "download-receipt.json"),
              "seed": config["seed"], "bootstrap": protocol["bootstrap"], "model_sha256": digest(model),
              "dense_revision": revision, "cpu": os.environ.get("DOCUMIND_BENCHMARK_CPU", os.environ.get("PROCESSOR_IDENTIFIER")),
              "threads": 3, "distractor_sources": sources}
    result["authored"] = evaluate(docs, questions, config, protocol, embeddings, reranker)
    result["with_distractors"] = evaluate([*docs, *distractors], questions, config, protocol, embeddings, reranker)
    write_json(output, result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frozen-run", type=Path, required=True)
    parser.add_argument("--public-pdfs", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    run(args.frozen_run, args.public_pdfs, args.output)
