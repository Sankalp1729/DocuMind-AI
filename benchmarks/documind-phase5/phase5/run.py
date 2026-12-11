"""Run the staged DocuMind benchmark and build a blind manual review."""

import argparse
import hashlib
import importlib.metadata as metadata
import json
import os
import platform
import subprocess
import sys
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

from .benchmark import (ARMS, PROTOCOL_COMMIT, ROOT, canonical, checked_suite, digest, evidence_ranks,
                        read_json, retrieval_summary, write_json)
from .local_models import (ANSWER_SCHEMA, JUDGE_SCHEMA, answer_prompt, is_refusal, judge_prompt,
                           model_receipt, structured, unload, valid_answer, valid_judgment)

FROZEN = ("benchmark_corpus.json", "artifacts/metrics.json", "artifacts/query_results.csv", "phase5/questions-v2.json",
          "phase5/protocol-v1.json", "phase5/PROTOCOL.md", "phase5/answer-prompt.txt", "phase5/judge-prompt.txt")


def git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT)


def frozen_sources():
    if git("status", "--porcelain"):
        raise ValueError("Commit the benchmark implementation before running it.")
    prefix = git("rev-parse", "--show-prefix").decode().strip()
    protocol_commit = PROTOCOL_COMMIT
    if prefix:
        protocol_commit = git(
            "log", "-1", "--format=%H", "--fixed-strings", f"--grep=Source-Commit: {PROTOCOL_COMMIT}", "HEAD"
        ).decode().strip()
        if not protocol_commit:
            raise ValueError("The frozen benchmark commit is unavailable. Fetch the full repository history.")
    for name in FROZEN:
        if (ROOT / name).read_bytes() != git("show", f"{protocol_commit}:{prefix}{name}"):
            raise ValueError(f"The frozen benchmark input changed: {name}")
    return {name: digest(ROOT / name) for name in FROZEN}


def provenance():
    packages = ("numpy", "torch", "transformers", "sentence-transformers", "faiss-cpu", "pymupdf", "reportlab",
                "onnxruntime", "langchain-community", "langchain-huggingface", "langchain-text-splitters", "Pillow", "huggingface-hub")
    return {"command": [Path(sys.executable).name, *sys.orig_argv[1:]],
            "git_commit": git("rev-parse", "HEAD").decode().strip(), "protocol_commit": PROTOCOL_COMMIT,
            "timestamp_utc": datetime.now(timezone.utc).isoformat(), "python": sys.version,
            "os": platform.platform(), "packages": {name: metadata.version(name) for name in packages}}


def retrieval(run):
    hashes = frozen_sources()
    cfg, corpus, questions = checked_suite()
    run.mkdir(parents=True)
    os.environ.update({"HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "TOKENIZERS_PARALLELISM": "false"})
    import torch
    from huggingface_hub.constants import HF_HUB_CACHE
    from langchain_community.vectorstores import FAISS

    from evaluate import create_corpus
    from backend.rag.multimodal_loader import load_multimodal_documents
    from backend.rag.text_splitter import split_documents
    from backend.rag.vector_store import EMBEDDING_MODEL, get_embeddings
    from backend.retrieval.reranker import OnnxBgeReranker

    torch.set_num_threads(3)
    model_home = Path(HF_HUB_CACHE) / "models--sentence-transformers--all-MiniLM-L6-v2"
    revision = (model_home / "refs" / "main").read_text().strip()
    if EMBEDDING_MODEL != cfg["embedding_model"] or revision != cfg["embedding_revision"]:
        raise ValueError("Dense embedding snapshot differs from the frozen model revision.")
    embedding_snapshot = model_home / "snapshots" / revision
    model = ROOT / "model-cache" / "bge" / "model_int8.onnx"
    if digest(model) != cfg["bge_model_sha256"]:
        raise ValueError("The BGE ONNX file differs from the frozen model.")
    model_hashes = {"dense": {p.relative_to(embedding_snapshot).as_posix(): digest(p) for p in embedding_snapshot.rglob("*") if p.is_file()},
                    "bge": {p.name: digest(p) for p in model.parent.iterdir() if p.is_file()}}
    write_json(run / "run-start.json", {**provenance(), "protocol_hashes": hashes, "model_hashes": model_hashes,
                                       "seeds": {"bootstrap": cfg["bootstrap"]["seed"], "generator": cfg["generator"]["seed"],
                                                 "judge": cfg["judge"]["seed"], "review": cfg["manual_review"]["seed"]}})
    print(f"Run evidence {run}", flush=True)
    corpus_dir = run / "pdfs"
    create_corpus(corpus, corpus_dir)
    parsed = load_multimodal_documents(corpus_dir)
    chunks = split_documents(parsed.documents)
    expected_pages = sum(len(doc["pages"]) for doc in corpus)
    if parsed.stats.files_processed != len(corpus) or parsed.stats.pages_processed != expected_pages:
        raise ValueError("The canonical PDF corpus did not load in full.")
    index = FAISS.from_documents(chunks, get_embeddings())
    reranker = OnnxBgeReranker(model)
    rows = []
    for i, question in enumerate(questions, 1):
        if any(value is None for value in evidence_ranks(chunks, question.evidence)):
            raise ValueError(f"An annotation for {question.id} is absent from the parsed chunks.")
        dense = index.similarity_search(question.question, k=cfg["retrieval_candidates"])
        ordering = reranker.rerank(question.question, [doc.page_content for doc in dense])
        if sorted(position for position, _ in ordering) != list(range(len(dense))):
            raise ValueError("BGE changed candidate membership.")
        variants = {"dense": dense, "bge": [dense[position] for position, _ in ordering]}
        contexts = {arm: [{"id": rank, "file": doc.metadata["source_file"], "page": doc.metadata["page"],
                           "text": doc.page_content} for rank, doc in enumerate(docs[:cfg["answer_context_chunks"]], 1)]
                    for arm, docs in variants.items()}
        rows.append({**asdict(question), "ranks": {arm: evidence_ranks(docs, question.evidence) for arm, docs in variants.items()},
                     "contexts": contexts})
        if i % 20 == 0:
            print(f"Retrieved {i}/{len(questions)} questions.", flush=True)
    write_json(run / "retrieval.json", {"questions": rows, "documents": len(corpus), "pages": expected_pages,
                                        "chunks": len(chunks), "metrics": retrieval_summary(rows, cfg),
                                        "pdf_sha256": {p.name: digest(p) for p in sorted(corpus_dir.glob("*.pdf"))}})


def entries(path):
    if not path.is_file():
        return {}
    records = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    by_key = {(row["id"], row["arm"]): row for row in records}
    if len(records) != len(by_key):
        raise ValueError(f"Duplicate checkpoint rows in {path.name}")
    return by_key


def run_stage(run, stage):
    cfg = read_json(ROOT / "phase5" / "protocol-v1.json")
    stage_record = run / f"{stage}-receipt.json"
    retrieval_file = run / "retrieval.json"
    header = read_json(run / "run-start.json")
    if git("rev-parse", "HEAD").decode().strip() != header["git_commit"] or frozen_sources() != header["protocol_hashes"]:
        raise ValueError("Run the scoring stages on the recorded executable commit.")
    if stage_record.exists():
        raise FileExistsError(f"Stage already completed: {stage}")
    rows = read_json(retrieval_file)["questions"]
    is_judge = stage == "judge"
    if is_judge:
        input_file = run / "generate.jsonl"
        if read_json(run / "generate-receipt.json")["rows_sha256"] != digest(input_file):
            raise ValueError("The generator checkpoint no longer matches its receipt.")
        generated = entries(input_file)
    model = cfg["judge" if is_judge else "generator"]
    receipt = {**provenance(), "ollama": model_receipt(model), "options": cfg["ollama_options"], "seed": model["seed"],
               "retrieval_sha256": digest(retrieval_file)}
    prompt_path = ROOT / "phase5" / ("judge-prompt.txt" if is_judge else "answer-prompt.txt")
    instruction = prompt_path.read_text(encoding="utf-8")
    output = run / f"{stage}.jsonl"
    saved = entries(output)
    memo = {record["prompt_sha256"]: (key, record["output"]) for key, record in saved.items()}
    expected = len(rows) * len(ARMS)
    count = len(saved)
    print(f"{stage}: {count}/{expected} complete. Using {model['name']}.", flush=True)
    try:
        with output.open("a", encoding="utf-8", newline="\n") as stream:
            for row in rows:
                for arm in ARMS:
                    key = (row["id"], arm)
                    if key in saved:
                        continue
                    prompt = (judge_prompt(instruction, row, arm, generated[key]["output"]) if is_judge
                              else answer_prompt(instruction, row, arm))
                    checksum = hashlib.sha256(prompt.encode()).hexdigest()
                    previous, result = memo.get(checksum, (None, None))
                    if previous is None:
                        result = structured(prompt, cfg, model, JUDGE_SCHEMA if is_judge else ANSWER_SCHEMA,
                                            valid_judgment if is_judge else valid_answer)
                        memo[checksum] = (key, result)
                    record = {"id": key[0], "arm": key[1], "prompt_sha256": checksum, "reused_from": previous, "output": result}
                    if not is_judge:
                        record["refused"] = is_refusal(result["value"], cfg)
                    stream.write(canonical(record).decode() + "\n")
                    stream.flush()
                    count += 1
                    if count % 10 == 0:
                        print(f"{stage}: {count}/{expected} complete.", flush=True)
    finally:
        unload(model)
    write_json(stage_record, {**receipt, "rows": count, "unique_prompts": len(memo), "rows_sha256": digest(output),
                              "generation_sha256": digest(input_file) if is_judge else None})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("retrieve", "generate", "review", "judge", "report", "agreement"))
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--ratings", type=Path)
    args = parser.parse_args()
    if args.stage == "retrieve":
        retrieval(args.run_dir)
    elif args.stage in {"generate", "judge"}:
        run_stage(args.run_dir, args.stage)
    else:
        from .review import agreement, prepare_review, report

        if args.stage == "agreement":
            if args.ratings is None:
                parser.error("Agreement requires --ratings from the completed blind review.")
            agreement(args.run_dir, args.ratings, provenance())
        elif args.stage == "review":
            print(prepare_review(args.run_dir)[1], flush=True)
        else:
            report(args.run_dir, provenance())


if __name__ == "__main__":
    main()
