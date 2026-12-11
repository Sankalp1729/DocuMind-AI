"""Measure evidence-level retrieval on a versioned, authored PDF benchmark."""

import argparse
import csv
import json
import os
import sys
from pathlib import Path
from xml.sax.saxutils import escape

from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import PageBreak, Paragraph, SimpleDocTemplate

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "source"))


def create_corpus(specifications, destination):
    styles = getSampleStyleSheet()
    destination.mkdir(parents=True, exist_ok=True)
    for item in specifications:
        content = []
        for page, text in enumerate(item["pages"], 1):
            if page > 1:
                content.append(PageBreak())
            content.append(Paragraph(escape(item["title"]), styles["Title"]))
            content.append(Paragraph(escape(text), styles["BodyText"]))
        SimpleDocTemplate(str(destination / f'{item["slug"]}.pdf')).build(content)


def normalized(text):
    return " ".join(text.casefold().split())


def find_gold_rank(documents, source, page, evidence):
    for position, doc in enumerate(documents, 1):
        if (doc.metadata.get("source_file") == source and doc.metadata.get("page") == page
                and normalized(evidence) in normalized(doc.page_content)):
            return position
    return None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--query", help="Print the highest-ranked evidence for a single question.")
    parser.add_argument("--reranker", default=os.getenv("DOCUMIND_RERANKER_MODEL"))
    args = parser.parse_args()
    import torch
    from langchain_community.vectorstores import FAISS
    from backend.rag.multimodal_loader import load_multimodal_documents
    from backend.rag.text_splitter import split_documents
    from backend.rag.vector_store import EMBEDDING_MODEL, get_embeddings
    from backend.retrieval.reranker import get_reranker

    torch.set_num_threads(3)
    output = ROOT / "artifacts"
    specification = json.loads((ROOT / "benchmark_corpus.json").read_text(encoding="utf-8"))
    corpus = output / "benchmark_pdfs"
    create_corpus(specification, corpus)
    parsed = load_multimodal_documents(corpus)
    chunks = split_documents(parsed.documents)
    index = FAISS.from_documents(chunks, get_embeddings())
    reranker_name, reranker = get_reranker(args.reranker)

    def retrieve(question):
        dense = index.similarity_search(question, k=8)
        ranking = reranker.rerank(question, [doc.page_content for doc in dense])
        return dense, [dense[position] for position, _ in ranking]

    if args.query:
        for doc in retrieve(args.query)[1][:3]:
            print(f'{doc.metadata["source_file"]}, page {doc.metadata["page"]}')
            print(doc.page_content, end="\n\n")
        return
    rows = []
    for document in specification:
        source = document["slug"] + ".pdf"
        for page, question, evidence in document["questions"]:
            if find_gold_rank(chunks, source, page, evidence) is None:
                raise ValueError(f"Expected evidence missing after parsing {source} page {page}: {evidence}")
            dense, reranked = retrieve(question)
            rows.append({"question": question, "source": source, "page": page, "evidence": evidence,
                         "dense_rank": find_gold_rank(dense, source, page, evidence),
                         "reranked_rank": find_gold_rank(reranked, source, page, evidence)})
    metrics = {"documents": len(specification), "pages": parsed.stats.pages_processed, "chunks": len(chunks),
               "questions": len(rows), "embedding_model": EMBEDDING_MODEL, "reranker_model": reranker_name,
               "dense_candidates": 8, "dataset": "Authored multipage PDF support-manual benchmark v1"}
    for method in ("dense", "reranked"):
        ranks = [row[f"{method}_rank"] for row in rows]
        metrics[method] = {f"hits_at_{k}": sum(rank is not None and rank <= k for rank in ranks)
                           for k in (1, 3, 5)}
        metrics[method]["mrr_at_8"] = sum(1 / rank for rank in ranks if rank is not None) / len(ranks)
    with (output / "query_results.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (output / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
