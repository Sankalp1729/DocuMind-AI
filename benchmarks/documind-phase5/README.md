# DocuMind AI

This directory contains the benchmark and the source it uses to parse PDFs, split text, embed and search with FAISS, and rerank passages. The [application README](../../README.md) covers the FastAPI service, Streamlit front end and Docker setup.

## Measured evidence retrieval

The benchmark contains 30 labelled questions across 10 authored, two-page PDF manuals. A hit requires the expected filename, page and answer-bearing phrase. Each cross-encoder reranks eight candidates from the same dense MiniLM and FAISS retrieval path.

| Retrieval | Hit@1 | Hit@3 | Hit@5 | MRR@8 |
| --- | ---: | ---: | ---: | ---: |
| MiniLM embeddings and FAISS | 25/30 | 29/30 | 30/30 | 0.908 |
| Existing MiniLM cross-encoder | 25/30 | 29/30 | 30/30 | 0.903 |
| BGE int8 ONNX cross-encoder | 24/30 | 27/30 | 29/30 | 0.871 |

Dense retrieval had the strongest ranking on this corpus. BGE support uses the [Xenova conversion of BAAI's BGE reranker](https://huggingface.co/Xenova/bge-reranker-base) with ONNX Runtime on CPU. The benchmark measures retrieval on authored manuals. Answer generation quality requires a separate evaluation.

## Expanded retrieval and answer evaluation

Phase 5 expands the same 10 authored text-native manuals to 100 questions. It freezes the original 30 and adds 15 paraphrases, 25 new single-evidence questions, 15 multi-page questions and 15 unanswerable questions. The original dense and BGE ranks reproduced exactly.

| Measured on the expanded suite | Dense | BGE |
| --- | ---: | ---: |
| Hit@3, 85 answerable | 84/85 | 82/85 |
| MRR@8, 85 answerable | 0.9304 | 0.9484 |
| Complete top-three evidence, 15 multi-page | 12/15 | 14/15 |
| Correct refusals, 15 unanswerable | 14/15 | 14/15 |
| Refusals, 85 answerable | 13/85 | 14/85 |

Reranking had mixed results. The observed all-question Hit@3 difference was two questions, with no detectable difference at the 95% level (BGE minus dense, −5.82 to 0.00 percentage points). BGE had higher observed Hit@1, MRR and multi-page completeness on the combined set. Those paired intervals include zero. On the 55 new answerable questions, BGE's MRR gain was +0.0485 (95% interval +0.0111 to +0.0953). Dense is the default because it skips a second model.

The raw Llama score table is a judge diagnostic. Llama mislabeled every exact refusal and accepted both answers to a question they did not address. Refusal accuracy is calculated directly from Gemma's output. The independent 30-rating audit is pending.

Use the [frozen protocol](phase5/PROTOCOL.md), [new questions and absence annotations](phase5/questions-v2.json), [judge prompt](phase5/judge-prompt.txt), and [measured report with confidence intervals and provenance](artifacts/phase5-summary-2026-12-11.json). The staged runner uses locally cached, digest-checked MiniLM, BGE, Gemma 2 and Llama 3.2 weights. It preserves every answer and judgment with receipts under a new run directory.

The [post-hoc follow-up](PHASE-5-FOLLOWUP.md) adds random and BM25 baselines, public PDF distractors, latency and index-size measurements, and deterministic answer-key checks.

```powershell
$run = 'artifacts/phase5-run-new'
foreach ($stage in @('retrieve', 'generate', 'review', 'judge', 'report')) {
    python -B -m phase5.run $stage --run-dir $run
    if ($LASTEXITCODE -ne 0) { break }
}
```

The benchmark covers these authored text-native documents and the recorded models. The application's full API, UI, OCR and live deployment are outside this evaluation.

## Run

```powershell
python -m pip install -r requirements.txt
python evaluate.py
python evaluate.py --query "How long can a card alert stay in the review queue?"
```

For the full API or UI, use the [application setup instructions](../../README.md). Run `python fetch_bge.py` to restore the local CPU ONNX model cache. Set `DOCUMIND_BGE_ONNX` to the absolute path of `model_int8.onnx` if the model is cached elsewhere.

The offline GitHub Actions job installs `requirements-ci.txt`, verifies the frozen inputs against the imported protocol commit and runs the benchmark unit tests. Full model evaluation uses the staged commands and local model artifacts above.

## Evidence

- [BGE aggregate metrics](artifacts/metrics.json)
- [Per-question evidence ranks](artifacts/query_results.csv)
- [MiniLM reranker baseline metrics](artifacts/minilm_metrics.json)
- [Benchmark questions and expected evidence](benchmark_corpus.json)
- [Public source repository](https://github.com/Sankalp1729/DocuMind-AI)

## AI assistance

AI tools assisted with the expansion, implementation and benchmark runs. The blind ratings are an independent manual task.
