# DocuMind AI

The source snapshot contains the existing multi-document RAG application, FastAPI service, Streamlit front end and Docker configuration. The portfolio benchmark exercises the project's PDF parser, text splitter, embedding model, FAISS retrieval and cross-encoder reranker.

## Measured evidence retrieval

The benchmark contains 30 labelled questions across 10 authored, two-page PDF manuals. A hit requires the expected filename, page and answer-bearing phrase. Each cross-encoder reranks eight candidates from the same dense MiniLM and FAISS retrieval path.

| Retrieval | Hit@1 | Hit@3 | Hit@5 | MRR@8 |
| --- | ---: | ---: | ---: | ---: |
| MiniLM embeddings and FAISS | 25/30 | 29/30 | 30/30 | 0.908 |
| Existing MiniLM cross-encoder | 25/30 | 29/30 | 30/30 | 0.903 |
| BGE int8 ONNX cross-encoder | 24/30 | 27/30 | 29/30 | 0.871 |

Dense retrieval had the strongest ranking on this corpus. BGE support uses the [Xenova conversion of BAAI's BGE reranker](https://huggingface.co/Xenova/bge-reranker-base) with ONNX Runtime on CPU. The benchmark measures retrieval on authored manuals. Answer generation quality requires a separate evaluation.

## Run

```powershell
python -m pip install -r requirements.txt
python evaluate.py
python evaluate.py --query "How long can a card alert stay in the review queue?"
```

For the full API or UI, use the [upstream setup instructions](source/README.md). The local snapshot loads the bundled BGE model when available. Install the portfolio benchmark requirements alongside the application dependencies for the CPU ONNX path. Set `DOCUMIND_BGE_ONNX` to the absolute path of `model_int8.onnx` if the model lives outside this project. The full container can use the same setting with the model and tokenizer folder mounted into the container. Run `python fetch_bge.py` to restore the cache in a fresh checkout.

## Evidence

- [BGE aggregate metrics](artifacts/metrics.json)
- [Per-question evidence ranks](artifacts/query_results.csv)
- [MiniLM reranker baseline metrics](artifacts/minilm_metrics.json)
- [Benchmark questions and expected evidence](benchmark_corpus.json)
- [Public source repository](https://github.com/Sankalp1729/DocuMind-AI)
