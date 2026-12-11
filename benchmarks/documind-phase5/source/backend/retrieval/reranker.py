from __future__ import annotations

import os
from pathlib import Path
from typing import List, Tuple
from sentence_transformers import CrossEncoder

DEFAULT_RERANKER = "cross-encoder/ms-marco-MiniLM-L-6-v2"
BGE_RERANKER = "Xenova/bge-reranker-base (ONNX int8)"
PACKAGED_BGE_MODEL = Path(__file__).resolve().parents[3] / "model-cache" / "bge" / "model_int8.onnx"


class CrossEncoderReranker:
    """Reranker using a cross-encoder model from sentence-transformers.

    Usage: instantiate with a lightweight cross-encoder, call `rerank(query, candidates)`.
    """

    def __init__(self, model_name: str = DEFAULT_RERANKER):
        self.model = CrossEncoder(model_name)

    def rerank(self, query: str, candidate_texts: List[str]) -> List[Tuple[int, float]]:
        # returns list of (index, score) sorted descending
        if not candidate_texts:
            return []

        pairs = [[query, c] for c in candidate_texts]
        scores = self.model.predict(pairs)
        indexed = list(enumerate(scores))
        indexed.sort(key=lambda x: x[1], reverse=True)
        return indexed


class OnnxBgeReranker:
    def __init__(self, model_path: Path):
        import onnxruntime as ort
        from transformers import AutoTokenizer

        self.tokenizer = AutoTokenizer.from_pretrained(model_path.parent, local_files_only=True)
        options = ort.SessionOptions()
        options.intra_op_num_threads = 3
        self.session = ort.InferenceSession(str(model_path), sess_options=options,
                                            providers=["CPUExecutionProvider"])
        self.inputs = {entry.name for entry in self.session.get_inputs()}

    def rerank(self, query: str, candidate_texts: List[str]) -> List[Tuple[int, float]]:
        if not candidate_texts:
            return []
        pairs = self.tokenizer([query] * len(candidate_texts), candidate_texts, padding=True,
                               truncation=True, max_length=512, return_tensors="np")
        feed = {name: pairs[name].astype("int64", copy=False) for name in self.inputs}
        logits = self.session.run(None, feed)[0].reshape(-1)
        return sorted(enumerate(map(float, logits)), key=lambda item: item[1], reverse=True)


def get_reranker(model_name: str | None = None):
    configured = os.getenv("DOCUMIND_BGE_ONNX")
    if model_name is None and (configured or PACKAGED_BGE_MODEL.is_file()):
        model_name = BGE_RERANKER
    if model_name == BGE_RERANKER:
        return model_name, OnnxBgeReranker(Path(configured) if configured else PACKAGED_BGE_MODEL)
    model_name = model_name or DEFAULT_RERANKER
    return model_name, CrossEncoderReranker(model_name)
