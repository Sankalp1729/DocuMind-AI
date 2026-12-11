"""Restore the public quantized BGE cache for a fresh copy of this project."""

from pathlib import Path

from huggingface_hub import snapshot_download

target = Path(__file__).resolve().parent / "model-cache" / "bge"
model = target / "model_int8.onnx"
if not model.exists():
    snapshot_download(
        "Xenova/bge-reranker-base",
        local_dir=target,
        allow_patterns=["onnx/model_int8.onnx", "config.json", "tokenizer.json",
                        "tokenizer_config.json", "special_tokens_map.json"],
    )
    (target / "onnx" / model.name).replace(model)
print(model)
