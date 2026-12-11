"""Compare one alternate prompt on the frozen dense contexts."""

import argparse
from pathlib import Path

from .benchmark import ROOT, canonical, digest, read_json, write_json
from .local_models import ANSWER_SCHEMA, answer_prompt, is_refusal, model_receipt, structured, unload, valid_answer
from .run import entries, provenance


def run(source, output):
    retrieval_file = source / "retrieval.json"
    if digest(retrieval_file) != read_json(source / "generate-receipt.json")["retrieval_sha256"]:
        raise ValueError("Original retrieval has changed.")
    config = read_json(ROOT / "phase5/protocol-v1.json")
    rows = read_json(retrieval_file)["questions"]
    prompt_file = ROOT / "phase5/posthoc-answer-prompt.txt"
    instruction = prompt_file.read_text(encoding="utf-8")
    model = config["generator"]
    output.mkdir(parents=True, exist_ok=True)
    path = output / "prompt-answers.jsonl"
    receipt_path = output / "prompt-receipt.json"
    if receipt_path.exists():
        raise FileExistsError(receipt_path)
    stamp = {**provenance(), "sha256": {"retrieval": digest(retrieval_file), "prompt": digest(prompt_file)},
             "options": config["ollama_options"], "seed": model["seed"], "ollama": model_receipt(model)}
    start = output / "prompt-start.json"
    if start.exists():
        old = read_json(start)
        for key in ("sha256", "options", "seed", "ollama"):
            if old[key] != stamp[key]:
                raise ValueError(f"The checkpoint differs in {key}.")
    else:
        write_json(start, stamp)
    saved = entries(path)
    try:
        with path.open("a", encoding="utf-8", newline="\n") as stream:
            for index, row in enumerate(rows, 1):
                if (row["id"], "dense") not in saved:
                    answer = structured(answer_prompt(instruction, row, "dense"), config, model,
                                        ANSWER_SCHEMA, valid_answer)
                    stream.write(canonical({"id": row["id"], "arm": "dense", "output": answer,
                                            "refused": is_refusal(answer["value"], config)}).decode() + "\n")
                    stream.flush()
                    if index % 10 == 0:
                        print(f"Post-hoc prompt: {index}/{len(rows)}", flush=True)
    finally:
        unload(model)
    if set(entries(path)) != {(row["id"], "dense") for row in rows}:
        raise ValueError("A question is missing from the prompt comparison.")
    write_json(receipt_path, {**read_json(start), "answers_sha256": digest(path), "questions": len(rows)})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frozen-run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    run(args.frozen_run, args.output)
