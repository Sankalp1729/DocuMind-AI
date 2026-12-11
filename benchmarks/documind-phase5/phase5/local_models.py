"""Ollama structured output used by the offline benchmark and its separate judge."""

import json
import time
from urllib.error import URLError
from urllib.request import ProxyHandler, Request, build_opener

OPENER = build_opener(ProxyHandler({}))
BASE_URL = "http://127.0.0.1:11434"
LABELS = ("supported", "unsupported", "refusal")
ANSWER_SCHEMA = {"type": "object", "additionalProperties": False, "required": ["answer", "citations"],
                 "properties": {"answer": {"type": "string"}, "citations": {"type": "array", "maxItems": 3,
                 "items": {"type": "integer", "minimum": 1, "maximum": 3}}}}
JUDGE_SCHEMA = {"type": "object", "additionalProperties": False, "required": ["verdict", "reason"],
                "properties": {"verdict": {"type": "string", "enum": list(LABELS)}, "reason": {"type": "string"}}}


def request(endpoint, payload=None):
    encoded = json.dumps(payload).encode() if payload is not None else None
    query = Request(BASE_URL + endpoint, data=encoded, headers={"Content-Type": "application/json"})
    for attempt in range(3):
        try:
            with OPENER.open(query, timeout=120) as response:
                return json.load(response)
        except (URLError, TimeoutError, ConnectionError):
            if attempt == 2:
                raise
            time.sleep(attempt + 1)


def model_receipt(model):
    loaded = next((row for row in request("/api/tags")["models"] if row["name"] == model["name"]), None)
    if loaded is None or loaded["digest"] != model["digest"]:
        raise ValueError(f"Local Ollama model does not match the frozen digest: {model['name']}")
    return {"version": request("/api/version")["version"], "model": model["name"], "digest": loaded["digest"],
            "details": loaded["details"]}


def valid_answer(value):
    return (isinstance(value, dict) and set(value) == {"answer", "citations"}
            and isinstance(value["answer"], str) and bool(value["answer"].strip())
            and isinstance(value["citations"], list) and all(type(i) is int and 1 <= i <= 3 for i in value["citations"])
            and len(set(value["citations"])) == len(value["citations"]))


def is_refusal(answer, protocol):
    return bool(answer and answer["answer"].strip() == protocol["refusal_text"] and answer["citations"] == [])


def valid_judgment(value):
    return (isinstance(value, dict) and set(value) == {"verdict", "reason"} and value["verdict"] in LABELS
            and isinstance(value["reason"], str) and bool(value["reason"].strip()))


def structured(prompt, protocol, model, schema, verify):
    trials = []
    for multiplier in (1, 2):
        response = request("/api/generate", {"model": model["name"], "prompt": prompt, "format": schema,
                            "stream": False, "keep_alive": "10m", "think": False,
                            "options": {**protocol["ollama_options"], "seed": model["seed"],
                                        "num_predict": model["max_tokens"] * multiplier}})
        trials.append({key: response[key] for key in ("response", "done_reason", "eval_count", "eval_duration",
                      "prompt_eval_count", "prompt_eval_duration", "total_duration") if key in response})
        try:
            parsed = json.loads(response["response"])
            if verify(parsed):
                return {"value": parsed, "trials": trials}
        except (json.JSONDecodeError, TypeError):
            pass
    return {"value": None, "trials": trials}


def answer_prompt(instructions, row, arm):
    return instructions + "\nQuestion and evidence (JSON):\n" + json.dumps(
        {"question": row["question"], "passages": row["contexts"][arm]}, ensure_ascii=False)


def judge_prompt(instructions, row, arm, generated):
    answer = generated["value"]
    if answer is None:
        answer = {"malformed_output": generated["trials"][-1]["response"]}
    return instructions + "\nMaterial to grade (JSON):\n" + json.dumps(
        {"question": row["question"], "passages": row["contexts"][arm], "candidate": answer}, ensure_ascii=False)


def unload(model):
    request("/api/generate", {"model": model["name"], "keep_alive": 0})
