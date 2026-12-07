"""Output schema of the scoring stage.

The pydantic models are built from the study config (dimension names, scale, status
values), and their JSON schema is passed to Ollama as `format`, so the model can only
produce valid output: one entry per dimension, score in the scale, status in the list.
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, create_model

DEFAULT_STATUSES = ("lived", "hypothetical", "denied", "absent")
ZERO_STATUSES = {"absent", "denied"}  # statuses that force score 0


def build_answer_model(
    dimensions: list[str],
    statuses: list[str] | tuple[str, ...] = DEFAULT_STATUSES,
    scale: tuple[int, int] | list[int] = (0, 4),
    reasoning_first: bool = True,
) -> type[BaseModel]:
    status_t = Literal[tuple(statuses)]  # type: ignore[valid-type]
    score_t = Literal[tuple(range(scale[0], scale[1] + 1))]  # type: ignore[valid-type]
    # field order matters: the model generates the JSON left to right, so with
    # reasoning_first it writes the evidence and its reasoning before the score (a small
    # chain of thought). False puts the decision first, to measure what that order brings.
    fields = {"quote": (str, ...), "rationale": (str, ...),
              "status": (status_t, ...), "score": (score_t, ...)}
    order = (["quote", "rationale", "status", "score"] if reasoning_first
             else ["status", "score", "quote", "rationale"])
    dim_model = create_model("DimCode", **{f: fields[f] for f in order})
    return create_model("AnswerCode", **{d: (dim_model, ...) for d in dimensions})


def ollama_schema(model: type[BaseModel]) -> dict[str, Any]:
    """JSON schema with the $refs inlined (simpler for Ollama's grammar)."""
    schema = model.model_json_schema()
    defs = schema.pop("$defs", {})

    def walk(x: Any) -> Any:
        if isinstance(x, dict):
            if "$ref" in x:
                return walk(defs[x["$ref"].rsplit("/", 1)[-1]])
            return {k: walk(v) for k, v in x.items()}
        if isinstance(x, list):
            return [walk(v) for v in x]
        return x

    return walk(schema)


def consistency_warnings(dim: str, code: dict[str, Any]) -> list[str]:
    """Rule breaks the schema can't express. Flagged, not fixed: we want to see them."""
    w = []
    if code["status"] in ZERO_STATUSES and code["score"] > 0:
        w.append(f"{dim}: status {code['status']} but score {code['score']}")
    if code["status"] not in ZERO_STATUSES and code["score"] == 0:
        w.append(f"{dim}: status {code['status']} but score 0")
    if code["status"] == "absent" and code["quote"].strip():
        w.append(f"{dim}: status absent but has a quote")
    if code["status"] != "absent" and not code["quote"].strip():
        w.append(f"{dim}: status {code['status']} but no quote")
    return w
