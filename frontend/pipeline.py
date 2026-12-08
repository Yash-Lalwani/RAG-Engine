"""What the page shows: the technique presets, the test questions, and the steps an answer took."""

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

GOLDENS_PATH = Path(__file__).resolve().parent.parent / "eval" / "goldens.yaml"

TECHNIQUES = ("search_mode", "rerank", "hyde", "crag", "self_rag")
CUSTOM = "Custom"
DEFAULT_PRESET = "Hybrid + rerank + CRAG (default)"


def _preset(search_mode: str, *enabled: str) -> dict[str, Any]:
    return {"search_mode": search_mode, **{name: name in enabled for name in TECHNIQUES[1:]}}


PRESETS: dict[str, dict[str, Any]] = {
    DEFAULT_PRESET: _preset("hybrid", "rerank", "crag"),
    "Dense only": _preset("dense"),
    "Keyword only (BM25)": _preset("sparse"),
    "Hybrid": _preset("hybrid"),
    "Hybrid + rerank": _preset("hybrid", "rerank"),
    "Hybrid + rerank + HyDE": _preset("hybrid", "rerank", "hyde"),
    "Hybrid + rerank + Self-RAG": _preset("hybrid", "rerank", "self_rag"),
    "All techniques": _preset("hybrid", "rerank", "hyde", "crag", "self_rag"),
}

QUESTION_GROUPS = {
    "Documents": "rag",
    "Database": "sql",
    "Documents + database": "hybrid",
    "Not in the documents": "web",
}
INTENT_LABELS = {"rag": "Documents", "sql": "Database", "hybrid": "Documents + database"}


@dataclass
class Step:
    name: str
    detail: str
    ran: bool = True
    ms: float | None = None


def preset_for(techniques: dict[str, Any]) -> str:
    return next((name for name, preset in PRESETS.items() if preset == techniques), CUSTOM)


def load_goldens() -> list[dict[str, Any]]:
    return yaml.safe_load(GOLDENS_PATH.read_text(encoding="utf-8"))


def readable_source(source: str) -> str:
    return source.replace("__", " / ")


def abstained(result: dict[str, Any]) -> bool:
    """The Engine said the documents do not cover the question."""
    search = result["metadata"]["search"] or {}
    return bool(result["insufficient_context"] or search.get("insufficient_context"))


def retrieved_expected(result: dict[str, Any], expected: list[str]) -> list[str]:
    retrieved = {chunk["source"] for chunk in result["chunks"]}
    return [source for source in expected if source in retrieved]


def pipeline_steps(result: dict[str, Any], options: dict[str, Any]) -> list[Step]:
    """Every step of the pipeline in order, including the ones that were off or not needed."""
    metadata = result["metadata"]
    timings = metadata["timings_ms"]
    intent = result["intent"]
    steps = [Step("Route", INTENT_LABELS.get(intent, "Unknown"), ms=timings.get("route_intent"))]
    steps += _search_steps(metadata["search"], len(result["chunks"]), options)
    if intent in ("sql", "hybrid"):
        steps.append(_sql_step(result, timings))
    if result["status"] == "pending_sql":
        return steps
    steps.append(Step("Generate", "Answer with citations", ms=timings.get("generate")))
    steps.append(_self_rag_step(metadata["self_rag"], intent, options, timings))
    steps.append(_verify_step(result["verification"], timings))
    return steps


def _search_steps(
    search: dict[str, Any] | None, kept: int, options: dict[str, Any]
) -> list[Step]:
    if search is None:
        return [Step(name, "Not needed", ran=False) for name in ("HyDE", "Search", "Rerank", "CRAG")]
    timings = search["timings_ms"]
    search_ms = timings.get("dense_ms", 0) + timings.get("sparse_ms", 0)
    shortlist = min(options["top_k"], search["candidates"])
    crag_ran = search["crag_action"] not in ("not_run", "grading_failed")
    crag_idle = "Grading failed" if search["crag_action"] == "grading_failed" else "Off"
    return [
        Step("HyDE", "Query expanded" if search["hyde_used"] else "Off", ran=search["hyde_used"]),
        Step("Search", f"{search['mode'].capitalize()}, {search['candidates']} found", ms=search_ms),
        Step(
            "Rerank",
            f"Best {shortlist} of {search['candidates']}" if search["reranked"] else "Off",
            ran=search["reranked"],
            ms=timings.get("rerank_ms"),
        ),
        Step(
            "CRAG",
            f"{kept} of {shortlist} passages kept" if crag_ran else crag_idle,
            ran=crag_ran,
            ms=timings.get("crag_ms"),
        ),
    ]


def _sql_step(result: dict[str, Any], timings: dict[str, float]) -> Step:
    rows = result["metadata"]["sql_row_count"]
    ms = timings.get("generate_sql", 0) + timings.get("execute_sql", 0)
    if result["status"] == "pending_sql":
        return Step("SQL", "Waiting for approval", ms=ms)
    if rows is None:
        return Step("SQL", "Not run", ran=False)
    return Step("SQL", f"{rows} row{'' if rows == 1 else 's'} returned", ms=ms)


def _self_rag_step(
    info: dict[str, Any] | None, intent: str, options: dict[str, Any], timings: dict[str, float]
) -> Step:
    if info is None or info["first_score"] is None:
        not_needed = options["self_rag"] and intent != "rag"
        return Step("Self-RAG", "Documents only" if not_needed else "Off", ran=False)
    detail = f"Scored {info['first_score']:.2f}"
    if info["retry_score"] is not None:
        detail += f", retry {info['retry_score']:.2f}"
    return Step("Self-RAG", detail, ms=timings.get("self_check"))


def _verify_step(verification: dict[str, Any] | None, timings: dict[str, float]) -> Step:
    if not verification or not verification["checked"]:
        return Step("Verify", "Nothing to check", ran=False)
    supported = sum(check["supported"] is True for check in verification["checks"])
    return Step(
        "Verify", f"{supported} of {verification['checked']} supported", ms=timings.get("verify")
    )
