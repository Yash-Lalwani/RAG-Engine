from pipeline import (
    CUSTOM,
    DEFAULT_PRESET,
    PRESETS,
    QUESTION_GROUPS,
    TECHNIQUES,
    load_goldens,
    pipeline_steps,
    preset_for,
    retrieved_expected,
)

from rag_engine.models import AskMetadata, AskResult, ChunkPreview, CollectionSettings, SearchInfo

OPTIONS = {**PRESETS[DEFAULT_PRESET], "top_k": 5}


def ask_result(**fields) -> dict:
    return AskResult(status="completed", query_id="q", **fields).model_dump(mode="json")


def chunk(source: str) -> ChunkPreview:
    return ChunkPreview(id=source, doc_id=source, source=source, text="text", fused_score=0.03)


def test_default_preset_matches_the_engine_defaults():
    defaults = CollectionSettings().model_dump()
    assert PRESETS[DEFAULT_PRESET] == {name: defaults[name] for name in TECHNIQUES}


def test_every_preset_is_valid_and_found_again():
    for name, preset in PRESETS.items():
        CollectionSettings.from_dict(preset)
        assert preset_for(preset) == name
    assert preset_for({**PRESETS["Dense only"], "self_rag": True}) == CUSTOM


def test_every_golden_belongs_to_a_question_group():
    assert {golden["intent"] for golden in load_goldens()} == set(QUESTION_GROUPS.values())


def test_document_answer_shows_which_steps_ran():
    search = SearchInfo(mode="hybrid", reranked=True, crag_action="correct", candidates=20)
    result = ask_result(
        intent="rag", chunks=[chunk("a"), chunk("b")], metadata=AskMetadata(search=search)
    )
    steps = {step.name: step for step in pipeline_steps(result, OPTIONS)}
    assert steps["CRAG"].detail == "2 of 5 passages kept"
    assert [name for name, step in steps.items() if not step.ran] == ["HyDE", "Self-RAG", "Verify"]


def test_pending_sql_stops_at_the_approval_step():
    result = ask_result(intent="sql", sql="SELECT 1")
    result["status"] = "pending_sql"
    steps = pipeline_steps(result, OPTIONS)
    assert (steps[-1].name, steps[-1].detail) == ("SQL", "Waiting for approval")
    assert not any(step.ran for step in steps if step.name in ("Search", "Rerank", "CRAG"))


def test_retrieved_expected_compares_with_the_passages():
    result = ask_result(intent="rag", chunks=[chunk("a")])
    assert retrieved_expected(result, ["a", "b"]) == ["a"]
