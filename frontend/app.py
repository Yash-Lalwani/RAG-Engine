"""A web page for trying the Engine: ask a question, switch techniques on and off, see each step.

Run from the repository root (the Engine must be running on localhost:8000):
    uv run --no-project --with-requirements frontend/requirements.txt streamlit run frontend/app.py

Settings (environment variables or .streamlit/secrets.toml):
    ENGINE_URL      default http://localhost:8000/mcp
    ENGINE_API_KEY  one of the Engine's ENGINE_API_KEYS; stays on this server
    ACCESS_CODE     what visitors type to get in; required unless the Engine is on localhost
"""

import hmac
import os
import threading
import time
from html import escape
from pathlib import Path
from typing import Any

import httpx
import pandas  # noqa: F401  st.dataframe needs it; loading it now keeps the first SQL answer fast
import streamlit as st
from engine_client import EngineClient, EngineUnavailable
from pipeline import (
    CUSTOM,
    DEFAULT_PRESET,
    PRESETS,
    QUESTION_GROUPS,
    TECHNIQUES,
    abstained,
    load_goldens,
    pipeline_steps,
    preset_for,
    readable_source,
    retrieved_expected,
)

COLLECTION_ID = "k8s-demo"
AWAKE_SECONDS = 600  # the hosted Engine sleeps after about 15 idle minutes
STYLE = (Path(__file__).parent / "style.css").read_text(encoding="utf-8")
DEFAULTS: dict[str, Any] = {
    **PRESETS[DEFAULT_PRESET],
    "preset": DEFAULT_PRESET,
    "question": "",
    "top_k": 5,
    "fetch_k": 20,
    "rrf_k": 60,
    "crag_threshold": 0.5,
    "self_rag_threshold": 0.7,
}
TOGGLES = [
    ("rerank", "Rerank", "A cross-encoder reorders the passages by how well they answer."),
    ("hyde", "HyDE", "Searches with hypothetical answers. Needs Dense or Hybrid."),
    ("crag", "CRAG", "An LLM grades each passage and drops the weak ones."),
    ("self_rag", "Self-RAG", "Scores the answer and retries once if the score is low."),
]


def setting(name: str, default: str = "") -> str:
    try:
        return str(st.secrets[name])
    except (FileNotFoundError, KeyError):
        return os.environ.get(name, default)


ENGINE_URL = setting("ENGINE_URL", "http://localhost:8000/mcp")
IS_LOCAL = httpx.URL(ENGINE_URL).host in ("localhost", "127.0.0.1")
client = EngineClient(ENGINE_URL, setting("ENGINE_API_KEY", "change-me-dev"))
state = st.session_state


@st.cache_data
def goldens() -> list[dict[str, Any]]:
    return load_goldens()


# ---------------------------------------------------------------- access


def login_page() -> None:
    _, middle, _ = st.columns([1, 2, 1])
    with middle:
        st.title("RAG Engine")
        st.write(
            "Ask questions about the Kubernetes documentation and see how each retrieval "
            "technique changes the answer."
        )
        expected = setting("ACCESS_CODE")
        if not expected:
            st.error("This page has no ACCESS_CODE set, so nobody can log in yet.")
            return
        with st.form("login"):
            code = st.text_input("Access code", type="password")
            submitted = st.form_submit_button("Open", type="primary", width="stretch")
        if submitted:
            if hmac.compare_digest(code.strip().encode(), expected.encode()):
                state.logged_in = True
                threading.Thread(target=client.is_awake, daemon=True).start()  # start waking it now
                st.rerun()
            st.error("That code is not right. Check it for a missing character and try again.")


# ---------------------------------------------------------------- sidebar


def apply_preset() -> None:
    state.update(PRESETS.get(state.preset, {}))


def sync_preset() -> None:
    state.preset = preset_for({name: state[name] for name in TECHNIQUES})


def reset_settings() -> None:
    state.update({name: value for name, value in DEFAULTS.items() if name != "question"})


def sidebar() -> dict[str, Any]:
    """Draw the technique controls and return them as options for ask()."""
    with st.sidebar:
        st.header("Techniques")
        names = [*PRESETS, CUSTOM] if state.preset == CUSTOM else list(PRESETS)
        st.selectbox("Preset", names, key="preset", on_change=apply_preset)
        st.segmented_control(
            "Search",
            ["dense", "sparse", "hybrid"],
            key="search_mode",
            format_func={"dense": "Dense", "sparse": "Keyword", "hybrid": "Hybrid"}.get,
            required=True,
            width="stretch",
            on_change=sync_preset,
            help="Dense compares meaning with embeddings. Keyword matches exact terms with BM25. "
            "Hybrid runs both and merges the rankings with Reciprocal Rank Fusion.",
        )
        for name, label, explanation in TOGGLES:
            st.toggle(label, key=name, on_change=sync_preset)
            st.caption(explanation)
        with st.expander("Advanced"):
            st.slider("Passages used", 1, 10, key="top_k")
            st.slider("Candidates per search", 10, 50, key="fetch_k")
            st.slider("RRF constant k", 1, 120, key="rrf_k", disabled=state.search_mode != "hybrid")
            st.slider("CRAG threshold", 0.0, 1.0, key="crag_threshold", disabled=not state.crag)
            st.slider("Self-RAG threshold", 0.0, 1.0, key="self_rag_threshold", disabled=not state.self_rag)
        st.button("Reset to defaults", on_click=reset_settings, width="stretch")
    return {name: state[name] for name in DEFAULTS if name not in ("preset", "question")}


# ---------------------------------------------------------------- asking


def use_test_question() -> None:
    """Copy the choice into the question box, and clear the list for the next one."""
    if state.test_question:
        state.question, state.test_question = state.test_question, None


def question_form() -> str | None:
    """Return the question when the visitor presses Ask."""
    group = st.segmented_control(
        "Test questions", list(QUESTION_GROUPS), default="Documents", required=True, key="group"
    )
    questions = [g["question"] for g in goldens() if g["intent"] == QUESTION_GROUPS[group]]
    st.selectbox(
        "Choose a test question",
        questions,
        index=None,
        key="test_question",
        placeholder=f"Choose one of {len(questions)} test questions, or write your own below",
        label_visibility="collapsed",
        on_change=use_test_question,
    )
    with st.form("ask", border=False):
        question = st.text_area("Your question", key="question", height=80, max_chars=2000)
        submitted = st.form_submit_button("Ask", type="primary")
    if submitted and not question.strip():
        st.warning("Write a question or choose a test question first.")
        return None
    return question.strip() if submitted else None


def call_engine(message: str, call, *args) -> dict[str, Any] | None:
    """Wake the Engine if it may be asleep, then make one call. Problems become a message."""
    try:
        if time.time() - state.get("last_contact", 0) > AWAKE_SECONDS:
            with st.spinner("Starting the Engine. After a quiet period this takes up to a minute.", show_time=True):
                client.wait_until_awake(10 if IS_LOCAL else 120)
        with st.spinner(message, show_time=True):
            result = call(*args)
        state.last_contact = time.time()
        return result
    except EngineUnavailable as error:
        st.error(f"The question could not be sent. {error}")
        if IS_LOCAL:
            st.code("uv run python -m rag_engine.mcp_server", language="bash")
        return None


# ---------------------------------------------------------------- result


def show_steps(result: dict[str, Any], options: dict[str, Any]) -> None:
    cells = []
    for step in pipeline_steps(result, options):
        ms = f'<span class="ms">{step.ms / 1000:.1f} s</span>' if step.ran and step.ms else ""
        css = "" if step.ran else ' class="off"'
        cells.append(f"<li{css}><b>{step.name}</b><span>{escape(step.detail)}</span>{ms}</li>")
    st.html(f'<ol class="steps" aria-label="Pipeline steps">{"".join(cells)}</ol>')


def show_approval(result: dict[str, Any]) -> None:
    st.subheader("Run this query?")
    st.write("The question needs data from the database. Nothing runs until you approve it.")
    st.code(result["sql"], language="sql", wrap_lines=True)
    if result["sql_explanation"]:
        st.caption(result["sql_explanation"])
    with st.container(horizontal=True):
        approved = st.button("Run query", type="primary")
        rejected = st.button("Reject")
    if approved or rejected:
        message = "Running the query and writing the answer" if approved else "Rejecting the query"
        if final := call_engine(message, client.approve_sql, result["query_id"], approved):
            state.run = {**state.run, "result": final}
            st.rerun()


def show_answer(result: dict[str, Any]) -> None:
    st.subheader("Answer")
    if result["status"] == "blocked":
        st.warning(f"The request was blocked. {result['message']}")
    elif result["status"] == "error":
        st.error(result["message"])
    else:
        st.markdown((result["answer"] or result["message"] or "No answer.").replace("$", r"\$"))
    if result["rows_preview"]:
        st.dataframe(result["rows_preview"], hide_index=True)
    for source in result["sources"]:
        st.caption(f"[{source['number']}] {readable_source(source['source'])}")
    for warning in result["metadata"]["warnings"]:
        st.warning(warning)


def show_expected(result: dict[str, Any], golden: dict[str, Any]) -> None:
    with st.container(border=True):
        st.subheader("Expected")
        if golden["intent"] == "web":
            st.write("The documents do not cover this, so the Engine should say so instead of guessing.")
            if abstained(result):
                st.success("It said so.", icon=":material/check:")
            else:
                st.warning("It answered anyway.", icon=":material/close:")
            return
        st.markdown(golden["reference"].replace("$", r"\$"))
        found = retrieved_expected(result, golden["sources"])
        for source in golden["sources"]:
            mark = "Retrieved" if source in found else "Not retrieved"
            icon = ":material/check:" if source in found else ":material/close:"
            st.caption(f"{icon} {mark}: {readable_source(source)}")


def show_passages(result: dict[str, Any]) -> None:
    if not result["chunks"]:
        st.write("No passages were used for this answer.")
        return
    numbers = {source["chunk_id"]: source["number"] for source in result["sources"]}
    blocks = []
    for chunk in result["chunks"]:
        cited = f"[{numbers[chunk['id']]}] " if chunk["id"] in numbers else ""
        scores = [f"RRF {chunk['fused_score']:.3f}"]
        if chunk["rerank_score"] is not None:
            scores.append(f"rerank {chunk['rerank_score']:.2f}")
        if chunk["grade"]:
            scores.append(f"CRAG {chunk['grade']} {chunk['grade_score']:.2f}")
        blocks.append(
            f'<div class="passage"><b>{cited}{escape(readable_source(chunk["source"]))}</b>'
            f'<div class="meta">{escape(", ".join(scores))}</div><p>{escape(chunk["text"])}…</p></div>'
        )
    st.html("".join(blocks))


def show_checks(result: dict[str, Any]) -> None:
    checks = (result["verification"] or {}).get("checks", [])
    if not checks:
        st.write("This answer has no document citations to check.")
    for check in checks:
        icon = {True: ":material/check:", False: ":material/close:"}.get(check["supported"], ":material/remove:")
        label = {True: "Supported", False: "Not supported"}.get(check["supported"], "Not checked")
        st.markdown(f"{icon} **{label}.** {check['text']}".replace("$", r"\$"))
        st.caption(check["reason"].replace("$", r"\$"))
    if info := result["metadata"]["self_rag"]:
        if info["retry_query"]:
            st.write(f"Self-RAG searched again with: {info['retry_query']}")
            st.caption(f"It kept the {'second' if info['kept'] == 'retry' else 'first'} answer.")


def show_usage(result: dict[str, Any]) -> None:
    metadata = result["metadata"]
    time_column, token_column, call_column = st.columns(3)
    time_column.metric("Time in the Engine", f"{metadata['timings_ms'].get('total_ms', 0) / 1000:.1f} s")
    token_column.metric("Tokens", f"{metadata['token_usage']['total_tokens']:,}")
    call_column.metric("LLM calls", metadata["token_usage"]["calls"])
    if metadata["cache_hit"]:
        st.caption("This exact question was asked before with the same settings, so the saved answer was used.")


def show_result(run: dict[str, Any], current_options: dict[str, Any]) -> None:
    result, golden = run["result"], run["golden"]
    st.header(run["question"], divider="gray")
    if run["options"] != current_options:
        st.info("You changed the techniques after this answer. Ask again to see the effect.")
    if result["intent"]:
        show_steps(result, run["options"])
    if result["status"] == "pending_sql":
        show_approval(result)
        return
    if golden and result["status"] == "completed":
        answer_column, expected_column = st.columns([3, 2], gap="large")
        with answer_column:
            show_answer(result)
        with expected_column:
            show_expected(result, golden)
    else:
        show_answer(result)
    if result["status"] != "completed":
        return
    passages, checks, sql, usage = st.tabs(["Passages", "Citation checks", "SQL", "Time and tokens"])
    with passages:
        show_passages(result)
    with checks:
        show_checks(result)
    with sql:
        if result["sql"]:
            st.code(result["sql"], language="sql", wrap_lines=True)
        else:
            st.write("This answer did not need the database.")
    with usage:
        show_usage(result)


def main_page() -> None:
    for name, value in DEFAULTS.items():
        state.setdefault(name, value)
    options = sidebar()
    st.title("Ask the Kubernetes docs")
    st.write(
        "47 documentation pages and a demo operations database are already loaded. "
        "Choose a test question to compare the answer with the expected one, or ask your own."
    )
    if question := question_form():
        state.pop("run", None)
        result = call_engine("Searching and writing the answer", client.ask, COLLECTION_ID, question, options)
        if result:
            golden = next((g for g in goldens() if g["question"] == question), None)
            state.run = {"question": question, "options": options, "result": result, "golden": golden}
    if "run" in state:
        show_result(state.run, options)


st.set_page_config(page_title="RAG Engine", page_icon=":material/manage_search:", layout="wide")
st.html(f"<style>{STYLE}</style>")
if IS_LOCAL or state.get("logged_in"):
    main_page()
else:
    login_page()
