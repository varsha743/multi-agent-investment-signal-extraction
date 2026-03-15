import logging
import sys
import time

import streamlit as st

import config

logging.basicConfig(level=logging.INFO, stream=sys.stdout)


@st.cache_resource
def _get_store():
    from vectorstore.store import VectorStore
    return VectorStore()

st.set_page_config(
    page_title="Investment Signal Extractor",
    page_icon="📊",
    layout="wide",
)

# ── Sidebar ──────────────────────────────────────────────────────────────────

with st.sidebar:
    st.title("Settings")

    model_name = st.text_input("Ollama Model", value=config.OLLAMA_MODEL)
    config.OLLAMA_MODEL = model_name

    base_url = st.text_input("Ollama Base URL", value=config.OLLAMA_BASE_URL)
    config.OLLAMA_BASE_URL = base_url

    top_k = st.slider("Top-K Passages", min_value=3, max_value=30, value=config.TOP_K_PASSAGES)
    config.TOP_K_PASSAGES = top_k

    max_docs = st.number_input(
        "Max Docs Per Dataset",
        min_value=50,
        max_value=5000,
        value=config.MAX_DOCS_PER_DATASET,
        step=50,
    )
    config.MAX_DOCS_PER_DATASET = int(max_docs)

    st.divider()

    store = _get_store()
    doc_count = store.doc_count
    st.metric("Indexed Chunks", doc_count)

    if st.button("Ingest Data", type="primary", use_container_width=True):
        from data.loader import load_and_ingest

        progress_bar = st.progress(0, text="Starting ingestion…")
        status_text = st.empty()
        steps = [
            "Loading earnings call dataset…",
            "Loading SEC EDGAR dataset…",
            "Chunking documents…",
            "Ingesting chunks into vector store…",
        ]
        step_idx = [0]

        def _progress_cb(msg: str):
            for i, s in enumerate(steps):
                if s in msg:
                    step_idx[0] = i
                    break
            pct = (step_idx[0] + 1) / (len(steps) + 1)
            progress_bar.progress(pct, text=msg)
            status_text.text(msg)

        try:
            count = load_and_ingest(store, progress_callback=_progress_cb)
            progress_bar.progress(1.0, text="Done!")
            st.success(f"Ingested {count} chunks.")
            st.rerun()
        except Exception as e:
            st.error(f"Ingestion failed: {e}")

    if doc_count == 0:
        st.warning("No data indexed yet. Click **Ingest Data** to get started.")

# ── Main Area ────────────────────────────────────────────────────────────────

st.title("Multi-Agent Investment Signal Extractor")
st.caption(
    "Analyze financial documents to extract investment signals using "
    "a 5-agent LangGraph pipeline powered by local LLMs."
)

query = st.text_area(
    "Enter your query",
    placeholder="e.g. What are the key risk signals for Apple in recent earnings calls?",
    height=80,
)

run_button = st.button("Analyze", type="primary", disabled=(not query))

if run_button and query:
    from agents.graph import graph

    agent_names = ["Retriever", "Reader", "Sentiment", "Critic", "Memo"]
    progress_bar = st.progress(0, text="Starting analysis pipeline…")
    log_container = st.expander("Agent Trace", expanded=True)
    log_area = log_container.empty()

    start_time = time.time()

    with st.spinner("Running multi-agent pipeline…"):
        try:
            all_logs: list[str] = []
            memo = ""
            validated_signals: list = []
            passages: list = []
            step = 0

            for event in graph.stream({"query": query, "agent_logs": []}):
                step += 1
                pct = min(step / len(agent_names), 1.0)
                node_name = list(event.keys())[0] if event else "unknown"
                progress_bar.progress(pct, text=f"Agent: {node_name}")

                node_output = event.get(node_name, {})

                new_logs = node_output.get("agent_logs", [])
                for log in new_logs:
                    if log not in all_logs:
                        all_logs.append(log)
                log_area.code("\n".join(all_logs), language="text")

                if "passages" in node_output:
                    passages = node_output["passages"]
                if "validated_signals" in node_output:
                    validated_signals = node_output["validated_signals"]
                if "memo" in node_output:
                    memo = node_output["memo"]

            elapsed = time.time() - start_time
            progress_bar.progress(1.0, text=f"Done in {elapsed:.1f}s")

        except Exception as e:
            st.error(f"Pipeline error: {e}")
            st.stop()

    # ── Results ──────────────────────────────────────────────────────────

    st.divider()
    st.header("Investment Memo")
    st.markdown(memo)

    col1, col2 = st.columns(2)

    with col1:
        with st.expander("Validated Signals (JSON)", expanded=False):
            if validated_signals:
                st.json(validated_signals)
            else:
                st.info("No validated signals.")

    with col2:
        with st.expander("Retrieved Passages", expanded=False):
            if passages:
                for i, p in enumerate(passages):
                    st.markdown(f"**Passage {i+1}**")
                    st.text(p[:500] + ("…" if len(p) > 500 else ""))
                    st.divider()
            else:
                st.info("No passages retrieved.")
