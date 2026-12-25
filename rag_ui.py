from __future__ import annotations

import logging
import tempfile
from pathlib import Path
from typing import Any
from uuid import uuid4

import streamlit as st
from langchain_core.messages import AIMessage, HumanMessage
from langgraph.checkpoint.memory import MemorySaver

from document_loader import DocumentLoader, DocumentLoaderException
from llm import embedding_model
from rag import create_rag_graph
from retriever import HybridRetriever

logger = logging.getLogger(__name__)

st.set_page_config(page_title="AI Tutor — Hybrid RAG", page_icon="🎓", layout="wide")


@st.cache_resource(show_spinner="Initializing hybrid retriever...")
def get_retriever_service() -> HybridRetriever:
    return HybridRetriever(embedding_model=embedding_model)


@st.cache_resource
def get_checkpointer() -> MemorySaver:
    return MemorySaver()


def _new_thread(title: str) -> str:
    thread_id = f"thread-{uuid4().hex[:8]}"
    st.session_state.threads[thread_id] = {"title": title, "messages": [], "sources": {}}
    st.session_state.active_thread_id = thread_id
    return thread_id


def _init_session_state() -> None:
    if "threads" not in st.session_state:
        st.session_state.threads = {}
        _new_thread("Session 1")
    st.session_state.setdefault("top_k", 3)
    st.session_state.setdefault("indexed_files", set())


def _sync_messages_from_checkpoint(graph: Any, thread_id: str) -> list[dict[str, str]]:
    """Read persisted messages from the checkpointer."""
    snapshot = graph.get_state({"configurable": {"thread_id": thread_id}})
    roles = {HumanMessage: "user", AIMessage: "assistant"}
    return [
        {"role": roles[type(m)], "content": str(m.content)}
        for m in (snapshot.values or {}).get("messages", [])
        if type(m) in roles
    ]


def _sources_from_docs(docs: list) -> list[dict[str, str]]:
    """Keep what the user needs to verify an answer. PDF pages are 0-indexed, so add 1."""
    return [
        {
            "source": d.metadata.get("source", "unknown"),
            "page": str(d.metadata["page"] + 1) if isinstance(d.metadata.get("page"), int) else "-",
            "text": d.page_content,
        }
        for d in docs
    ]


def _render_sources(sources: list[dict[str, str]]) -> None:
    """Show a one-line page summary plus the retrieved excerpts."""
    if not sources:
        return
    pages: dict[str, list[str]] = {}
    for s in sources:
        plist = pages.setdefault(s["source"], [])
        if s["page"] != "-" and s["page"] not in plist:
            plist.append(s["page"])
    st.caption(
        "📄 Pages consultées : "
        + " · ".join(f"`{src}` p. {', '.join(p)}" if p else f"`{src}`" for src, p in pages.items())
    )
    with st.expander(f"Extraits utilisés ({len(sources)})"):
        for i, s in enumerate(sources, start=1):
            page = f"page {s['page']}" if s["page"] != "-" else "page non disponible"
            st.markdown(f"**{i}. `{s['source']}` ({page})**")
            st.caption(s["text"][:400] + ("…" if len(s["text"]) > 400 else ""))


def _index_uploads(retriever_service: HybridRetriever, files: list) -> None:
    """Load, tag with the original file name as source, and index new uploads once."""
    for f in files:
        key = (f.name, f.size)
        if key in st.session_state.indexed_files:
            continue
        with st.spinner(f"Indexation de {f.name}..."):
            with tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp) / Path(f.name).name
                path.write_bytes(f.getvalue())
                try:
                    docs = DocumentLoader.load_document(str(path))
                except (DocumentLoaderException, FileNotFoundError) as exc:
                    st.sidebar.error(str(exc))
                    continue
            for d in docs:
                d.metadata["source"] = f.name
            n = retriever_service.index_documents(docs)
        st.session_state.indexed_files.add(key)
        st.sidebar.success(f"{f.name} : {n} chunks indexés")


def _render_sidebar(retriever_service: HybridRetriever) -> str:
    with st.sidebar:
        st.title("🎓 AI Tutor")
        st.caption("Hybrid RAG (Chroma + BM25) · French responses")

        if st.button("+ New Chat", use_container_width=True, type="primary"):
            _new_thread(f"Session {len(st.session_state.threads) + 1}")
            st.rerun()

        st.divider()
        st.subheader("Documents")
        files = st.file_uploader(
            "Upload documents for Q&A",
            type=[e.lstrip(".") for e in DocumentLoader.supported_extensions],
            accept_multiple_files=True,
        )
        _index_uploads(retriever_service, files or [])

        st.divider()
        st.subheader("Chat History")
        for thread_id, meta in reversed(list(st.session_state.threads.items())):
            is_active = thread_id == st.session_state.active_thread_id
            if st.button(
                f"{'▸ ' if is_active else ''}{meta['title']}",
                key=f"select_{thread_id}",
                use_container_width=True,
                type="secondary" if is_active else "tertiary",
            ):
                st.session_state.active_thread_id = thread_id
                st.rerun()

        st.divider()
        st.subheader("Retrieval Settings")
        st.slider("Top-K chunks", min_value=1, max_value=12, key="top_k")
        source_filter = st.text_input(
            "Source filter (optional)",
            placeholder="e.g. cours_ml.pdf",
            help="Maps to Chroma metadata filter on 'source'.",
        ).strip()

        with st.expander("Index Status"):
            st.write(f"**Collection:** `{retriever_service.collection_name}`")
            st.write(f"**Chroma Dir:** `{retriever_service.persist_directory}`")
            st.write(f"**Chunks:** `{len(retriever_service.vector_store.get(include=[])['ids'])}`")

    return source_filter


def main() -> None:
    _init_session_state()
    retriever_service = get_retriever_service()
    source_filter = _render_sidebar(retriever_service)

    search_kwargs: dict[str, Any] = {"k": st.session_state.top_k}
    if source_filter:
        search_kwargs["filter"] = {"source": source_filter}

    graph = create_rag_graph(
        retriever_service, search_kwargs=search_kwargs, checkpointer=get_checkpointer()
    )

    active_id = st.session_state.active_thread_id
    thread_meta = st.session_state.threads[active_id]
    thread_meta.setdefault("sources", {})
    thread_meta["messages"] = _sync_messages_from_checkpoint(graph, active_id) or thread_meta["messages"]

    header_col, meta_col = st.columns([4, 1])
    header_col.header(thread_meta["title"])
    meta_col.caption(f"Thread: `{active_id}`")

    for i, msg in enumerate(thread_meta["messages"]):
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg["role"] == "assistant":
                _render_sources(thread_meta["sources"].get(i, []))

    user_query = st.chat_input("Posez votre question en français ou en anglais...")
    if not user_query:
        return

    with st.chat_message("user"):
        st.markdown(user_query)
    thread_meta["messages"].append({"role": "user", "content": user_query})

    if thread_meta["title"].startswith("Session ") and len(thread_meta["messages"]) == 1:
        thread_meta["title"] = user_query[:32] + ("…" if len(user_query) > 32 else "")

    with st.chat_message("assistant"):
        with st.spinner("Recherche, génération et vérification..."):
            try:
                result = graph.invoke(
                    {"question": user_query, "messages": [HumanMessage(content=user_query)]},
                    config={"configurable": {"thread_id": active_id}},
                )
            except Exception as exc:
                logger.exception("Graph execution failed for thread %s", active_id)
                st.error(f"Erreur lors de l'exécution du graphe : {exc}")
                return

        answer = str(result["messages"][-1].content)
        st.markdown(answer)

        if result.get("issues_detected") and result.get("issues_report"):
            with st.expander("Vérification : corrections appliquées"):
                st.write(result["issues_report"])

        sources = _sources_from_docs(result.get("context", []))
        _render_sources(sources)

    thread_meta["messages"] = _sync_messages_from_checkpoint(graph, active_id) or [
        *thread_meta["messages"],
        {"role": "assistant", "content": answer},
    ]
    thread_meta["sources"][len(thread_meta["messages"]) - 1] = sources
    st.rerun()


main()
