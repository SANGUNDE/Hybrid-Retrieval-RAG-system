"""LangGraph RAG workflow: retrieve -> generate -> double_check -> finalize."""
import logging
import re
from typing import Annotated, Any

from langchain_core.documents import Document
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph, add_messages
from typing_extensions import TypedDict

from llm import chat_model
from retriever import HybridRetriever

logger = logging.getLogger(__name__)

SYSTEM_PROMPT = (
    "You are a helpful, accurate AI Tutor. "
    "The provided school documents are in FRENCH; YOU MUST respond in FRENCH. "
    "If none of the documents are relevant to the question, explicitly state in French "
    "that no relevant document was found, then answer using your general knowledge.\n\n"
    "School documents:\n{context}"
)
PROMPT = ChatPromptTemplate.from_messages([("system", SYSTEM_PROMPT), ("human", "{question}")])

_THINK_TAG_RE = re.compile(r"<think>.*?</think>", flags=re.DOTALL)


class GraphState(TypedDict):
    """State carried across RAG nodes."""

    question: str
    context: list[Document]
    answer: str
    issues_report: str
    issues_detected: bool
    messages: Annotated[list[BaseMessage], add_messages]


def _strip_thinking(text: str) -> str:
    cleaned = _THINK_TAG_RE.sub("", text)
    return cleaned.split("</think>", 1)[-1].strip()


def _extract_question(state: GraphState) -> str:
    """Prefer the latest HumanMessage; fall back to state['question']."""
    for msg in reversed(state.get("messages", [])):
        if isinstance(msg, HumanMessage) and msg.content:
            return str(msg.content)
    question = state.get("question", "").strip()
    if not question:
        raise ValueError("No question found in state['messages'] or state['question'].")
    return question


def _context_text(state: GraphState) -> str:
    return "\n\n".join(d.page_content for d in state.get("context", []) if d.page_content)


def _ask(prompt: Any) -> str:
    return _strip_thinking(str(chat_model.invoke(prompt).content))


def create_rag_graph(
    retriever: HybridRetriever,
    *,
    search_kwargs: dict[str, Any] | None = None,
    checkpointer: Any | None = None,
):

    def retrieve(state: GraphState) -> dict[str, Any]:
        question = _extract_question(state)
        docs = retriever.retrieve(question, search_kwargs=search_kwargs)
        logger.info("Retrieved %d documents for query.", len(docs))
        return {"question": question, "context": docs}

    def generate(state: GraphState) -> dict[str, Any]:
        prompt = PROMPT.invoke({"question": _extract_question(state), "context": _context_text(state)})
        return {"answer": _ask(prompt)}

    def double_check(state: GraphState) -> dict[str, Any]:
        review_msg = (
            "Check the tutor answer below against the context and instructions:\n"
            "1. Is it written in clear French?\n"
            "2. Does it avoid inventing facts not supported by the context (or clearly note when outside context)?\n"
            "3. Does it directly answer the user's question?\n\n"
            "Respond with 'NO ISSUES' if compliant, or 'ISSUES FOUND' followed by concise bullet points.\n\n"
            f"Question: {state.get('question', '')}\n"
            f"Context:\n{_context_text(state)}\n\n"
            f"Answer:\n{state.get('answer', '')}"
        )
        verdict = _ask([{"role": "user", "content": review_msg}])

        if "ISSUES FOUND" in verdict.upper():
            report = re.split("ISSUES FOUND", verdict, maxsplit=1, flags=re.I)[-1].strip(" :\n")
            logger.warning("Verification flagged issues in generated answer.")
            return {"issues_detected": True, "issues_report": report}

        logger.info("Verification passed with no issues.")
        return {"issues_detected": False, "issues_report": ""}

    def doc_finalizer(state: GraphState) -> dict[str, Any]:
        answer = state.get("answer", "")
        if not state.get("issues_detected"):
            return {"messages": [AIMessage(content=answer)]}

        revision_msg = (
            "Revise the French tutor answer below to fix ONLY the reported issues. "
            "Keep the French language requirement and return the complete final answer.\n\n"
            f"Issues:\n{state.get('issues_report', '')}\n\n"
            f"Draft Answer:\n{answer}"
        )
        final_answer = _ask([{"role": "user", "content": revision_msg}]) or answer
        return {"answer": final_answer, "messages": [AIMessage(content=final_answer)]}

    builder = StateGraph(GraphState)
    builder.add_node("retrieve", retrieve)
    builder.add_node("generate", generate)
    builder.add_node("double_check", double_check)
    builder.add_node("doc_finalizer", doc_finalizer)
    builder.add_edge(START, "retrieve")
    builder.add_edge("retrieve", "generate")
    builder.add_edge("generate", "double_check")
    builder.add_edge("double_check", "doc_finalizer")
    builder.add_edge("doc_finalizer", END)
    return builder.compile(checkpointer=checkpointer or MemorySaver())


def ask_question(graph: Any, question: str, *, thread_id: str = "default-session") -> str:
    config: RunnableConfig = {"configurable": {"thread_id": thread_id}}
    result = graph.invoke(
        {"question": question, "messages": [HumanMessage(content=question)]}, config=config
    )
    return str(result["messages"][-1].content)
