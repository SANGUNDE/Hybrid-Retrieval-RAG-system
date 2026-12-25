import hashlib
from pathlib import Path
from typing import Any, Sequence

from langchain_chroma import Chroma
from langchain_classic.retrievers import EnsembleRetriever
from langchain_community.retrievers import BM25Retriever
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter


class HybridRetriever:

    def __init__(
        self,
        embedding_model: Embeddings,
        persist_directory: Path | str = "./chroma_db",
        collection_name: str = "store",
        chunk_size: int = 1500,
        chunk_overlap: int = 200,
        weights: tuple[float, float] = (0.7, 0.3),
    ) -> None:
        self.persist_directory = Path(persist_directory)
        self.persist_directory.mkdir(parents=True, exist_ok=True)
        self.collection_name = collection_name
        self.weights = list(weights)
        self.vector_store = Chroma(
            collection_name=collection_name,
            persist_directory=str(self.persist_directory),
            embedding_function=embedding_model,
        )
        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size, chunk_overlap=chunk_overlap
        )
        self._bm25: dict[str, BM25Retriever] = {} 

    def index_documents(self, docs: Sequence[Document]) -> int:
        chunks = {
            hashlib.sha1(
                f"{c.metadata.get('source')}|{c.metadata.get('page')}|{c.page_content}".encode()
            ).hexdigest(): c
            for c in self.splitter.split_documents(list(docs))
        }
        if chunks:
            self.vector_store.add_documents(list(chunks.values()), ids=list(chunks))
        self._bm25.clear()
        return len(chunks)

    def retrieve(self, query: str, search_kwargs: dict[str, Any] | None = None) -> list[Document]:
        kwargs = search_kwargs or {}
        k, flt = kwargs.get("k", 5), kwargs.get("filter")

        key = str(flt)
        if key not in self._bm25:
            data = self.vector_store.get(where=flt, include=["documents", "metadatas"])
            if not data["documents"]:
                return []
            corpus = [
                Document(page_content=text, metadata=meta or {})
                for text, meta in zip(data["documents"], data["metadatas"])
            ]
            self._bm25[key] = BM25Retriever.from_documents(corpus)
        sparse = self._bm25[key]
        sparse.k = k

        dense = self.vector_store.as_retriever(search_kwargs={"k": k, "filter": flt})
        ensemble = EnsembleRetriever(retrievers=[dense, sparse], weights=self.weights)
        return ensemble.invoke(query)[:k]
