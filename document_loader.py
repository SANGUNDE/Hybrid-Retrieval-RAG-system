import logging
from pathlib import Path

from langchain_community.document_loaders import (
    PyPDFLoader,
    TextLoader,
    UnstructuredEPubLoader,
    UnstructuredWordDocumentLoader,
)
from langchain_core.documents import Document


class DocumentLoaderException(Exception):
    """Raised when a file can't be loaded."""


class DocumentLoader:
    """Loads a document with a supported extension."""

    supported_extensions = {
        ".pdf": PyPDFLoader,
        ".txt": TextLoader,
        ".epub": UnstructuredEPubLoader,
        ".docx": UnstructuredWordDocumentLoader,
        ".doc": UnstructuredWordDocumentLoader,
    }

    @classmethod
    def load_document(cls, filepath: str) -> list[Document]:
        path = Path(filepath)
        if not path.is_file():
            raise FileNotFoundError(f"File doesn't exist: {filepath}")

        ext = path.suffix.lower()
        loader_cls = cls.supported_extensions.get(ext)
        if loader_cls is None:
            raise DocumentLoaderException(
                f"Invalid extension '{ext}'. Supported: {', '.join(cls.supported_extensions)}"
            )

        try:
            docs = loader_cls(str(path)).load()
        except Exception as e:
            raise DocumentLoaderException(f"Failed to load {filepath}: {e}") from e

        logging.info("Loaded %d documents from %s", len(docs), filepath)
        return docs
