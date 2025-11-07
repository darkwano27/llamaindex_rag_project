"""PDF ingestion logic for the RAG application."""

from __future__ import annotations

from typing import Any, Dict, Tuple

from llama_index.core import Document, Settings, StorageContext, VectorStoreIndex
from llama_index.core.node_parser import SentenceSplitter

_parser = SentenceSplitter(chunk_size=800, chunk_overlap=100)


def ingest_document(content: bytes, metadata: Dict[str, Any] | None = None) -> Tuple[Document, VectorStoreIndex]:
	"""Create a Document from raw bytes, chunk it and add it to the vector store."""

	text = content.decode("utf-8", errors="replace")
	document = Document(text=text, metadata=metadata or {})
	nodes = _parser.get_nodes_from_documents([document])
	vector_store = Settings.vector_store
	if vector_store is None:  # pragma: no cover - misconfiguration guard
		raise RuntimeError("Vector store no configurado. Llama a _configure_llama_index primero.")
	storage_context = StorageContext.from_defaults(vector_store=vector_store)
	if getattr(vector_store, "stores_text", True):
		index = VectorStoreIndex.from_vector_store(
			vector_store=vector_store,
			storage_context=storage_context,
		)
		index.insert_nodes(nodes)
	else:
		index = VectorStoreIndex(
			nodes,
			storage_context=storage_context,
		)
	return document, index

