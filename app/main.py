"""FastAPI application exposing basic LlamaIndex-powered RAG endpoints."""

from __future__ import annotations

import logging
import os
from typing import Optional
from contextlib import asynccontextmanager

from fastapi import FastAPI, File, HTTPException, UploadFile
from dotenv import load_dotenv
from llama_index.core import Settings, StorageContext, VectorStoreIndex
from llama_index.embeddings.openai import OpenAIEmbedding
from llama_index.vector_stores.qdrant import QdrantVectorStore
from llama_index.core.vector_stores import SimpleVectorStore
from pydantic import BaseModel
from qdrant_client import QdrantClient

from .ingestion import ingest_document
from .query import query_index

logger = logging.getLogger(__name__)

# Load environment variables from .env if present (optional but convenient in dev)
load_dotenv()


def _ensure_openai_key() -> None:
	"""Warn if the OPENAI_API_KEY env var is missing."""

	if not os.environ.get("OPENAI_API_KEY"):
		logger.warning(
			"OPENAI_API_KEY not found. Set it in your environment or .env file "
			"before running ingestion/query workflows that rely on OpenAI services."
		)


@asynccontextmanager
async def lifespan(_: FastAPI):
	"""Manage application lifespan events."""

	_ensure_openai_key()
	_configure_llama_index()
	yield


app = FastAPI(title="LlamaIndex RAG API", version="0.2.0", lifespan=lifespan)

index: Optional[VectorStoreIndex] = None
document_count = 0


class QueryRequest(BaseModel):
	"""Request body schema for `/preguntar`."""

	query: str
def reset_state() -> None:
	"""Utility to clear in-memory state (primarily for tests)."""

	global index, document_count
	index = None
	document_count = 0


@app.post("/subir_pdf", summary="Sube un PDF y lo indexa")
async def subir_pdf(file: UploadFile = File(...)) -> dict[str, str]:
	"""Receive a PDF-like file, store it as a Document and rebuild the index."""

	if not file.filename:
		raise HTTPException(status_code=400, detail="Archivo inválido")

	content = await file.read()

	if not content:
		raise HTTPException(status_code=400, detail="El archivo está vacío")

	global index, document_count
	try:
		document, index = ingest_document(
			content,
			metadata={"filename": file.filename},
		)
	except UnicodeDecodeError as exc:
		raise HTTPException(
			status_code=400, detail="No se pudo decodificar el contenido del PDF"
		) from exc

	document_count += 1

	logger.info(
		"Documento %s indexado. Total documentos: %s",
		file.filename,
		document_count,
	)
	return {
		"msg": f"PDF '{file.filename}' subido e indexado",
		"document_length": str(len(document.text)),
		"document_count": str(document_count),
	}


@app.post("/preguntar", summary="Realiza una consulta sobre los documentos indexados")
async def preguntar(payload: QueryRequest) -> dict[str, str]:
	"""Run a natural language query against the vector index."""

	if document_count == 0:
		raise HTTPException(status_code=400, detail="No hay documentos indexados")

	active_index = _require_index()

	query = payload.query.strip()
	if not query:
		raise HTTPException(status_code=400, detail="La pregunta no puede estar vacía")

	respuesta = query_index(active_index, query)
	return {"respuesta": respuesta}


def _configure_llama_index() -> None:
	"""Configure embeddings and vector store providers based on environment."""

	embedding_model = os.environ.get("EMBEDDING_MODEL", "text-embedding-3-small")
	try:
		Settings.embed_model = OpenAIEmbedding(model=embedding_model)
	except Exception as exc:  # pragma: no cover - only logs when OpenAI misconfigured
		logger.warning("Fallo al configurar embeddings OpenAI (%s)", exc)

	vector_store = _init_qdrant_vector_store()
	if vector_store is None:
		logger.info("Usando vector store en memoria (SimpleVectorStore)")
		Settings.vector_store = SimpleVectorStore()
	else:
		Settings.vector_store = vector_store
		logger.info("Qdrant conectado en colección '%s'", os.environ.get("QDRANT_COLLECTION", "rag_documents"))


def _init_qdrant_vector_store() -> Optional[QdrantVectorStore]:
	"""Create a Qdrant vector store when configuration is available."""

	collection = os.environ.get("QDRANT_COLLECTION", "rag_documents")
	try:
		client = _build_qdrant_client()
		if client is None:
			return None
		return QdrantVectorStore(client=client, collection_name=collection)
	except Exception as exc:  # pragma: no cover - defensive fallback
		logger.warning("No se pudo inicializar Qdrant: %s", exc)
		return None


def _build_qdrant_client() -> Optional[QdrantClient]:
	"""Instantiate a Qdrant client from env vars, fallback to embedded storage."""

	qdrant_url = os.environ.get("QDRANT_URL")
	qdrant_api_key = os.environ.get("QDRANT_API_KEY")
	qdrant_path = os.environ.get("QDRANT_PATH")

	if os.environ.get("QDRANT_DISABLED", "0") == "1":
		return None

	if qdrant_path:
		return QdrantClient(path=qdrant_path)

	if qdrant_url:
		kwargs = {"url": qdrant_url}
		if qdrant_api_key:
			kwargs["api_key"] = qdrant_api_key
		return QdrantClient(**kwargs)

	# Embedded (in-memory) Qdrant instance for local dev/tests without external service
	return QdrantClient(path=":memory:")


def _require_index() -> VectorStoreIndex:
	"""Ensure there is an index bound to the configured vector store."""

	global index
	if index is None:
		vector_store = Settings.vector_store
		if vector_store is None:
			raise HTTPException(status_code=500, detail="Vector store no configurado")
		storage_context = StorageContext.from_defaults(vector_store=vector_store)
		index = VectorStoreIndex.from_vector_store(
			vector_store=vector_store,
			storage_context=storage_context,
		)
	return index

