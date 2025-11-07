"""Basic tests for the FastAPI LlamaIndex application."""

from fastapi.testclient import TestClient

from app.main import app, reset_state
from llama_index.core import Settings
from llama_index.core.embeddings import MockEmbedding
from llama_index.core.llms import MockLLM
from llama_index.core.vector_stores import SimpleVectorStore

client = TestClient(app)


def setup_function() -> None:
    """Reset in-memory state between tests."""

    reset_state()
    Settings.embed_model = MockEmbedding(embed_dim=1536)
    Settings.llm = MockLLM()
    Settings.vector_store = SimpleVectorStore()


def test_query_without_documents_returns_error() -> None:
    response = client.post("/preguntar", json={"query": "hola?"})
    assert response.status_code == 400
    assert response.json()["detail"] == "No hay documentos indexados"


def test_ingest_and_query_flow() -> None:
    files = {"file": ("sample.txt", b"Hola mundo desde FastAPI", "text/plain")}

    upload_response = client.post("/subir_pdf", files=files)
    assert upload_response.status_code == 200

    query_response = client.post(
        "/preguntar", json={"query": "¿Qué dice el documento?"}
    )
    assert query_response.status_code == 200
    body = query_response.json()
    assert "respuesta" in body
    assert isinstance(body["respuesta"], str)
