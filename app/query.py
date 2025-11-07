"""Helpers for querying a LlamaIndex vector index."""

from __future__ import annotations

from typing import Protocol

from llama_index.core import VectorStoreIndex


class SupportsQueryEngine(Protocol):
	"""Protocol for objects exposing a query method returning a string-like response."""

	def query(self, query: str):
		...


def _get_query_engine(index: VectorStoreIndex) -> SupportsQueryEngine:
	"""Return a query engine for the provided index.

	Separated for easier testing and future customisation.
	"""

	return index.as_query_engine()


def query_index(index: VectorStoreIndex, query: str) -> str:
	"""Execute the query against the index and return the stringified result."""

	engine = _get_query_engine(index)
	response = engine.query(query)
	return str(response)
