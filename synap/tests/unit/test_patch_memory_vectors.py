"""PATCH /memories/{id} keeps the vector metadata and drops the old questions."""
from __future__ import annotations

import hashlib
import uuid
from types import SimpleNamespace

import pytest

from synap.cloud.agents.ingestion.storage.vector_wrapper import AsyncVectorWrapper
from synap.cloud.application.sdk_api import sdk_memories
from synap.cloud.application.sdk_api.sdk_auth import SDKAuthContext


class FakeChroma:
    def __init__(self):
        self.stored, self.upserts, self.deletes = {}, [], []

    def get_metadata(self, namespace, ids):
        return {i: dict(self.stored[i]) for i in ids if i in self.stored}

    def upsert(self, namespace, docs):
        self.upserts.extend(docs)

    def delete(self, namespace, ids):
        self.deletes.append((namespace, list(ids)))


class FakeSession:
    def __init__(self, row):
        self.row = row

    async def execute(self, stmt, params=None):
        return SimpleNamespace(fetchone=lambda: self.row)

    async def commit(self):
        pass


class FakeEmbedding:
    async def embed(self, text):
        return [0.1, 0.2]


async def _patch(monkeypatch, chroma, *, customer_id, embedding=FakeEmbedding()):
    memory_id = str(uuid.uuid4())
    wrapper = AsyncVectorWrapper.__new__(AsyncVectorWrapper)
    wrapper._provider = chroma

    async def nothing(*args, **kwargs):
        return []

    monkeypatch.setattr(sdk_memories, "_enqueue_graph", nothing)
    monkeypatch.setattr(sdk_memories, "_invalidate_query_cache", nothing)
    monkeypatch.setattr(sdk_memories, "get_memory", nothing)
    monkeypatch.setattr(
        "synap.cloud.application.shared.providers.get_cached_providers",
        lambda: {"vector": wrapper, "embedding": embedding},
    )
    row = SimpleNamespace(
        content="old text", customer_id=customer_id, user_id=None,
        memory_type="fact", confidence=0.9, category="c", subcategory=None,
    )
    auth = SDKAuthContext.__new__(SDKAuthContext)
    object.__setattr__(auth, "__dict__", {
        "client_id": str(uuid.uuid4()), "instance_id": str(uuid.uuid4()),
        "correlation_id": None,
    })
    request = sdk_memories.UpdateMemoryRequest(document="new text", merge_strategy="replace")
    return memory_id, lambda: sdk_memories.update_memory(
        memory_id, request, auth=auth, session=FakeSession(row))


async def _run(call):
    try:
        await call()
    except AttributeError:
        # The route re-reads the row to build its response; the fake row has no
        # id or timestamps, and every store write has happened by then.
        pass


@pytest.mark.asyncio
async def test_existing_metadata_survives_the_edit(monkeypatch):
    chroma = FakeChroma()
    memory_id, call = await _patch(monkeypatch, chroma, customer_id=uuid.uuid4())
    kept = {
        "source_document_id": "doc-1", "created_at": "2026-01-01T00:00:00+00:00",
        "entities_mentioned": "Ann", "valid_from": "2026-02-01",
        "document_created_at": "2025-12-31", "memory_type": "fact",
    }
    chroma.stored[memory_id] = kept
    await _run(call)

    (doc,) = chroma.upserts
    assert doc.content == "new text"
    assert {k: doc.metadata[k] for k in kept} == kept
    assert "updated_at" in doc.metadata


@pytest.mark.asyncio
async def test_client_scope_never_writes_the_string_none(monkeypatch):
    chroma = FakeChroma()
    _, call = await _patch(monkeypatch, chroma, customer_id=None)
    await _run(call)

    (doc,) = chroma.upserts
    assert "None" not in doc.metadata.values()
    assert None not in doc.metadata.values()


@pytest.mark.asyncio
async def test_old_questions_go_even_when_embedding_fails(monkeypatch):
    class Broken:
        async def embed(self, text):
            raise RuntimeError("model down")

    chroma = FakeChroma()
    memory_id, call = await _patch(
        monkeypatch, chroma, customer_id=uuid.uuid4(), embedding=Broken())
    await _run(call)

    ((namespace, ids),) = chroma.deletes
    assert namespace.endswith("_questions_v2")
    assert hashlib.blake2b(f"{memory_id}|0".encode(), digest_size=16).hexdigest() in ids
    assert len(ids) == 5
