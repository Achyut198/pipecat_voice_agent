import os
import json
import uuid
import asyncio
import numpy as np
from openai import AsyncOpenAI

_openai_clients: dict[str, AsyncOpenAI] = {}


def _openai_client(api_key: str) -> AsyncOpenAI:
    client = _openai_clients.get(api_key)
    if client is None:
        client = AsyncOpenAI(api_key=api_key)
        _openai_clients[api_key] = client
    return client


# Helper to get embeddings from OpenAI
async def get_embedding(text: str, api_key: str, model: str = "text-embedding-3-small") -> list[float]:
    return (await get_embeddings([text], api_key, model))[0]


async def get_embeddings(
    texts: list[str], api_key: str, model: str = "text-embedding-3-small"
) -> list[list[float]]:
    if not texts:
        return []
    response = await _openai_client(api_key).embeddings.create(input=texts, model=model)
    return [item.embedding for item in sorted(response.data, key=lambda item: item.index)]

class VectorStore:
    async def collection_exists(self, collection_name: str) -> bool:
        raise NotImplementedError

    async def create_collection(self, collection_name: str, vector_size: int):
        raise NotImplementedError

    async def add_embeddings(self, collection_name: str, ids: list[str], embeddings: list[list[float]], payloads: list[dict]):
        raise NotImplementedError

    async def search(self, collection_name: str, query_embedding: list[float], limit: int = 3, threshold: float = 0.0) -> list[dict]:
        raise NotImplementedError


class LocalVectorStore(VectorStore):
    def __init__(self, cache_file: str = "data/local_vectors.json"):
        self.cache_file = cache_file
        self.data = {}  # collection_name -> list of {id, vector, payload}
        self.load()

    def load(self):
        if os.path.exists(self.cache_file):
            try:
                with open(self.cache_file, "r") as f:
                    self.data = json.load(f)
            except Exception as e:
                print(f"[LocalVectorStore] Error loading cache: {e}")
                self.data = {}
        else:
            os.makedirs(os.path.dirname(self.cache_file), exist_ok=True)

    def save(self):
        try:
            with open(self.cache_file, "w") as f:
                json.dump(self.data, f)
        except Exception as e:
            print(f"[LocalVectorStore] Error saving cache: {e}")

    async def collection_exists(self, collection_name: str) -> bool:
        return collection_name in self.data

    async def create_collection(self, collection_name: str, vector_size: int):
        if collection_name not in self.data:
            self.data[collection_name] = []
            self.save()

    async def add_embeddings(self, collection_name: str, ids: list[str], embeddings: list[list[float]], payloads: list[dict]):
        if collection_name not in self.data:
            self.data[collection_name] = []
        for i, idx in enumerate(ids):
            existing = next((item for item in self.data[collection_name] if item["id"] == idx), None)
            if existing:
                existing["vector"] = embeddings[i]
                existing["payload"] = payloads[i]
            else:
                self.data[collection_name].append({
                    "id": idx,
                    "vector": embeddings[i],
                    "payload": payloads[i]
                })
        self.save()

    async def search(self, collection_name: str, query_embedding: list[float], limit: int = 3, threshold: float = 0.0) -> list[dict]:
        if collection_name not in self.data or not self.data[collection_name]:
            return []
        
        results = []
        q_vec = np.array(query_embedding)
        q_norm = np.linalg.norm(q_vec)
        if q_norm == 0:
            return []

        for item in self.data[collection_name]:
            i_vec = np.array(item["vector"])
            i_norm = np.linalg.norm(i_vec)
            if i_norm == 0:
                score = 0.0
            else:
                score = float(np.dot(q_vec, i_vec) / (q_norm * i_norm))
            
            if score >= threshold:
                results.append({
                    "id": item["id"],
                    "score": score,
                    "payload": item["payload"]
                })
        
        results.sort(key=lambda x: x["score"], reverse=True)
        return results[:limit]


class QdrantVectorStore(VectorStore):
    def __init__(self, host: str = "localhost", port: int = 6333):
        from qdrant_client import AsyncQdrantClient
        self.client = AsyncQdrantClient(host=host, port=port)

    async def collection_exists(self, collection_name: str) -> bool:
        return await self.client.collection_exists(collection_name)

    async def create_collection(self, collection_name: str, vector_size: int):
        from qdrant_client.models import Distance, VectorParams
        exists = await self.collection_exists(collection_name)
        if not exists:
            await self.client.create_collection(
                collection_name=collection_name,
                vectors_config=VectorParams(size=vector_size, distance=Distance.COSINE)
            )

    async def add_embeddings(self, collection_name: str, ids: list[str], embeddings: list[list[float]], payloads: list[dict]):
        from qdrant_client.models import PointStruct
        points = []
        for id_val, emb, pay in zip(ids, embeddings, payloads):
            # Qdrant points need UUID or numeric ID. We use uuid5 to deterministically hash string IDs
            try:
                point_id = str(uuid.UUID(id_val))
            except ValueError:
                point_id = str(uuid.uuid5(uuid.NAMESPACE_DNS, id_val))
            
            points.append(PointStruct(id=point_id, vector=emb, payload=pay))

        await self.client.upsert(
            collection_name=collection_name,
            points=points
        )

    async def search(self, collection_name: str, query_embedding: list[float], limit: int = 3, threshold: float = 0.0) -> list[dict]:
        response = await self.client.query_points(
            collection_name=collection_name,
            query=query_embedding,
            limit=limit,
            score_threshold=threshold
        )
        
        results = []
        for res in response.points:
            results.append({
                "id": str(res.id),
                "score": res.score,
                "payload": res.payload
            })
        return results
